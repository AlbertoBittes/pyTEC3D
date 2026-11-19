"""The DOF system of a model: one MFEM space per DOF field, the element library terms assembled with MFEM integrators.

Spaces. A DOF field gets one parallel space on the whole mesh: H1 (``LAGRANGE``) or Nedelec (``NEDELEC_ONE``) at the
order of its regions (option2). Its unknowns are the DOFs of the elements of the regions where it is active; the
others are fixed to zero (essential), like the DOFs of the essential boundary conditions.

Terms. Each ``K`` term (test^T coeff trial) becomes a bilinear integrator restricted to the regions where it is
active (attribute markers), its coefficient piecewise by region (coefficients.py): a block (test field, trial field)
of K, or of C / M for a ``dt`` / ``dt(dt)`` trial. Each ``F`` term becomes a linear form integrator.

| term                      | spaces    | integrator                              |
|---------------------------|-----------|-----------------------------------------|
| (c curl u, curl v)        | ND, ND    | CurlCurlIntegrator                      |
| (c u, v)                  | ND, ND    | VectorFEMassIntegrator                  |
| (c u, v)                  | H1, H1    | MassIntegrator                          |
| (c grad u, grad v)        | H1, H1    | DiffusionIntegrator                     |
| (c grad u, v)             | H1 -> ND  | MixedVectorGradientIntegrator           |
| (c u, grad v)             | ND -> H1  | transpose of MixedVectorGradient (c^T)  |
| (f, v) / (f, curl v)      | ND        | VectorFEDomainLF(Curl)Integrator        |
| (f, v) / (f, grad v)      | H1        | DomainLFIntegrator / DomainLFGradIntegrator |

Time steps (time_scheme.py): (K + c_v C + c_a M) u = F - C h_v - M h_a on the block system of the fields, the
essential DOFs eliminated block by block. K, C, M are assembled once (linear); the eliminated system and its solver
are reused while c_v, c_a and the essential DOFs do not change (a step then costs a right-hand side and a solve).

Linear solvers (no gauge):

* Krylov (default): the block rows are scaled to make the system symmetric when possible (A-V: the V rows by
  theta dt), CG then, GMRES otherwise. Preconditioner: AMS on the Nedelec blocks, BoomerAMG on the H1 ones, block
  diagonal - in the variables A' = A + alpha grad V for an edge field A and its potential V (A-V: V is redundant in
  the ungauged formulation, the transformed system is block diagonal). A Nedelec block with a mass term on part of
  the regions only (zero conductivity elsewhere) is singular: its AMS is built on the block plus a small mass
  (``ams_regularization``) on the other regions. With no mass term at all (magnetostatics) AMS is set singular.
  The loads of a singular Nedelec block are made compatible with its kernel (grad phi), as MFEM's ``tesla``
  miniapp: b <- b - M G L^-1 G^T b.
* MUMPS: the monolithic matrix (``HypreParMatrixFromBlocks``) with a small mass (relative 1e-10) on the singular
  blocks, LDL^T when symmetric.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import time

import numpy as np

from . import library
from . import entities
from . import vector_h1 as vh1
from ._mfem import mfem
from .coefficients import Coefficients
from .model import Model, ModelError, Region, field_kind
from .time_scheme import TimeScheme
from . import laws as _laws
from .fields import FieldCoefficients


@dataclass
class FieldSpace:
    """The space of one DOF field."""

    name: str
    family: str                       # LAGRANGE | NEDELEC_ONE
    order: int
    regions: list[Region]             # where it is active
    fec: Any = None
    fes: Any = None
    inactive_tdofs: Any = None        # mfem.intArray: true DOFs of no active element
    keep: list[Any] = field(default_factory=list)

    kind: str = "h1"                  # h1 | nd | oop (2D: the out-of-plane component of a vector field, scalar H1)
    #                                   | vh1 (vector H1: ncomp components, Ordering byNODES)
    ncomp: int = 1                    # components of a vector H1 field
    sfes: Any = None                  # the scalar space of one component (= fes for the other kinds)

    @property
    def nedelec(self) -> bool:
        return self.family == "NEDELEC_ONE"


@dataclass
class ScalarUnknown:
    """A global scalar unknown s: a group of DOFs of a field sharing one value through a shape vector z (true DOFs),
    the field being u = u_free + sum_k z_k s_k. Circuits: VOLT, EMF of a coil (z = 1 on the H1 DOFs of the coil: shape
    function 1 on it), the voltage drop V of a 2D circuit-coupled conductor.

    ``fixed``: a prescribed value (None: free); ``load``: the load on its equation (CURR on VOLT, AMPS on V); after a
    step ``value`` is its value and ``reaction`` the residual of its equation (the current of a VOLT fixed)."""

    field: str
    name: str
    regions: frozenset[int]
    z: Any = None
    dofs: np.ndarray | None = None    # the true DOFs of the group (replaced by z s), default z != 0
    fixed: float | None = None
    load: float = 0.0
    value: float = 0.0
    reaction: float = 0.0


#: fields carried by scalar unknowns only: one value per group (by default per CONSTANT id), as the coupled DOFs of the
#: C++ solver; V only in the circuit-coupled conductor domain
SCALAR_FIELDS = {"VOLT": None, "EMF": None, "V": {"CIRCUIT_COUPLED_CONDUCTOR"}}


class DofSystem:
    """Spaces, forms and solution of the DOF system of a model."""

    def __init__(self, model: Model):
        self.model = model
        self.mesh = model.mesh
        self.dim = self.mesh.Dimension()
        if self.dim not in (2, 3):
            raise ModelError(f"meshes of dimension {self.dim} are not supported")
        self.coefficients = Coefficients(model)
        self.keep: list[Any] = []
        self._build_spaces()
        self.essential: dict[str, list[tuple[Any, Any]]] = {name: [] for name in self.fields}
        self.essential_tdofs: dict[str, np.ndarray] = {}   # extra essential true DOFs (fixed to zero)
        self.boundary_loads: list[tuple[str, Any, Any]] = []  # (field, boundary marker, coefficient)
        self.law_selections = _laws.selections(model)
        self.field_coefficients = FieldCoefficients(self)
        self.newton_tolerance, self.max_newton = 1e-8, 30
        #: "mfem": MFEM's NewtonSolver in residual form (systems without circuit scalars, laws in K terms), else the
        #: own iteration (the change of the solution in the energy norm)
        self.newton_solver = "mfem"
        #: MFEM Newton: also converged when the relative step is below this (None: the residual test only)
        self.newton_step_tolerance = 1e-8
        #: MFEM Newton: also converged when ||u_k - u_k-1|| is below this (None: no absolute step test; the old
        #: solver used 1e-8 - in the units of the unknowns, so model dependent: off by default)
        self.newton_absolute_step_tolerance = None
        #: MFEM Newton: residual evaluations of a line search when the full step does not reduce ||R|| (0: none; on
        #: the iron case it costs more iterations than it saves: off by default)
        self.newton_line_search = 0
        #: MFEM Newton: the reference of the relative residual test, "initial" (||R_0|| of the step, MFEM's) or
        #: "max" (the largest ||R|| seen, across the steps: the old solver's, libMesh's - a looser test)
        self.newton_residual_reference = "initial"
        self.newton_jacobian = "tangent"   # "secant": fixed-point (Picard) iterations, the same residual
        self._law_terms: list[tuple] = []
        self._law_inputs: dict[tuple, Any] = {}
        self._law_coefficients: dict[tuple, Any] = {}
        self._matrices_eff: dict | None = None
        self._matrix_version = 0
        self._build_scalars()
        self.names = [n for n in self.fields if n not in self.carriers]
        sizes = [self.fields[n].fes.GetTrueVSize() for n in self.names]
        self.offsets = _ia(np.concatenate([[0], np.cumsum(sizes)]).astype(np.int32))
        self.global_true_size = sum(self.fields[n].fes.GlobalTrueVSize() for n in self.names)
        self.solution = {name: self._new_gf(f) for name, f in self.fields.items()}
        # state at the end of the last step (true DOFs): u, v = du/dt, a = d2u/dt2
        self.time = 0.0
        self.u, self.v, self.a = ({n: _zeros(self.fields[n]) for n in self.fields} for _ in range(3))
        self._border: dict | None = None
        self.tolerance, self.max_iterations, self.print_level = 1e-12, 2000, 0
        self.max_refinements = 5   # iterative refinement steps on the true residual
        # hypre AMS options for zero-conductivity regions (HYPRE_AMSSetInteriorNodes): off, it slows the A-V solves
        self.ams_interior_nodes, self.ams_projection_frequency = False, 5
        self.transform_tolerance = 1e-8  # largest relative mismatch A_AV x - alpha A_AA G x of a potential transform
        self.transform_report: dict[tuple[str, str], tuple[float, float]] = {}
        self.rotation_axis: tuple | None = None   # (axis, centre) of a rotational periodicity: set_rotation_axis()
        self._rotation_pis: dict[str, tuple] = {}
        #: solver "mumps": MUMPS on the free DOFs only (P^T A P), its ordering ("metis", "parmetis", "scotch",
        #: "ptscotch", "amd", "pord", "auto"), the symbolic analysis reused across steps, MUMPS's own print level
        self.mumps_reduced, self.mumps_ordering, self.mumps_reuse, self.mumps_print_level = True, "auto", True, 0
        #: nonlinear laws on vector H1 fields evaluated at the quadrature points in one vectorised pass per iterate
        #: (QuadratureFunction coefficients) instead of per point inside each block integrator
        self.law_quadrature, self.law_quadrature_order = True, None
        #: law terms of one vector H1 field assembled in one element pass (the extension's tensor integrator)
        self.law_fused = True
        #: the law terms of a vector H1 field in one threaded pass of the extension (Jacobian and residual together)
        self.law_threaded = True
        #: linear terms with vector H1 fields assembled in one element pass (the tensor integrator) instead of
        #: blocks of scalar integrators joined
        self.fused_assembly = True
        self.mumps_stats: dict = {}
        self.ams_regularization = 1e-4   # relative mass added to the zero-conductivity regions in the AMS matrix
        self._matrices: dict | None = None
        self._load_forms: dict | None = None
        self._system: dict | None = None
        self._compat_cache: dict[tuple, dict] = {}
        self._h1_spaces: dict[int, tuple[Any, Any]] = {}
        self._ess_bdr: dict[str, Any] = {}

    # ---- spaces --------------------------------------------------------------------------------------------------

    def _build_spaces(self) -> None:
        by_field: dict[str, FieldSpace] = {}
        for region in self.model.regions:
            for fdef in region.element_type.dof_fields(region.domain):
                # h1 | nd | oop (2D: the out-of-plane component, vector A_z, the scalar V of a z voltage drop) | vh1
                # (nodal vector field: dim components, 3D nodal A, displacements)
                kind = field_kind(fdef, self.dim)
                f = by_field.setdefault(fdef.name, FieldSpace(fdef.name, fdef.family, region.order, [], kind=kind,
                                                              ncomp=self.dim if kind == "vh1" else 1))
                if f.family != fdef.family or f.order != region.order:
                    raise ModelError(f"field {fdef.name}: different finite elements in TYPE {region.type_id}")
                f.regions.append(region)
        self.fields = by_field
        for f in self.fields.values():
            # the model's spaces (its constraint grid functions are on them); vector H1: byNODES, the true DOFs those
            # of the scalar space per component, the order of HypreParMatrixFromBlocks over the component blocks
            f.fec, f.fes, f.sfes = self.model.space(f.family, f.order, f.kind, f.ncomp)
            f.inactive_tdofs = self._inactive_tdofs(f)

    def _build_scalars(self) -> None:
        """The scalar unknowns: per carrier field, one per CONSTANT id of its regions (a coil, a circuit-coupled
        conductor); z = 1 on the DOFs touched by the group's elements."""
        self.scalars: list[ScalarUnknown] = []
        # a list, in field order: a set of strings iterates in a per-process (hash seeded) order, and the collective
        # calls made per field (grid function updates) would then differ between the ranks
        self.carriers: list[str] = []
        for name, f in self.fields.items():
            if name not in SCALAR_FIELDS:
                continue
            domains = SCALAR_FIELDS[name]
            if domains is not None:
                inside = [r for r in f.regions if r.domain in domains]
                if not inside:
                    continue
                if len(inside) != len(f.regions):
                    raise ModelError(f"field {name}: scalar in {sorted(domains)} and spatial elsewhere")
            self.carriers.append(name)
            groups: dict[int, set[int]] = {}
            for r in f.regions:
                groups.setdefault(r.constant, set()).add(r.attribute)
            used = np.zeros(f.fes.GetTrueVSize(), dtype=bool)
            for constant, attrs in sorted(groups.items()):
                touched = self._touched(f, attrs)
                if (touched & used).any():
                    raise ModelError(f"field {name}: the groups of CONSTANT {constant} share DOFs with another group")
                used |= touched
                z = mfem.Vector(f.fes.GetTrueVSize())
                z.GetDataArray()[:] = touched.astype(float)
                self.scalars.append(ScalarUnknown(name, f"{name}[{constant}]", frozenset(attrs), z))

    def add_cut(self, field_name: str, layer: set[int] | list[Region], top, name: str | None = None) -> ScalarUnknown:
        """A cut layer of an edge field (T-phi: the net current of a multiply connected conductor): one layer of
        elements spanning the hole, T = I grad(c) in it, c = 1 on its @p top face (a function of the coordinates
        (n, sdim) -> bool), 0 on the other. All the DOFs of @p field_name touched by the layer elements are replaced by
        I z, z = grad c there (zero on the edges in the two faces, the circulation of grad c on the crossing ones):
        one scalar unknown, I, free (its equation: the circulation of H around the conductor) or fixed (``fixed``:
        an imposed current). Call before the first step."""
        f = self.fields[field_name]
        if not f.nedelec:
            raise ModelError(f"a cut needs an edge field, {field_name} is {f.family}")
        attrs = {r.attribute if isinstance(r, Region) else int(r) for r in layer}
        h1 = self._h1_space(f.order)
        c = mfem.ParGridFunction(h1)
        coeff = _IndicatorCoefficient(top, self.dim)
        c.ProjectCoefficient(coeff)
        grad = mfem.ParDiscreteLinearOperator(h1, f.fes)
        grad.AddDomainInterpolator(mfem.GradientInterpolator())
        grad.Assemble()
        grad.Finalize()
        G = grad.ParallelAssemble()
        ct = mfem.Vector(h1.GetTrueVSize())
        c.ParallelProject(ct)
        z = mfem.Vector(f.fes.GetTrueVSize())
        G.Mult(ct, z)
        inside = self._touched(f, attrs)
        z.GetDataArray()[~inside] = 0.0
        sc = ScalarUnknown(field_name, name or f"{field_name}.cut{len(self.scalars)}", frozenset(attrs), z, inside)
        self.scalars.append(sc)
        self.keep.extend([c, coeff, grad, G])
        self._system = None
        self._border = None
        return sc

    def scalar(self, field_name: str, constant: int) -> ScalarUnknown:
        """The scalar unknown of @p field_name of the group of CONSTANT id @p constant."""
        for s in self.scalars:
            if s.name == f"{field_name}[{constant}]":
                return s
        raise ModelError(f"no scalar unknown {field_name} for CONSTANT {constant}")

    def _inactive_tdofs(self, f: FieldSpace) -> Any:
        """True DOFs of the space touched by no element of an active region."""
        if len(f.regions) == len(self.model.regions):
            return mfem.intArray()
        # The diagonal of a mass matrix on the active regions only: nonzero exactly on the DOFs of active elements
        # (all in MFEM: no loop over the elements in Python).
        inactive = np.nonzero(~self._mass_diag(f, set(r.attribute for r in f.regions)))[0]
        return _ia(inactive.astype(np.int32))

    @staticmethod
    def _new_gf(f: FieldSpace) -> Any:
        gf = mfem.ParGridFunction(f.fes)
        gf.Assign(0.0)
        return gf

    # ---- boundary conditions -------------------------------------------------------------------------------------

    def add_essential_boundary(self, field_name: str, boundary_attributes: list[int], value: Any = None,
                               component: int | None = None) -> None:
        """Fixes @p field_name on the boundary elements of the given attributes: to the coefficient @p value (tangential
        trace for an edge field; a vector coefficient for a vector H1 field), zero by default. Vector H1: only the
        @p component (0, 1, 2) if given, @p value then a scalar coefficient."""
        if field_name not in self.fields:
            raise ModelError(f"no DOF field {field_name}")
        n = self.mesh.bdr_attributes.Max() if self.mesh.bdr_attributes.Size() else 0
        marker = _attribute_marker(boundary_attributes, n)
        self.keep.append(marker)
        if value is not None:
            self.keep.append(value)
        f = self.fields[field_name]
        if component is not None and (f.kind != "vh1" or not 0 <= component < f.ncomp):
            raise ModelError(f"field {field_name}: no component {component} (vector H1 fields only)")
        self.essential[field_name].append((marker, value, component))

    def add_boundary_load(self, field_name: str, boundary_attributes: list[int], value: Any) -> None:
        """A natural boundary condition: the boundary integral of @p value times the test function of @p field_name
        (H1: (f, v) on the faces; Nedelec: (f, n x v x n), value a vector) over the boundary elements of the given
        attributes, added to F at every step (the coefficient may change between steps). 2D: times the out-of-plane
        length (the same in all the regions; axisymmetric, times 2 pi r)."""
        if field_name not in self.fields:
            raise ModelError(f"no DOF field {field_name}")
        n = self.mesh.bdr_attributes.Max() if self.mesh.bdr_attributes.Size() else 0
        marker = _attribute_marker(boundary_attributes, n)
        self.boundary_loads.append((field_name, marker, value))
        self._load_forms = None

    def add_essential_interface(self, field_name: str, regions: list[Region] | set[int] | None = None) -> None:
        """Fixes @p field_name to zero on the interface between the regions where it is active and the others (or the
        given @p regions): T-phi, n x T = 0 on the conductor surface. The DOFs touched by elements of both sides
        (two mass diagonals, no element loop)."""
        f = self.fields[field_name]
        inside = {r.attribute for r in f.regions} if regions is None else \
            {r.attribute if isinstance(r, Region) else int(r) for r in regions}
        outside = {r.attribute for r in self.model.regions} - inside
        d_in, d_out = self._touched(f, inside), self._touched(f, outside)
        tdofs = np.nonzero(d_in & d_out)[0].astype(np.int32)
        self.essential_tdofs[field_name] = np.union1d(self.essential_tdofs.get(field_name, np.zeros(0, np.int32)),
                                                      tdofs).astype(np.int32)

    def _touched(self, f: FieldSpace, attributes: set[int]) -> np.ndarray:
        """Boolean over the true DOFs of @p f: touched by an element of @p attributes."""
        if not attributes:
            return np.zeros(f.fes.GetTrueVSize(), dtype=bool)
        return self._mass_diag(f, attributes)

    def _mass_diag(self, f: FieldSpace, attributes: set[int]) -> np.ndarray:
        """Boolean over the true DOFs: the diagonal of the unit mass on the elements of @p attributes is nonzero
        (vector H1: that of the scalar space, per component)."""
        one = mfem.ConstantCoefficient(1.0)
        fes = f.sfes if f.sfes is not None else f.fes
        form = mfem.ParBilinearForm(fes)
        marker = self.model.marker(attributes)
        form.AddDomainIntegrator(mfem.VectorFEMassIntegrator(one) if f.nedelec else mfem.MassIntegrator(one), marker)
        form.Assemble()
        form.Finalize()
        M = form.ParallelAssemble()
        diag = mfem.Vector(fes.GetTrueVSize())
        M.GetDiag(diag)
        return np.tile(diag.GetDataArray() != 0.0, f.ncomp)

    def _component_values(self, f: FieldSpace, value: Any, component: int) -> Any:
        """A vector coefficient that is @p value on @p component, zero on the others (projected on the boundary: the
        other components get their current values back from the essential DOFs not fixed)."""
        e = mfem.Vector(np.eye(f.ncomp)[component])
        c = mfem.ScalarVectorProductCoefficient(value, mfem.VectorConstantCoefficient(e))
        self.keep.extend([e, c])
        return c

    def _essential(self, f: FieldSpace) -> tuple[Any, Any]:
        """(all the essential true DOFs, boundary marker of the essential boundary) of a field; sets their values in
        the solution grid function."""
        n = self.mesh.bdr_attributes.Max() if self.mesh.bdr_attributes.Size() else 0
        union = np.zeros(n, dtype=np.int32)
        gf = self.solution[f.name]
        by_component: dict[int | None, np.ndarray] = {}
        for marker, value, component in self.essential[f.name]:
            m = _np(marker, np.int32)
            if component is None:
                union |= m
            else:
                by_component[component] = by_component.get(component, np.zeros(n, dtype=np.int32)) | m
            if value is not None:
                if f.nedelec:
                    gf.ProjectBdrCoefficientTangent(value, marker)
                elif component is not None:
                    # projected on a copy, the DOFs of that component on these faces copied (the other components
                    # keep their values, possibly prescribed by another condition)
                    tmp = mfem.ParGridFunction(f.fes)
                    tmp.Assign(0.0)
                    tmp.ProjectBdrCoefficient(self._component_values(f, value, component), marker)
                    vdofs = mfem.intArray()
                    f.fes.GetEssentialVDofs(marker, vdofs, component)
                    sel = _np(vdofs) != 0
                    gf.GetDataArray()[sel] = tmp.GetDataArray()[sel]
                else:
                    gf.ProjectBdrCoefficient(value, marker)
        bdr = _ia(union)
        tdofs = mfem.intArray()
        if n:
            f.fes.GetEssentialTrueDofs(bdr, tdofs)
        parts = [_np(tdofs, np.int32)]
        for component, m in sorted(by_component.items()):
            cb, ct = _ia(m), mfem.intArray()
            f.fes.GetEssentialTrueDofs(cb, ct, component)
            parts.append(_np(ct, np.int32))
            self.keep.append(cb)
            union |= m   # the boundary of essential DOFs (kernel analysis of the edge fields: not vector H1)
        parts.append(self._model_constraints(f))
        all_tdofs = np.union1d(np.concatenate(parts), _np(f.inactive_tdofs, np.int32))
        extra = self.essential_tdofs.get(f.name)
        if extra is not None:  # the same on all the ranks (collective below), whatever the local size
            all_tdofs = np.union1d(all_tdofs, extra)
            t = mfem.Vector(f.fes.GetTrueVSize())
            gf.ParallelProject(t)
            t.GetDataArray()[extra] = 0.0
            gf.SetFromTrueDofs(t)
        self.keep.append(bdr)
        return _ia(all_tdofs.astype(np.int32)), bdr

    # ---- the model's constraints and circuit drives -------------------------------------------------------------------

    def _model_constraints(self, f: FieldSpace) -> np.ndarray:
        """The true DOFs fixed by the model's boundary conditions of @p f (``model.constraints``: the fixed marker
        to true DOFs by MFEM's path), their values set in the solution grid function."""
        if not self.model.has_constraints(f.name):
            return np.zeros(0, dtype=np.int32)
        bc = self.model.constraint(f.name)
        tdofs = bc.true_dofs()   # collective (as true_values): has_constraints is the same on every rank
        gf = self.solution[f.name]
        t = gf.GetTrueDofs()
        t.GetDataArray()[tdofs] = bc.true_values()[tdofs]
        gf.SetFromTrueDofs(t)
        return tdofs

    def _fixed_entity_tdofs(self, f: FieldSpace, h1: Any) -> np.ndarray:
        """The true DOFs of the H1 space @p h1 on the mesh entities whose DOFs of @p f are all fixed by the model's
        boundary conditions (and their closure): the potentials vanishing there (kernel of an edge field)."""
        if not self.model.has_constraints(f.name):
            return np.zeros(0, dtype=np.int32)
        dof_fixed = self.model.constraint(f.name).synchronized().GetDataArray() != 0
        key = (f.name, id(h1), _local_key(np.nonzero(dof_fixed)[0]))
        cache = self.__dict__.setdefault("_entity_tdofs", {})
        if key in cache:
            return cache[key]
        topo = self.model.topology
        # the entities all of whose DOFs of f are fixed (vector H1: of the scalar space, all the components), closed
        if f.kind == "vh1":
            dof_fixed = dof_fixed.reshape(f.ncomp, -1).all(axis=0)
        masks = entities.closure(topo, topo.covered(f.sfes, dof_fixed))
        t = topo.ldof_to_ltdof(h1)[topo.entity_dofs(h1, masks)]
        cache[key] = np.unique(t[t >= 0]).astype(np.int32)
        return cache[key]

    def _apply_circuit(self) -> None:
        """The circuit drives of the model (``model.circuit``) on the scalar unknowns."""
        for sc in self.scalars:
            if "[" not in sc.name:
                continue
            constant = int(sc.name.split("[", 1)[1].rstrip("]"))
            spec = self.model.circuit.get((sc.field, constant))
            if spec is not None:
                sc.fixed = spec.get("fixed")
                sc.load = float(spec.get("load") or 0.0)

    # ---- assembly ------------------------------------------------------------------------------------------------

    def _terms(self, group: str) -> dict[tuple, list[Region]]:
        """Distinct terms of a group (K or F) -> the regions where they are active."""
        out: dict[tuple, list[Region]] = {}
        for region in self.model.regions:
            for term in region.element_type.dof_terms(region.domain):
                if term.group != group:
                    continue
                out.setdefault(_term_key(term), []).append(region)
        return out

    def _region_groups(self, regions: list[Region]) -> list[list[Region]]:
        """The regions of a term split by axisymmetry (different weights)."""
        groups: dict[bool, list[Region]] = {}
        for r in regions:
            groups.setdefault(r.axisymmetric and self.dim == 2, []).append(r)
        return list(groups.values())

    def _length(self, region: Region) -> float:
        """2D: the out-of-plane length (constant part): the declared length, times 2 pi if axisymmetric (r apart)."""
        if self.dim != 2:
            return 1.0
        name = region.element_type.out_of_plane_length
        length = float(self.coefficients.scopes[region.attribute].get(name, 1.0)) if name else 1.0
        return length * (2.0 * np.pi if region.axisymmetric else 1.0)

    def _integrators(self, term: library.Term, regions: list[Region], law: tuple | None = None) -> list[Any]:
        """The bilinear integrators of a K term (several for axisymmetric out-of-plane curls); @p law = (selection,
        "secant" | "tangent"): its coefficient from the nonlinear law. [(test component, trial component,
        integrator)]: the components of vector H1 fields (0 for the others), integrators on their scalar spaces."""
        out = []
        kinds = (self.fields[term.trial.field].kind, self.fields[term.test.field].kind)
        for group in self._region_groups(regions):
            if "vh1" in kinds:
                for f, c, (kind, coeff) in self._vh1_integrators(term, group, law):
                    integ = vh1.integrator(kind, coeff)
                    rule = getattr(coeff, "_qf_rule", None)
                    if rule is not None:   # a QuadratureFunction coefficient: the rule of its space
                        integ.SetIntRule(rule)
                    out.append((f, c, integ))
            else:
                integs = self._group_integrators(term, group, law)
                if law is not None and self.law_quadrature and self._law_qs is not None and self._law_qs[1] is not None:
                    for integ in integs:   # the law at the points of the QuadratureSpace: its rule
                        integ.SetIntRule(self._law_qs[1])
                out.extend((0, 0, integ) for integ in integs)
        return out

    def _law_qf_coefficient(self, term: library.Term, regions: list[Region], law: tuple, transform: Any, r_power: int,
                            factor: Any) -> tuple[Any, int]:
        """A law coefficient read from a QuadratureFunction: the law evaluated once per iterate at all the points
        (laws.evaluate on its input projected by MFEM), scalar / vector / matrix QuadratureFunction coefficient (the
        integrators use the rule of the space), times r^r_power (axisymmetric weights)."""
        law_obj, rank = self._law_coefficient(term, regions, law, transform, 0, factor, pointwise=False)
        values = self._law_point_values(law_obj)
        qs = self._law_qs[0]
        store = self._law_qs[3]
        key = ("qfc", id(law_obj))
        width = int(np.prod(values.shape[1:])) if values.ndim > 1 else 1
        if key not in store:
            qf = mfem.QuadratureFunction(qs, width)
            if rank == 0:
                c = mfem.QuadratureFunctionCoefficient(qf)
            elif rank == 1:
                c = mfem.VectorQuadratureFunctionCoefficient(qf)
            else:
                c = _ext().matrix_qf_coefficient(qf, values.shape[1], values.shape[2])
            store[key] = (qf, c, self.coefficients._weighted((c, rank), r_power))
        qf, _, weighted = store[key]
        qf.GetDataArray()[:] = values.reshape(-1)
        return weighted

    def _coefficient_rank(self, term: library.Term, regions: list[Region]) -> int:
        if term.coefficient is None:
            return 0
        scope = self.coefficients.scopes[regions[0].attribute]
        if term.coefficient in scope:
            return int(np.ndim(scope[term.coefficient]))
        return int(np.ndim(self.model.element_loads[term.coefficient])) - 1   # an element load: one row per element

    def _vh1_integrators(self, term: library.Term, regions: list[Region], law: tuple | None = None
                         ) -> list[tuple[int, int, Any]]:
        """The terms with a vector H1 field as blocks of scalar integrators per (test, trial) component (vector_h1.py):
        exact for any coefficient; in cylindrical components when a rotation axis is set (rotational periodicity)."""
        ft, fv = self.fields[term.trial.field], self.fields[term.test.field]
        Pt = vh1.operand_map(ft.kind == "vh1", term.trial.operator, self.dim)
        Pv = vh1.operand_map(fv.kind == "vh1", term.test.operator, self.dim)
        return self._vh1_blocks(term, regions, Pv, Pt, fv, ft, law)

    def _vh1_blocks(self, term: library.Term, regions: list[Region], Pv: np.ndarray, Pt: np.ndarray,
                    fv: FieldSpace, ft: FieldSpace | None, law: tuple | None = None) -> list[tuple[int, int, Any]]:
        """[(f, c, (kind, coefficient))] of the nonzero blocks of D = P_v^T C P_t (ft None: a load, W_t = 1)."""
        dim = self.dim
        rank = self._coefficient_rank(term, regions)
        D = vh1.d_function(Pv, Pt, dim)
        vec_v, vec_t = fv.kind == "vh1", ft is not None and ft.kind == "vh1"
        frame = self.rotation_axis is not None
        if frame and dim != 3:
            raise ModelError("vector H1 fields in cylindrical components: 3D only")
        fr_v, fr_t = frame and vec_v, frame and vec_t
        if law is not None and (fr_v or fr_t):
            raise ModelError(f"the term {term}: nonlinear laws on vector H1 fields in cylindrical components are not "
                             "supported yet")
        law_tensor = None
        if law is not None:   # the law's tensor coefficient (numba, of the iterate); each block a linear map of it
            law_tensor, law_rank = self._law_coefficient(term, regions, law, None, 0, self._length)
            if law_rank not in (0, 2) or dim != 3:
                raise ModelError(f"the term {term}: a law on a vector H1 field needs a scalar or a 3 x 3 tensor (3D)")
            rank = law_rank
        axis, center = (self.rotation_axis if frame else (np.zeros(3), np.zeros(3)))
        # the zero pattern of the blocks, from a random coefficient of the rank (the same on all the ranks)
        rng = np.random.default_rng(12345)
        sample = D(rng.standard_normal((3,) * rank) if rank else 1.0, rank)
        if fr_v or fr_t:
            sample = abs(sample) + abs(vh1.sample_frame(sample, fr_v, fr_t, axis, center, rng))
        tol = 1e-12 * max(float(np.max(np.abs(sample))), 1e-300)
        out = []
        for f in range(fv.ncomp):
            for c in range(ft.ncomp if ft is not None else 1):
                for kind in vh1.KINDS:
                    if ft is None and kind in ("gv", "gg"):   # a load: no trial gradient
                        continue
                    blk = vh1.block(vec_v, vec_t, dim, f, c, kind)
                    if np.max(np.abs(blk(sample))) <= tol:
                        continue
                    if law_tensor is not None and self._law_quadrature() is not None and self._law_qs[1] is not None:
                        coeff = self._law_qf_block(law_tensor, (f, c, kind), lambda C, blk=blk: blk(D(C, rank)), rank)
                    elif law_tensor is not None:
                        coeff = vh1.law_block(kind, lambda C, blk=blk: blk(D(C, rank)), law_tensor, rank,
                                              self.coefficients.keep)
                    elif fr_v or fr_t:
                        packed = self.coefficients.build(
                            term.coefficient, term.sign, regions, dim,
                            lambda v, r, f=f, c=c, kind=kind: vh1.pack(D(v, r), f, c, kind, fr_v, fr_t, axis, center))[0]
                        coeff = vh1.frame_coefficient(kind, packed, self.coefficients.keep)
                    else:
                        coeff = self.coefficients.build(term.coefficient, term.sign, regions, dim,
                                                        lambda v, r, blk=blk: blk(D(v, r)))[0]
                    out.append((f, c, (kind, coeff)))
        return out

    def _group_integrators(self, term: library.Term, regions: list[Region], law: tuple | None = None) -> list[Any]:
        trial, test = term.trial, term.test
        ft, fv = self.fields[trial.field], self.fields[test.field]
        ops = (trial.operator, test.operator)
        kinds = (ft.kind, fv.kind)
        axi = self.dim == 2 and regions[0].axisymmetric
        rp = 1 if axi else 0

        def C(transform=None, r_power=rp, factor=None):
            if law is not None and self.law_quadrature and self._law_quadrature() is not None \
                    and self._law_qs[1] is not None:
                return self._law_qf_coefficient(term, regions, law, transform, r_power, factor or self._length)
            if law is not None:
                return self._law_coefficient(term, regions, law, transform, r_power, factor or self._length)
            return self.coefficients.build(term.coefficient, term.sign, regions, self.dim, transform,
                                           factor or self._length, r_power)

        keep = self.coefficients._keep
        if self.dim == 3 or "oop" not in kinds:
            coeff, rank = C()
            if kinds == ("nd", "nd") and ops == ("curl", "curl"):
                if self.dim == 2:
                    coeff, rank = C(_zz)
                return [mfem.CurlCurlIntegrator(coeff)]
            if kinds == ("nd", "nd") and ops == ("value", "value"):
                return [mfem.VectorFEMassIntegrator(coeff)]
            if kinds == ("h1", "h1") and ops == ("value", "value") and rank == 0:
                return [mfem.MassIntegrator(coeff)]
            if kinds == ("h1", "h1") and ops == ("grad", "grad"):
                return [mfem.DiffusionIntegrator(coeff)]
            if kinds == ("h1", "nd") and ops == ("grad", "value"):
                return [mfem.MixedVectorGradientIntegrator(coeff)]
            if kinds == ("nd", "h1") and ops == ("value", "grad"):
                if rank == 2:
                    coeff = keep(mfem.TransposeMatrixCoefficient(coeff))
                return [mfem.TransposeIntegrator(mfem.MixedVectorGradientIntegrator(coeff))]
            # scalar unknowns of circuits (VOLT, EMF: H1 fields of shape 1 on a coil) and edge fields, c a vector
            if kinds == ("h1", "nd") and ops == ("value", "value") and rank == 1:
                return [mfem.MixedVectorProductIntegrator(coeff)]
            if kinds == ("nd", "h1") and ops == ("value", "value") and rank == 1:
                return [mfem.MixedDotProductIntegrator(coeff)]
            if kinds == ("h1", "h1") and ops == ("value", "value") and rank == 0:
                return [mfem.MassIntegrator(coeff)]
        elif kinds == ("oop", "oop"):
            if ops == ("value", "value"):
                return [mfem.MassIntegrator(C(_zz)[0])]
            # the gradient of an out-of-plane scalar (2D circuit-coupled V, a voltage drop): -u / L e_z, L the
            # out-of-plane length (2 pi r t axisymmetric): with the weight L, (c grad u, v) = -(c_zz u, v) unweighted
            if ops in (("grad", "value"), ("value", "grad")):
                return [mfem.MassIntegrator(C(_zz, 0, lambda r: -1.0)[0])]
            if ops == ("grad", "grad"):
                return [mfem.MassIntegrator(C(_zz, -rp, lambda r: 1.0 / self._length(r))[0])]
            if ops == ("curl", "curl"):
                # curl(u e_z) = s R grad u + axi (0, u / r), R grad u = (du/dy, -du/dx), s = -1 axisymmetric
                out = [mfem.DiffusionIntegrator(C(_rt_c_r)[0])]
                if axi:
                    out.append(mfem.TransposeIntegrator(mfem.MixedDirectionalDerivativeIntegrator(C(_axi_q1, 0)[0])))
                    out.append(mfem.MixedDirectionalDerivativeIntegrator(C(_axi_q2, 0)[0]))
                    out.append(mfem.MassIntegrator(C(_c22, -1)[0]))
                return out
        raise ModelError(f"no MFEM integrator for the term {term} ({ft.kind} -> {fv.kind}, dimension {self.dim})")

    def _lf_integrators(self, term: library.Term, regions: list[Region]) -> list[Any]:
        """[(component, integrator)]: on the scalar space of the component (0 for the fields not vector H1)."""
        out = []
        for group in self._region_groups(regions):
            if self.fields[term.test.field].kind == "vh1":
                out.extend(self._vh1_lf_integrators(term, group))
            else:
                out.extend((0, integ) for integ in self._group_lf_integrators(term, group))
        return out

    def _vh1_lf_integrators(self, term: library.Term, regions: list[Region]) -> list[tuple[int, Any]]:
        """Loads on a vector H1 field per component: g^T (P_v w_v), the blocks of D = P_v^T g (vector_h1.py)."""
        fv = self.fields[term.test.field]
        Pv = vh1.operand_map(True, term.test.operator, self.dim)
        blocks = self._vh1_blocks(term, regions, Pv, np.ones((1, 1)), fv, None)
        return [(f, vh1.lf_integrator(kind, coeff)) for f, _, (kind, coeff) in blocks]

    def _group_lf_integrators(self, term: library.Term, regions: list[Region]) -> list[Any]:
        fv = self.fields[term.test.field]
        op = term.test.operator
        axi = self.dim == 2 and regions[0].axisymmetric
        rp = 1 if axi else 0

        def C(transform=None, r_power=rp):
            return self.coefficients.build(term.coefficient, term.sign, regions, self.dim, transform, self._length,
                                           r_power)

        if fv.kind == "oop":
            if op == "value":
                return [mfem.DomainLFIntegrator(C(_zz)[0])]
            if op == "curl":
                out = [mfem.DomainLFGradIntegrator(C(_axi_rt if axi else _rt)[0])]
                if axi:
                    out.append(mfem.DomainLFIntegrator(C(_comp1, 0)[0]))
                return out
        else:
            coeff, rank = C()
            if fv.kind == "nd" and op == "value" and rank == 1:
                return [mfem.VectorFEDomainLFIntegrator(coeff)]
            if fv.kind == "nd" and op == "curl" and rank == 1 and self.dim == 3:
                return [mfem.VectorFEDomainLFCurlIntegrator(coeff)]
            if fv.kind == "h1" and op == "value" and rank == 0:
                return [mfem.DomainLFIntegrator(coeff)]
            if fv.kind == "h1" and op == "grad" and rank == 1:
                return [mfem.DomainLFGradIntegrator(coeff)]
        raise ModelError(f"no MFEM linear form integrator for the term {term} ({fv.kind}, dimension {self.dim})")

    # ---- assembly ------------------------------------------------------------------------------------------------

    # ---- nonlinear laws -------------------------------------------------------------------------------------------

    def _law_of(self, coefficient: str | None, region: Region):
        for sel in self.law_selections:
            if coefficient in sel.replaces and region in sel.regions:
                return sel
        return None

    def _law_input(self, sel, regions: list[Region]) -> Any:
        key = (sel.name, sel.row, tuple(r.attribute for r in regions))
        if key not in self._law_inputs:
            c, rank = self.field_coefficients.coefficient(sel.input, regions)
            if rank != 1:
                raise ModelError(f"law {sel.name}: the input {sel.input} is not a vector")
            self._law_inputs[key] = c
        return self._law_inputs[key]

    def _law_coefficient(self, term: library.Term, regions: list[Region], law: tuple, transform: Any, r_power: int,
                         factor: Any, pointwise: bool = True) -> tuple[Any, int]:
        sel, kind = law
        names = {None: None if self.dim == 3 else "_first2", _zz: "_zz", _rt_c_r: "_rt_c_r", _c22: "_c22",
                 _axi_q1: "_axi_q1", _axi_q2: "_axi_q2"}
        if transform not in names:
            raise ModelError(f"law {sel.name}: the term {term} needs a transform not supported with laws")
        factors = {round(float(factor(r)), 14) for r in regions}
        if len(factors) != 1:
            raise ModelError(f"law {sel.name}: regions with different out-of-plane lengths in one term")
        key = (_term_key(term), sel.name, sel.row, kind, tuple(r.attribute for r in regions), names[transform], r_power,
               factors_key := tuple(sorted(factors)), pointwise)
        if key in self._law_coefficients:   # compiled once: it reads the iterate through the grid functions
            return self._law_coefficients[key]
        del factors_key
        inp = self._law_input(sel, regions)
        c, rank = _laws.build_coefficient(sel, term.coefficient, kind, self.coefficients.scopes[regions[0].attribute],
                                          inp, inp.GetVDim(), term.sign, factors.pop(), names[transform], self.keep,
                                          pointwise=pointwise)
        c._law_input = inp
        c._law_selection = (sel, regions)
        self._law_coefficients[key] = self.coefficients._weighted((c, rank), r_power)
        return self._law_coefficients[key]

    def _law_quadrature(self) -> tuple | None:
        """(QuadratureSpace, rule, point coordinates) of the vectorised law path, None when it does not apply (meshes
        of several geometries: the integrators take one rule; self.law_quadrature False). Order 2 p + 1 (p the highest
        field order; law_quadrature_order to change it)."""
        if "_law_qs" not in self.__dict__:
            self._law_qs = None
            topo = self.model.topology
            geoms = np.unique(topo._geometries("elem"))
            from ._mfem import MPI
            comm = self.model.comm if hasattr(self.model.comm, "allgather") else MPI.COMM_WORLD
            all_geoms = set().union(*comm.allgather({int(g) for g in geoms}))
            if self.law_quadrature and all_geoms:
                # 2 p + 1 (Gauss 2 x 2 x 2 for linear hexahedra): the rule of the old solver (libMesh's default) - the
                # law is evaluated at these points, the nonlinear solution depends on them
                order = self.law_quadrature_order or (2 * max(f.order for f in self.fields.values()) + 1)
                qs = mfem.QuadratureSpace(self.mesh, order)
                # one rule for the block integrators (one geometry); the fused integrator reads its space's rules
                rule = mfem.IntRules.Get(int(next(iter(all_geoms))), order) if len(all_geoms) == 1 else None
                xq = mfem.QuadratureFunction(qs, 3)
                coords = mfem.VectorGridFunctionCoefficient(topo._coordinates())
                coords.Project(xq)
                X = np.array(xq.GetDataArray()).reshape(-1, 3) if self.mesh.SpaceDimension() == 3 else \
                    np.hstack([np.array(xq.GetDataArray()).reshape(-1, 2), np.zeros((qs.GetSize(), 1))])
                self._law_qs = (qs, rule, X, {})
        return self._law_qs

    def _law_qf_block(self, law: Any, block: tuple, block_of: Any, rank: int) -> Any:
        """A block coefficient of a law term on the vector H1 path, vectorised: the law evaluated once per iterate at
        all the quadrature points (its input projected by MFEM, the law in one compiled loop: laws.evaluate), the block
        = L vec(law) (numpy) stored in a QuadratureFunction, read by the integrators through its coefficient."""
        qs, rule, X, store = self._law_qs
        values = self._law_point_values(law).reshape(len(X), -1)
        basis = [1.0] if rank == 0 else [np.eye(9)[k].reshape(3, 3) for k in range(9)]
        L = np.stack([np.asarray(block_of(e), dtype=float).reshape(-1) for e in basis], axis=1)   # (out, n)
        key = (id(law), block)
        if key not in store:
            qf = mfem.QuadratureFunction(qs, L.shape[0])
            if block[2] == "vv":
                c = mfem.QuadratureFunctionCoefficient(qf)
            elif block[2] == "gg":
                c = _ext().matrix_qf_coefficient(qf, 3, 3)
            else:
                c = mfem.VectorQuadratureFunctionCoefficient(qf)
            c._qf_rule = rule
            store[key] = (qf, c)
        qf, c = store[key]
        qf.GetDataArray()[:] = (values @ L.T).reshape(-1)
        return c

    def _tangent(self, term: library.Term, sel, region: Region) -> bool:
        """The Jacobian of a law term uses the tangent when its trial (dt included) is a trial of the law input with a
        sign alone as coefficient (B = curl(A), H = T - grad(PHI)), the secant otherwise."""
        trials = {(t.trial.field, t.trial.operator, t.trial.dt)
                  for t in self.field_coefficients.terms(sel.input, region) if t.trial is not None and t.coefficient is None}
        return (term.trial.field, term.trial.operator, term.trial.dt) in trials

    def _assemble_law_matrices(self, kind: str, products: bool = False) -> dict[tuple[str, str, str], Any]:
        """The law terms with their secant (@p kind "secant") or their Jacobian coefficient ("jacobian": tangent or
        secant by term) at the current iterate (the solution and velocity grid functions)."""
        forms: dict[tuple[str, str, str], Any] = {}
        self._law_values = {}   # the law at the quadrature points of this iterate (vectorised path), per coefficient
        fused: dict[tuple, list] = {}
        for term, sel, regions in self._law_terms:
            which = "secant" if kind == "secant" or self.newton_jacobian == "secant" else (
                "tangent" if self._tangent(term, sel, regions[0]) else "secant")
            if self._fused_law(term):
                fused.setdefault((term.matrix, term.test.field, tuple(r.attribute for r in regions)), []).append(
                    (term, sel, regions, which))
                continue
            integs = self._integrators(term, regions, (sel, which))
            marker = self.model.marker(regions)
            k = (term.matrix, term.test.field, term.trial.field)
            if k not in forms:
                forms[k] = self._component_forms(self.fields[k[2]], self.fields[k[1]])
            for i, j, integ in integs:
                forms[k][(i, j)].AddDomainIntegrator(integ, marker)
            forms[k][(0, 0)]._keep = getattr(forms[k][(0, 0)], "_keep", []) + [*integs, marker]
        # zeros kept (skip_zeros 0): the sparsity does not depend on the iterate (B = 0: zero off-diagonal tangent
        # entries), so a direct solver's symbolic analysis stays valid across the Newton iterations and the steps
        out = {k: self._join(f, skip_zeros=0) for k, f in forms.items()}
        self._law_products = {}
        for (m, fname, attrs), items in fused.items():
            k = (m, fname, fname)
            if self.law_threaded and m == "K":
                # one threaded pass of the extension per iterate: the Jacobian and the residual together
                A, v = self._threaded_law(fname, attrs, items)
                if not products:
                    A = A.get()
                if products:
                    if k in self._law_products:
                        v.GetDataArray()[:] += self._law_products[k].GetDataArray()
                    self._law_products[k] = v
                else:
                    out[k] = mfem.Add(1.0, out[k], 1.0, A) if k in out else A
                continue
            if products and m == "K" and self._law_qs[1] is not None:
                # the secant is needed only through S u_k (the Newton right-hand side): its residual vector at the
                # current iterate, no matrix (the solution grid functions hold u_k)
                v = self._fused_law_product(fname, attrs, items)
                if k in self._law_products:
                    v.GetDataArray()[:] += self._law_products[k].GetDataArray()
                self._law_products[k] = v
                continue
            A = self._fused_law_matrix(fname, attrs, items)
            out[k] = mfem.Add(1.0, out[k], 1.0, A) if k in out else A
        return out

    def _threaded_law(self, fname: str, attrs: tuple, items: list) -> tuple[Any, Any]:
        """(Jacobian matrix, residual true DOF vector S u) of the law terms of a vector H1 field at the current iterate,
        from ONE threaded element pass of the extension's LawAssembler (cached for the iterate: the residual and the
        gradient of a Newton iteration share it). The law values (tangent and secant) at the points, by MFEM's
        vectorised input projection and laws.evaluate; D built in the kernel."""
        f = self.fields[fname]
        gf = self.solution[fname]
        u = gf.GetDataArray()
        key = (fname, attrs, hash(u.tobytes()))
        cache = self.__dict__.setdefault("_threaded_cache", {})
        if key in cache:
            return cache[key]
        qs = self._law_qs[0]
        store = self._law_qs[3]
        akey = ("assembler", fname, attrs)
        if akey not in store:
            elements = np.nonzero(np.isin(self.model.attributes, np.asarray(attrs)))[0].astype(np.int32)
            terms = []
            for term, sel, regions, which in items:
                Pt = vh1.operand_map(True, term.trial.operator, self.dim)
                Pv = vh1.operand_map(True, term.test.operator, self.dim)
                _, rank = self._law_coefficient(term, regions, (sel, "secant"), None, 0, self._length, pointwise=False)
                terms.append((np.ascontiguousarray(Pv), np.ascontiguousarray(Pt), int(rank)))
            store[akey] = _ext().LawAssembler(f.fes, qs, elements, terms)
        assembler = store[akey]
        prof = self.__dict__.setdefault("law_profile", {})
        t0 = time.perf_counter()
        tangent, secant = [], []
        for term, sel, regions, _which in items:
            # the Jacobian's coefficient whatever the caller asked (the residual and the gradient share the pass)
            which = "secant" if self.newton_jacobian == "secant" else (
                "tangent" if self._tangent(term, sel, regions[0]) else "secant")
            law_t, _ = self._law_coefficient(term, regions, (sel, which), None, 0, self._length, pointwise=False)
            law_s, _ = self._law_coefficient(term, regions, (sel, "secant"), None, 0, self._length, pointwise=False)
            tangent.append(np.ascontiguousarray(self._law_point_values(law_t).reshape(-1)))
            secant.append(np.ascontiguousarray(self._law_point_values(law_s).reshape(-1)))
        t1 = time.perf_counter()
        assembler.assemble(tangent, secant, np.ascontiguousarray(u), True, True)
        t2 = time.perf_counter()
        v = assembler.true_residual()
        for k, dt in (("law values", t1 - t0), ("threaded element pass", t2 - t1)):
            prof[k] = prof.get(k, 0.0) + dt
        lazy = _LazyMatrix(assembler, prof)   # the true DOF matrix only if a gradient is asked at this iterate
        cache.clear()
        cache[key] = (lazy, v)
        return lazy, v

    def _fused_law_D(self, items: list) -> np.ndarray:
        """D (points, W, W) of the law terms of a fused group at the current iterate."""
        D = None
        for term, sel, regions, which in items:
            law, rank = self._law_coefficient(term, regions, (sel, which), None, 0, self._length, pointwise=False)
            values = self._law_point_values(law)
            Pt = vh1.operand_map(True, term.trial.operator, self.dim)
            Pv = vh1.operand_map(True, term.test.operator, self.dim)
            C = values.reshape(-1, 3, 3) if rank == 2 else values.reshape(-1)
            d = vh1.d_function(Pv, Pt, self.dim)(C, rank)
            D = d if D is None else D + d
        return D

    def _fused_law_product(self, fname: str, attrs: tuple, items: list) -> Any:
        """S u (true DOFs) of the law terms of a fused group, matrix free: w(u) = [u, grad u] at the points (MFEM's
        vectorised QuadratureInterpolator), q = D w (numpy), the extension's linear form integrator of q . w(v)."""
        f = self.fields[fname]
        qs, _, X, store = self._law_qs
        t0 = time.perf_counter()
        D = self._fused_law_D(items)
        gf = self.solution[fname]
        qv, qg = mfem.QuadratureFunction(qs, f.ncomp), mfem.QuadratureFunction(qs, 3 * f.ncomp)
        mfem.VectorGridFunctionCoefficient(gf).Project(qv)
        mfem.GradientGridFunctionCoefficient(gf).Project(qg)
        # gradients: MFEM's layout gf_vdim x sdim (component fastest) -> w's order d_b u_c at 3 c + b
        grads = np.array(qg.GetDataArray()).reshape(-1, 3, f.ncomp).transpose(0, 2, 1).reshape(-1, 3 * f.ncomp)
        w = np.hstack([np.array(qv.GetDataArray()).reshape(-1, f.ncomp), grads])
        q = np.matmul(D, w[:, :, None])[:, :, 0]
        key = ("lf", fname, attrs)
        if key not in store:
            qq = mfem.QuadratureFunction(qs, q.shape[1])
            lf = mfem.ParLinearForm(f.fes)
            integ = _ext().vector_h1_tensor_lf_integrator(qq, f.ncomp)
            marker = self.model.marker(set(attrs))
            lf.AddDomainIntegrator(integ, marker)
            store[key] = (lf, integ, marker, qq)
        lf, _, _, qq = store[key]
        qq.GetDataArray()[:] = q.reshape(-1)
        t1 = time.perf_counter()
        lf.Assemble()
        v = lf.ParallelAssemble()
        prof = self.__dict__.setdefault("law_profile", {})
        prof["residual values"] = prof.get("residual values", 0.0) + t1 - t0
        prof["residual assembly"] = prof.get("residual assembly", 0.0) + time.perf_counter() - t1
        return v

    def _fused_law(self, term: library.Term) -> bool:
        """A law term assembled in one pass by the tensor integrator (vector H1 test and trial of the same field,
        Cartesian components, the vectorised law path)."""
        ft, fv = self.fields[term.trial.field], self.fields[term.test.field]
        return (self.law_fused and ft is fv and ft.kind == "vh1" and self.rotation_axis is None and self.dim == 3
                and self._law_quadrature() is not None)

    def _fused_law_matrix(self, fname: str, attrs: tuple, items: list) -> Any:
        """The law terms of a vector H1 field on some regions, at the current iterate, as one matrix: D = sum of
        P_v^T C(law) P_t per point (numpy, W x W), one QuadratureFunction, the tensor integrator of the extension
        on the vector space (all the components in one element pass), zeros kept (a fixed sparsity)."""
        f = self.fields[fname]
        qs, _, X, store = self._law_qs
        prof = self.__dict__.setdefault("law_profile", {})
        t0 = time.perf_counter()
        D = self._fused_law_D(items)
        W = D.shape[-1]
        t1 = time.perf_counter()
        key = ("fused", fname, attrs)
        if key not in store:
            store[key] = mfem.QuadratureFunction(qs, W * W)
        qf = store[key]
        qf.GetDataArray()[:] = D.reshape(-1)
        # one form per (field, regions), kept: its finalized sparsity is reused - the next assemblies add the element
        # matrices into the existing CSR structure (zeroed) instead of building a new sparse matrix
        fkey = ("form", fname, attrs)
        if fkey not in store:
            form = mfem.ParBilinearForm(f.fes)
            integ = _ext().vector_h1_tensor_integrator(qf, f.ncomp)
            marker = self.model.marker(set(attrs))
            form.AddDomainIntegrator(integ, marker)
            store[fkey] = (form, integ, marker)
            fresh = True
        else:
            fresh = False
        form = store[fkey][0]
        t2 = time.perf_counter()
        if not fresh:
            form.SpMat().GetDataArray()[:] = 0.0   # zero-copy view of the CSR values
        form.Assemble(0)
        form.Finalize(0)
        t3 = time.perf_counter()
        A = form.ParallelAssemble()
        t4 = time.perf_counter()
        for k, v in (("law values + D", t1 - t0), ("qf copy + setup", t2 - t1), ("element assembly", t3 - t2),
                     ("ParallelAssemble", t4 - t3)):
            prof[k] = prof.get(k, 0.0) + v
        A._keep = (store[fkey], qf)
        return A

    def _law_point_values(self, law: Any) -> np.ndarray:
        """The law at all the quadrature points of the vectorised path at the current iterate (cached per assembly):
        its input projected by MFEM (Coefficient::Project), the law in one compiled loop (laws.evaluate)."""
        values = self._law_values.get(id(law))
        if values is None:
            qs, rule, X, _ = self._law_qs
            inp = law._law_input
            Y = self._curl_at_points(law) if rule is not None else None
            if Y is None:
                yq = mfem.QuadratureFunction(qs, inp.GetVDim())
                inp.Project(yq)
                Y = np.array(yq.GetDataArray()).reshape(-1, inp.GetVDim())
            values = _laws.evaluate(law, X, Y)
            self._law_values[id(law)] = values
        return values

    def _curl_at_points(self, law: Any) -> np.ndarray | None:
        """The law input at the quadrature points when it is s curl(u) of a vector H1 field u (B = curl A): the
        gradients of u by MFEM's vectorised QuadratureInterpolator (GradientGridFunctionCoefficient::Project, one
        geometry), the curl in numpy; None otherwise (the input projected point by point)."""
        sel, regions = law._law_selection
        terms = {(t.trial, t.coefficient, t.sign) for r in regions for t in self.field_coefficients.terms(sel.input, r)}
        if len(terms) != 1:
            return None
        trial, cname, sign = terms.pop()
        if trial is None or cname is not None or trial.operator != "curl" or trial.dt:
            return None
        f = self.fields[trial.field]
        if f.kind != "vh1" or self.rotation_axis is not None:
            return None
        qs = self._law_qs[0]
        qg = mfem.QuadratureFunction(qs, 9)
        mfem.GradientGridFunctionCoefficient(self.solution[trial.field]).Project(qg)
        # MFEM's layout gf_vdim x sdim (column major: the component fastest): d_b u_c at c + 3 b
        G = np.array(qg.GetDataArray()).reshape(-1, 3, 3).transpose(0, 2, 1)      # G[q, c, b] = d_b u_c
        return sign * np.stack([G[:, 2, 1] - G[:, 1, 2], G[:, 0, 2] - G[:, 2, 0], G[:, 1, 0] - G[:, 0, 1]], axis=1)

    def _component_forms(self, ft: FieldSpace, fv: FieldSpace) -> dict[tuple[int, int], Any]:
        """The bilinear forms of a (test, trial) field pair per (test, trial) component, on the scalar spaces."""
        same = ft is fv
        return {(i, j): (mfem.ParBilinearForm(ft.sfes) if same else mfem.ParMixedBilinearForm(ft.sfes, fv.sfes))
                for i in range(fv.ncomp) for j in range(ft.ncomp)}

    @staticmethod
    def _join(forms: dict[tuple[int, int], Any], skip_zeros: int = 1) -> Any:
        """Assembles component forms and joins them into one matrix (byNODES true DOFs of vector H1 fields)."""
        mats = {}
        for ij, form in forms.items():
            form.Assemble(skip_zeros)
            form.Finalize(skip_zeros)
            mats[ij] = form.ParallelAssemble()
        if len(mats) == 1:
            A = mats[(0, 0)]
            A._form = forms[(0, 0)]
            return A
        ni = 1 + max(i for i, _ in mats)
        nj = 1 + max(j for _, j in mats)
        arr = mfem.HypreParMatrixArray2D(ni, nj)
        for (i, j), A in mats.items():
            arr[i, j] = A
        A = mfem.HypreParMatrixFromBlocks(arr)
        A._form = (forms, mats, arr)
        return A

    def matrices(self) -> dict[tuple[str, str, str], Any]:
        """The matrices of the current (Newton) iteration: the linear ones plus the Jacobian of the law terms."""
        lin = self.assemble_matrices()
        return self._matrices_eff if self._matrices_eff is not None else lin

    def assemble_matrices(self) -> dict[tuple[str, str, str], Any]:
        """{(K | C | M, test field, trial field): HypreParMatrix} on the true DOFs, before the essential conditions.

        Linear: assembled once (``invalidate()`` to assemble again)."""
        if self._matrices is not None:
            return self._matrices
        forms: dict[tuple[str, str, str], Any] = {}
        fused: dict[tuple, list] = {}
        self._mass_regions = {}      # (matrix, ND field) -> attributes with a (c u, v) term
        self._gauge_coupling = {}    # (matrix, ND field) -> attributes with a (c grad V, u) term (V in H1)
        self._potentials = {}        # ND field -> {H1 field V: matrix of its (c grad V, u) term}
        self._law_terms = []
        for key, all_regions in self._terms("K").items():
            term = _term_of(key)
            # the regions where a nonlinear law replaces the coefficient: their terms are assembled per iteration
            by_law: dict[int, list[Region]] = {}
            regions = []
            for r in all_regions:
                sel = self._law_of(term.coefficient, r)
                if sel is None:
                    regions.append(r)
                else:
                    by_law.setdefault(id(sel), [sel]).append(r)
            for sel, *regs in by_law.values():
                self._law_terms.append((term, sel, regs))
            k = (term.matrix, term.test.field, term.trial.field)
            ft, fv = self.fields[k[2]], self.fields[k[1]]
            ops = (term.trial.operator, term.test.operator)
            attrs = {r.attribute for r in all_regions}
            if ft is fv and ft.nedelec and ops == ("value", "value"):
                self._mass_regions.setdefault((k[0], ft.name), set()).update(attrs)
            if fv.nedelec and not ft.nedelec and ops == ("grad", "value"):
                self._gauge_coupling.setdefault((k[0], fv.name), set()).update(attrs)
                self._potentials.setdefault(fv.name, {})[ft.name] = k[0]
            if not regions:
                continue
            if self._fused_linear(term):
                fused.setdefault((k, tuple(sorted(r.attribute for r in regions))), []).append((term, regions))
                continue
            if k not in forms:
                forms[k] = self._component_forms(ft, fv)
            integs = self._integrators(term, regions)
            marker = self.model.marker(regions)
            self.keep.extend([*integs, marker])
            for i, j, integ in integs:
                forms[k][(i, j)].AddDomainIntegrator(integ, marker)
        mats = {k: self._join(f) for k, f in forms.items()}
        self.keep.extend(forms.values())
        for (k, attrs), items in fused.items():
            A = self._fused_linear_matrix(k, attrs, items)
            mats[k] = mfem.Add(1.0, mats[k], 1.0, A) if k in mats else A
        self._matrices = mats
        return mats

    def _fused_linear(self, term: library.Term) -> bool:
        """A linear term assembled in one element pass by the tensor integrator: a vector H1 test or trial, the other
        H1 too (vector or scalar), Cartesian components (not the cylindrical frame of a rotation axis)."""
        ft, fv = self.fields[term.trial.field], self.fields[term.test.field]
        kinds = {ft.kind, fv.kind}
        return (self.fused_assembly and "vh1" in kinds and kinds <= {"vh1", "h1"} and self.rotation_axis is None
                and ft.order == fv.order)

    def _quadrature(self, order: int) -> tuple:
        """(QuadratureSpace of @p order, its point coordinates (n, 3)), cached."""
        cache = self.__dict__.setdefault("_qspaces", {})
        if order not in cache:
            qs = mfem.QuadratureSpace(self.mesh, order)
            xq = mfem.QuadratureFunction(qs, self.mesh.SpaceDimension())
            mfem.VectorGridFunctionCoefficient(self.model.topology._coordinates()).Project(xq)
            X = np.array(xq.GetDataArray()).reshape(-1, self.mesh.SpaceDimension())
            if X.shape[1] < 3:
                X = np.hstack([X, np.zeros((len(X), 3 - X.shape[1]))])
            cache[order] = (qs, X)
        return cache[order]

    def _coefficient_at_points(self, term: library.Term, regions: list[Region], qs: Any) -> tuple[np.ndarray, int]:
        """The coefficient of a (linear) term at the points of @p qs (MFEM: Coefficient::Project), row major:
        (n,), (n, dim) or (n, dim, dim); with its rank."""
        coeff, rank = self.coefficients.build(term.coefficient, term.sign, regions, self.dim)
        if rank == 0:
            qf = mfem.QuadratureFunction(qs, 1)
            coeff.Project(qf)
            return np.array(qf.GetDataArray()), 0
        if rank == 1:
            qf = mfem.QuadratureFunction(qs, coeff.GetVDim())
            coeff.Project(qf)
            return np.array(qf.GetDataArray()).reshape(-1, coeff.GetVDim()), 1
        h, w = coeff.GetHeight(), coeff.GetWidth()
        qf = mfem.QuadratureFunction(qs, h * w)
        coeff.Project(qf, True)   # transposed: row major per point
        return np.array(qf.GetDataArray()).reshape(-1, h, w), 2

    def _fused_linear_matrix(self, k: tuple, attrs: tuple, items: list) -> Any:
        """The linear terms (matrix, test, trial) of some regions as one matrix: D = sum of P_v^T C P_t per point
        (C: the coefficient projected on the points), the tensor integrator (a mixed form for a scalar side)."""
        _, test, trial = k
        fv, ft = self.fields[test], self.fields[trial]
        order = 2 * max(fv.order, ft.order) + 2 * self.model.topology.mesh_order
        qs, _ = self._quadrature(order)
        D = None
        for term, regions in items:
            C, rank = self._coefficient_at_points(term, regions, qs)
            Pt = vh1.operand_map(ft.kind == "vh1", term.trial.operator, self.dim)
            Pv = vh1.operand_map(fv.kind == "vh1", term.test.operator, self.dim)
            d = vh1.d_function(Pv, Pt, self.dim)(C, rank)
            D = d if D is None else D + d
        Wv, Wt = D.shape[-2:]
        qf = mfem.QuadratureFunction(qs, Wv * Wt)
        qf.GetDataArray()[:] = D.reshape(-1)
        vt, vu = fv.ncomp if fv.kind == "vh1" else 1, ft.ncomp if ft.kind == "vh1" else 1
        integ = _ext().vector_h1_tensor_integrator(qf, vt, vu)
        form = mfem.ParBilinearForm(fv.fes) if fv is ft else mfem.ParMixedBilinearForm(ft.fes, fv.fes)
        marker = self.model.marker(set(attrs))
        form.AddDomainIntegrator(integ, marker)
        form.Assemble()
        form.Finalize()
        A = form.ParallelAssemble()
        self.keep.extend([qf, integ, form, marker])
        return A

    def assemble_loads(self) -> dict[str, Any]:
        """{test field: true DOF vector} of the F terms with the current loads (assembled at every call)."""
        if self._load_forms is None:
            self._load_forms = {}
            for key, regions in self._terms("F").items():
                term = _term_of(key)
                if any(self._law_of(term.coefficient, r) is not None for r in regions):
                    raise ModelError(f"the load term {term}: its coefficient is replaced by a law (not supported yet)")
                integs = self._lf_integrators(term, regions)
                marker = self.model.marker(regions)
                self.keep.extend([*integs, marker])
                name = term.test.field
                for comp, integ in integs:
                    key = (name, comp)
                    if key not in self._load_forms:
                        self._load_forms[key] = mfem.ParLinearForm(self.fields[name].sfes)
                    self._load_forms[key].AddDomainIntegrator(integ, marker)
            for name, marker, value in self.boundary_loads:
                key = (name, -1)   # on the whole space (vector H1: a vector coefficient)
                if key not in self._load_forms:
                    self._load_forms[key] = mfem.ParLinearForm(self.fields[name].fes)
                coeff = value
                if self.dim == 2:
                    lengths = {round(self._length(r), 14) for r in self.model.regions}
                    axi = {r.axisymmetric for r in self.model.regions}
                    if len(lengths) != 1 or len(axi) != 1:
                        raise ModelError("2D boundary loads need the same out-of-plane length in all the regions")
                    if self.fields[name].nedelec:
                        raise ModelError("2D boundary loads on edge fields are not supported")
                    coeff = self.coefficients._keep(mfem.ProductCoefficient(lengths.pop(), value))
                    if axi.pop():
                        coeff = self.coefficients._keep(mfem.ProductCoefficient(self.coefficients.radius_power(1), coeff))
                f = self.fields[name]
                integ = (mfem.VectorFEBoundaryTangentLFIntegrator(coeff) if f.nedelec
                         else mfem.VectorBoundaryLFIntegrator(coeff) if f.kind == "vh1" else mfem.BoundaryLFIntegrator(coeff))
                self.keep.append(integ)
                self._load_forms[key].AddBoundaryIntegrator(integ, marker)
        self.coefficients.refresh_element_loads()
        out = {}
        for (name, comp), lf in self._load_forms.items():
            f = self.fields[name]
            lf.Assemble()
            v = lf.ParallelAssemble()
            if name not in out:
                out[name] = mfem.Vector(f.fes.GetTrueVSize())
                out[name].Assign(0.0)
            dst = out[name].GetDataArray()
            if comp < 0:
                dst += v.GetDataArray()
            else:   # byNODES: the true DOFs of the component, a block of the scalar true DOFs
                ns = f.sfes.GetTrueVSize()
                dst[comp * ns:(comp + 1) * ns] += v.GetDataArray()
        return out

    def invalidate(self) -> None:
        """Assemble the matrices (and rebuild the preconditioners) again at the next step: the model changed."""
        self._matrices = None
        self._system = None

    @property
    def time_order(self) -> int:
        return max(r.element_type.time_order for r in self.model.regions)

    # ---- time steps ----------------------------------------------------------------------------------------------

    def solve_static(self, tolerance: float = 1e-12, max_iterations: int = 2000, print_level: int = 0,
                     solver: str = "auto") -> dict:
        """A static step at the current time (v = a = 0)."""
        return self.step(self.time, transient_effects=False, tolerance=tolerance, max_iterations=max_iterations,
                         print_level=print_level, solver=solver)

    def step(self, time: float, transient_effects: bool = True, theta: float = 1.0, beta: float = 0.25,
             gamma: float = 0.5, tolerance: float = 1e-12, max_iterations: int = 2000, print_level: int = 0,
             solver: str = "auto") -> dict:
        """Solves the step ending at @p time: (K + c_v C + c_a M) u = F - C h_v - M h_a (time_scheme.py).

        @p solver: "auto" (Krylov: CG when the block system is symmetric up to a scaling of its block rows, GMRES
        otherwise; AMS on the Nedelec blocks, BoomerAMG on the H1 ones; potential transforms, block substitution),
        "gmres" (forced, no symmetrization) or "mumps" (the monolithic system, MFEM's MUMPSSolver). The matrix, its
        eliminated form and the preconditioner are reused while the matrices, the time scheme coefficients and the
        essential DOFs do not change.

        Scalar unknowns (circuits) are coupled by bordering: the field system S, solved as above, gives
        u = S^-1 (b - B s), and the scalar equations C^T u + D s = g a small dense system for s; S^-1 B is reused
        with S."""
        self.tolerance, self.max_iterations, self.print_level = tolerance, max_iterations, print_level
        self._apply_circuit()
        scheme = TimeScheme.make(time - self.time, self.time_order, transient_effects, theta, beta, gamma)
        self.assemble_matrices()
        if not self._law_terms:
            report, new_u, hist = self._solve_step(time, scheme, solver, None)
            self._commit(time, scheme, new_u, hist)
            return report
        if self.newton_solver == "mfem" and not self.scalars and all(t.matrix == "K" for t, _, _ in self._law_terms):
            return self._newton_mfem(time, scheme, solver)
        return self._newton(time, scheme, solver)

    def _newton_mfem(self, time: float, scheme: TimeScheme, solver: str) -> dict:
        """The Newton iterations of a step with nonlinear laws by MFEM's NewtonSolver, in residual form: R(u) =
        A u + L(u) - b (A = K + c_v C + c_a M of the linear terms, L the law terms at u - their residual vectors on
        the fused path, else secant matrix products -, b = F - C h_v - M h_a), zero on the essential DOFs; its
        gradient J = A + the law Jacobians, eliminated and solved by the solver of the step (MUMPS or Krylov) with
        homogeneous conditions. Converged when ||R|| <= newton_tolerance ||R_0||."""
        comm = self.mesh.GetComm()
        names = self.names
        coeff = {"K": 1.0, "C": scheme.c_v, "M": scheme.c_a}
        lin = self.assemble_matrices()
        loads = self.assemble_loads()
        ess, X = self._essential_state()
        hist = self._history(scheme)
        offsets = self.offsets
        state = {"x": None, "system": None, "norms": [], "gradients": [], "solves": 0, "iterations": 0,
                 "refinements": 0}
        system_ref = self

        def set_iterate(x):
            for i, n in enumerate(names):
                v = mfem.Vector(np.ascontiguousarray(x.GetBlock(i).GetDataArray() if hasattr(x, "GetBlock") else
                                                     x.GetDataArray()[offsets[i]:offsets[i + 1]]))
                self.solution[n].SetFromTrueDofs(v)

        def blocks_of(x):
            a = np.asarray(x.GetDataArray())
            return {n: a[offsets[i]:offsets[i + 1]] for i, n in enumerate(names)}

        def gradient_system(x):
            # J at x (cached for the same iterate): the law Jacobians added to the linear matrices, eliminated
            key = np.asarray(x.GetDataArray()).tobytes()
            if state["x"] == key and state["system"] is not None:
                return state["system"]
            set_iterate(x)
            JS = self._assemble_law_matrices("jacobian")
            eff = dict(lin)
            for k, A in JS.items():
                eff[k] = mfem.Add(1.0, eff[k], 1.0, A) if k in eff else A
            self._matrices_eff = eff
            self._matrix_version += 1
            system, _ = self._linear_system(scheme, list(ess), solver)
            for i, held in system["held"].items():
                ess[i] = held
            state["x"], state["system"] = key, system
            return system

        # the right-hand side b (its loads made compatible through the system at the initial iterate)
        X0 = mfem.Vector(X.Size())
        X0.Assign(X)
        system0 = gradient_system(X0)
        if system0["triangular"] or system0["held"]:
            # block substitution (static A-V, T-phi, PHI3D) or held fields: not validated in residual form yet (PHI3D
            # converged to a wrong solution): the own iteration
            self._matrices_eff = None
            self._matrix_version += 1
            return self._newton(time, scheme, solver)
        b_full = self._full_rhs(system0, lin, loads, hist, None)
        bvec = np.concatenate([b_full[n].GetDataArray() for n in names])
        ess_idx = [np.asarray(_np(e, np.int64)) + int(offsets[i]) for i, e in enumerate(ess)]
        ess_all = np.concatenate(ess_idx) if ess_idx else np.zeros(0, np.int64)

        class _NewtonResidual(mfem.Operator):
            def __init__(self, n):
                mfem.Operator.__init__(self, n)

            def Mult(self, x, y):
                set_iterate(x)
                u = blocks_of(x)
                r = np.zeros(x.Size())
                ro = {n: r[offsets[i]:offsets[i + 1]] for i, n in enumerate(names)}
                for (m, test, trial), A in lin.items():
                    if test in ro and trial in u and coeff[m] != 0.0:
                        out = mfem.Vector(ro[test].size)
                        A.Mult(mfem.Vector(np.ascontiguousarray(u[trial])), out)
                        ro[test] += coeff[m] * out.GetDataArray()
                SS = system_ref._assemble_law_matrices("secant", products=True)
                for (m, test, trial), A in SS.items():
                    out = mfem.Vector(ro[test].size)
                    A.Mult(mfem.Vector(np.ascontiguousarray(u[trial])), out)
                    ro[test] += out.GetDataArray()
                for (m, test, trial), v in system_ref._law_products.items():
                    ro[test] += v.GetDataArray()
                r -= bvec
                r[ess_all] = 0.0
                y.GetDataArray()[:] = r
                state["norms"].append(float(np.sqrt(comm.allreduce(float(r @ r)))) if hasattr(comm, "allreduce")
                                      else float(np.linalg.norm(r)))

            def GetGradient(self, x):
                state["gradients"].append(state["norms"][-1] if state["norms"] else 0.0)
                gradient_system(x)
                return self

        class _JacobianSolve(mfem.Solver):
            def __init__(self, n):
                mfem.Solver.__init__(self, n)

            def SetOperator(self, op):
                pass

            def Mult(self, r, c):
                system = state["system"]
                Bv = mfem.BlockVector(offsets)
                Bv.GetDataArray()[:] = r.GetDataArray()
                Z = mfem.BlockVector(offsets)
                Z.Assign(0.0)
                system_ref._field_rhs(system, Bv, Z, ess, values=False)
                its, refs = system_ref._solve(system, Bv, Z, ess)
                state["solves"] += 1
                state["iterations"] += its
                state["refinements"] += refs
                c.GetDataArray()[:] = Z.GetDataArray()

        n = int(offsets[len(names)])
        F, Jinv = _NewtonResidual(n), _JacobianSolve(n)
        # MFEM's NewtonSolver, with the extension's line search (full step when ||R|| decreases, else golden section)
        newton = _ext().line_search_newton(self.mesh, self.newton_line_search) if self.newton_line_search \
            else mfem.NewtonSolver(comm)
        newton.iterative_mode = True
        newton.SetSolver(Jinv)
        newton.SetOperator(F)
        newton.SetRelTol(self.newton_tolerance)
        newton.SetAbsTol(0.0)
        newton.SetMaxIter(self.max_newton)
        newton.SetPrintLevel(-1)
        controller = None
        max_ref = self.newton_residual_reference == "max"
        if self.newton_step_tolerance or self.newton_absolute_step_tolerance or max_ref:
            # converged also when the step ||u_k - u_k-1|| is small, relative to ||u_k|| or absolute, or (option
            # "max") when ||R|| <= tol * the largest ||R|| seen, kept across the steps (libMesh's relative residual)
            controller = self.__dict__.get("_newton_controller")
            if controller is None:
                controller = _ext().newton_step_controller(self.mesh, self.newton_step_tolerance or 0.0,
                                                           self.newton_absolute_step_tolerance or 0.0,
                                                           self.newton_tolerance if max_ref else 0.0)
                self._newton_controller = controller
            newton.SetController(controller)
        x = mfem.Vector(n)
        x.Assign(X)
        b = mfem.Vector()
        newton.Mult(b, x)
        self._matrices_eff = None
        self._matrix_version += 1
        new_u = {nm: v.copy() for nm, v in blocks_of(x).items()}
        for name in self.carriers:
            new_u[name] = np.zeros(self.fields[name].fes.GetTrueVSize())
        self._commit(time, scheme, new_u, hist)
        norms = state["norms"]
        system = state["system"]
        return {"time": time, "fields": names, "dofs": self.global_true_size, "solver": system["name"],
                "symmetric": system["symmetric"], "reused": False, "iterations": state["iterations"] or None,
                "refinements": state["refinements"], "scalars": {},
                "true_residual": norms[-1] / norms[0] if norms and norms[0] > 0 else 0.0,
                "converged": bool(newton.GetConverged()),
                # the residual after each Newton iteration (relative), one per iteration
                "newton": [v / norms[0] if norms[0] > 0 else 0.0 for v in (state["gradients"][1:] + [norms[-1]])],
                "newton_iterations": int(newton.GetNumIterations()),
                "newton_solver": "MFEM NewtonSolver" + (" + line search" if self.newton_line_search else ""),
                "residual_evaluations": len(norms), "linear_solves": state["solves"]}

    def _newton(self, time: float, scheme: TimeScheme, solver: str) -> dict:
        """Newton iterations of a step with nonlinear laws: each iteration is a linear step with the Jacobian
        J = K + K_T + c_v (C + C_T) + c_a (M + M_T) and the right-hand side F - C_J h + (K_T - K_S) u_k + (C_T - C_S) v_k
        + (M_T - M_S) a_k (u_k, v_k = c_v u_k + h_v, a_k the iterate; S / T the law terms with the secant / the
        Jacobian coefficient). Converged when the relative change of the solution is below newton_tolerance."""
        comm = self.mesh.GetComm()
        u_k = {n: self.u[n].GetDataArray().copy() for n in self.fields}
        h = {}
        for which, cu, cv, ca in (("v", scheme.hu_v, scheme.hv_v, scheme.ha_v), ("a", scheme.hu_a, scheme.hv_a, scheme.ha_a)):
            for n in self.fields:
                h[(which, n)] = cu * self.u[n].GetDataArray() + cv * self.v[n].GetDataArray() + ca * self.a[n].GetDataArray()
        lin = self.assemble_matrices()
        history = []
        report = None
        for it in range(1, self.max_newton + 1):
            v_k = {n: scheme.c_v * u_k[n] + h[("v", n)] for n in self.fields}
            a_k = {n: scheme.c_a * u_k[n] + h[("a", n)] for n in self.fields}
            for n in self.fields:
                tmp = mfem.Vector(u_k[n].copy())
                self.solution[n].SetFromTrueDofs(tmp)
                self.field_coefficients.set_velocity(n, v_k[n])
            JS = self._assemble_law_matrices("jacobian")
            SS = self._assemble_law_matrices("secant", products=True)
            SV = self._law_products   # S u_k as vectors (fused vector H1 terms), the other secants as matrices
            eff = dict(lin)
            for k, A in JS.items():
                eff[k] = mfem.Add(1.0, eff[k], 1.0, A) if k in eff else A
            self._matrices_eff = eff
            self._matrix_version += 1
            extra: dict[str, Any] = {}
            for (m, test, trial), A in JS.items():
                w = {"K": u_k, "C": v_k, "M": a_k}[m][trial]
                y = extra.setdefault(test, _zeros(self.fields[test]))
                x = mfem.Vector(w.copy())
                A.AddMult(x, y, 1.0)
                if (m, test, trial) in SS:
                    SS[(m, test, trial)].AddMult(x, y, -1.0)
                if (m, test, trial) in SV:
                    y.GetDataArray()[:] -= SV[(m, test, trial)].GetDataArray()
            report, new_u, hist = self._solve_step(time, scheme, solver, extra)
            # the change in the energy norm of the step operator: blind to the kernel of ungauged edge fields
            # (gradients in the regions without conductivity), whose component in a solution is arbitrary - it moves
            # with round-off changes of the law matrices, the fields (B, H, J) not
            num = self._energy(self._system, {n: new_u[n] - u_k[n] for n in self.names})
            den = self._energy(self._system, new_u)
            change = float(np.sqrt(num / den)) if den > 0 else 0.0
            history.append(change)
            u_k = new_u
            if change <= self.newton_tolerance:
                break
        self._matrices_eff = None
        self._matrix_version += 1
        self._commit(time, scheme, u_k, hist)
        report["newton"] = history
        report["converged"] = report["converged"] and history[-1] <= self.newton_tolerance
        return report

    def _energy(self, system: dict, u: dict[str, np.ndarray]) -> float:
        """|u^T A u| with A the (eliminated, row scaled) operator of the step: an energy norm squared of u."""
        x, y = mfem.BlockVector(self.offsets), mfem.BlockVector(self.offsets)
        for i, name in enumerate(self.names):
            x.GetBlock(i).GetDataArray()[:] = u[name]
        system["operator"].Mult(x, y)
        return abs(_global_dot(x, y, self.mesh.GetComm()))

    def _solve_step(self, time: float, scheme: TimeScheme, solver: str, extra: dict | None) -> tuple[dict, dict, dict]:
        """One linear solve of a step (the matrices of matrices(), @p extra added to the right-hand sides):
        (report, the new solution {field: true DOFs}, the history vectors). The state is not changed."""
        coeff = {"K": 1.0, "C": scheme.c_v, "M": scheme.c_a}
        mats = self.matrices()
        loads = self.assemble_loads()
        names = self.names
        comm = self.mesh.GetComm()
        ess, X = self._essential_state()
        hist = self._history(scheme)
        system, reused = self._linear_system(scheme, ess, solver)
        for i, held in system["held"].items():
            ess[i] = held
        b_full = self._full_rhs(system, mats, loads, hist, extra)
        return self._finish_step(time, scheme, system, reused, coeff, mats, loads, hist, ess, X, b_full)

    def _essential_state(self) -> tuple[list[Any], Any]:
        """The essential true DOFs of the block fields and a block vector with the current solution and the essential
        values (the DOFs of the scalar groups of the block fields are essential, zero in u_free)."""
        names = self.names
        X = mfem.BlockVector(self.offsets)
        ess = []
        for i, name in enumerate(names):
            f = self.fields[name]
            gf = self.solution[name]
            gf.SetFromTrueDofs(self.u[name])
            tdofs, bdr = self._essential(f)
            gf.ParallelProject(X.GetBlock(i))
            groups = [sc for sc in self.scalars if sc.field == name]
            if groups:
                idx = np.nonzero(sum((sc.z.GetDataArray() != 0.0) if sc.dofs is None else sc.dofs for sc in groups))[0]
                X.GetBlock(i).GetDataArray()[idx] = 0.0
                tdofs = _ia(np.union1d(_np(tdofs, np.int32), idx).astype(np.int32))
            ess.append(tdofs)
            self._ess_bdr[name] = bdr
        return ess, X

    def _history(self, scheme: TimeScheme) -> dict:
        """The history terms h_v, h_a of the step (true DOF vectors per field)."""
        hist = {}
        for name in self.fields:
            for which, cu, cv, ca in (("v", scheme.hu_v, scheme.hv_v, scheme.ha_v), ("a", scheme.hu_a, scheme.hv_a, scheme.ha_a)):
                if cu == 0.0 and cv == 0.0 and ca == 0.0:
                    continue
                h = mfem.Vector(self.fields[name].fes.GetTrueVSize())
                h.GetDataArray()[:] = (cu * self.u[name].GetDataArray() + cv * self.v[name].GetDataArray()
                                       + ca * self.a[name].GetDataArray())
                hist[(which, name)] = h
        return hist

    def _full_rhs(self, system: dict, mats: dict, loads: dict, hist: dict, extra: dict | None) -> dict:
        """The full right-hand sides b = F - C h_v - M h_a (+ @p extra) of all the fields (the loads of the singular
        edge blocks made compatible with their kernel)."""
        b_full = {}
        for test in self.fields:
            b = _zeros(self.fields[test])
            if test in loads:
                load = loads[test]
                if test in system["clean"]:
                    self._make_compatible(self.fields[test], load, system["clean"][test])
                b.Add(1.0, load)
            for matrix, which in (("C", "v"), ("M", "a")):
                for trial in self.fields:
                    A = mats.get((matrix, test, trial))
                    h = hist.get((which, trial))
                    if A is not None and h is not None:
                        A.AddMult(h, b, -1.0)
            if extra is not None and test in extra:
                b.Add(1.0, extra[test])
            b_full[test] = b
        return b_full

    def _finish_step(self, time, scheme, system, reused, coeff, mats, loads, hist, ess, X, b_full) -> tuple:
        names = self.names
        comm = self.mesh.GetComm()
        Bv = mfem.BlockVector(self.offsets)
        for i, test in enumerate(names):
            Bv.GetBlock(i).Assign(b_full[test])
        X0 = mfem.BlockVector(self.offsets)
        X0.Assign(X)
        self._field_rhs(system, Bv, X0, ess)
        zero_rhs = _global_norm(Bv, comm) == 0.0 and not self.scalars
        iterations = refinements = 0
        if zero_rhs:
            X.Assign(0.0)
        else:
            iterations, refinements = self._solve(system, Bv, X, ess)
        reports = {}
        if self.scalars:
            s_values, extra = self._solve_scalars(system, reused, coeff, mats, b_full, Bv, X, X0, ess, loads, hist)
            iterations += extra
            reports = {sc.name: (sc.value, sc.reaction) for sc in self.scalars}
        r = mfem.BlockVector(self.offsets)
        system["operator"].Mult(X, r)
        b_eff = mfem.BlockVector(self.offsets)   # the right-hand side of the fields with the scalars: b - B s
        b_eff.Assign(Bv)
        if self.scalars:
            for k, Bk in enumerate(self._border["B"]):
                b_eff.Add(-self.scalars[k].value, Bk)
        r -= b_eff
        nb = _global_norm(b_eff, comm)
        true_residual = _global_norm(r, comm) / nb if nb > 0.0 else 0.0
        report = {"time": time, "fields": names, "true_residual": true_residual, "dofs": self.global_true_size,
                  "solver": system["name"], "symmetric": system["symmetric"], "reused": reused,
                  "iterations": iterations if hasattr(system["solver"], "GetNumIterations") else None,
                  "refinements": refinements, "converged": zero_rhs or true_residual <= max(self.tolerance, 1e-300) * 10,
                  "scalars": reports}
        # the new solution: the block fields from X (plus their scalar groups), the carrier fields from their scalars
        new_u = {}
        for i, name in enumerate(names):
            new_u[name] = X.GetBlock(i).GetDataArray().copy()
        for name in self.carriers:
            new_u[name] = np.zeros(self.fields[name].fes.GetTrueVSize())
        for sc in self.scalars:
            new_u[sc.field] += sc.value * sc.z.GetDataArray()
        return report, new_u, hist

    def _commit(self, time: float, scheme: TimeScheme, new_u: dict, hist: dict) -> None:
        """The state at the end of the step: u, v = c_v u + h_v, a = c_a u + h_a; the solution grid functions."""
        for name, u_new in new_u.items():
            for which, c, store in (("v", scheme.c_v, self.v), ("a", scheme.c_a, self.a)):
                h = hist.get((which, name))
                store[name].GetDataArray()[:] = c * u_new + (h.GetDataArray() if h is not None else 0.0)
            self.u[name].GetDataArray()[:] = u_new
            self.solution[name].SetFromTrueDofs(self.u[name])
        for name in self.fields:
            self.field_coefficients.set_velocity(name, self.v[name].GetDataArray())
        self.time = time

    def _field_rhs(self, system: dict, Bv: Any, X: Any, ess: list[Any], values: bool = True) -> None:
        """The right-hand side of the eliminated, scaled block system from the full one (in place): row scaling,
        the eliminated columns (essential values in @p X), the consistency with the kernels, the essential rows."""
        names = self.names
        for i in range(len(names)):
            Bv.GetBlock(i).__imul__(system["scale"][i])
        if values:
            for (i, j), Ae in system["eliminated"].items():
                Ae.AddMult(X.GetBlock(j), Bv.GetBlock(i), -1.0)
        # the whole right-hand side of the edge fields of the potential transforms made consistent with the kernel of
        # their transformed block (gradients vanishing on the conductors), before the essential values are set
        for name, constrained in system["clean_total"].items():
            self._make_compatible(self.fields[name], Bv.GetBlock(names.index(name)), constrained)
        for i in range(len(names)):
            idx = _np(ess[i], np.int64)
            if idx.size:
                Bv.GetBlock(i).GetDataArray()[idx] = X.GetBlock(i).GetDataArray()[idx] if values else 0.0
        self._project_consistent(system, Bv, ess, clean_loads=not values)

    def _solve(self, system: dict, Bv: Any, X: Any, ess: list[Any]) -> tuple[int, int]:
        """Solves the eliminated block system for the right-hand side @p Bv: X keeps its essential values, the free
        DOFs start from zero (the tolerance is relative to the right-hand side; a warm start would make the initial
        residual, the reference of the relative tolerance, tiny). Iterative refinement on the true residual: Krylov
        methods test the preconditioned residual (inflated by the near-kernel of AMS on singular blocks), MUMPS solves
        a regularized matrix. Returns (iterations, refinements)."""
        n = len(self.names)
        comm = self.mesh.GetComm()
        it = system["solver"]
        free = mfem.BlockVector(self.offsets)
        free.Assign(X)
        X.Assign(0.0)
        for i in range(n):
            idx = _np(ess[i], np.int64)
            if idx.size:
                X.GetBlock(i).GetDataArray()[idx] = free.GetBlock(i).GetDataArray()[idx]
        nb = _global_norm(Bv, comm)
        if nb == 0.0:
            return 0, 0
        it.Mult(Bv, X)
        iterations = it.GetNumIterations() if hasattr(it, "GetNumIterations") else 0
        refinements = 0
        r, d = mfem.BlockVector(self.offsets), mfem.BlockVector(self.offsets)
        nr = None
        while True:
            system["operator"].Mult(X, r)
            r *= -1.0
            r += Bv
            for i in range(n):
                r.GetBlock(i).SetSubVector(ess[i], 0.0)
            nr_new = _global_norm(r, comm)
            if nr is not None and nr_new > 0.5 * nr:
                X.Add(-1.0, d)   # no progress (the floor of a singular system): the last correction is undone
                refinements -= 1
                break
            nr = nr_new
            if nr <= self.tolerance * nb or refinements >= self.max_refinements:
                break
            self._project_consistent(system, r, ess, clean_loads=True)
            d.Assign(0.0)
            # the correction only needs the true residual below tolerance * |b|: relative to |r| (already small, at
            # the floor of a singular system its full relative tolerance cannot be reached: CG ran to its cap)
            relaxed = isinstance(it, (_PCG, mfem.CGSolver, mfem.GMRESSolver))
            if relaxed:
                it.SetRelTol(max(self.tolerance, min(0.5, 0.1 * self.tolerance * nb / nr)))
            it.Mult(r, d)
            if relaxed:
                it.SetRelTol(self.tolerance)
            X += d
            iterations += it.GetNumIterations() if hasattr(it, "GetNumIterations") else 0
            refinements += 1
        return iterations, refinements

    def _full_product(self, coeff: dict[str, float], mats: dict, field: str, z: Any, transpose: bool) -> dict[str, Any]:
        """S z (columns of field @p field) or z^T S (its rows), S = K + c_v C + c_a M of all the fields (unscaled, not
        eliminated): {other field: vector}."""
        out: dict[str, Any] = {}
        for (m, test, trial), A in mats.items():
            c = coeff[m]
            if c == 0.0:
                continue
            if not transpose and trial == field:
                y = out.setdefault(test, _zeros(self.fields[test]))
                A.AddMult(z, y, c)
            elif transpose and test == field:
                y = out.setdefault(trial, _zeros(self.fields[trial]))
                A.AddMultTranspose(z, y, c)
        return out

    def _clean_row(self, system: dict, row: dict[str, Any], ess: list[Any]) -> tuple[Any, Any, dict[str, Any]]:
        """A row z^T S (per trial field) split for the scalar equations: (the block-field part made consistent with the
        kernels, zero on the essential DOFs; its raw values there; the carrier-field parts, raw)."""
        names = self.names
        R = mfem.BlockVector(self.offsets)
        R.Assign(0.0)
        for i, name in enumerate(names):
            if name in row:
                R.GetBlock(i).Assign(row[name])
        Re = mfem.BlockVector(self.offsets)
        Re.Assign(0.0)
        for i in range(len(names)):
            idx = _np(ess[i], np.int64)
            if idx.size:
                Re.GetBlock(i).GetDataArray()[idx] = R.GetBlock(i).GetDataArray()[idx]
                R.GetBlock(i).GetDataArray()[idx] = 0.0
        self._project_consistent(system, R, ess, clean_loads=True)
        return R, Re, {k: v for k, v in row.items() if k in self.carriers}

    def _row_dot(self, row: tuple, w: dict[str, Any]) -> float:
        """A row from _clean_row times the vectors @p w of the fields (true DOFs, all fields)."""
        R, Re, carriers = row
        comm = self.mesh.GetComm()
        local = 0.0
        for i, name in enumerate(self.names):
            if name in w:
                local += float(R.GetBlock(i).GetDataArray() @ w[name].GetDataArray())
                local += float(Re.GetBlock(i).GetDataArray() @ w[name].GetDataArray())
        for name, v in carriers.items():
            if name in w:
                local += float(v.GetDataArray() @ w[name].GetDataArray())
        return float(comm.allreduce(local) if hasattr(comm, "allreduce") else local)

    def _solve_scalars(self, system: dict, reused: bool, coeff: dict, mats: dict, b_full: dict, Bv: Any, X: Any,
                       X0: Any, ess: list[Any], loads: dict, hist: dict) -> tuple[np.ndarray, int]:
        """The bordered system of the scalar unknowns: u = y0 - Y s (X = y0 on entry), (D - C^T Y) s = g - C^T y0.

        B_k = S z_k (block rows, scaled, eliminated, made consistent), C^T_k = z_k^T S, D_jk = z_j^T S z_k,
        g_k = z_k^T (F - C h_v - M h_a) + load_k. The rows act on the block fields through their part consistent with
        the kernels (the history through the rows of C and M, the same way: a gauge component of the solution must not
        enter the circuit equations); their part on the essential DOFs acts on the essential values. S^-1 B is reused
        with the field system."""
        names = self.names
        comm = self.mesh.GetComm()
        ns = len(self.scalars)
        iterations = 0
        key = (system["key"], id(system))
        border = self._border
        if not (reused and border is not None and border["key"] == key):
            B, Y, rows, rowsC, rowsM, D = [], [], [], [], [], np.zeros((ns, ns))
            for k, sc in enumerate(self.scalars):
                col = self._full_product(coeff, mats, sc.field, sc.z, transpose=False)
                for j, sj in enumerate(self.scalars):
                    if sj.field in col:
                        D[j, k] = _global_dot(sj.z, col[sj.field], comm)
                Bk = mfem.BlockVector(self.offsets)
                Bk.Assign(0.0)
                for i, name in enumerate(names):
                    if name in col:
                        Bk.GetBlock(i).Assign(col[name])
                self._field_rhs(system, Bk, X0, ess, values=False)
                Yk = mfem.BlockVector(self.offsets)
                Yk.Assign(0.0)
                its, _ = self._solve(system, Bk, Yk, ess)
                iterations += its
                B.append(Bk)
                Y.append(Yk)
                rows.append(self._clean_row(system, self._full_product(coeff, mats, sc.field, sc.z, True), ess))
                rowsC.append(self._clean_row(system, self._full_product({"K": 0.0, "C": 1.0, "M": 0.0}, mats, sc.field, sc.z, True), ess))
                rowsM.append(self._clean_row(system, self._full_product({"K": 0.0, "C": 0.0, "M": 1.0}, mats, sc.field, sc.z, True), ess))
            border = self._border = {"key": key, "B": B, "Y": Y, "rows": rows, "rowsC": rowsC, "rowsM": rowsM, "D": D}
        B, Y, rows, D = border["B"], border["Y"], border["rows"], border["D"]
        h_v = {name: h for (which, name), h in hist.items() if which == "v"}
        h_a = {name: h for (which, name), h in hist.items() if which == "a"}
        g = np.zeros(ns)
        CY = np.zeros((ns, ns))
        Cy0 = np.zeros(ns)
        for k, sc in enumerate(self.scalars):
            F = loads.get(sc.field)
            g[k] = (_global_dot(sc.z, F, comm) if F is not None else 0.0) + sc.load
            g[k] -= self._row_dot(border["rowsC"][k], h_v) + self._row_dot(border["rowsM"][k], h_a)
            R, Re, carriers = rows[k]
            # the essential values act through the raw row; the rest of the block fields through the consistent row
            g[k] -= _global_dot(Re, X0, comm)
            Cy0[k] = _global_dot(R, X, comm)
            for j in range(ns):
                CY[k, j] = _global_dot(R, Y[j], comm)
        M = D - CY
        rhs = g - Cy0
        A = M.copy()
        r = rhs.copy()
        for k, sc in enumerate(self.scalars):
            if sc.fixed is not None:
                A[k, :] = 0.0
                A[k, k] = 1.0
                r[k] = sc.fixed
        s_values = np.linalg.solve(A, r)
        for k, sc in enumerate(self.scalars):
            sc.value = float(s_values[k])
            sc.reaction = float(M[k] @ s_values - rhs[k])  # the residual of its equation: the load it takes
        for k in range(ns):
            X.Add(-s_values[k], Y[k])
        return s_values, iterations

    def _project_consistent(self, system: dict, v: Any, ess: list[Any], clean_loads: bool) -> None:
        """Makes a right-hand side (or residual) @p v consistent with the kernels of the singular system, in place:
        the coupled kernel of the potential transforms (-alpha G x, x) on V - b_V -= b_V - alpha G^T b_A on the
        redundant potentials - and, with @p clean_loads, the gradient kernels of the singular edge blocks without a
        transform (for the right-hand side these are applied to the loads, in step())."""
        names = self.names
        if clean_loads:
            for name, constrained in [*system["clean"].items(), *system["clean_total"].items()]:
                i = names.index(name)
                self._make_compatible(self.fields[name], v.GetBlock(i), constrained)
                v.GetBlock(i).SetSubVector(ess[i], 0.0)
        for ia, iv, alpha, G, extra in system["transforms"]:
            zt = mfem.Vector(G.Width())
            G.MultTranspose(v.GetBlock(ia), zt)
            kept = extra[2]
            bv = v.GetBlock(iv).GetDataArray()
            # the left kernel of the system solved: D z, D = sym_scale / applied scale (1 when symmetrized)
            w = system["left_kernel_weights"]
            bv[kept] -= bv[kept] - alpha * w[ia] / w[iv] * zt.GetDataArray()[kept]

    # ---- linear system -------------------------------------------------------------------------------------------

    def _linear_system(self, scheme: TimeScheme, ess: list[Any], solver: str) -> tuple[dict, bool]:
        """The eliminated block system of a step and its solver, reused when nothing changed."""
        key = (scheme.c_v, scheme.c_a, solver, self._matrix_version, tuple(_signature(e, self.mesh.GetComm()) for e in ess))
        if self._system is not None and self._system["key"] == key:
            return self._system, True
        mats = self.matrices()
        names = self.names
        n = len(names)
        coeff = {"K": 1.0, "C": scheme.c_v, "M": scheme.c_a}
        blocks: dict[tuple[int, int], Any] = {}
        for (matrix, test, trial), A in mats.items():
            c = coeff[matrix]
            if c == 0.0 or test not in names or trial not in names:
                continue
            ij = (names.index(test), names.index(trial))
            blocks[ij] = mfem.Add(1.0, blocks[ij], c, A) if ij in blocks else mfem.Add(c, A, 0.0, A)
        # a field without equation in this step (the time-integrated potential of a static step) keeps its values:
        # all its DOFs essential, an identity block
        held = [i for i in range(n) if (i, i) not in blocks]
        for i in held:
            f = self.fields[names[i]]
            I = self._unit_mass(f)
            ess[i] = _ia(np.arange(f.fes.GetTrueVSize()))
            blocks[(i, i)] = mfem.Add(1.0, I, 0.0, I)   # a copy: scaled and eliminated in place below
        # the scaling of the block rows making the system symmetric, if any; applied except for "gmres" (forced
        # unsymmetric), known anyway: the left kernel of the system solved, for the consistency projections
        sym_scale, symmetrizable = _symmetric_scaling(blocks, n)
        scale, symmetric = (sym_scale, symmetrizable) if solver != "gmres" else ([1.0] * n, False)
        for (i, j), A in blocks.items():
            if scale[i] != 1.0:
                A *= scale[i]
        eliminated = {}
        for (i, j), A in blocks.items():
            if i == j:
                eliminated[(i, j)] = A.EliminateRowsCols(ess[i])
            else:
                eliminated[(i, j)] = A.EliminateCols(ess[j])
                A.EliminateRows(ess[i])
        # which Nedelec fields have a singular block (no gauge): kernel analysis
        # Nedelec fields with a singular block (no gauge): the kernel is grad phi, phi free on the regions without
        # mass term (zero conductivity) and on those whose mass term is coupled to an H1 potential (A-V)
        clean, singular, partial, partial_regions = {}, {}, {}, {}
        mass_of: dict[str, set[int]] = {}
        for i, name in enumerate(names):
            f = self.fields[name]
            if not f.nedelec:
                continue
            mass = set().union(*[self._mass_regions.get((m, name), set()) for m in "KCM" if coeff[m] != 0.0])
            coupled = set().union(*[self._gauge_coupling.get((m, name), set()) for m in "KCM" if coeff[m] != 0.0])
            active = {r.attribute for r in f.regions}
            mass_of[name] = mass
            free = (active - mass) | (mass & coupled)
            singular[name] = not mass
            if free:
                clean[name] = self._kernel_constraints(f, free, ess_bdr=self._ess_bdr[name])
            if mass and active - mass:
                partial[name] = self._interior_nodes(f, mass) if self.ams_interior_nodes else None
                partial_regions[name] = active - mass
        comm = self.mesh.GetComm()
        keep = [blocks, eliminated]
        name_extra = ""
        triangular = None
        exact = dict(blocks)
        # the potential transforms (A-V, T-phi): the preconditioner of the Krylov path, and for both paths the exact
        # consistency of the right-hand sides with the coupled kernel
        transforms = self._potential_transforms(blocks, ess, coeff) if n > 1 else []
        if solver == "mumps":
            # a direct solver needs a regular matrix: a small mass (relative 1e-10) on the singular Nedelec blocks and
            # on the blocks of their potentials (A-V: a floating conductor fixes V up to a constant)
            potentials = {v for a in clean for v in self._potentials.get(a, {})}
            for i, fname in enumerate(names):
                if fname in clean or singular.get(fname) or fname in potentials:
                    M = self._unit_mass(self.fields[fname])
                    A = blocks[(i, i)]
                    eps = 1e-10 * A.FNorm() / M.FNorm()
                    Me = mfem.Add(eps, M, 0.0, M)
                    Me.EliminateBC(ess[i], mfem.Operator.DIAG_ZERO)
                    blocks[(i, i)] = mfem.Add(1.0, A, 1.0, Me)
                    keep += [A, Me]
            arr = mfem.HypreParMatrixArray2D(n, n)
            for i in range(n):
                for j in range(n):
                    arr[i, j] = blocks.get((i, j))
            mono = mfem.HypreParMatrixFromBlocks(arr)
            sym = symmetric and all(s > 0 for s in scale)
            if self.mumps_reduced:
                # MUMPS on the free rows / columns only (P^T A P): the eliminated matrix keeps the constrained rows
                # (identity rows of EliminateRowsCols); the symbolic analysis kept while the free set is the same
                off = np.concatenate([[0], np.cumsum([self.fields[nm].fes.GetTrueVSize() for nm in names])])
                fixed = np.concatenate([_np(ess[i]) + off[i] for i in range(n)]) if n else np.zeros(0, np.int32)
                free = np.setdiff1d(np.arange(off[-1], dtype=np.int32), fixed).astype(np.int32)
                mkey = (tuple(_signature(e, comm) for e in ess), sym, self.mumps_ordering)
                cached = getattr(self, "_mumps_cache", None)
                if cached is not None and cached[0] == mkey:
                    it = cached[1]
                    it.SetOperator(mono)
                else:
                    it = _ext().reduced_mumps(mono, free, symmetric=sym, ordering=self.mumps_ordering,
                                              reuse=self.mumps_reuse, print_level=self.mumps_print_level)
                    self._mumps_cache = (mkey, it)
                rap, fact, size, analysed = _ext().reduced_mumps_stats(it)
                prof = self.__dict__.setdefault("law_profile", {})
                prof["MUMPS analysis+factorization"] = prof.get("MUMPS analysis+factorization", 0.0) + rap + fact
                self.mumps_stats = {"rap": rap, "factorization": fact, "unknowns": size, "reused_analysis": not analysed}
            else:
                it = _mumps(mono, sym)
            prec = None
            op = mfem.BlockOperator(self.offsets)  # the exact (unregularized) operator, for the residual
            for (i, j), A in exact.items():
                op.SetBlock(i, j, A)
            keep.append(op)
            keep += [arr, mono]
            name = "MUMPS"
        else:
            precs = []
            for i, fname in enumerate(names):
                f = self.fields[fname]
                if f.nedelec:
                    P = blocks[(i, i)]
                    if fname in partial and not self.ams_interior_nodes:
                        # AMS of a block with a mass term on part of the regions only is singular: it is built on the
                        # block plus a small mass on the other (zero conductivity) regions, an SPD preconditioner of
                        # the exact block
                        P = self._regularized(f, P, partial_regions[fname], ess[i])
                        keep.append(P)
                    p = mfem.HypreAMS(P, f.fes)
                    if self.rotation_axis is not None:
                        pis = self._rotation_interpolations(f)
                        _ext().ams_set_interpolations(p, *pis)
                        keep.append(pis)
                    if singular[fname]:
                        p.SetSingularProblem()
                    elif fname in partial and self.ams_interior_nodes:
                        _ext().ams_set_interior_nodes(p, partial[fname], self.ams_projection_frequency)
                        keep.append(partial[fname])
                else:
                    p = mfem.HypreBoomerAMG(blocks[(i, i)])
                    if f.kind == "vh1":
                        p.SetSystemsOptions(f.ncomp, True)   # the unknown approach, byNODES
                p.SetPrintLevel(0)
                precs.append(p)
            if n == 1:
                op, prec = blocks[(0, 0)], precs[0]
            else:
                op = mfem.BlockOperator(self.offsets)
                for (i, j), A in blocks.items():
                    op.SetBlock(i, j, A)
                diag = mfem.BlockDiagonalPreconditioner(self.offsets)
                for i, p in enumerate(precs):
                    diag.SetDiagonalBlock(i, p)
                order = None if transforms or symmetric else self._triangular_order(blocks, n)
                if transforms:
                    prec = _TransformedPreconditioner(comm, self.offsets, diag, transforms)
                    keep.append(diag)
                    name_extra = " (potential transformed)"
                elif order is not None:
                    prec = _TriangularPreconditioner(comm, self.offsets, blocks, precs, order)
                    keep.append(diag)
                    name_extra = " (block triangular)"
                    triangular = order
                else:
                    prec = diag
            # CG needs an SPD preconditioner: AMS of a block with a mass term on part of the regions only (zero
            # conductivity elsewhere) is not, GMRES is used then (and for unsymmetric systems)
            if symmetric and (not partial or not self.ams_interior_nodes):
                it, name = _PCG(comm), "CG"
            else:
                it, name = mfem.GMRESSolver(comm), "GMRES"
                it.SetKDim(100)
            it.SetRelTol(self.tolerance)
            it.SetAbsTol(0.0)
            it.SetMaxIter(self.max_iterations)
            it.SetPrintLevel(self.print_level)
            it.SetPreconditioner(prec)
            it.SetOperator(op)
            keep += [precs, op, prec]
            name = (f"{name} + {'AMS' if self.fields[names[0]].nedelec else 'AMG'}" + (" block-diagonal" if n > 1 else "")
                    + (name_extra if n > 1 else ""))
        if triangular is not None:
            # block triangular (static A-V, T-phi, PHI3D): solved exactly by block substitution, one Krylov solve per
            # block (CG + AMS / AMG; the loads of a singular edge block made compatible), no outer iteration
            inner = []
            for i, fname in enumerate(names):
                f = self.fields[fname]
                cg = mfem.CGSolver(comm)
                cg.SetRelTol(self.tolerance)
                cg.SetAbsTol(0.0)
                cg.SetMaxIter(self.max_iterations)
                cg.SetPrintLevel(self.print_level)
                cg.SetPreconditioner(precs[i])
                cg.SetOperator(blocks[(i, i)])
                inner.append(cg)
            compat = {names.index(k): (self.fields[k], c) for k, c in clean.items()}
            it = _BlockSubstitution(comm, self.offsets, blocks, inner, triangular, compat, self._make_compatible, ess)
            name = "block substitution: " + ", ".join(
                f"{fname} CG + {'AMS' if self.fields[fname].nedelec else 'AMG'}" for fname in (names[i] for i in triangular))
            keep += [inner, it]
        # with the potential transforms (symmetric systems): the coupled kernel is made consistent on V (step()), the
        # rest of the kernel of the edge field, grad phi with phi = 0 on the nodes of its mass regions, on the whole
        # right-hand side of the edge field (instead of the loads only)
        clean_total = {}
        if symmetrizable:
            for ia, iv, *_ in transforms:
                a_name = names[ia]
                f = self.fields[a_name]
                clean.pop(a_name, None)
                if {r.attribute for r in f.regions} - mass_of.get(a_name, set()):
                    clean_total[a_name] = self._mass_node_constraints(f, mass_of[a_name], self._ess_bdr[a_name])
        self._system = {"key": key, "solver": it, "operator": op, "prec": prec, "clean_total": clean_total,
                        "held": {i: ess[i] for i in held},
                        "transforms": transforms if symmetrizable else [],
                        "left_kernel_weights": [sym_scale[i] / scale[i] for i in range(n)], "name": name, "scale": scale, "symmetric": symmetric,
                        "eliminated": eliminated, "clean": clean, "keep": keep,
                        "triangular": triangular is not None}
        return self._system, False

    def _potential_transforms(self, blocks: dict, ess: list[Any], coeff: dict[str, float]) -> list[tuple]:
        """The changes of variables of the preconditioner for an edge field A and a potential V coupled by a
        (c grad V, v) term: [(i_A, i_V, alpha, G)].

        Where both exist the mass and coupling terms are the energy of c (A + alpha grad V) (A-V: alpha = 1 / c_v,
        T-phi: H = T - grad phi, alpha = -1): with A' = A + alpha G V (G the discrete gradient, exact) the block
        system is block diagonal there, V redundant (the ungauged kernel). alpha is found from the blocks:
        A_AV x = alpha A_AA G x for any x (checked on a random x); a block-diagonal preconditioner (AMS, AMG) applied
        to the transformed variables then captures the coupling."""
        out = []
        names = self.names
        comm = self.mesh.GetComm()
        for a_name, potentials in getattr(self, "_potentials", {}).items():
            for v_name in potentials:
                ia, iv = names.index(a_name), names.index(v_name)
                AV, AA = blocks.get((ia, iv)), blocks.get((ia, ia))
                if AV is None or AA is None:
                    continue
                fa, fv = self.fields[a_name], self.fields[v_name]
                grad = mfem.ParDiscreteLinearOperator(fv.fes, fa.fes)
                grad.AddDomainInterpolator(mfem.GradientInterpolator())
                grad.Assemble()
                grad.Finalize()
                G = grad.ParallelAssemble()
                # the potentials V whose gradient touches an essential DOF of A are not redundant (T-phi: phi on the
                # conductor surface, n x T = 0 there): left out of the transform, with the essential DOFs of V
                ind = mfem.Vector(G.Height())
                ind.Assign(0.0)
                ind.SetSubVector(ess[ia], 1.0)
                touch = mfem.Vector(G.Width())
                G.AbsMultTranspose(1.0, ind, 0.0, touch)
                keep_cols = touch.GetDataArray() == 0.0
                keep_cols[_np(ess[iv], np.int64)] = False
                drop = _ia(np.nonzero(~keep_cols)[0].astype(np.int32))
                G.EliminateRows(ess[ia])
                Ge = G.EliminateCols(drop)
                if _global_dot_bool(keep_cols, comm) == 0:
                    continue
                x = mfem.Vector(fv.fes.GetTrueVSize())
                x.GetDataArray()[:] = np.random.default_rng(1 + comm.rank if hasattr(comm, "rank") else 1).random(x.Size())
                x.SetSubVector(drop, 0.0)
                gx, y1, y2 = mfem.Vector(G.Height()), mfem.Vector(G.Height()), mfem.Vector(G.Height())
                G.Mult(x, gx)
                AA.Mult(gx, y2)
                AV.Mult(x, y1)
                d22 = _global_dot(y2, y2, comm)
                if d22 == 0.0:
                    continue
                alpha = _global_dot(y1, y2, comm) / d22
                d11 = _global_dot(y1, y1, comm)
                y1.Add(-alpha, y2)
                mismatch = np.sqrt(_global_dot(y1, y1, comm) / d11) if d11 > 0.0 else 1.0
                self.transform_report[(a_name, v_name)] = (alpha, mismatch)
                if mismatch > self.transform_tolerance:
                    continue
                out.append((ia, iv, alpha, G, [grad, Ge, np.nonzero(keep_cols)[0]]))
        return out

    def _triangular_order(self, blocks: dict, n: int) -> list[int] | None:
        """An order of the fields in which the block matrix is lower triangular, if any (static A-V, T-phi,
        PHI3D)."""
        deps = {i: {j for (k, j) in blocks if k == i and j != i} for i in range(n)}
        order: list[int] = []
        while len(order) < n:
            ready = [i for i in range(n) if i not in order and deps[i] <= set(order)]
            if not ready:
                return None
            order.append(ready[0])
        return order

    def _kernel_constraints(self, f: FieldSpace, free: set[int], ess_bdr: Any) -> Any:
        """The H1 true DOFs where the potentials phi of the kernel (grad phi) vanish: the essential boundary and the
        DOFs touched by no element of the @p free regions (where grad phi is not in the kernel)."""
        h1 = self._h1_space(f.order)
        tdofs = mfem.intArray()
        if ess_bdr.Size():
            h1.GetEssentialTrueDofs(ess_bdr, tdofs)
        out = np.union1d(_np(tdofs, np.int32), self._fixed_entity_tdofs(f, h1))
        if free != {r.attribute for r in self.model.regions}:
            one = mfem.ConstantCoefficient(1.0)
            mass = mfem.ParBilinearForm(h1)
            marker = self.model.marker(free)
            mass.AddDomainIntegrator(mfem.MassIntegrator(one), marker)
            mass.Assemble()
            mass.Finalize()
            M = mass.ParallelAssemble()
            diag = mfem.Vector(h1.GetTrueVSize())
            M.GetDiag(diag)
            out = np.union1d(out, np.nonzero(diag.GetDataArray() == 0.0)[0].astype(np.int32))
        return _ia(out.astype(np.int32))

    def _regularized(self, f: FieldSpace, A: Any, regions: set[int], ess: Any) -> Any:
        """A + delta M_regions: the unit Nedelec mass of @p regions, delta = ams_regularization |A| / |M|."""
        one = mfem.ConstantCoefficient(1.0)
        form = mfem.ParBilinearForm(f.fes)
        marker = self.model.marker(regions)
        form.AddDomainIntegrator(mfem.VectorFEMassIntegrator(one), marker)
        form.Assemble()
        form.Finalize()
        M = form.ParallelAssemble()
        M.EliminateBC(ess, mfem.Operator.DIAG_ZERO)
        delta = self.ams_regularization * A.FNorm() / max(M.FNorm(), 1e-300)
        return mfem.Add(1.0, A, delta, M)

    def _mass_node_constraints(self, f: FieldSpace, mass: set[int], ess_bdr: Any) -> Any:
        """H1 true DOFs (order of @p f) on the essential boundary or touched by an element of the @p mass regions."""
        h1 = self._h1_space(f.order)
        tdofs = mfem.intArray()
        if ess_bdr.Size():
            h1.GetEssentialTrueDofs(ess_bdr, tdofs)
        touched = self._touched(FieldSpace("h1", "LAGRANGE", f.order, [], fes=h1), mass)
        out = np.union1d(_np(tdofs, np.int32), np.nonzero(touched)[0].astype(np.int32))
        out = np.union1d(out, self._fixed_entity_tdofs(f, h1))
        return _ia(out.astype(np.int32))

    def set_rotation_axis(self, axis, center=(0.0, 0.0, 0.0)) -> None:
        """Declares a rotational periodicity (Mesh::MakePeriodic with a rotation about @p axis through @p center).

        AMS works with a vector auxiliary space interpolated into the edge space; with Cartesian components it is not
        periodic under the rotation (a constant field is not rotation invariant) and AMS fails on the cut. Its
        interpolations are then built from a rotation invariant frame (e_r, e_theta, e_axis) instead.

        Vector H1 fields are then in cylindrical components (r, theta, axis) of that frame: their values identified
        across the cut are the same rotated vector (vector_h1.py); their components 0, 1 are fixed to zero at the DOFs
        on the axis; component conditions (add_essential_boundary) and their solution are in these components.
        Call before the first step."""
        a = np.asarray(axis, dtype=float)
        self.rotation_axis = (a / np.linalg.norm(a), np.asarray(center, dtype=float))
        self._rotation_pis = {}
        self._system = None
        self._matrices = None
        self._load_forms = None
        for f in self.fields.values():
            if f.kind == "vh1":
                on_axis = self._axis_dofs(f)
                ns = f.sfes.GetTrueVSize()
                tdofs = np.concatenate([on_axis, on_axis + ns]).astype(np.int32)
                self.essential_tdofs[f.name] = np.union1d(self.essential_tdofs.get(f.name, np.zeros(0, np.int32)),
                                                          tdofs).astype(np.int32)

    def _axis_dofs(self, f: FieldSpace) -> np.ndarray:
        """The local true DOFs of the scalar space of @p f whose nodes are on the rotation axis (the node positions:
        the geometry projected on the space, per element)."""
        axis, center = self.rotation_axis
        topo = self.model.topology
        x = topo._project_coordinates("h1", f.order)
        p = np.zeros((len(x), 3))
        p[:, : x.shape[1]] = x
        p -= center
        d = np.linalg.norm(p - np.outer(p @ axis, axis), axis=1)
        scale = float(np.linalg.norm(p, axis=1).max()) if len(p) else 1.0
        comm = self.mesh.GetComm()
        scale = comm.allreduce(scale, op=_mpi_max()) if hasattr(comm, "allreduce") else scale
        t = topo.ldof_to_ltdof(f.sfes)[np.nonzero(d <= 1e-9 * scale)[0]]
        return np.unique(t[t >= 0]).astype(np.int32)

    # ---- adaptive refinement -------------------------------------------------------------------------------------

    #: the settings a refined system inherits (DofSystem.refine)
    _SETTINGS = ("newton_tolerance", "max_newton", "newton_solver", "newton_step_tolerance", "newton_jacobian",
                 "newton_absolute_step_tolerance", "newton_line_search", "newton_residual_reference",
                 "tolerance", "max_iterations", "print_level", "max_refinements", "ams_interior_nodes",
                 "ams_projection_frequency", "transform_tolerance", "mumps_reduced", "mumps_ordering", "mumps_reuse",
                 "mumps_print_level", "law_quadrature", "law_quadrature_order", "law_fused", "law_threaded",
                 "fused_assembly")

    def error_indicators(self, field: str | None = None) -> np.ndarray:
        """Per local element, a recovery error indicator of the derived field of @p field (default: the first
        field): B = curl A of an edge / vector H1 field, grad u of a scalar one - the field averaged at the nodes of
        a continuous space (ProjectDiscCoefficient, arithmetic mean) against the discontinuous one, per element in L2
        (GridFunction::ComputeElementL2Errors). Collective."""
        name = field or self.names[0]
        f = self.fields[name]
        gf = self.solution[name]
        if f.nedelec or f.kind == "vh1":
            c = mfem.CurlGridFunctionCoefficient(gf)
        else:
            c = mfem.GradientGridFunctionCoefficient(gf)
        vdim = c.GetVDim()
        fec = mfem.H1_FECollection(max(f.order, 1), self.dim)
        fes = mfem.ParFiniteElementSpace(self.mesh, fec, vdim)
        avg = mfem.ParGridFunction(fes)
        avg.ProjectDiscCoefficient(c, mfem.GridFunction.ARITHMETIC)
        err = mfem.Vector(self.mesh.GetNE())
        avg.ComputeElementL2Errors(c, err)
        self.keep.extend([fec, fes])
        return np.array(err.GetDataArray())

    def refine(self, elements: np.ndarray | None = None, fraction: float | None = None, field: str | None = None,
               nonconforming: bool = True) -> "DofSystem":
        """Adaptive refinement: refines the @p elements (local indices), or those whose error indicator
        (error_indicators) exceeds @p fraction of its largest value, carries the model and the state (u, v, a of
        every field: MFEM's transfer operators; circuit scalars, time) onto the refined mesh and returns a NEW
        DofSystem there with the same settings and conditions (essential and boundary conditions by attribute; the
        model's constraints are carried by the model). Off unless called. Collective."""
        if elements is None and fraction is not None:
            eta = self.error_indicators(field)
            from ._mfem import MPI
            comm = self.model.comm if hasattr(self.model.comm, "allreduce") else MPI.COMM_WORLD
            top = comm.allreduce(float(eta.max()) if eta.size else 0.0, op=MPI.MAX)
            elements = np.nonzero(eta > fraction * top)[0]
        state = {}
        for n, f in self.fields.items():
            for which, store in (("u", self.u), ("v", self.v), ("a", self.a)):
                gf = mfem.ParGridFunction(f.fes)
                gf.SetFromTrueDofs(store[n])
                state[(which, n)] = gf
        self.model.refine(elements, nonconforming, tuple(state.values()))
        new = DofSystem(self.model)
        for name in self._SETTINGS:
            if hasattr(self, name):
                setattr(new, name, getattr(self, name))
        if self.rotation_axis is not None:
            new.set_rotation_axis(*self.rotation_axis)
        for name, conds in self.essential.items():
            new.essential[name] = list(conds)
        new.boundary_loads = list(self.boundary_loads)
        new.time = self.time
        for (which, n), gf in state.items():
            store = {"u": new.u, "v": new.v, "a": new.a}[which]
            t = gf.GetTrueDofs()
            store[n].GetDataArray()[:] = t.GetDataArray()
            new.solution[n].SetFromTrueDofs(new.u[n]) if which == "u" else None
        for old_sc, new_sc in zip(self.scalars, new.scalars):
            new_sc.value, new_sc.fixed = old_sc.value, old_sc.fixed
        for n in new.fields:
            new.field_coefficients.set_velocity(n, new.v[n].GetDataArray())
        return new

    def _rotation_interpolations(self, f: FieldSpace) -> tuple:
        """The interpolations of (phi e_r, phi e_theta, phi e_axis), phi in the H1 space of the order of @p f, into the
        edge space of @p f (zero on the axis, where e_r and e_theta are undefined)."""
        if f.name in self._rotation_pis:
            return self._rotation_pis[f.name][:3]
        axis, c0 = self.rotation_axis
        h1 = self._h1_space(f.order)
        out, keep, frame = [], [], {}
        for which in ("r", "theta", "axis"):
            coeff = _frame_coefficient(axis, c0, which, keep, frame)
            op = mfem.ParDiscreteLinearOperator(h1, f.fes)
            op.AddDomainInterpolator(mfem.VectorScalarProductInterpolator(coeff))
            op.Assemble()
            op.Finalize()
            out.append(op.ParallelAssemble())
            keep += [coeff, op]
        self._rotation_pis[f.name] = (*out, keep)
        return tuple(out)

    def _interior_nodes(self, f: FieldSpace, mass: set[int]) -> Any:
        """HypreParVector on the H1 true DOFs of the order of @p f (the AMS vertex space): 1 on the DOFs touched by no
        element of the @p mass regions (interior to the zero-conductivity regions), 0 elsewhere."""
        h1 = self._h1_space(f.order)
        one = mfem.ConstantCoefficient(1.0)
        form = mfem.ParBilinearForm(h1)
        marker = self.model.marker(mass)  # referenced by the form until assembled
        form.AddDomainIntegrator(mfem.MassIntegrator(one), marker)
        form.Assemble()
        form.Finalize()
        M = form.ParallelAssemble()
        diag = mfem.Vector(h1.GetTrueVSize())
        M.GetDiag(diag)
        nodes = mfem.HypreParVector(h1)
        nodes.GetDataArray()[:] = (diag.GetDataArray() == 0.0).astype(float)
        return nodes

    def _unit_mass(self, f: FieldSpace) -> Any:
        """The mass matrix of @p f with coefficient 1 (assembled once per field; callers must not modify it)."""
        cache = self.__dict__.setdefault("_unit_masses", {})
        if f.name not in cache:
            cache[f.name] = self._assemble_unit_mass(f)
        return cache[f.name]

    def _assemble_unit_mass(self, f: FieldSpace) -> Any:
        one = mfem.ConstantCoefficient(1.0)
        form = mfem.ParBilinearForm(f.fes)
        form.AddDomainIntegrator(mfem.VectorFEMassIntegrator(one) if f.nedelec else
                                 mfem.VectorMassIntegrator(one) if f.kind == "vh1" else mfem.MassIntegrator(one))
        form.Assemble()
        form.Finalize()
        M = form.ParallelAssemble()
        self.keep.extend([one, form])
        return M

    def _h1_space(self, order: int) -> Any:
        if order not in self._h1_spaces:
            fec = mfem.H1_FECollection(order, self.dim)
            self._h1_spaces[order] = (fec, mfem.ParFiniteElementSpace(self.mesh, fec))
        return self._h1_spaces[order][1]

    def _make_compatible(self, f: FieldSpace, b: Any, constrained: Any) -> None:
        """b <- b - M G L^-1 G^T b, in place: the load made orthogonal to the kernel of the singular Nedelec block,
        the gradients grad phi of the H1 functions phi vanishing on @p constrained (H1 true DOFs). G is the discrete
        gradient, M the Nedelec mass, L = G^T M G the H1 Laplacian (exact: grad H1_p is in ND_p).

        The operators and the AMG of L are built once per field and constraints, then reused: a later load costs one
        preconditioned CG on L."""
        key = (f.name, _signature(constrained, self.mesh.GetComm()))
        cache = self._compat_cache.get(key)
        if cache is None:
            h1 = self._h1_space(f.order)
            grad = mfem.ParDiscreteLinearOperator(h1, f.fes)
            grad.AddDomainInterpolator(mfem.GradientInterpolator())
            grad.Assemble()
            grad.Finalize()
            G = grad.ParallelAssemble()
            one = mfem.ConstantCoefficient(1.0)
            lap = mfem.ParBilinearForm(h1)
            lap.AddDomainIntegrator(mfem.DiffusionIntegrator(one))
            lap.Assemble()
            lap.Finalize()
            L = lap.ParallelAssemble()
            Le = L.EliminateRowsCols(constrained)
            mass = mfem.ParBilinearForm(f.fes)
            mass.AddDomainIntegrator(mfem.VectorFEMassIntegrator(one))
            mass.Assemble()
            mass.Finalize()
            M = mass.ParallelAssemble()
            amg = mfem.HypreBoomerAMG(L)
            amg.SetPrintLevel(0)
            cg = mfem.CGSolver(self.mesh.GetComm())
            cg.SetRelTol(1e-12)
            cg.SetAbsTol(0.0)
            cg.SetMaxIter(1000)
            cg.SetPrintLevel(0)
            cg.SetPreconditioner(amg)
            cg.SetOperator(L)
            cache = {"G": G, "M": M, "cg": cg, "h1": h1, "constrained": constrained,
                     "keep": [grad, one, lap, L, Le, mass, amg]}
            self._compat_cache[key] = cache
        G, M, h1, cg = cache["G"], cache["M"], cache["h1"], cache["cg"]
        g = mfem.Vector(h1.GetTrueVSize())
        G.MultTranspose(b, g)
        g.SetSubVector(cache["constrained"], 0.0)
        psi = mfem.Vector(h1.GetTrueVSize())
        psi.Assign(0.0)
        cg.Mult(g, psi)
        gpsi = mfem.Vector(f.fes.GetTrueVSize())
        G.Mult(psi, gpsi)
        M.AddMult(gpsi, b, -1.0)

    # ---- derived fields ------------------------------------------------------------------------------------------

    def curl(self, field_name: str) -> Any:
        """curl of an edge field, exactly: Raviart-Thomas of one order less (3D), L2 of one order less (2D, scalar)."""
        f = self.fields[field_name]
        if not f.nedelec:
            raise ModelError(f"{field_name} is not an edge field")
        # 3D: Raviart-Thomas of one order less; 2D: the scalar curl, L2 of one order less
        rt_fec = mfem.RT_FECollection(f.order - 1, 3) if self.dim == 3 else mfem.L2_FECollection(f.order - 1, 2)
        rt = mfem.ParFiniteElementSpace(self.mesh, rt_fec)
        op = mfem.ParDiscreteLinearOperator(f.fes, rt)
        op.AddDomainInterpolator(mfem.CurlInterpolator())
        op.Assemble()
        op.Finalize()
        b = mfem.ParGridFunction(rt)
        op.Mult(self.solution[field_name], b)
        self.keep.extend([rt_fec, rt, op])
        return b


_FRAME_FN: dict[str, Any] = {}


def _frame_coefficient(axis: np.ndarray, center: np.ndarray, which: str, keep: list[Any],
                       cache: dict[str, Any] | None = None) -> Any:
    """A unit vector field of the cylindrical frame about an axis: e_r, e_theta or e_axis (zero on the axis): the
    column of the frame Q(x) = [e_r e_theta e_axis], one numba matrix coefficient (compiled once per @p cache, the
    axis / centre passed as a constant vector) times a constant unit vector (MFEM product coefficient)."""
    cache = {} if cache is None else cache
    if "Q" not in cache:
        def frame(x, P):
            Q = np.zeros((3, 3))
            a = P[0:3]
            Q[0, 2] = a[0]; Q[1, 2] = a[1]; Q[2, 2] = a[2]
            d = x - P[3:6]
            t = d[0] * a[0] + d[1] * a[1] + d[2] * a[2]
            rv = d - t * a
            r = np.sqrt(rv[0] ** 2 + rv[1] ** 2 + rv[2] ** 2)
            if r < 1e-12:   # on the axis: e_r = e_theta = 0
                return Q
            er = rv / r
            for i in range(3):
                Q[i, 0] = er[i]
            Q[0, 1] = a[1] * er[2] - a[2] * er[1]
            Q[1, 1] = a[2] * er[0] - a[0] * er[2]
            Q[2, 1] = a[0] * er[1] - a[1] * er[0]
            return Q

        packed = mfem.VectorConstantCoefficient(mfem.Vector(np.r_[np.asarray(axis, float), np.asarray(center, float)]))
        from . import jit
        cache["Q"] = jit.coefficient("matrix", _FRAME_FN.setdefault("Q", frame), (packed,), (3, 3))
        keep.extend([cache["Q"], packed])
    column = mfem.VectorConstantCoefficient(mfem.Vector(np.eye(3)[{"r": 0, "theta": 1, "axis": 2}[which]]))
    c = mfem.MatrixVectorProductCoefficient(cache["Q"], column)
    keep.extend([column, c])
    return c


class _IndicatorCoefficient(mfem.PyCoefficient):
    """1 where a function of the coordinates is true, else 0 (projected once: Python callback)."""

    def __init__(self, predicate, dim: int):
        mfem.PyCoefficient.__init__(self)
        self.predicate, self.dim = predicate, dim

    def EvalValue(self, x):
        return 1.0 if bool(np.asarray(self.predicate(np.asarray(x, dtype=float)[None, : self.dim])).reshape(-1)[0]) else 0.0


class _LazyMatrix:
    """The true DOF matrix of a LawAssembler pass, assembled (ParallelAssemble) on first request."""

    def __init__(self, assembler: Any, prof: dict):
        self.assembler, self.prof, self.A = assembler, prof, None

    def get(self) -> Any:
        if self.A is None:
            t = time.perf_counter()
            self.A = self.assembler.matrix()
            self.prof["ParallelAssemble"] = self.prof.get("ParallelAssemble", 0.0) + time.perf_counter() - t
        return self.A


class _TransformedPreconditioner(mfem.PyIterativeSolver):
    """z = T D^-1 T^T r: the block-diagonal preconditioner D in the variables (A', V), A = A' - alpha G V."""

    def __init__(self, comm: Any, offsets: Any, diag: Any, transforms: list[tuple]):
        mfem.PyIterativeSolver.__init__(self, comm)
        self.offsets, self.diag, self.transforms = offsets, diag, transforms
        self.r = mfem.BlockVector(offsets)
        self.z = mfem.BlockVector(offsets)

    def SetOperator(self, op: Any) -> None:
        pass

    def Mult(self, r: Any, z: Any) -> None:
        rt = self.r
        rt.Assign(r)
        for ia, iv, alpha, G, _ in self.transforms:
            G.AddMultTranspose(rt.GetBlock(ia), rt.GetBlock(iv), -alpha)     # r_V - alpha G^T r_A
        self.diag.Mult(rt, z)
        zb = mfem.BlockVector(z, self.offsets)
        for ia, iv, alpha, G, _ in self.transforms:
            G.AddMult(zb.GetBlock(iv), zb.GetBlock(ia), -alpha)               # z_A - alpha G z_V


# ---- 2D transforms of the coefficients (value, tensor rank) -> integrator coefficient, batched over leading axes ----
# R = [[0, 1], [-1, 0]]: curl(u e_z) = R grad u (planar); axisymmetric, (x, y) = (r, z): -R grad u + (0, u / r).

def _zz(v: Any, rank: int) -> Any:
    a = np.asarray(v, dtype=float)
    return a if rank == 0 else a[..., 2] if rank == 1 else a[..., 2, 2]


def _c22(v: Any, rank: int) -> Any:
    a = np.asarray(v, dtype=float)
    return a if rank == 0 else a[..., 1, 1]


def _comp1(v: Any, rank: int) -> Any:
    return np.asarray(v, dtype=float)[..., 1]


def _rt_c_r(v: Any, rank: int) -> Any:
    """R^T c R of the in-plane part of c."""
    a = np.asarray(v, dtype=float)
    if rank == 0:
        return a
    c = a[..., :2, :2]
    return np.stack([np.stack([c[..., 1, 1], -c[..., 1, 0]], -1), np.stack([-c[..., 0, 1], c[..., 0, 0]], -1)], -2)


def _rt(v: Any, rank: int) -> Any:
    """R^T f of the in-plane part of a vector: (-f_y, f_x)."""
    a = np.asarray(v, dtype=float)
    return np.stack([-a[..., 1], a[..., 0]], -1)


def _axi_rt(v: Any, rank: int) -> Any:
    return -_rt(v, rank)


def _axi_q1(v: Any, rank: int) -> Any:
    """s R^T c^T e_2 (s = -1): the u (q . grad v) term of the axisymmetric curl-curl."""
    a = np.asarray(v, dtype=float)
    x = np.stack([np.zeros_like(a), a], -1) if rank == 0 else a[..., 1, :2]
    return -_rt(x, 1)


def _axi_q2(v: Any, rank: int) -> Any:
    """s R^T c e_2 (s = -1): the (q . grad u) v term."""
    a = np.asarray(v, dtype=float)
    x = np.stack([np.zeros_like(a), a], -1) if rank == 0 else a[..., :2, 1]
    return -_rt(x, 1)


class _PCG:
    """Preconditioned conjugate gradients stopping on the unpreconditioned residual: |r| <= max(rel |b|, abs).

    MFEM's CGSolver tests the preconditioned norm (B r, r) relative to its initial value. With AMS on a singular
    (ungauged) block, regularized by a small mass, B amplifies the round-off component of r in the kernel by the
    inverse regularization: that norm stalls above the tolerance while the true residual is far below it, and CG ran
    to its iteration cap (4 ranks, periodic coil case). The same iteration, the residual 2-norm as criterion. Starts
    from zero (the essential values come from the eliminated rows)."""

    def __init__(self, comm: Any):
        self.comm = comm
        self.rel, self.abs, self.max_iter, self.print_level = 1e-10, 0.0, 1000, 0
        self.op = self.prec = None
        self.iterations, self.final, self.converged = 0, 0.0, False

    def SetRelTol(self, t: float) -> None: self.rel = float(t)
    def SetAbsTol(self, t: float) -> None: self.abs = float(t)
    def SetMaxIter(self, n: int) -> None: self.max_iter = int(n)
    def SetPrintLevel(self, p: int) -> None: self.print_level = p
    def SetOperator(self, op: Any) -> None: self.op = op
    def SetPreconditioner(self, prec: Any) -> None: self.prec = prec
    def GetNumIterations(self) -> int: return self.iterations
    def GetFinalNorm(self) -> float: return self.final
    def GetConverged(self) -> bool: return self.converged

    def _dot(self, a: Any, b: Any) -> float:
        return _global_dot(a, b, self.comm)

    def Mult(self, b: Any, x: Any) -> None:
        n = b.Size()
        r, z, p, ap = (mfem.Vector(n) for _ in range(4))
        x.Assign(0.0)
        r.Assign(b)
        target = max(self.rel * np.sqrt(self._dot(b, b)), self.abs)
        self.iterations, self.converged = 0, False
        nr = np.sqrt(self._dot(r, r))
        if nr <= target:
            self.final, self.converged = nr, True
            return
        self.prec.Mult(r, z)
        p.Assign(z)
        rz = self._dot(r, z)
        xa, ra, pa, za, apa = (v.GetDataArray() for v in (x, r, p, z, ap))
        for k in range(1, self.max_iter + 1):
            self.op.Mult(p, ap)
            pap = self._dot(p, ap)
            if pap <= 0.0 or rz <= 0.0:   # not positive definite (round-off at the floor of a singular system)
                break
            alpha = rz / pap
            xa += alpha * pa
            ra -= alpha * apa
            self.iterations = k
            nr = np.sqrt(self._dot(r, r))
            if self.print_level > 0 and getattr(self.comm, "rank", 0) == 0:
                print(f"   PCG {k}: |r| = {nr:.3e} (target {target:.3e})", flush=True)
            if nr <= target:
                self.converged = True
                break
            self.prec.Mult(r, z)
            rz_new = self._dot(r, z)
            pa *= rz_new / rz
            pa += za
            rz = rz_new
        self.final = nr


class _BlockSubstitution(mfem.PyIterativeSolver):
    """Exact solve of a block lower triangular system in @p order: x_i = A_ii^-1 (b_i - sum_j A_ij x_j), each by its
    inner Krylov solver; the right-hand side of a singular edge block is made compatible with its kernel first."""

    def __init__(self, comm: Any, offsets: Any, blocks: dict, inner: list[Any], order: list[int],
                 compat: dict[int, tuple], make_compatible: Any, ess: list[Any]):
        mfem.PyIterativeSolver.__init__(self, comm)
        self.offsets, self.blocks, self.inner, self.order = offsets, blocks, inner, order
        self.compat, self.make_compatible, self.ess = compat, make_compatible, ess
        self.t = mfem.BlockVector(offsets)
        self.iterations = 0

    def SetOperator(self, op: Any) -> None:
        pass

    def GetNumIterations(self) -> int:
        return self.iterations

    def Mult(self, b: Any, x: Any) -> None:
        xb = mfem.BlockVector(x, self.offsets)
        t = self.t
        t.Assign(b)
        self.iterations = 0
        for i in self.order:
            ti = t.GetBlock(i)
            for (k, j), A in self.blocks.items():
                if k == i and j != i:
                    A.AddMult(xb.GetBlock(j), ti, -1.0)
            if i in self.compat:
                f, constrained = self.compat[i]
                saved = ti.GetDataArray()[_np(self.ess[i], np.int64)].copy()
                self.make_compatible(f, ti, constrained)
                ti.GetDataArray()[_np(self.ess[i], np.int64)] = saved
            xi = xb.GetBlock(i)
            xi.Assign(0.0)
            xi.SetSubVector(self.ess[i], 0.0)
            self.inner[i].Mult(ti, xi)
            self.iterations += self.inner[i].GetNumIterations()


class _TriangularPreconditioner(mfem.PyIterativeSolver):
    """Block forward substitution in a triangular order: z_i = P_i^-1 (r_i - sum_j A_ij z_j)."""

    def __init__(self, comm: Any, offsets: Any, blocks: dict, precs: list[Any], order: list[int]):
        mfem.PyIterativeSolver.__init__(self, comm)
        self.offsets, self.blocks, self.precs, self.order = offsets, blocks, precs, order
        self.t = mfem.BlockVector(offsets)

    def SetOperator(self, op: Any) -> None:
        pass

    def Mult(self, r: Any, z: Any) -> None:
        rb = mfem.BlockVector(r, self.offsets)
        zb = mfem.BlockVector(z, self.offsets)
        t = self.t
        t.Assign(r)
        zb.Assign(0.0)
        for i in self.order:
            ti = t.GetBlock(i)
            for (k, j), A in self.blocks.items():
                if k == i and j != i:
                    A.AddMult(zb.GetBlock(j), ti, -1.0)
            self.precs[i].Mult(ti, zb.GetBlock(i))
        del rb


def _ess_dot(a: Any, b: Any, ess: list[Any]) -> float:
    """Local dot product of two block vectors on the essential DOFs only."""
    out = 0.0
    for i, e in enumerate(ess):
        idx = _np(e, np.int64)
        if idx.size:
            out += float(a.GetBlock(i).GetDataArray()[idx] @ b.GetBlock(i).GetDataArray()[idx])
    return out


def _global_dot_bool(mask: np.ndarray, comm: Any) -> int:
    from ._mfem import MPI
    local = int(np.count_nonzero(mask))
    return int(comm.allreduce(local) if hasattr(comm, "allreduce") else MPI.COMM_WORLD.allreduce(local))


def _global_dot(a: Any, b: Any, comm: Any) -> float:
    from ._mfem import MPI
    local = float(np.dot(a.GetDataArray(), b.GetDataArray()))
    return float(comm.allreduce(local) if hasattr(comm, "allreduce") else MPI.COMM_WORLD.allreduce(local))


def _global_norm(v: Any, comm: Any) -> float:
    from ._mfem import MPI
    local = float(np.dot(v.GetDataArray(), v.GetDataArray()))
    return float(np.sqrt(MPI.COMM_WORLD.allreduce(local) if not hasattr(comm, "allreduce") else comm.allreduce(local)))


def _zeros(f: FieldSpace) -> Any:
    v = mfem.Vector(f.fes.GetTrueVSize())
    v.Assign(0.0)
    return v


def _term_key(term: library.Term) -> tuple:
    return (term.group, term.trial, term.test, term.coefficient, term.sign)


def _term_of(key: tuple) -> library.Term:
    group, trial, test, coefficient, sign = key
    return library.Term(group, trial, test, coefficient, sign, frozenset())


def _local_key(v: np.ndarray) -> tuple[int, int]:
    """A hashable summary of local DOF indices (this rank only: for local caches)."""
    v = np.asarray(v, dtype=np.int64)
    return int(v.size), int((v * 2654435761 % 4294967291).sum() % 1000000007) if v.size else 0


def _signature(a: Any, comm: Any) -> tuple:
    """A hashable summary of an intArray of local DOFs (essential DOFs), the same on all the ranks (cache keys must
    agree: a rank building a cached operator collectively while another reuses it deadlocks)."""
    from ._mfem import MPI
    v = _np(a, np.int64)
    local = np.array([v.size, int((v * 2654435761 % 4294967291).sum() % 1000000007) if v.size else 0], dtype=np.int64)
    c = comm if hasattr(comm, "allgather") else MPI.COMM_WORLD
    return tuple(int(x) for row in c.allgather(local) for x in row)


def _symmetric_scaling(blocks: dict[tuple[int, int], Any], n: int, tolerance: float = 1e-10) -> tuple[list[float], bool]:
    """Positive block-row scales s making the block matrix symmetric (s_i A_ij = (s_j A_ji)^T), if they exist.

    The scales follow from the norms of the off-diagonal pairs (s_j = s_i |A_ij| / |A_ji|), then the symmetry of
    every block is checked. A-V formulations: the V rows of a transient step are scaled by theta dt."""
    scale: list[float | None] = [None] * n
    scale[0] = 1.0
    norms = {ij: A.FNorm() for ij, A in blocks.items()}
    for _ in range(n):
        for (i, j), nij in norms.items():
            if i == j or scale[i] is None or scale[j] is not None:
                continue
            nji = norms.get((j, i), 0.0)
            if nij == 0.0 or nji == 0.0:
                return [1.0] * n, False
            scale[j] = scale[i] * nij / nji
    s = [1.0 if v is None else float(v) for v in scale]
    for (i, j), A in blocks.items():
        if j < i:
            continue
        B = blocks.get((j, i))
        if B is None:
            return [1.0] * n, False
        Bt = B.Transpose()
        D = mfem.Add(s[i], A, -s[j], Bt)
        if D.FNorm() > tolerance * max(s[i] * norms[(i, j)], 1e-300):
            return [1.0] * n, False
    return s, True


def _ext() -> Any:
    """The compiled extension (python/ext/mfem_ext.cpp)."""
    from ._mfem import ext
    return ext()



def _attribute_marker(attributes: Any, n: int) -> Any:
    from ._mfem import attribute_marker
    return attribute_marker(attributes, n)


def _np(a: Any, dtype: Any = np.int32) -> np.ndarray:
    """A NumPy copy of an mfem.intArray (from its zero-copy view: no Python list)."""
    n = a.Size()
    return np.array(a.GetDataArray(), dtype=dtype) if n else np.zeros(0, dtype=dtype)


def _ia(values: Any) -> Any:
    """An mfem.intArray of integer values (filled through its zero-copy view: no Python list)."""
    v = np.asarray(values).reshape(-1)
    out = mfem.intArray(int(v.size))
    if v.size:
        out.GetDataArray()[:] = v
    return out

def _mumps(A: Any, symmetric: bool) -> Any:
    """MFEM's MUMPSSolver on @p A."""
    return _ext().mumps_solver(A, symmetric=symmetric)


def _mpi_max():
    from ._mfem import MPI
    return MPI.MAX
