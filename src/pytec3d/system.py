"""The systems: a formulation on a model - its MFEM spaces, coefficients, forms and assembled operators.

    from pytec3d import AV, LinearSystem, NonlinearSystem
    system = LinearSystem(model, AV(dim=3, order=1))

The constructor distributes a serial model (MFEM's partitioning) and builds:

* ``spaces``: per DOF field on the mesh, its ParFiniteElementSpace (the formulation's collection at its order);
  ``inactive``: its true DOFs off the field's domains (to fix to zero); ``instances``: per scalar field, the materials
  of its domains (one unknown each);
* the coefficients of the integrators: piecewise constant by material (MFEM's PW coefficients) where the formulation's
  coefficient depends on the material only, else values at the quadrature points (order 2 order + mesh order; MFEM
  quadrature functions): from the points ``x``, the per-element current direction
  ``T`` of the 3D stranded coils (solved from their shapes when the system is built), the laws, by NumPy; every
  integrator on that one rule (MFEM's defaults differ by integrator: on curved elements the A-V gauge pair
  (grad psi, -psi / dt) would leave the kernel by 1e-6 and stall FGMRES);
* ``forms``: by (form, test, trial) - a ParBilinearForm (one space) or ParMixedBilinearForm for two mesh fields, a
  ParLinearForm for F, per instance a ParLinearForm for a scalar's row or column (on the mesh field's space) or for the
  integral of scalar x scalar (on L2 of order 0);
* ``boundary_conditions``, ``boundary_fluxes``, ``vertex_loads``, ``vertex_constraints``, ``element_constraints``,
  ``body_loads``: what was applied (pytec3d.loads_boundary_conditions), in order, read by every step: plain lists -
  removing a record (or assigning a load's ``value``) changes what the next step applies. The body loads and boundary
  fluxes are linear forms of their own, rebuilt from the lists when these changed; the others keep their true DOFs;
* ``operators``: :meth:`LinearSystem.assemble` - HypreParMatrix, HypreParVector (F), per instance the local true-DOF
  values of a row or column, or a number (scalar x scalar);
* ``outputs``: per output field of the formulation (B, H, E, Jt, ...), an L2 ParGridFunction of the formulation's
  order, set after each step: its domains' terms at the quadrature points, L2-projected element by element (zero
  where the formulation has no term). :meth:`LinearSystem.write` adds them to a ParaView data collection, a cycle per
  call: nothing else is written.

An analysis::

    system = LinearSystem(model, AV(dim=3), circuit=None)          # (selections: made after the system)
    system.boundary_condition(Field.A, "box", [0.0, 0.0, 0.0])       # (attribute sets: Model.add_set)
    system.body_load(Field.JS, "coil", lambda x, t: ...)
    for t in times:
        system.step(t)                                              # (static=True; theta=0.5: Crank-Nicolson)
        ... system.solution, system.rate, system.time, system.outputs ...
        system.write("run")                                         # (output/run.pvd)

``step`` solves (K + c_v C + c_a M) u = F - C h_v - M h_a + loads (v = c_v u + h_v, a = c_a u + h_a: the theta method,
time order 1; Newmark's, time order 2; static: K u = F): the unknowns are the mesh fields' true DOFs, then on the first
rank the dense ones (the scalars' instances, the circuit's). The essential DOFs (inactive, boundary conditions - the
later win -, vertex and element constraints, the circuit's current sources) are eliminated (MFEM's EliminateRowsCols /
EliminateBC). Linear solves: one field - CG with AMS (edge) or BoomerAMG (H1); else FGMRES with the block
lower-triangular preconditioner by field (AMS singular without a mass term on the field, else on its block with the
diagonal times 1 + 1e-4; the dense block inverted exactly). The right-hand side and the scalars' rows and columns are
projected off the gradient kernel of the step matrix (the discrete gradients a curl-curl block leaves free, and the
coupled A-V / T-phi vectors): no gauge. A floating potential (V of a conductor without circuit) is grounded by the
user (``vertex_constraint`` at one vertex): else the step matrix has a null vector the projection does not handle. A
LinearSystem keeps its step matrix while the scheme's weights and the essential DOFs stay.

A LinearSystem uses the materials' properties. A :class:`NonlinearSystem` also reads their nonlinear laws
(pytec3d.materials.NonlinearLaw) of the types the formulation accepts: the coefficient a law replaces (and every
coefficient after it) is evaluated at the points from the law's curve and the solution (``solution``, ``rate``: its
grid functions), and the tangent forms (``K_t``, ...) are built; ``step`` is Newton's method on them.

Attribute, MATERIAL id and material are one; the domain of an attribute is its material's (NON_CONDUCTING without).

The internal methods are split over mixins: ``_points`` (the values at the quadrature points, the outputs), ``_blocks``
(the block matrix, its products, the solvers), ``_kernel`` (the gradient kernel and the projection off it).
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from ._blocks import (
    _Blocks,
    _mult,
)
from ._coil_direction import coil_direction, zeta
from ._kernel import _Kernel
from ._logging import Log
from ._mfem import MPI, attribute_marker, mfem, owned, rebalance, set_threads, true_dofs
from ._native import Native
from ._points import _Points
from ._source_field import source_field
from .circuit import Circuit, _CircuitBlock
from .domain import Domain
from .errors import ModelError, SolveError
from .field import Field as F
from .formulation import Formulation
from .loads_boundary_conditions import (
    BodyLoad,
    BoundaryCondition,
    BoundaryFlux,
    ElementConstraint,
    VertexConstraint,
    VertexLoad,
)
from .model import Model
from .selection import Selection

LOGGER = Log.get("pytec3d.system")
#: t0: the unknown of the carried loads, fixed to 1 (its carrier's values x' + T0 of the loads).
SOURCES = "SOURCES"

__all__ = ["LinearSystem", "NonlinearSystem"]

class _Breakdown(SolveError):
    """A Krylov solve failed with hypre's AMS on a singular problem: solved again with its matrix regularized
    (:attr:`LinearSystem._regularize`)."""


_caught: list | None = None   # (while a system's call runs: the errors of the user's numba functions)


def _raising(method: Any) -> Any:
    """A system method that raises the errors of the user's functions compiled by numba (``f(x, t)`` of a load or a
    boundary condition): MFEM calls them from C, where numba can only print the error ("Exception ignored") and return
    0. The outermost call catches them (sys.unraisablehook) and raises after the call, on every rank. Collective."""

    @functools.wraps(method)
    def call(self: Any, *args: Any, **kwargs: Any) -> Any:
        global _caught
        set_threads(getattr(self, "threads", kwargs.get("threads", 1)))   # (the system's, at each call)
        if _caught is not None:
            return method(self, *args, **kwargs)
        if method.__name__ != "__init__":
            self._check_model(method.__name__)
        caught, previous = [], sys.unraisablehook

        def hook(u: Any) -> None:
            if "numba" in repr(u.object) and u.exc_value is not None:
                caught.append(u.exc_value)
            else:
                previous(u)

        _caught, sys.unraisablehook = caught, hook
        try:
            result = method(self, *args, **kwargs)
        finally:
            _caught, sys.unraisablehook = None, previous
        if self.model.comm.allreduce(len(caught)):
            if caught:
                raise ModelError(f"{method.__name__}: a function of the model failed: {caught[0]!r}") from caught[0]
            raise ModelError(f"{method.__name__}: a function of the model failed on another rank")
        return result

    return call


class LinearSystem(_Points, _Blocks, _Kernel):
    """A formulation on a model, its materials' properties (see the module documentation)."""

    #: The linear solves: relative tolerance, maximum number of iterations.
    rel_tol: float = 1e-8
    max_iter: int = 2000
    #: A transient step whose solve fails is halved, at most this many times in a row (the loads take their values at
    #: the end of each part: g(t), f(x, t)); 0: the failure is raised.
    max_bisections: int = 0

    @_raising
    def __init__(self, model: Model, formulation: Formulation, lz: float = 1.0, circuit: Circuit | None = None,
                 threads: int = 1) -> None:
        """Distribute the model and build the spaces, coefficients and forms of the formulation. Collective.

        Args:
            model: The model, with its materials.
            formulation: The formulation (pytec3d.AV, TPhi, ReducedPhi), with its order.
            lz: 2D: the out-of-plane length (axisymmetric: the fraction of the revolution).
            circuit: The circuit connecting the scalar unknowns (pytec3d.circuit.Circuit).
            threads: The OpenMP threads of each rank in hypre's preconditioners (AMG, AMS) and MFEM, for this system's
                calls (:attr:`threads`). 1: one per rank, for runs on several ranks; more: one rank (the viewer).

        Raises:
            ModelError: If a material's domain is not one of the formulation, or a 3D stranded coil's direction cannot
                be solved (no electrodes nor cut).
        """
        start = time.perf_counter()
        f = formulation
        _check_settings(model, f, lz, threads)
        #: The OpenMP threads of each rank (set at each call of the system).
        self.threads = int(threads)
        if not model.distributed:
            model._distribute(MPI.COMM_WORLD)
        self.model, self.formulation, self.order, self.lz = model, f, int(f.order), float(lz)
        mesh = model.mesh
        #: The attributes (MATERIAL ids) of the mesh, over the ranks, and their domains.
        self._attributes = sorted(mesh.attributes.ToList())
        self._domain = {a: Domain(getattr(model.materials.get(a), "domain", Domain.NON_CONDUCTING))
                        for a in self._attributes}
        unknown = sorted(d.name for d in set(self._domain.values()) - set(f.domains))
        if unknown:
            raise ModelError(f"{type(f).__name__}: no domain {', '.join(unknown)} "
                             f"(domains: {', '.join(d.name for d in f.domains)})")
        #: MFEM objects the forms refer to (PyMFEM does not keep them alive).
        self._kept: list[Any] = []
        self._markers: dict[tuple, Any] = {}   # (the attribute markers by attributes: _kept_marker)
        self._gradients: dict[tuple, tuple] = {}   # (the discrete gradients by field and order: _gradient)
        self._edge_mass: dict[Any, Any] = {}   # (the edge fields' mass matrices: _kernel)
        # the solves' state: Newton's Q = C(x) x and its rate, the largest residual of the analysis, the halving depth,
        # the step's Newton text (the log), the harmonic phasors; L2 spaces of order 0 made on demand
        self._q = self._dq = self._qx = None
        self._max_residual, self._depth, self._newton_text = 0.0, 0, ""
        self._phasor: tuple | None = None
        #: AMS on a singular curl-curl block broke down (hypre: first order tetrahedra, no essential boundary): from
        #: then on built on the block plus a small edge mass (the operator unchanged).
        self._regularize = False
        self._static_free: np.ndarray | None = None   # (the unknowns without a static equation: step)
        self._l2_0 = self._l2 = None

        # ---- the blocks: the spaces of the mesh fields, their inactive true DOFs, the instances of the scalars
        self.spaces: dict[Any, Any] = {}
        self.inactive: dict[Any, np.ndarray] = {}
        self.instances: dict[Any, list[int]] = {}
        for name, d in f.dof_fields.items():
            on = self._on(d.domains)
            if d.scalar:
                self.instances[name] = on
                continue
            fec = d.fec(self.order, mesh.Dimension())
            fes = mfem.ParFiniteElementSpace(mesh, fec, max(1, len(d.components)), mfem.Ordering.byVDIM)
            self._kept.append(fec)
            self.spaces[name] = fes
            self.inactive[name] = np.flatnonzero(~true_dofs(fes, np.isin(model._attributes, on)))
        carriers = sorted({dof.name for dof, integ in f.body_loads.values() if integ is None} if f.t0 else set())
        if len(carriers) > 1:
            raise ModelError(f"{type(f).__name__}: the carried loads load one DOF field (not {', '.join(carriers)})")
        if carriers:
            self.instances[SOURCES] = [0]

        #: The carried scalars: name -> (carrier, per instance P and P_r on its true DOFs - a cut's ICUT: G zeta on the
        #: instance's elements' DOFs; a scalar of a density, the carried loads (SOURCES): T0 of the density in its
        #: column and row, of the loads, made by the steps -; the carrier's values T' + P I, its rows P_r^T A).
        self._carried: dict[Any, tuple[Any, dict[Any, tuple[np.ndarray, np.ndarray]]]] = {}
        self._t0_key: Any = None
        self._edge: Any = None
        for name, d in f.dof_fields.items():
            if d.carrier is not None and self.instances.get(name):
                zero = np.zeros(self.spaces[d.carrier].GetTrueVSize())
                self._carried[name] = (d.carrier, {m: (zero, zero) if d.density else (P := self._cut(d.carrier, m), P)
                                                   for m in self.instances[name]})
        if carriers:
            carrier = F[carriers[0]]
            zero = np.zeros(self.spaces[carrier].GetTrueVSize())
            self._carried[SOURCES] = (carrier, {0: (zero, zero)})

        # ---- the unknowns: the mesh fields' true DOFs, then the dense ones on the first rank (the scalars' instances,
        # the circuit's unknowns); the state
        comm = model.comm
        self._fields = list(self.spaces)
        self._dense = {(n, m): k for k, (n, m) in enumerate((n, m) for n in self.instances for m in self.instances[n])}
        self.circuit = circuit
        self._block = None if circuit is None else _CircuitBlock(circuit, frozenset(self.instances.get(F.ICOIL, [])))
        # (the instance unknowns are time integrals: a time-integrated formulation - their diagonal forms are C)
        self._integrated = any(i.form == "C" and i.test == i.trial and i.test in (F.ICOIL, F.V) and i.test in
                               self.instances for i in f.integrators)
        self._n_dense = len(self._dense) + (self._block.size if self._block else 0)
        sizes = [fes.GetTrueVSize() for fes in self.spaces.values()] + [self._n_dense if comm.rank == 0 else 0]
        self._offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        #: The time; the solution, its rate and its acceleration (time order 2): per mesh field a grid function, per
        #: scalar field one value per instance, ``"CIRCUIT"`` the circuit's unknowns (node potentials, branch currents).
        self.time = 0.0
        self.solution: dict[Any, Any] = {}
        self.rate: dict[Any, Any] = {}
        self.acceleration: dict[Any, Any] = {}
        for state in (self.solution, self.rate, self.acceleration):
            for n, fes in self.spaces.items():
                state[n] = mfem.ParGridFunction(fes)
                state[n].Assign(0.0)
            state.update({n: np.zeros(len(m)) for n, m in self.instances.items()})
            if self._block is not None:
                state["CIRCUIT"] = np.zeros(self._block.size)
        self._kernels: dict[bytes, list] = {}
        self._cache: Any = None

        # ---- the laws (a NonlinearSystem's), the material values of the coefficients (by attribute)
        #: The nonlinear laws by attribute (a LinearSystem: none).
        self._laws: dict[int, list[Any]] = self._find_laws()
        self._p: dict[int, dict[str, Any]] = {}
        coils = [a for a in self._attributes if self._domain[a] == Domain.STRANDED_COIL]
        for a in self._attributes:
            for k, v in getattr(model.materials.get(a), "properties", {}).items():
                if callable(v) or isinstance(v, str):
                    continue
                if np.shape(v) not in ((), (3,), (3, 3)):
                    raise ModelError(f"MATERIAL {a}: {k} is a number, a 3-vector or a 3 x 3 tensor (or a function of "
                                     f"the points giving them), not of shape {np.shape(v)}")
                if not np.all(np.isfinite(np.asarray(v, dtype=float))):
                    raise ModelError(f"MATERIAL {a}: {k} is not finite ({v!r})")
                if k == "T" and a in coils and not np.any(v):
                    raise ModelError(f"MATERIAL {a}: a stranded coil's T (its winding direction) is zero")
            p = {k: v for k, v in self._properties(a).items() if not callable(v)}   # (f(x): coefficients by point)
            if f.t0 and a in coils:   # (t0: T by point, curl T0 of it)
                p.pop("T", None)
            replaced = {n for law in self._laws.get(a, []) for n in (law.coefficient, law.coefficient + "_t")}
            for name in replaced:   # (a law's coefficients, and those made from them, vary by point)
                p.pop(name, None)
            for name, fn in f.coefficients.items():
                if name not in replaced:
                    with contextlib.suppress(KeyError):   # (reads the points, a law, a property)
                        p[name] = self._evaluate(a, name, fn, p)
            self._p[a] = p

        # ---- the quadrature points (the point coefficients), the forms (the tangent forms with laws)
        self._quadrature()
        if mesh.Dimension() == mesh.SpaceDimension():   # (inverted elements: MFEM integrates |det J|, silently)
            bad = np.concatenate([np.flatnonzero(self._geometry == g)[(self._jacobian(g)[1] <= 0).any(axis=1)]
                                  for g in np.unique(self._geometry).tolist()] or [np.zeros(0, np.int64)])
            count = model.comm.allreduce(len(bad))
            if count:
                where = model.comm.allgather(self._X.reshape(len(self._point_element), -1)[
                    np.searchsorted(self._point_element, bad[0])].tolist() if len(bad) else None)
                raise ModelError(f"{count} inverted element(s) (a Jacobian determinant not positive), e.g. at "
                                 f"{next(w for w in where if w is not None)}: the vertex order of the mesh file "
                                 "(e.g. a VTK wedge: the normal of its vertices 0, 1, 2 away from 3, 4, 5)")

        # ---- the stranded coils' current directions at the points: 3D solved from their shapes unless the material
        # gives ``T`` (a vector, or a function of the points) - by every new system: after a refinement too
        self._directed = {a for a in coils if mesh.Dimension() == 3 and "T" not in model.materials[a].properties}
        #: The current direction at each quadrature point of the 3D stranded coils it is solved for (zero elsewhere).
        self._direction = np.zeros((len(self._X), 3))
        for a in sorted(self._directed):
            m = model.materials[a]
            self._direction += coil_direction(model, a, m.entry, m.exit, m.cut, self._qf, self._point_element)
        if f.t0:   # (t0: the direction of every coil its solenoidal part, curl T0 of it - coil by coil, all walls free)
            direction = np.zeros((len(self._X), 3))
            for a in coils:
                at, j = self._points_of[a], np.zeros((len(self._X), 3))
                given = model.materials[a].properties.get("T")
                j[at] = (self._direction[at] if a in self._directed else
                         given(self._X[at].copy()) if callable(given) else np.asarray(given, dtype=float))
                direction[at] = self._curl(self._t0(self._edge_space(), j, []))[at]
            self._direction, self._directed = direction, set(coils)
        #: The properties given as functions of the points, at the quadrature points: (attribute, name) -> values.
        self._at_x: dict[tuple, np.ndarray] = {}
        self.forms: dict[tuple, Any] = {}
        self._uses: dict[tuple, set[str]] = {}   # (the point coefficients of each form: reassembled when they change)
        # (a bilinear form's integrators on the attributes of a point coefficient - a law's, f(x) -, apart: the rest is
        # assembled once, these again when their coefficients change; the operator is the sum)
        self._point_forms: dict[tuple, Any] = {}
        self._parts: dict[tuple, list[Any]] = {}
        self._changed: set[str] = set()   # (the point coefficients the last _update_points changed)
        #: The loads and boundary conditions applied, in order (pytec3d.loads).
        self.boundary_conditions: list[BoundaryCondition] = []
        self.boundary_fluxes: list[BoundaryFlux] = []
        self.vertex_loads: list[VertexLoad] = []
        self.vertex_constraints: list[VertexConstraint] = []
        self.element_constraints: list[ElementConstraint] = []
        self.body_loads: list[BodyLoad] = []
        for integ in f.integrators:
            on = self._on(integ.domains)
            if not on:
                continue
            kinds = [(integ.form, integ.coefficient)]
            if self._laws and integ.form != "F":   # (the tangent forms: every integrator, its tangent coefficient)
                kinds.append((integ.form + "_t", integ.tangent or integ.coefficient))
            for form, coefficient in kinds:
                self._add(form, integ, coefficient, on)
        self.operators: dict[tuple, Any] = {}
        # ---- the output fields: per field of the formulation an L2 grid function of the order (3 components; the
        # coil densities 1), filled by every step: its values at the points (a QuadratureFunction), L2-projected by
        # MFEM - QuadratureLFIntegrator, the inverse of the L2 mass (InverseIntegrator, block diagonal; the same rule)
        dim = mesh.Dimension()
        self._kept.append(mfem.L2_FECollection(self.order, dim))
        l2 = {k: mfem.ParFiniteElementSpace(mesh, self._kept[-1], k, mfem.Ordering.byVDIM) for k in (1, 3)}
        self._l2_output = l2[1]
        self._kept += list(l2.values())
        self._inverse_mass = {}
        for k, space in l2.items():
            integ = mfem.MassIntegrator() if k == 1 else mfem.VectorMassIntegrator()
            if k > 1:
                integ.SetVDim(k)   # (3 components on a 2D mesh too)
            inner = Native.geometry_rule(integ, self._qorder)
            mass = mfem.ParBilinearForm(space)
            mass.AddDomainIntegrator(mfem.InverseIntegrator(inner, 0))
            mass.Assemble()
            mass.Finalize()
            self._inverse_mass[k] = mass.SpMat()
            self._kept += [integ, inner, mass]
        #: The output fields of the formulation (B, H, E, Jt, ...): L2 grid functions, set by every step.
        self.outputs: dict[Any, Any] = {}
        self._output_parts: dict[Any, Any] = {}
        self._output_forms: dict[Any, Any] = {}
        for field in f.outputs:
            k = 1 if field in f.scalar_outputs else 3
            qf = self._output_parts[field] = mfem.QuadratureFunction(self._qs, k)
            c = mfem.QuadratureFunctionCoefficient(qf) if k == 1 else mfem.VectorQuadratureFunctionCoefficient(qf)
            lf = mfem.ParLinearForm(l2[k])
            lf.AddDomainIntegrator(mfem.QuadratureLFIntegrator(c) if k == 1 else mfem.VectorQuadratureLFIntegrator(c))
            self._output_forms[field] = (lf, self._inverse_mass[k])
            self._kept.append(c)
            self.outputs[field] = mfem.ParGridFunction(l2[k])
            self.outputs[field].Assign(0.0)
        self._collections: dict[str, Any] = {}
        self.assemble()
        #: The circuit's matrix entries (pytec3d.circuit._CircuitBlock.stamps).
        self._stamps = {} if self._block is None else self._block.stamps(self._instance)
        #: The body loads and boundary fluxes: per DOF field the assembled vector (true DOFs), the lists they were
        #: built from, the fields of time-dependent value (assembled at every step), what they keep alive.
        self._load_vectors: dict[F, np.ndarray] = {}
        self._load_forms: dict[F, Any] = {}
        self._applied: tuple = ()
        self._timed: set = set()
        self._load_kept: list = []
        self._curled: list = []   # (t0: the loads replaced by curl T0, its grid function)
        #: Krylov iterations of the current step (the log).
        self._iterations = 0
        sizes = ", ".join(f"{n.name} {fes.GlobalTrueVSize():,} ({comm.allreduce(len(self.inactive[n])):,} inactive)"
                          for n, fes in self.spaces.items())
        LOGGER.info("System %s, order %d, on %d rank(s): %s; %d dense unknown(s); set up in %.2f s.", type(f).__name__,
                    self.order, comm.size, sizes, self._n_dense, time.perf_counter() - start)
        self._built = (mesh, model._version["elements"], model._version["vertices"], np.copy(model._attributes),
                       {a for a in self._attributes if a in model.materials})

    def _check_model(self, method: str) -> None:
        """Raise a ModelError if the model changed since this system was made: the mesh refined, made periodic or
        replaced, an element's attribute or an attribute's domain changed, the circuit's branches (the spaces, the
        coefficients, the stranded coils' directions and the circuit's unknowns are those at :meth:`__init__`).
        Collective."""
        m, (mesh, elements, vertices, attributes, given) = self.model, self._built
        changed = (m.mesh is not mesh or m._version["elements"] != elements or m._version["vertices"] != vertices
                   or not np.array_equal(m._attributes, attributes)
                   or given != {a for a in self._attributes if a in m.materials}
                   or any(Domain(getattr(m.materials.get(a), "domain", Domain.NON_CONDUCTING)) != d
                          for a, d in self._domain.items())
                   or (self._block is not None and self._block.network != self._block.layout(self.circuit)))
        if m.comm.allreduce(int(changed)):
            raise ModelError(f"{method}: the model changed after the system was made (the mesh refined or made "
                             "periodic, an attribute set, a material's domain changed or a material removed, a "
                             "branch of the circuit added or changed but a source's value or mode): make the system "
                             "again (System.adapt refines and makes it again)")

    @_raising
    def assemble(self) -> dict[tuple, Any]:
        """Assemble every form (again: after the element arrays or the solution changed). Collective.

        Returns:
            :attr:`operators`.
        """
        comm = self.model.comm
        self._update_points()
        with Native.assembling(comm):
            self._assemble(comm)
        return self.operators

    def integrate(self, field: Any, on: Selection | str | None = None, dl: bool = True) -> Any:
        """The integral of an output field over a selection's elements (None: all): a number or a vector of 3.
        Collective.

        Args:
            field: An output field of the formulation (:attr:`outputs`).
            on: The elements, or the name of an attribute set.
            dl: 2D: times the out-of-plane measure ``dl`` (lz, axisymmetric 2 pi r lz: a volume integral); False: over
                the mesh only (a current through a cross-section).
        """
        if field not in self.outputs:
            raise ModelError(f"integrate: {getattr(field, 'name', field)} is not an output field of "
                             f"{type(self.formulation).__name__} ({', '.join(f.name for f in self.outputs)})")
        if isinstance(on, str):
            on = self.model.select(attribute=on)
        lf = mfem.ParLinearForm(self._l2_output)   # (int chi phi_i dl)
        lz = mfem.ConstantCoefficient(self.lz if self.formulation.geometry == 2 and dl else 1.0)
        dl = mfem.ProductCoefficient(mfem.jit.scalar(lambda x: 2.0 * np.pi * x[0]), lz) \
            if self.formulation.axisymmetric and dl else lz
        chi = self._indicator(on)
        c = dl if chi is None else mfem.ProductCoefficient(chi, dl)
        lf.AddDomainIntegrator(mfem.DomainLFIntegrator(c))
        lf.Assemble()
        gf = self.outputs[field]
        local = np.asarray(lf.GetDataArray()) @ np.asarray(gf.GetDataArray()).reshape(-1, gf.VectorDim())   # (byVDIM)
        total = np.array([self.model.comm.allreduce(float(v)) for v in local])
        return float(total[0]) if gf.VectorDim() == 1 else total

    def write(self, name: str, directory: str = "output") -> None:
        """Save the output fields (:attr:`outputs`) at :attr:`time` as the next cycle of a ParaView data collection
        (MFEM's ParaViewDataCollection ``directory/name``: Lagrange cells of the order; a mesh with pyramids, linear
        cells refined to the order). Collective."""
        dc = self._collections.get(name)
        if dc is None:
            error = None
            if self.model.comm.rank == 0:   # (MFEM only warns when it cannot make the folder)
                try:
                    (Path(directory) / name).mkdir(parents=True, exist_ok=True)
                except OSError as e:
                    error = f"write: {Path(directory) / name}: {e}"
            error = self.model.comm.bcast(error, root=0)
            if error:
                raise ModelError(error)
            dc = self._collections[name] = mfem.ParaViewDataCollection(name, self.model.mesh)
            dc.SetPrefixPath(directory)
            dc.SetLevelsOfDetail(max(1, self.order))
            geometries = mfem.GeometryTypeArray()
            self.model.mesh.GetGeometries(self.model.mesh.Dimension(), geometries)
            pyramids = self.model.comm.allreduce(int(mfem.Geometry.PYRAMID in geometries.ToList()), op=MPI.MAX)
            dc.SetHighOrderOutput(not pyramids)   # (MFEM's VTK has no Lagrange pyramid: then refined linear cells)
            dc.SetCompressionLevel(1)   # (zlib: the fastest level - the files hardly larger, a third faster)
            for field, gf in self.outputs.items():
                dc.RegisterField(field.value, gf)
            dc.cycle = 0
        dc.SetCycle(dc.cycle)
        dc.SetTime(self.time)
        dc.Save()
        dc.cycle += 1

    def _assemble(self, comm: Any, changed: set[str] | None = None) -> None:
        """Assemble the forms into operators; with @p changed only those whose point coefficients are in it (the
        others keep their operators: the laws' forms in Newton's iterations)."""
        keys = list(self.forms) + [key for key in self._point_forms if key not in self.forms]
        for key in keys:
            form = self.forms.get(key)
            skip = int(key[1] != key[2])   # (a coupling: no zeros stored where no integrator acts)
            if key in self._point_forms:   # (a constant part assembled once, the point part when it changes)
                parts = self._parts.setdefault(key, [None, None])
                if changed is not None and key in self.operators and not self._uses.get(key, set()) & changed:
                    continue
                for i, f in enumerate((form, self._point_forms[key])):
                    if f is not None and (i or changed is None or parts[0] is None):
                        f.Update()
                        f.Assemble(skip)
                        f.Finalize(skip)
                        parts[i] = f.ParallelAssemble()
                self.operators[key] = parts[1] if parts[0] is None else owned(mfem.ParAdd(parts[0], parts[1]))
                continue
            if changed is not None and key in self.operators and not self._uses.get(key, set()) & changed:
                continue
            if isinstance(form, dict):   # (per instance: a row, a column, or the integral of scalar x scalar)
                out = {}
                for material, lf in form.items():
                    lf.Assemble()
                    v = np.asarray(lf.ParallelAssemble().GetDataArray()).copy()
                    scalars = key[1] in self.instances and key[2] in self.instances
                    out[material] = comm.allreduce(float(v.sum())) if scalars else v
                self.operators[key] = out
                continue
            if key[2] is None:
                form.Assemble()
            else:   # (Assemble adds to the matrix: zero it; a field's own: keep the zeros, the pattern is reused)
                form.Update()
                form.Assemble(skip)
                form.Finalize(skip)
            self.operators[key] = form.ParallelAssemble()
        self._carry()

    def _carry(self) -> None:
        """The carried scalars' operators (x_carrier = x' + P I: rows P_r^T A, columns A P, P_r^T A P). Collective."""
        for name, (carrier, cuts) in self._carried.items():
            for (form, test, trial), A in list(self.operators.items()):
                if isinstance(A, dict) or trial is None or carrier not in (test, trial):
                    continue
                for m, (P, Pr) in cuts.items():
                    if test == carrier:
                        r = mfem.Vector(A.Width())
                        A.MultTranspose(mfem.Vector(Pr), r)
                        self.operators.setdefault((form, name, trial), {})[m] = r.GetDataArray().copy()
                    if trial == carrier:
                        c = mfem.Vector(A.Height())
                        A.Mult(mfem.Vector(P), c)
                        self.operators.setdefault((form, test, name), {})[m] = c.GetDataArray().copy()
                    if test == trial:
                        self.operators.setdefault((form, name, name), {})[m] = self.model.comm.allreduce(
                            float(Pr @ np.asarray(c.GetDataArray())))

    def _sources(self, t: float) -> None:
        """t0: P of the carried scalars of a density (T0 of it) and of the carried loads (T0 of their values at t), n x
        T0 = 0 on the walls of the boundary conditions of ``t0_walls``: made again when these or the loads changed, at
        every step with a load of time-dependent value; then the carried operators, the step matrix. Collective."""
        f = self.formulation
        if not f.t0 or not self._carried:
            return
        walls = sorted({a for bc in self.boundary_conditions if bc.field == f.t0_walls
                        for a in self._set(bc.on, boundary=True)})
        loads = [(load, load.on, load.value) for load in self.body_loads if f.body_loads[load.field][1] is None]
        old = self._t0_key
        same = old is not None and old[0] == walls and len(old[1]) == len(loads) and all(
            a[0] is b[0] and a[1] == b[1] and a[2] is b[2] for a, b in zip(old[1], loads))
        if same and not any(_timed(load.value) for load, _, _ in loads):
            return
        self._t0_key = (walls, loads)
        for name, (carrier, cuts) in self._carried.items():
            d, fes = f.dof_fields.get(name), self.spaces[carrier]
            if name == SOURCES:
                P = self._t0(fes, sum((self._load_at(load, t) for load, _, _ in loads),
                                      np.zeros((len(self._X), 3))), walls, self._on(f.dof_fields[carrier].domains))
                cuts[0] = (P, P)
            elif d.density and (old is None or old[0] != walls):
                for m in cuts:
                    at = self._points_of[m]
                    j = [np.zeros((len(self._X), 3)) for _ in d.density]
                    if len(at):
                        n, p = self._at_points(m, at)
                        for k, c in enumerate(d.density):
                            j[k][at] = np.broadcast_to(p[c], (n, 3))[:len(at)]
                    quiet = self._on(f.dof_fields[carrier].domains)
                    P = self._t0(fes, j[0], walls, quiet)
                    same_row = self.model.comm.allreduce(int(np.array_equal(j[0], j[1])), op=MPI.MIN)
                    cuts[m] = (P, P if same_row else self._t0(fes, j[1], walls, quiet))
        self._carry()
        self._cache = None

    def _t0(self, fes: Any, j: np.ndarray, fixed: list[int], curl_free: list[int] = ()) -> np.ndarray:
        """T0 of a current density at the points on an edge space (true DOFs), n x T0 = 0 on the walls fixed, curl
        T0 = 0 on the attributes ``curl_free`` (where the carrier has unknowns of its own). Collective."""
        return source_field(fes, self._qs, j, lambda integ: Native.geometry_rule(integ, self._qorder), fixed,
                            curl_free)

    def _edge_space(self) -> Any:
        """An edge space of the order on the whole mesh (T0 not carried), made once."""
        if self._edge is None:
            fec = mfem.ND_FECollection(self.order, self.model.mesh.Dimension())
            self._edge = mfem.ParFiniteElementSpace(self.model.mesh, fec)
            self._edge._fec = fec
        return self._edge

    def _curl(self, t0: np.ndarray, fes: Any = None) -> np.ndarray:
        """The curl of an edge field (true DOFs; default space: :meth:`_edge_space`) at the points."""
        gf = mfem.ParGridFunction(fes or self._edge_space())
        gf.SetFromTrueDofs(mfem.Vector(t0))
        return self._qf(mfem.CurlGridFunctionCoefficient(gf), 3)

    def _load_at(self, load: BodyLoad, t: float) -> np.ndarray:
        """A body load's value at the points at time t (zero off its set)."""
        load.coefficient.SetTime(t)
        v = self._qf(load.coefficient, 3)
        v[~np.isin(self.model._attributes[self._point_element], self._set(load.on))] = 0.0
        return v

    def _cut(self, carrier: Any, material: int) -> np.ndarray:
        """A cut's P on the carrier's true DOFs: the discrete gradient of zeta (1 at the vertices of the side of the
        CutLayer, 0 elsewhere) on the DOFs of the layer's elements (those on the conductors too: with n x T' = 0 there,
        the conductors carry I), zero elsewhere. Collective."""
        model, fes = self.model, self.spaces[carrier]
        side = getattr(model.materials.get(material), "side", None)
        if side is None or side not in model.sets(True):
            raise ModelError(f"cut layer {material}: no side (CutLayer.side: a boundary attribute set)")
        grad, h1, _ = self._gradient(carrier, 1)
        z = zeta(model, h1, side)
        g = mfem.ParGridFunction(fes)
        grad.Mult(z, g)
        P = np.asarray(g.ParallelProject().GetDataArray()).copy()
        P[~true_dofs(fes, model._attributes == material)] = 0.0
        return P

    @_raising
    def boundary_condition(self, field: F, on: str, value: Any) -> BoundaryCondition:
        """Fix a DOF field (Dirichlet) on a boundary attribute set: an H1 field its value, an edge field its tangential
        trace; a scalar unknown at the materials of an attribute set. Collective.

        Args:
            field: A DOF field of the formulation.
            on: The name of a boundary attribute set (a scalar unknown: of an attribute set; Model.add_set).
            value: See pytec3d.loads (2D A_z: a number, the out-of-plane component; a scalar unknown: a number or a
                function of time ``g(t)``).

        Returns:
            The condition (its ``dofs``; the values: :meth:`_boundary_values`).
        """
        self._check_load("boundary_condition", field, on, {**self.spaces, **self.instances})
        if field in self.instances:
            if on not in self.model.sets():
                raise ModelError(f"boundary_condition: {field.name} is a scalar unknown of materials: fixed on an "
                                 f"attribute set of them, not {on!r} (the sets: {', '.join(self.model.sets())})")
            bc = BoundaryCondition(field, on, value, dofs=np.array(self._set(on), dtype=int))
        else:
            fes = self.spaces[field]
            bc = BoundaryCondition(field, on, value, _coefficient(value, self._vdim(field)))
            dofs = mfem.intArray()
            fes.GetEssentialTrueDofs(self._kept_marker(self._set(on, boundary=True), boundary=True), dofs)
            bc.dofs = np.array(dofs.ToList(), dtype=int)
            self._kept.append(bc.coefficient)
        self.boundary_conditions.append(bc)
        return bc

    @_raising
    def boundary_flux(self, field: F, on: str, value: Any) -> BoundaryFlux:
        """Apply a flux (``K_s``, ``J_in``, ``B_in``) through a boundary attribute set: the boundary integral of the
        value with the test functions of the DOF field it loads (an edge field: the value's tangential trace) added to
        a linear form of the loads, assembled again. Collective.

        Args:
            field: The flux's field (one of the formulation's ``boundary_fluxes``).
            on: The name of a boundary attribute set (Model.add_set).
            value: See pytec3d.loads (2D: a number, times ``dl``).

        Returns:
            The flux.
        """
        self._check_load("boundary_flux", field, on, self.formulation.boundary_fluxes)
        self._set(on, boundary=True)   # (a ModelError now if no such set)
        flux = BoundaryFlux(field, on, value)
        self.boundary_fluxes.append(flux)
        try:
            self._apply_loads()
        except Exception:
            self.boundary_fluxes.pop()   # (a call that failed leaves nothing)
            raise
        return flux

    def vertex_load(self, field: F, on: Selection, value: Any) -> VertexLoad:
        """Apply a load (``AMPS``, ``U``, ``VLTG``) at the vertices of a selection (each vertex: the value) or, on a
        scalar unknown, at the materials of its elements. Collective.

        Args:
            field: The load's field (one of the formulation's ``vertex_loads``).
            on: Its vertices (a selection of another kind: its vertices), or elements (a scalar unknown).
            value: A number or a function of time ``g(t)``.

        Returns:
            The load: its true DOFs (a scalar unknown: the materials), added to the right-hand side by the steps.
        """
        self._check_load("vertex_load", field, on, self.formulation.vertex_loads)
        dof = self.formulation.vertex_loads[field][0]
        load = VertexLoad(field, on, value)
        if dof in self.instances:
            load.dofs = np.array(self._attributes_of(on), dtype=int)
        else:
            load.dofs = self._vertex_dofs(dof, on)
        self.vertex_loads.append(load)
        return load

    def vertex_constraint(self, field: F, on: Selection, value: Any) -> VertexConstraint:
        """Fix an H1 field (Dirichlet) at the vertices of a selection (a gauge, the reference of a floating potential):
        their vertex DOFs, essential DOFs of the steps like the boundary conditions' (after them: they win).
        Collective.

        Args:
            field: An H1 DOF field of the formulation.
            on: Its vertices (a selection of another kind: its vertices).
            value: A number or a function of time ``g(t)``.

        Returns:
            The constraint (its local true DOFs).
        """
        h1 = {n: fes for n, fes in self.spaces.items() if self.formulation.dof_fields[n].fec == mfem.H1_FECollection}
        self._check_load("vertex_constraint", field, on, h1)
        constraint = VertexConstraint(field, on, value, self._vertex_dofs(field, on))
        self.vertex_constraints.append(constraint)
        return constraint

    @_raising
    def element_constraint(self, field: F, on: Selection, value: Any) -> ElementConstraint:
        """Fix a DOF field (Dirichlet) on every DOF of a selection's elements (their closure, over the ranks) to a value
        projected on its space (``T = 0`` in the conductors of a static T-phi step); essential DOFs of the steps like
        the boundary conditions' (after them: they win). Collective.

        Args:
            field: A DOF field of the formulation on the mesh.
            on: Its elements.
            value: See pytec3d.loads_boundary_conditions.

        Returns:
            The constraint (its local true DOFs).
        """
        self._check_load("element_constraint", field, on, self.spaces)
        fes = self.spaces[field]
        constraint = ElementConstraint(field, on, value, _coefficient(value, self._vdim(field)))
        self._kept.append(constraint.coefficient)
        mass = mfem.ParBilinearForm(fes)   # (the DOFs of the elements: > 0 on the diagonal of a mass weighted by them)
        chi = self._indicator(on)
        fec = self.formulation.dof_fields[field].fec
        mass.AddDomainIntegrator(mfem.VectorFEMassIntegrator(chi) if fec in (mfem.ND_FECollection, mfem.RT_FECollection)
                                 else mfem.VectorMassIntegrator(chi) if fes.GetVDim() > 1 else mfem.MassIntegrator(chi))
        mass.Assemble()
        mass.Finalize()
        diagonal = mfem.Vector(fes.GetTrueVSize())
        mass.ParallelAssemble().GetDiag(diagonal)   # (true DOFs: summed over the ranks)
        constraint.dofs = np.flatnonzero(np.asarray(diagonal.GetDataArray()) > 0.0)
        self.element_constraints.append(constraint)
        return constraint

    @_raising
    def body_load(self, field: F, on: str, value: Any) -> BodyLoad:
        """Apply a load per unit volume (``Js``) on an attribute set: the formulation's integrator of the load in a
        linear form of the loads of the DOF field it loads, assembled again. Collective.

        Args:
            field: The load's field (one of the formulation's ``body_loads``).
            on: The name of an attribute set (Model.add_set).
            value: See pytec3d.loads (2D: a number, the out-of-plane component, times ``dl``).

        Returns:
            The load.
        """
        self._check_load("body_load", field, on, self.formulation.body_loads)
        self._set(on)   # (a ModelError now if no such set)
        load = BodyLoad(field, on, value)
        self.body_loads.append(load)
        try:
            self._apply_loads()
        except Exception:
            self.body_loads.pop()   # (a call that failed leaves nothing)
            raise
        return load

    @_raising
    def step(self, to: float, static: bool = False, theta: float = 1.0, beta: float = 0.25,
             gamma: float = 0.5) -> dict[Any, Any]:
        """Solve the step from :attr:`time` to ``to``: transient - time order 1 by the theta method (v = (u - u_n) /
        (theta dt) - (1 - theta) / theta v_n), time order 2 by Newmark's (u = u_n + dt v_n + dt^2 ((1/2 - beta) a_n +
        beta a), v = v_n + dt ((1 - gamma) a_n + gamma a)) -, or static (the rates zero). The loads take their values
        at ``to``. Collective.

        Args:
            to: The end time of the step.
            static: A static step (a formulation of time order 0: always).
            theta: Time order 1, in (0, 1]: 1 backward Euler, 1/2 Crank-Nicolson.
            beta, gamma: Time order 2: Newmark's parameters (1/4, 1/2: the average acceleration, unconditionally
                stable; gamma > 1/2 damps).

        Returns:
            :attr:`solution` (and :attr:`rate`, :attr:`acceleration`, :attr:`time` updated).

        Raises:
            ValueError: If a transient step does not go forward in time or the scheme's parameters are out of range.
            SolveError: If a solve does not converge.
        """
        start, to = time.perf_counter(), float(to)
        if not np.isfinite(to):
            raise ValueError(f"step: the time is a finite number, not {to}")
        dt = to - self.time
        order = 0 if static else self.formulation.time_order
        if order and (dt <= 0.0 or not 0.0 < theta <= 1.0 or beta <= 0.0 or gamma < 0.5):
            raise ValueError(f"step: a transient step needs to > time ({to} > {self.time}), theta in (0, 1], "
                             "beta > 0 and gamma >= 1/2")
        self._apply_loads(to)   # (at the step's end; rebuilt if the lists changed)
        self._sources(to)
        for load in (*self.boundary_conditions, *self.element_constraints):
            if load.coefficient is not None:
                load.coefficient.SetTime(to)
        if self.circuit is not None:
            if not order and self._integrated:
                raise ModelError("step: a static step of a time-integrated formulation with a circuit - its currents "
                                 "are rates, zero in a static step, against its sources and resistors: transient steps")
            self.circuit.at(to)
            self.circuit._check_topology(order == 0)
        x, v, a = (self._vector(state) for state in (self.solution, self.rate, self.acceleration))
        # (the scheme: v = c_v u + h_v, a = c_a u + h_a; hv: the weight of v_n in h_v, time order 1)
        if order == 1:
            c_v, c_a, hv = 1.0 / (theta * dt), 0.0, -(1.0 - theta) / theta
            h_v, h_a = -c_v * x + hv * v, np.zeros_like(x)
        elif order == 2:
            c_v, c_a, hv = gamma / (beta * dt), 1.0 / (beta * dt * dt), 0.0
            h_v = -c_v * x + (1.0 - gamma / beta) * v + dt * (1.0 - gamma / (2.0 * beta)) * a
            h_a = -c_a * x - v / (beta * dt) - (1.0 / (2.0 * beta) - 1.0) * a
        else:
            c_v = c_a = hv = 0.0
            h_v = h_a = np.zeros_like(x)
        ess, values = self._essential(to)
        if not order:   # (the unknowns whose rows of K are zero - only rates, as a time-integrated formulation's
            if self._static_free is None:   # integrated potential and circuit unknowns: kept, their rate zero)
                A = self._matrix({"K": 1.0})[0]
                r = mfem.Vector(A.Height())
                A.AbsMult(mfem.Vector(np.ones(A.Width())), r)
                self._static_free = np.flatnonzero(np.asarray(r.GetDataArray()) == 0.0).astype(np.int64)
            kept = np.setdiff1d(self._static_free, ess)
            ess, values = np.concatenate([ess, kept]), np.concatenate([values, x[kept]])
            ess, values = ess[np.argsort(ess, kind="stable")], values[np.argsort(ess, kind="stable")]
        guess = x + (dt * v + (0.5 * dt * dt * a if order == 2 else 0.0) if order else 0.0)
        guess[ess] = values
        saved = (x, v, a, self._q, self._dq, self._max_residual)
        self._iterations = 0
        try:
            x = self._solve(guess, (c_v, h_v, hv, c_a, h_a), ess, to)
        except SolveError as error:   # (the state as before the step; halved if allowed)
            for state, vector in zip((self.solution, self.rate, self.acceleration), saved[:3], strict=True):
                self._store(vector, state)
            self._q, self._dq, self._max_residual = saved[3:]
            depth = self._depth
            if not order or depth >= self.max_bisections:
                raise
            LOGGER.warning("Step to t = %g failed (%s): halved, dt = %g.", to, error, dt / 2)
            self._depth = depth + 1
            try:
                self.step(self.time + dt / 2, static, theta, beta, gamma)
                return self.step(to, static, theta, beta, gamma)
            finally:
                self._depth = depth
        self._store(x, self.solution)
        self._store(c_v * x + h_v, self.rate)
        self._store(c_a * x + h_a, self.acceleration)
        self.time = to
        self._outputs()
        LOGGER.info("Step to t = %g (%s): %d linear iteration(s)%s, %.2f s.", to,
                    "static" if not order else f"theta = {theta:g}" if order == 1 else f"Newmark {beta:g}, {gamma:g}",
                    self._iterations, self._newton_text, time.perf_counter() - start)
        return self.solution

    @_raising
    def harmonic(self, frequency: float, phase: float = 0.0) -> dict[Any, Any]:
        """The time-harmonic steady state at a frequency, u(t) = Re(U e^(j omega t)): the phasors U of (K - omega^2 M +
        j omega C) U = F (the loads, the essential values, the circuit's sources: a constant value the phasor at phase
        0; a value of time a constant plus a sinusoid at the frequency, its waveform: F = q(t) - j (q(t + T/4) - (q(t) +
        q(t + T/2)) / 2) at t = :attr:`time`, so cos(omega t + a) gives e^(j a)), then the state at one phase angle -
        :attr:`solution` Re(U e^(j phase)), :attr:`rate` Re(j omega U e^(j phase)), :attr:`acceleration` Re(-omega^2 U
        e^(j phase)) - and its outputs. Another phase at the same frequency reuses the phasors (any value linear in the
        state has the phasor q(0) - j q(pi / 2)). A linear solve: a NonlinearSystem's forms at their state. Collective.

        The real form [[K', -wC], [wC, K']] [U_r; U_i] = [F_r; F_i] (K' = K - w^2 M) by FGMRES with the block diagonal
        preconditioner diag(P, P), P the system's preconditioner of K' + wC: for symmetric positive semi-definite K and
        C the iterations hardly grow with the frequency.

        Returns:
            :attr:`solution`.

        Raises:
            ValueError: If the frequency is negative or not finite.
            SolveError: If the solve does not converge, or a body load carried through T0 changes with time.
        """
        if not (np.isfinite(float(frequency)) and float(frequency) >= 0.0) or not np.isfinite(float(phase)):
            raise ValueError(f"harmonic: a frequency >= 0 and a phase, finite, not {frequency}, {phase}")
        w = 2.0 * np.pi * float(frequency)
        if self._phasor is None or self._phasor[0] != float(frequency):
            self._phasor, start, self._iterations = None, time.perf_counter(), 0   # (the previous solve released first)
            self._phasor = (float(frequency), self._harmonic(w))
            LOGGER.info("Time-harmonic solve at f = %g Hz: %d FGMRES iteration(s), %.2f s.", frequency,
                        self._iterations, time.perf_counter() - start)
        u = self._phasor[1] * np.exp(1j * phase)
        self._store(u.real, self.solution)
        self._store((1j * w * u).real, self.rate)
        self._store((-w * w * u).real, self.acceleration)
        self._outputs()
        return self.solution

    @_raising
    def adapt(self, fraction: float = 0.5, tolerance: float = 0.0, field: Any = F.B, coarsen: float = 0.0) -> float:
        """Estimate the error of an output field (Zienkiewicz-Zhu: per element, the distance of the field from its
        smoothed version - its global L2 projection on continuous H1 of the order -, ``eta_e^2 = int_e |F - P F|^2``
        at the quadrature points); if the global estimate, relative to ``||F||``, exceeds ``tolerance``, refine the
        elements whose eta_e exceeds ``fraction`` of the largest, coarsen (a non-conforming mesh) those whose eta_e is
        below ``coarsen`` of it, rebalance the ranks (a distributed non-conforming mesh) and make this system again on
        the new model: same formulation, circuit, lz, settings, loads and boundary conditions (the selections follow
        the mesh); the time and the state carried (the mesh fields interpolated by MFEM), so a transient goes on::

            for k in range(1, 101):
                system.step(k * dt)
                system.adapt(0.5, tolerance=0.01, coarsen=0.05)

        Hexahedra and quadrilaterals refine only on a non-conforming mesh (``Model.read(path, nonconforming=True)``).
        Collective.

        Returns:
            The relative error estimate of the solution before the refinement.
        """
        comm, mesh = self.model.comm, self.model.mesh
        if field not in self._output_parts:
            raise ModelError(f"adapt: {getattr(field, 'name', field)} is not an output field of "
                             f"{type(self.formulation).__name__} ({', '.join(f.name for f in self._output_parts)})")
        qf = self._output_parts[field]
        k = qf.GetVDim()
        values = np.asarray(qf.GetDataArray()).reshape(-1, k)
        fec = mfem.H1_FECollection(self.order, mesh.Dimension())   # (the smoothed field: M x = b)
        h1 = mfem.ParFiniteElementSpace(mesh, fec, k, mfem.Ordering.byVDIM)
        coefficient = mfem.QuadratureFunctionCoefficient(qf) if k == 1 else mfem.VectorQuadratureFunctionCoefficient(qf)
        b = mfem.ParLinearForm(h1)
        b.AddDomainIntegrator(Native.geometry_rule(
            mfem.DomainLFIntegrator(coefficient) if k == 1 else mfem.VectorDomainLFIntegrator(coefficient),
            self._qorder))
        with Native.assembling(comm):
            b.Assemble()
        m = mfem.ParBilinearForm(h1)
        ones = mfem.VectorConstantCoefficient(mfem.Vector(np.ones(k)))   # (its k components: not the space's)
        m.AddDomainIntegrator(mfem.MassIntegrator() if k == 1 else mfem.VectorMassIntegrator(ones))
        m.Assemble()
        m.Finalize()
        M, B, X = m.ParallelAssemble(), b.ParallelAssemble(), mfem.Vector(h1.GetTrueVSize())
        X.Assign(0.0)
        jacobi = mfem.HypreSmoother(M, mfem.HypreSmoother.Jacobi)
        cg = mfem.CGSolver(comm)
        cg.SetRelTol(1e-12)
        cg.SetMaxIter(self.max_iter)
        cg.SetPreconditioner(jacobi)
        cg.SetOperator(M)
        cg.Mult(B, X)
        smooth = mfem.ParGridFunction(h1)
        smooth.SetFromTrueDofs(X)
        smoothed = self._qf(mfem.GridFunctionCoefficient(smooth) if k == 1
                            else mfem.VectorGridFunctionCoefficient(smooth), k)
        w = self._weights()
        eta2 = np.bincount(self._point_element, w * np.sum((values - smoothed) ** 2, axis=1), minlength=mesh.GetNE())
        norm2 = comm.allreduce(float(w @ np.sum(values**2, axis=1)))
        error = float(np.sqrt(comm.allreduce(float(eta2.sum())) / norm2)) if norm2 > 0.0 else 0.0
        LOGGER.info("Error estimate of %s: %.3e (relative), %s elements.", field.name, error,
                    f"{comm.allreduce(mesh.GetNE()):,}")
        if error <= tolerance:
            return error
        largest = comm.allreduce(float(eta2.max(initial=0.0)), op=MPI.MAX)
        if not comm.allreduce(int((eta2 > fraction**2 * largest).sum())) and not (coarsen > 0.0
                                                                                 and mesh.Nonconforming()):
            return error   # (no element to refine nor to coarsen)
        # the state kept: the mesh fields' grid functions (interpolated by MFEM), the dense values, the loads
        grids = [state[n] for state in (self.solution, self.rate, self.acceleration) for n in self.spaces]
        dense = [{n: np.copy(v) for n, v in state.items() if n not in self.spaces}
                 for state in (self.solution, self.rate, self.acceleration)]
        loads = [(self.boundary_condition, self.boundary_conditions), (self.boundary_flux, self.boundary_fluxes),
                 (self.vertex_load, self.vertex_loads), (self.vertex_constraint, self.vertex_constraints),
                 (self.element_constraint, self.element_constraints), (self.body_load, self.body_loads)]
        loads = [(add, [(r.field, r.on, r.value) for r in records]) for add, records in loads]
        t, spaces = self.time, list(self.spaces.values())   # (the old spaces alive until the state is copied)
        l2c = mfem.L2_FECollection(0, mesh.Dimension())   # (the indicator carried: each child its parent's)
        l2 = mfem.ParFiniteElementSpace(mesh, l2c)
        eta = mfem.ParGridFunction(l2)
        eta.Assign(mfem.Vector(np.sqrt(eta2)))
        self.model.refine(Selection(self.model, "elements", lambda m: eta2 > fraction**2 * largest),
                          gridfunctions=(*grids, eta))
        if coarsen > 0.0 and mesh.Nonconforming() and mesh.DerefineByError(eta, coarsen * np.sqrt(largest), 0, 2):
            self.model._updated(grids)
        if comm.size > 1 and mesh.Nonconforming():
            rebalance(mesh, grids)
            self.model._updated()
        self._cache = self._phasor = None   # (the old matrices and solvers released first)
        self.__init__(self.model, self.formulation, self.lz, self.circuit, self.threads)
        self.time = t
        for old, (n, new) in zip(grids, ((n, state[n]) for state in (self.solution, self.rate, self.acceleration)
                                         for n in self.spaces), strict=True):   # (conforming, inactive DOFs zero)
            x = mfem.Vector(self.spaces[n].GetTrueVSize())
            old.ParallelProject(x)
            x.GetDataArray()[self.inactive[n]] = 0.0
            new.SetFromTrueDofs(x)
        for kept, state in zip(dense, (self.solution, self.rate, self.acceleration), strict=True):
            state.update(kept)
        for add, records in loads:
            for record in records:
                add(*record)
        del spaces
        return error

    # ---- internal ----------------------------------------------------------------------------------------------------

    def _check_load(self, method: str, field: Any, on: Any, fields: Any) -> None:
        """A load's field one of those it takes; ``on`` an attribute set's name, or a selection of this model (the
        vertex loads and the constraints)."""
        if field not in fields:
            raise ModelError(f"{method}: {getattr(field, 'name', field)} is not one of its fields in "
                             f"{type(self.formulation).__name__} ({', '.join(f.name for f in fields) or 'none'})")
        selection = method in ("vertex_load", "vertex_constraint", "element_constraint")
        if selection and not isinstance(on, Selection):
            raise ModelError(f"{method}: on a selection (Model.select), not {on!r}")
        if selection and on.model is not self.model:
            raise ModelError(f"{method}: the selection is of another model than the system's")
        if not selection and not isinstance(on, str):
            hint = "; a selection: vertex_constraint, element_constraint" if isinstance(on, Selection) else ""
            raise ModelError(f"{method}: on the name of an attribute set (Model.add_set), not a {type(on).__name__}"
                             + hint)

    def _harmonic(self, w: float) -> np.ndarray:
        """The phasors of the time-harmonic state at the angular frequency w (see :meth:`harmonic`). Collective."""
        f = self.formulation
        if f.t0 and any(_timed(load.value) for load in self.body_loads if f.body_loads[load.field][1] is None):
            raise SolveError("harmonic: a body load carried through T0 changes with time (no phase): drive the coil "
                             "from a circuit source, or give the load a constant value")
        self._sources(self.time)
        if self.circuit is not None:
            if w == 0.0 and self._integrated:
                raise ModelError("harmonic: frequency 0 of a time-integrated formulation with a circuit - its currents "
                                 "are rates, zero at frequency 0: a frequency > 0")
            self.circuit._check_topology(w == 0.0)

        def data(t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:   # (the right-hand side, the essential values)
            self._apply_loads(t)
            for load in (*self.boundary_conditions, *self.element_constraints):
                if load.coefficient is not None:
                    load.coefficient.SetTime(t)
            if self.circuit is not None:
                self.circuit.at(t)
            return (self._rhs(t), *self._essential(t))

        # a value of time: a constant plus a sinusoid at the frequency, F = q(t) - j (q(t+T/4) - (q(t) + q(t+T/2)) / 2)
        quarter = np.pi / (2.0 * w) if w else 0.0
        (b1, _, v1), (b2, _, v2), (b0, ess, v0) = (data(self.time + k * quarter) for k in (1, 2, 0))
        imag_b, imag_v = 0.5 * (b0 + b2) - b1, 0.5 * (v0 + v2) - v1
        real = {"K": 1.0, "M": -w * w, "C": w}
        kernel = self._kernel(real, ess, ({"K": 1.0, "M": -w * w}, {"C": 1.0}))
        K = self._matrix({"K": 1.0, "M": -w * w}, kernel)[0]
        C = self._matrix({"C": w}, kernel)[0]
        S, diag, D = self._matrix(real, kernel)
        n, ess_list = K.Height(), mfem.intArray(ess.tolist())
        self._project(kernel, b0, ess)   # (before the fixed values: it reads the rows as they are)
        self._project(kernel, imag_b, ess)
        xr, xi = np.zeros(n), np.zeros(n)
        xr[ess], xi[ess] = v0, imag_v
        Xr, Br = mfem.Vector(xr), mfem.Vector(b0)
        Ke = owned(K.EliminateRowsCols(ess_list))
        mfem.EliminateBC(K, Ke, ess_list, Xr, Br)
        Ce = owned(C.EliminateCols(ess_list))
        C.EliminateRows(ess_list)
        # the fixed values through [[K', -w C], [w C, K']] into the right-hand side
        br = np.asarray(Br.GetDataArray()) + _mult(Ce, xi)
        bi = imag_b - _mult(Ce, xr) - _mult(Ke, xi)
        br[ess], bi[ess] = v0, imag_v
        owned(S.EliminateRowsCols(ess_list))   # (the preconditioner's matrix as the steps': the solver sets it on S)
        inner = self._linear_solver(S, diag, D, real, ess)   # (eliminates S's blocks itself)
        # MFEM's K' + j w C as the operator of its real form, [[K', -w C], [w C, K']] (on each rank: the real rows,
        # then the imaginary; no 2n matrix made), preconditioned by diag(P, P)
        Z = mfem.ComplexHypreParMatrix(K, C, False, False)
        offsets = mfem.intArray([0, n, 2 * n])
        prec = mfem.BlockDiagonalPreconditioner(offsets)
        prec.SetDiagonalBlock(0, inner._prec)
        prec.SetDiagonalBlock(1, inner._prec)
        prec._kept = (offsets, Z, K, C, Ce, inner)
        gmres = mfem.FGMRESSolver(self.model.comm)
        gmres.SetKDim(200)
        gmres.SetMaxIter(self.max_iter)
        gmres.SetPrintLevel(-1)
        gmres.SetPreconditioner(prec)
        gmres.SetOperator(Z)
        gmres._prec, gmres._op = prec, Z
        X = mfem.Vector(np.concatenate([np.asarray(Xr.GetDataArray()), xi]))
        gmres._singular = inner._singular
        try:
            self._krylov(gmres, mfem.Vector(np.concatenate([br, bi])), X, np.concatenate([ess, ess + n]))
        except _Breakdown:
            self._regularize = True
            return self._harmonic(w)
        x = np.asarray(X.GetDataArray())
        return x[:n] + 1j * x[n:]

    # ---- the steps: one linear solve (LinearSystem), Newton (NonlinearSystem)

    def _solve(self, x: np.ndarray, scheme: tuple, ess: np.ndarray, t: float) -> np.ndarray:
        """Solve (K + c_v C + c_a M) x = F - C h_v - M h_a + loads from the initial guess x (holding the essential
        values): the step matrix, its solver and the gradient kernel kept while c_v, c_a and the essential DOFs stay.
        Collective."""
        comm = self.model.comm
        c_v, h_v, _, c_a, h_a = scheme
        weights = {"K": 1.0, "C": c_v, "M": c_a}
        key = (float(f"{c_v:.12g}"), float(f"{c_a:.12g}"), ess.tobytes())
        if not comm.allreduce(int(self._cache is not None and self._cache[0] == key), op=MPI.MIN):
            self._cache = None   # (the previous matrix and preconditioner released first)
            LOGGER.debug("Step matrix set up: K + %.6g C + %.6g M, %d essential DOF(s) on this rank.", c_v, c_a,
                         len(ess))
            kernel = self._kernel(weights, ess)
            A, diag, D = self._matrix(weights, kernel)
            C = self._dense_parts({"C": 1.0}, kernel) if c_v else None   # (C and M by products: _product)
            M = self._dense_parts({"M": 1.0}, kernel) if c_a else None
            ess_list = mfem.intArray(ess.tolist())
            Ae = owned(A.EliminateRowsCols(ess_list))
            self._cache = (key, A, Ae, ess_list, C, M, kernel, self._linear_solver(A, diag, D, weights, ess))
        _, A, Ae, ess_list, C, M, kernel, solver = self._cache
        b = self._rhs(t)
        if C is not None:
            b -= self._product({"C": 1.0}, h_v, C)
        if M is not None:
            b -= self._product({"M": 1.0}, h_a, M)
        self._project(kernel, b, ess)
        X, B = mfem.Vector(x.copy()), mfem.Vector(b)   # (a Vector of an array is a view of it: x kept for a retry)
        mfem.EliminateBC(A, Ae, ess_list, X, B)
        try:
            self._krylov(solver, B, X, ess)
        except _Breakdown:
            self._regularize, self._cache = True, None
            return self._solve(x, scheme, ess, t)
        return np.asarray(X.GetDataArray()).copy()

    def _krylov(self, solver: Any, b: Any, x: Any, ess: np.ndarray, floor: float | None = None) -> None:
        """Solve from x to the tolerance relative to the right-hand side's free rows (CG: in its preconditioned norm,
        FGMRES: the true one), not to the initial residual: a good initial guess is not held to a stricter test.
        Collective.

        Args:
            floor: A Newton step: the solve stops at this residual at the latest (inexact Newton: a tenth of Newton's
                target), and one that stops short of the tolerance (a rounding floor) keeps its iterate if its residual
                is below the right-hand side's (Newton checks its own residual).

        Raises:
            SolveError: If the solve does not converge.
        """
        comm = self.model.comm
        free = np.array(b.GetDataArray(), copy=True)
        if not comm.allreduce(bool(np.isfinite(free).all()), op=MPI.LAND):   # (MFEM's solvers abort on them)
            raise SolveError("the right-hand side is not finite: a load, a boundary value or a source gives NaN or inf "
                             "(a function of x, t?)")
        free[ess] = 0.0
        def residual() -> np.ndarray:   # (b - A x on the free rows)
            r = mfem.Vector(len(free))
            solver._op.Mult(x, r)
            r = free - np.asarray(r.GetDataArray())
            r[ess] = 0.0
            return r

        # (the initial residual: a guess far from the solution - a right-hand side near zero, the previous state to
        # undo - is measured against it)
        r0 = residual() if solver._op is not None else None

        def norm(r: np.ndarray) -> float:   # (CG: in its preconditioned norm; FGMRES: the true one - and the
            z = mfem.Vector(len(r))          # preconditioner checked: MFEM's FGMRES aborts on a NaN)
            solver._prec.Mult(mfem.Vector(r), z)
            if not comm.allreduce(bool(np.isfinite(z.GetDataArray()).all()), op=MPI.LAND):
                return np.nan
            if isinstance(solver, mfem.CGSolver):
                return float(np.sqrt(max(comm.allreduce(float(r @ np.asarray(z.GetDataArray()))), 0.0)))
            return float(np.sqrt(comm.allreduce(float(r @ r))))

        reference = norm(free)
        if r0 is not None and np.isfinite(reference) and reference > 0.0:
            reference = max(reference, norm(r0))
        if not np.isfinite(reference):
            raise SolveError("the preconditioned right-hand side is not finite: the matrix has NaN or inf (a material "
                             "property, a nonlinear law's curve?)")
        if reference == 0.0:   # (no load on the free rows: zero there)
            keep = np.array(x.GetDataArray())[ess]
            x.Assign(0.0)
            x.GetDataArray()[ess] = keep
            return
        if floor and isinstance(solver, mfem.CGSolver):   # (Newton's floor, in the 2-norm: in CG's norm)
            floor *= reference / max(np.sqrt(comm.allreduce(float(free @ free))), np.finfo(float).tiny)
        solver.iterative_mode = True
        solver.SetRelTol(0.0)
        target = max(self.rel_tol * reference, floor or 0.0)
        solver.SetAbsTol(target)

        bound = None
        if floor is None and solver._op is not None:   # (a solver that reports convergence must have it: the true
            scale = np.sqrt(comm.allreduce(float(free @ free)))   # residual within 1e3 (CG: its norm) / 10 of the
            if r0 is not None:                                    # target, else solved on from there, twice)
                scale = max(scale, float(np.sqrt(comm.allreduce(float(r0 @ r0)))))
            bound = (1e3 if isinstance(solver, mfem.CGSolver) else 10.0) * self.rel_tol * scale
        for attempt in range(3):
            solver.Mult(b, x)
            self._iterations += solver.GetNumIterations()
            if bound is None or not solver.GetConverged():
                break
            r = residual()
            true = float(np.sqrt(comm.allreduce(float(r @ r))))
            if true <= bound:
                break
            LOGGER.info("%s reported convergence but the true residual is %.3e (bound %.3e)%s.",
                        type(solver).__name__, true, bound, ": solved on" if attempt < 2 else "")
        else:
            raise SolveError(f"the linear solve reported convergence, but its true residual {true:.3e} exceeds "
                             f"{bound:.3e}: a poor preconditioner (a singular block?)")
        LOGGER.debug("%s: %d iteration(s), residual %.3e (target %.3e, right-hand side %.3e).", type(solver).__name__,
                     solver.GetNumIterations(), solver.GetFinalNorm(), target, reference)
        if not solver.GetConverged() and floor is not None and solver.GetFinalNorm() < reference:
            LOGGER.debug("Inexact Newton step kept: the linear solve stopped short of its target.")
        failed = not solver.GetConverged() and (floor is None or not solver.GetFinalNorm() < reference)
        if failed and getattr(solver, "_singular", False) and not self._regularize:
            LOGGER.info("The solve with AMS on a singular problem failed (hypre: first order tetrahedra?): solved "
                        "again with its matrix regularized.")
            raise _Breakdown("AMS broke down")
        if failed:
            hint = "" if np.isfinite(solver.GetFinalNorm()) else (": a singular system? (a field without a boundary "
                                                                  "condition in a static step, a floating potential)")
            raise SolveError(f"the linear solve did not converge: {solver.GetNumIterations()} iterations, "
                             f"residual {solver.GetFinalNorm():.3e} (target {self.rel_tol * reference:.3e}){hint}")

    def _instance(self, material: int) -> tuple[Any, int, int, str, None]:
        """A coil of the circuit: its scalar field (ICOIL: its current; else its voltage), index, vertex load sign, the
        form of its diagonal (C: time-integrated)."""
        for name, materials in self.instances.items():
            if material in materials and name in (F.ICOIL, F.V):
                sign = next(s for d, s in self.formulation.vertex_loads.values() if d == name)
                return name, materials.index(material), sign, "C" if ("C", name, name) in self.forms else "K", None
        raise ModelError(f"circuit: material {material} is not a coil or circuit-coupled conductor of the system")

    # ---- the analysis data of a step, the state

    def _rhs(self, t: float) -> np.ndarray:
        """The right-hand side at time t: F, the vertex loads (with their signs), the circuit's sources."""
        b = np.zeros(self._offsets[-1])
        for n in self._fields:
            if ("F", n, None) in self.operators:
                b[self._slice(n)] += np.asarray(self.operators["F", n, None].GetDataArray())
            if n in self._load_vectors:
                b[self._slice(n)] += self._load_vectors[n]
        root = self.model.comm.rank == 0
        for load in self.vertex_loads:
            dof, sign = self.formulation.vertex_loads[load.field]
            value = sign * _number(load.value, t)
            if dof in self._fields:
                b[self._slice(dof)][load.dofs] += value
            elif root:
                for m in load.dofs:
                    if (dof, m) in self._dense:
                        b[self._offsets[-2] + self._dense[dof, m]] += value
        if self._block is not None and root:
            b[self._offsets[-2] + len(self._dense):] += self._block.rhs()
        return b

    def _essential(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        """The essential DOFs of the system (increasing) and their values: the inactive DOFs (zero), the boundary
        conditions in the order they were set (the later ones win), the circuit's sources in current mode.
        Collective."""
        idx = [self._offsets[i] + self.inactive[n] for i, n in enumerate(self._fields)]
        val = [np.zeros(len(k)) for k in idx]
        root, od = self.model.comm.rank == 0, self._offsets[-2]
        for bc in self.boundary_conditions:
            if bc.field in self._fields:
                idx.append(self._offsets[self._fields.index(bc.field)] + bc.dofs)
                val.append(self._boundary_values(bc))
            elif root:
                k = [self._dense[bc.field, m] for m in bc.dofs if (bc.field, m) in self._dense]
                idx.append(od + np.array(k, dtype=np.int64))
                val.append(np.full(len(k), _number(bc.value, t)))
        for pc in self.vertex_constraints:
            idx.append(self._offsets[self._fields.index(pc.field)] + pc.dofs)
            val.append(np.full(len(pc.dofs), _number(pc.value, t)))
        for ec in self.element_constraints:   # (the value projected on the space; the coefficient at its time)
            gf = mfem.ParGridFunction(self.spaces[ec.field])
            gf.ProjectCoefficient(ec.coefficient)
            idx.append(self._offsets[self._fields.index(ec.field)] + ec.dofs)
            val.append(np.asarray(gf.ParallelProject().GetDataArray())[ec.dofs].copy())
        if SOURCES in self.instances and root:
            idx.append(np.array([od + self._dense[SOURCES, 0]], dtype=np.int64))
            val.append(np.ones(1))
        if self._block is not None and root:
            k, v = self._block.essential()
            idx.append(od + len(self._dense) + k)
            val.append(v)
        keys, last = np.unique(np.concatenate(idx)[::-1], return_index=True)
        return keys.astype(np.int64), np.concatenate(val)[::-1][last]

    def _vector(self, state: dict[Any, Any]) -> np.ndarray:
        """A state (solution, rate) as the system's vector of true DOFs."""
        x = np.zeros(self._offsets[-1])
        for n in self._fields:
            t = mfem.Vector(self.spaces[n].GetTrueVSize())
            state[n].GetTrueDofs(t)
            x[self._slice(n)] = t.GetDataArray()
        for name, (carrier, cuts) in self._carried.items():   # (x' = x_carrier - P I)
            for m, (P, _) in cuts.items():
                x[self._slice(carrier)] -= P * state[name][self.instances[name].index(m)]
        if self.model.comm.rank == 0:
            od = self._offsets[-2]
            for (n, m), k in self._dense.items():
                x[od + k] = state[n][self.instances[n].index(m)]
            if self._block is not None:
                x[od + len(self._dense):] = state["CIRCUIT"]
        return x

    def _store(self, x: np.ndarray, state: dict[Any, Any]) -> None:
        """Put the system's vector in a state (the dense unknowns: from the first rank to all; a carrier: x' + P I).
        Collective."""
        dense = self.model.comm.bcast(x[self._offsets[-2]:].copy() if self.model.comm.rank == 0 else None, root=0)
        for (n, m), k in self._dense.items():
            state[n][self.instances[n].index(m)] = dense[k]
        for n in self._fields:
            t = x[self._slice(n)].copy()
            for name, (carrier, cuts) in self._carried.items():
                for m, (P, _) in (cuts.items() if carrier == n else ()):
                    t += P * state[name][self.instances[name].index(m)]
            state[n].SetFromTrueDofs(mfem.Vector(t))
        if self._block is not None:
            state["CIRCUIT"][:] = dense[len(self._dense):]

    def _boundary_values(self, bc: BoundaryCondition) -> np.ndarray:
        """The values of a boundary condition at its DOFs (at the coefficient's time): MFEM's boundary projection
        (H1: the value, edge: the tangential trace, Raviart-Thomas: the normal trace). Collective."""
        gf = mfem.ParGridFunction(self.spaces[bc.field])
        gf.Assign(0.0)
        marker = self._kept_marker(self._set(bc.on, boundary=True), boundary=True)
        if self._vdim(bc.field) == 1:
            gf.ProjectBdrCoefficient(bc.coefficient, marker)
        elif self.formulation.dof_fields[bc.field].fec is mfem.RT_FECollection:
            gf.ProjectBdrCoefficientNormal(bc.coefficient, marker)
        else:
            gf.ProjectBdrCoefficientTangent(bc.coefficient, marker)
        return np.asarray(gf.ParallelProject().GetDataArray())[bc.dofs].copy()

    def _vertex_dofs(self, field: F, on: Selection) -> np.ndarray:
        """The local true DOFs of an H1 field at a selection's vertices (the vertex DOFs are the first local DOFs; R
        picks the owned ones)."""
        fes = self.spaces[field]
        x = np.zeros(fes.GetVSize())
        x[on.vertices().indices] = 1.0
        t = mfem.Vector(fes.GetTrueVSize())
        fes.GetRestrictionMatrix().Mult(mfem.Vector(x), t)
        return np.flatnonzero(np.asarray(t.GetDataArray()))

    def _indicator(self, on: Selection | None) -> Any:
        """The coefficient 1 on a selection's elements, 0 elsewhere (an L2 grid function of order 0; None: None)."""
        if on is None:
            return None
        if self._l2_0 is None:
            self._kept.append(mfem.L2_FECollection(0, self.model.mesh.Dimension()))
            self._l2_0 = mfem.ParFiniteElementSpace(self.model.mesh, self._kept[-1])
        gf = mfem.ParGridFunction(self._l2_0)
        gf.Assign(on.mask.astype(float))
        c = mfem.GridFunctionCoefficient(gf)
        c._gf = gf
        return c

    def _attributes_of(self, on: Selection) -> list[int]:
        """The attributes of a selection's elements or boundary elements, over the ranks. Collective."""
        mine = np.unique(on.attributes).tolist()
        return sorted({a for part in self.model.comm.allgather(mine) for a in part})

    def _set(self, name: str, boundary: bool = False) -> list[int]:
        """The attributes of an attribute set (boundary: a boundary attribute set).

        Raises:
            ModelError: If the model has no such set.
        """
        sets = self.model.sets(boundary)
        if not isinstance(name, str) or name not in sets:
            raise ModelError(f"no {'boundary ' if boundary else ''}attribute set {name!r} (Model.add_set)")
        mesh = self.model.mesh
        present = (mesh.bdr_attributes if boundary else mesh.attributes).ToList()
        absent = sorted(set(sets[name].tolist()) - set(present))
        if absent:
            raise ModelError(f"the {'boundary ' if boundary else ''}attribute set {name!r} has attributes not in the "
                             f"mesh: {absent}")
        return sets[name].tolist()

    def _kept_marker(self, attributes: list[int], boundary: bool = False) -> Any:
        """An MFEM attribute marker (boundary: of boundary attributes), made once per attributes and kept alive."""
        key = (tuple(attributes), boundary)
        if key not in self._markers:
            mesh = self.model.mesh
            n = mesh.bdr_attributes.Max() if boundary and mesh.bdr_attributes.Size() else max(self._attributes)
            self._markers[key] = attribute_marker(attributes, n)
        return self._markers[key]

    def _vdim(self, dof: F) -> int:
        """The components of a load's value on a DOF field: an H1 field one, an edge field the space dimension."""
        return 1 if self.formulation.dof_fields[dof].fec is mfem.H1_FECollection else self.model.mesh.SpaceDimension()

    def _scaled(self, c: Any, dof: F, sign: int) -> Any:
        """A load's coefficient times its sign and, on a scalar 2D field, ``dl`` (lz; axisymmetric 2 pi lz r)."""
        self._kept.append(c)
        if self._vdim(dof) == 1 and self.formulation.geometry == 2:
            lz = sign * self.lz
            dl = (mfem.jit.scalar(lambda x: 2.0 * np.pi * lz * x[0]) if self.formulation.axisymmetric
                  else mfem.ConstantCoefficient(lz))
            c = mfem.ProductCoefficient(c, dl)
            self._kept += [dl, c]
        elif sign != 1:
            c = (mfem.ProductCoefficient(float(sign), c) if self._vdim(dof) == 1
                 else mfem.ScalarVectorProductCoefficient(float(sign), c))
            self._kept.append(c)
        return c

    def _apply_loads(self, t: float | None = None) -> None:
        """The vectors of the body loads and boundary fluxes at time t (None: the system's): the linear forms made
        again from :attr:`boundary_fluxes` / :attr:`body_loads` when these changed (records, fields, sets or values;
        a load's coefficient made again when its value was assigned), else those of time-dependent value assembled
        again. Collective (the lists the same on every rank)."""
        t = self.time if t is None else t
        loads = (*self.boundary_fluxes, *self.body_loads)
        applied = tuple((load, load.field, load.on, load.value) for load in loads)   # (kept: no id reused)
        same = len(applied) == len(self._applied) and all(
            a[0] is b[0] and a[1] == b[1] and a[2] == b[2] and a[3] is b[3] for a, b in zip(applied, self._applied))
        t0 = self.formulation.t0
        if not same:
            start, forms, self._timed, self._curled = len(self._kept), {}, set(), []
            for load in loads:
                boundary = isinstance(load, BoundaryFlux)
                dof, extra = (self.formulation.boundary_fluxes if boundary else self.formulation.body_loads)[load.field]
                if load.coefficient is None or getattr(load, "_made_from", None) is not load.value:
                    load.coefficient, load._made_from = _coefficient(load.value, self._vdim(dof)), load.value
                if extra is None:   # (carried: _sources)
                    continue
                form = forms.setdefault(dof, mfem.ParLinearForm(self.spaces[dof]))
                if t0 and not boundary:   # (curl T0 of the value, on the whole mesh)
                    gf = mfem.ParGridFunction(self._edge_space())
                    c = mfem.CurlGridFunctionCoefficient(gf)
                    self._kept += [gf, c]
                    self._curled.append((load, gf))
                    form.AddDomainIntegrator(extra(c))
                    if _timed(load.value):
                        self._timed.add(dof)
                    continue
                c = self._scaled(load.coefficient, dof, extra if boundary else 1)
                if boundary:
                    integ = mfem.BoundaryLFIntegrator(c) if self._vdim(dof) == 1 else mfem.VectorFEDomainLFIntegrator(c)
                    form.AddBoundaryIntegrator(integ, self._kept_marker(self._set(load.on, boundary=True), True))
                else:
                    form.AddDomainIntegrator(extra(c), self._kept_marker(self._set(load.on)))
                if _timed(load.value):
                    self._timed.add(dof)
            self._load_kept = [*self._kept[start:], *forms.values()]   # (the previous forms released)
            del self._kept[start:]
            self._load_forms, self._applied, self._load_vectors = forms, applied, {}
        for load in loads:
            load.coefficient.SetTime(t)
        for load, gf in self._curled if not same or self._timed else ():
            if not same or _timed(load.value):
                gf.SetFromTrueDofs(mfem.Vector(self._t0(self._edge_space(), self._load_at(load, t), [])))
        for dof in self._load_forms if not same else self._timed:
            form = self._load_forms[dof]
            form.Assemble()
            self._load_vectors[dof] = np.asarray(form.ParallelAssemble().GetDataArray()).copy()

    def _on(self, domains: list | None) -> list[int]:
        """The attributes of some domains (None: the formulation's)."""
        return [a for a in self._attributes
                if self._domain[a] in (self.formulation.domains if domains is None else domains)]

    def _find_laws(self) -> dict[int, list[Any]]:
        """The nonlinear laws by attribute: a LinearSystem has none."""
        return {}

    def _add(self, form: str, integ: Any, coefficient: str | None, on: list[int]) -> None:
        """Add an integrator to its form, with its MFEM coefficient on some attributes."""
        model, test, trial = self.model, integ.test, integ.trial

        def make(attributes: list[int]) -> Any:
            c, point = (None, False) if coefficient is None else self._coefficient(coefficient, attributes)
            if point:
                self._uses.setdefault(key, set()).add(coefficient)
            obj = integ.integrator() if c is None else integ.integrator(c)
            obj = mfem.TransposeIntegrator(obj) if integ.transpose else obj
            return Native.geometry_rule(obj, self._qorder)   # (one rule for all the forms: the A-V gauge exact)

        def marker(attributes: list[int]) -> Any:
            self._kept.append(model._marker(attributes))
            return self._kept[-1]

        key = (form, test, trial)
        scalar = [field for field in (test, trial) if field in self.instances]
        if not scalar:
            constant = [a for a in on if coefficient is None or coefficient in self._p[a]]
            for part, forms in ((constant, self.forms), ([a for a in on if a not in constant],
                                                          self.forms if trial is None else self._point_forms)):
                if not part:
                    continue
                if key not in forms:
                    fi = self.spaces[test]
                    forms[key] = (mfem.ParLinearForm(fi) if trial is None else mfem.ParBilinearForm(fi)
                                  if trial == test else mfem.ParMixedBilinearForm(self.spaces[trial], fi))
                forms[key].AddDomainIntegrator(make(part), marker(part))
            return
        mesh_field = next((field for field in (test, trial) if field not in self.instances), None)
        if mesh_field is None and self._l2 is None:   # (scalar x scalar: integrals on L2 of order 0)
            self._kept.append(mfem.L2_FECollection(0, model.mesh.Dimension()))
            self._l2 = mfem.ParFiniteElementSpace(model.mesh, self._kept[-1])
        fes = self._l2 if mesh_field is None else self.spaces[mesh_field]
        per = self.forms.setdefault(key, {})
        for material in self.instances[scalar[0]]:
            if material in on:
                lf = per.setdefault(material, mfem.ParLinearForm(fes))
                lf.AddDomainIntegrator(make([material]), marker([material]))

    def _coefficient(self, name: str, attributes: list[int]) -> tuple[Any, bool]:
        """The MFEM coefficient of a formulation's coefficient on some attributes: piecewise constant by attribute
        (MFEM's PW coefficients), else a checked QuadratureFunction coefficient (a matrix: MatrixArrayCoefficient of
        scalar ones) whose values :meth:`_update_points` sets at the quadrature points. Collective.

        Returns:
            The coefficient; whether it is a point coefficient (its integrator must use the points' rules).

        Raises:
            ModelError: If a material lacks a property the coefficient reads.
        """
        if all(name in self._p[a] for a in attributes):
            values = {a: np.asarray(self._p[a][name], dtype=float) for a in attributes}
            shape = next(iter(values.values())).shape
            if any(x.shape != shape for x in values.values()):
                raise ModelError(f"the coefficient {name!r} of {type(self.formulation).__name__} has other shapes on "
                                 f"other materials: {', '.join(f'{a} {x.shape}' for a, x in values.items())}")
            if not shape:
                v = np.zeros(max(self._attributes))
                for a, x in values.items():
                    v[a - 1] = x
                self._kept.append(mfem.Vector(v))
                c = mfem.PWConstCoefficient(self._kept[-1])
            else:
                c = mfem.PWVectorCoefficient(shape[0]) if len(shape) == 1 else mfem.PWMatrixCoefficient(shape[0])
                for a, x in values.items():
                    self._kept.append(mfem.Vector(x) if len(shape) == 1 else mfem.DenseMatrix(np.ascontiguousarray(x)))
                    self._kept.append(mfem.VectorConstantCoefficient(self._kept[-1]) if len(shape) == 1
                                      else mfem.MatrixConstantCoefficient(self._kept[-1]))
                    c.UpdateCoefficient(a, self._kept[-1])
            self._kept.append(c)
            return c, False
        if name in self._points:
            self._points[name][2].update(attributes)
            return self._points[name][3], True
        local = error = None   # (its shape: from the points of an attribute of this rank)
        for a in attributes:
            if len(self._points_of[a]):
                n, p = self._at_points(a, self._points_of[a][:1])
                if name not in p:
                    error = self._needs(a, name, p)
                    break
                v = np.asarray(p[name], dtype=float)
                local = v.shape[1:] if v.shape[:1] == (n,) else v.shape
                break
        shapes, errors = zip(*self.model.comm.allgather((local, error)), strict=True)
        if any(errors):   # (raised on every rank)
            raise ModelError(next(e for e in errors if e))
        shape = next((s for s in shapes if s is not None), ())
        qfs = [mfem.QuadratureFunction(self._qs, int(np.prod(shape)) if len(shape) < 2 else 1)
               for _ in range(shape[0] ** 2 if len(shape) == 2 else 1)]
        if len(shape) < 2:
            c = Native.checked(qfs[0])
        else:
            c = mfem.MatrixArrayCoefficient(shape[0])
            for k, qf in enumerate(qfs):
                self._kept.append(Native.checked(qf))
                c.Set(k // shape[0], k % shape[0], self._kept[-1], False)
        self._kept += [*qfs, c]
        self._points[name] = (shape, qfs, set(attributes), c)
        return c, True

    def _properties(self, a: int) -> dict[str, Any]:
        """The values an attribute's coefficients read: the constants, the optional properties of its domain its
        material omits, its material's properties, ``lz``."""
        f, m = self.formulation, self.model.materials.get(a)
        given = m.properties if m is not None else {}
        optional = {k: v for k, v in f.optional.get(self._domain[a], {}).items() if k not in given}
        return {**f.constants, **optional, **given, "lz": self.lz}

    def _missing(self, name: str, p: dict[str, Any]) -> str:
        """The property a coefficient misses (through the coefficients it reads)."""
        try:
            self.formulation.coefficients[name](p)
        except KeyError as error:
            key = error.args[0]
            return self._missing(key, p) if key in self.formulation.coefficients and key != name else key
        return name


def _check_settings(model: Model, f: Formulation, lz: Any, threads: Any) -> None:
    """The settings of a system that MFEM would abort on, as errors: the formulation's dimension, its order, the
    out-of-plane length, the threads."""
    dim = model.mesh.Dimension()
    if getattr(f, "geometry", dim) != dim:
        raise ModelError(f"{type(f).__name__}(dim={f.geometry}) on a {dim}D mesh")
    if isinstance(f.order, bool) or not float(f.order).is_integer() or f.order < 1:
        raise ModelError(f"{type(f).__name__}: the order is an integer >= 1, not {f.order!r}")
    if not (np.isfinite(float(lz)) and float(lz) > 0.0):
        raise ModelError(f"lz (the out-of-plane length; axisymmetric: the fraction of the revolution) > 0, not {lz!r}")
    if isinstance(threads, bool) or not float(threads).is_integer() or threads < 1:
        raise ModelError(f"threads: an integer >= 1, not {threads!r}")


def _number(value: Any, t: float) -> float:
    """A number, or a function of time at t."""
    return float(value(t)) if callable(value) else float(value)


def _timed(value: Any) -> bool:
    """Whether a load's value may change with time: a function f(x, t), or an MFEM coefficient."""
    if isinstance(value, mfem.Coefficient | mfem.VectorCoefficient):
        return True
    return callable(value) and len(inspect.signature(value).parameters) == 2


def _coefficient(value: Any, vdim: int) -> Any:
    """The MFEM coefficient of a load's value (see pytec3d.loads) with vdim components (1: a scalar coefficient)."""
    if isinstance(value, mfem.Coefficient | mfem.VectorCoefficient):
        return value
    if callable(value):
        n = len(inspect.signature(value).parameters)
        if n not in (1, 2):
            raise ValueError(f"a load's function takes the point x (and the time t): f(x) or f(x, t), not {n} "
                             "argument(s)")
        try:
            return mfem.jit.scalar(td=n == 2)(value) if vdim == 1 else \
                mfem.jit.vector(shape=(vdim,), td=n == 2)(value)
        except Exception as error:   # (numba's own message is long)
            raise ValueError(f"a load's function could not be compiled by numba: it returns "
                             f"{'a number' if vdim == 1 else f'{vdim} values'} from numbers and NumPy "
                             f"({type(error).__name__}: {str(error).splitlines()[0][:200]})") from error
    v = np.asarray(value, dtype=float)
    if v.size != vdim:
        raise ValueError(f"the value {value!r} has {v.size} component(s); this field takes "
                         f"{'a number' if vdim == 1 else f'{vdim} (a vector)'}")
    return mfem.ConstantCoefficient(float(v.flat[0])) if vdim == 1 else \
        mfem.VectorConstantCoefficient(mfem.Vector(v.ravel()))


class NonlinearSystem(LinearSystem):
    """A formulation on a model, its materials' properties and nonlinear laws (see the module documentation):
    ``solution`` and ``rate`` - per mesh field, the grid functions (its value, its time derivative) the laws read, set
    by the caller before :meth:`assemble`."""

    #: Newton: converged when ||R|| <= newton_rel_tol times the largest residual of the analysis so far, or <=
    #: newton_abs_tol; at most newton_max_iter iterations; line_search: the most halvings of a step (backtracking until
    #: the residual decreases; 0: full steps).
    newton_rel_tol: float = 1e-10
    newton_abs_tol: float = 0.0
    newton_max_iter: int = 20
    line_search: int = 0

    def _solve(self, x: np.ndarray, scheme: tuple, ess: np.ndarray, t: float) -> np.ndarray:
        """Newton's method on R(x) = K(x) x + C(x) v(x) + M(x) a(x) - F(x) - loads from the initial guess x, with the
        tangent K_t + c_v C_t + c_a M_t. Time order 1 with laws of state inputs only (H, B, Jt: not rates): the C term
        is the rate of Q(x) = C(x) x by the scheme, c_v Q(x) - c_v Q_n + hv Q'_n (B = mu(H) H: dB/dt), Q and Q' kept
        from step to step. Collective.

        Raises:
            SolveError: If Newton does not converge.
        """
        comm = self.model.comm
        c_v, h, hv, c_a, h_a = scheme
        weights = {"K": 1.0, "C": c_v, "M": c_a}
        tangent = {"K_t": 1.0, "C_t": c_v, "M_t": c_a} if self._laws else weights   # (no law: no tangent forms)
        kernel = self._kernel(weights, ess)
        inputs = {i for laws in self._laws.values() for law in laws for i in law.inputs if not isinstance(i, str)}
        outputs = self.formulation.outputs
        q_rate = c_v and not c_a and not any(term.dt for i in inputs for terms in outputs[i].values() for term in terms)
        if q_rate and self._q is None:   # (Q at the start of the analysis: the state now)
            self.assemble()
            C = self._dense_parts({"C": 1.0}, kernel)
            self._q = self._product({"C": 1.0}, self._vector(self.solution), C)
            self._dq = self._product({"C": 1.0}, self._vector(self.rate), C)

        def residual(x: np.ndarray) -> tuple[np.ndarray, float]:
            self._store(x, self.solution)
            self._store(c_v * x + h, self.rate)
            self._store(c_a * x + h_a, self.acceleration)
            self._update_points()   # (the forms of the coefficients the solution changed: the laws')
            with Native.assembling(comm):
                self._assemble(comm, self._changed)
            r = self._product({"K": 1.0}, x, kernel=kernel) - self._rhs(t)
            if c_v:
                C = self._dense_parts({"C": 1.0}, kernel)
                self._qx = self._product({"C": 1.0}, x, C) if q_rate else None
                r += (c_v * self._qx - c_v * self._q + hv * self._dq) if q_rate else \
                    self._product({"C": 1.0}, c_v * x + h, C)
            if c_a:
                r += self._product({"M": 1.0}, c_a * x + h_a, kernel=kernel)
            self._project(kernel, r, ess)
            r[ess] = 0.0
            return r, float(np.sqrt(comm.allreduce(float(r @ r))))

        # the start: the guess (extrapolated) if its residual is finite and below the previous solution's, which enters
        # the reference of the test either way (a better guess is not held to a stricter test)
        previous = self._vector(self.solution)
        previous[ess] = x[ess]
        r0, norm0 = residual(previous)
        moved = comm.allreduce(not np.array_equal(x, previous), op=MPI.LOR)   # (collective: on every rank alike)
        r, norm = residual(x) if moved else (r0, norm0)
        if not np.isfinite(norm) or norm >= norm0:
            x, r, norm = previous, *residual(previous)
        self._max_residual = max(self._max_residual, norm0)
        target = max(self.newton_abs_tol, self.newton_rel_tol * self._max_residual)
        LOGGER.debug("Newton 0: ||R|| = %.3e (target %.3e).", norm, target)
        iteration = 0
        for iteration in range(1, self.newton_max_iter + 1):
            if norm <= target:
                iteration -= 1
                break
            J, diag, D = self._matrix(tangent, kernel)
            ess_list = mfem.intArray(ess.tolist())
            Je = owned(J.EliminateRowsCols(ess_list))
            dx, b = mfem.Vector(len(x)), mfem.Vector(-r)
            dx.Assign(0.0)
            mfem.EliminateBC(J, Je, ess_list, dx, b)
            try:
                self._krylov(self._linear_solver(J, diag, D, tangent, ess), b, dx, ess, floor=0.1 * target)
            except _Breakdown:
                self._regularize = True
                dx.Assign(0.0)
                self._krylov(self._linear_solver(J, diag, D, tangent, ess), b, dx, ess, floor=0.1 * target)
            step, start = np.asarray(dx.GetDataArray()).copy(), x
            for halving in range(self.line_search + 1):
                x = start + step / 2 ** halving
                r, trial = residual(x)
                if trial < norm or halving == self.line_search:
                    break
            norm = trial
            LOGGER.debug("Newton %d: ||R|| = %.3e%s.", iteration, norm, f" ({halving} halving(s))" if halving else "")
            if not np.isfinite(norm):
                raise SolveError(f"Newton: the residual is not finite at iteration {iteration}")
        else:
            if norm > target:
                raise SolveError(f"Newton did not converge in {self.newton_max_iter} iterations: ||R|| = {norm:.3e} "
                                 f"(target {target:.3e})")
        self._newton_text = f", {iteration} Newton iteration(s) (||R|| = {norm:.3e})"
        if q_rate:   # (Q and its rate at the end of the step)
            self._q, self._dq = self._qx, c_v * self._qx - c_v * self._q + hv * self._dq
        elif self._q is not None and not c_v:
            self._q = None
        return x

    def _find_laws(self) -> dict[int, list[Any]]:
        """The laws of the materials, by attribute.

        Raises:
            ModelError: If the formulation has no coefficient a law replaces (and its tangent) or no field it reads.
        """
        f = self.formulation
        laws = {a: list(getattr(self.model.materials.get(a), "laws", [])) for a in self._attributes}
        for a, law in ((a, law) for a, v in laws.items() for law in v):
            fields = {i for i in law.inputs if not isinstance(i, str)}
            if {law.coefficient, law.coefficient + "_t"} - set(f.coefficients) or fields - set(f.outputs):
                raise ModelError(f"MATERIAL {a}: {type(f).__name__} has no coefficient {law.coefficient!r} (and its "
                                 f"tangent) or no output field among {[getattr(i, 'name', i) for i in law.inputs]}")
            law.curve._check(f"MATERIAL {a}, the law of {law.coefficient!r}")
        return {a: v for a, v in laws.items() if v}
