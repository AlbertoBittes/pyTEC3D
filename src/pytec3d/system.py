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
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import sys
import time
from typing import Any

import numpy as np

from ._coil_direction import coil_direction, zeta
from ._logging import Log
from ._mfem import MPI, attribute_marker, mfem, owned, rebalance, set_threads, true_dofs
from ._native import Native
from ._source_field import source_field
from .circuit import Circuit, CircuitBlock
from .domain import Domain
from .errors import ModelError, SolveError
from .field import Field as F
from .formulation import Formulation, R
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


class LinearSystem:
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
        #: The OpenMP threads of each rank (set at each call of the system).
        self.threads = int(threads)
        f = formulation
        if not model.distributed:
            model._distribute(MPI.COMM_WORLD)
        self.model, self.formulation, self.order, self.lz = model, f, f.order, float(lz)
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
        self._block = None if circuit is None else CircuitBlock(circuit, frozenset(self.instances.get(F.ICOIL, [])))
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
            p = {k: v for k, v in self._properties(a).items() if not callable(v)}   # (f(x): coefficients by point)
            if f.t0 and a in coils:   # (t0: T by point, curl T0 of it)
                p.pop("T", None)
            replaced = {n for law in self._laws.get(a, []) for n in (law.coefficient, law.coefficient + "_t")}
            for name in replaced:   # (a law's coefficients, and those made from them, vary by point)
                p.pop(name, None)
            for name, fn in f.coefficients.items():
                if name not in replaced:
                    with contextlib.suppress(KeyError):   # (reads the points, a law, a property)
                        p[name] = fn(p)
            self._p[a] = p

        # ---- the quadrature points (the point coefficients), the forms (the tangent forms with laws)
        self._quadrature()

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
        #: The circuit's matrix entries (pytec3d.circuit.CircuitBlock.stamps).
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

    def integrate(self, field: Any, on: Selection | None = None, dl: bool = True) -> Any:
        """The integral of an output field over a selection's elements (None: all): a number or a vector of 3.
        Collective.

        Args:
            field: An output field of the formulation (:attr:`outputs`).
            on: The elements.
            dl: 2D: times the out-of-plane measure ``dl`` (lz, axisymmetric 2 pi r lz: a volume integral); False: over
                the mesh only (a current through a cross-section).
        """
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
        if field in self.instances:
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
        self._set(on, boundary=True)   # (a ModelError now if no such set)
        flux = BoundaryFlux(field, on, value)
        self.boundary_fluxes.append(flux)
        self._apply_loads()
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
        self._set(on)   # (a ModelError now if no such set)
        load = BodyLoad(field, on, value)
        self.body_loads.append(load)
        self._apply_loads()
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
            self.circuit.at(to)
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
            SolveError: If the solve does not converge, or a body load carried through T0 changes with time.
        """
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
        m.AddDomainIntegrator(mfem.MassIntegrator() if k == 1 else mfem.VectorMassIntegrator())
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

    def _harmonic(self, w: float) -> np.ndarray:
        """The phasors of the time-harmonic state at the angular frequency w (see :meth:`harmonic`). Collective."""
        f = self.formulation
        if f.t0 and any(_timed(load.value) for load in self.body_loads if f.body_loads[load.field][1] is None):
            raise SolveError("harmonic: a body load carried through T0 changes with time (no phase): drive the coil "
                             "from a circuit source, or give the load a constant value")
        self._sources(self.time)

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
        X = mfem.Vector(np.concatenate([np.asarray(Xr.GetDataArray()), xi]))
        self._krylov(gmres, mfem.Vector(np.concatenate([br, bi])), X, np.concatenate([ess, ess + n]))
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
        X, B = mfem.Vector(x), mfem.Vector(b)
        mfem.EliminateBC(A, Ae, ess_list, X, B)
        self._krylov(solver, B, X, ess)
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
        free[ess] = 0.0
        if isinstance(solver, mfem.CGSolver):
            z = mfem.Vector(len(free))
            solver._prec.Mult(mfem.Vector(free), z)
            reference = np.sqrt(max(comm.allreduce(float(free @ np.asarray(z.GetDataArray()))), 0.0))
        else:
            reference = np.sqrt(comm.allreduce(float(free @ free)))
        if reference == 0.0:   # (no load on the free rows: zero there)
            keep = np.array(x.GetDataArray())[ess]
            x.Assign(0.0)
            x.GetDataArray()[ess] = keep
            return
        if floor and isinstance(solver, mfem.CGSolver):   # (Newton's floor, in the 2-norm: in CG's norm)
            floor *= reference / np.sqrt(comm.allreduce(float(free @ free)))
        solver.iterative_mode = True
        solver.SetRelTol(0.0)
        target = max(self.rel_tol * reference, floor or 0.0)
        solver.SetAbsTol(target)
        solver.Mult(b, x)
        self._iterations += solver.GetNumIterations()
        LOGGER.debug("%s: %d iteration(s), residual %.3e (target %.3e, right-hand side %.3e).", type(solver).__name__,
                     solver.GetNumIterations(), solver.GetFinalNorm(), target, reference)
        if not solver.GetConverged() and floor is not None and solver.GetFinalNorm() < reference:
            LOGGER.debug("Inexact Newton step kept: the linear solve stopped short of its target.")
        if not solver.GetConverged() and (floor is None or not solver.GetFinalNorm() < reference):
            raise SolveError(f"the linear solve did not converge: {solver.GetNumIterations()} iterations, "
                             f"residual {solver.GetFinalNorm():.3e} (target {self.rel_tol * reference:.3e})")

    # ---- the block matrix: the mesh fields' blocks (HypreParMatrix), the dense block of the scalars and the circuit

    def _matrix(self, weights: dict[str, float], kernel: list | None = None,
                dense: bool = True) -> tuple[Any, list[Any], np.ndarray]:
        """A weighted sum of the forms as one HypreParMatrix (hypre's ParAdd per block, MFEM's
        HypreParMatrixFromBlocks), with the circuit's entries; the scalars' rows and columns projected off the
        gradient kernel. Collective.

        Args:
            weights: Form -> weight (a tangent form ``K_t``: the circuit's ``K`` entries with its weight).
            kernel: The gradient kernel (:meth:`_kernel`) the rows and columns are projected off.
            dense: False: the mesh fields only.

        Returns:
            The matrix, its blocks on and below the diagonal (by block row and column: the mesh fields, then the
            dense block), the dense block (on every rank).
        """
        comm, fields = self.model.comm, self._fields
        index = {n: i for i, n in enumerate(fields)}
        nf, nd = len(fields), self._n_dense if dense else 0
        blocks: dict[tuple[int, int], Any] = {}

        def add(i: int, j: int, M: Any) -> None:
            blocks[i, j] = M if (i, j) not in blocks else owned(mfem.ParAdd(blocks[i, j], M))

        for i, n in enumerate(fields):   # (structural zeros on the diagonal: inactive DOFs, the elimination)
            lo, hi, _ = self._range(n)
            add(i, i, _hypre(hi - lo, np.arange(hi - lo + 1), lo + np.arange(hi - lo), np.zeros(hi - lo), (lo, hi)))
        for (form, test, trial), op in self.operators.items():
            w = weights.get(form, 0.0)
            if w and trial is not None and test in index and trial in index:
                M = mfem.HypreParMatrix(op)
                M *= w
                add(index[test], index[trial], M)
        if not dense:
            return _from_blocks(blocks, nf), {k: M for k, M in blocks.items() if k[0] >= k[1]}, np.zeros((0, 0))
        columns, rows, D = self._dense_parts(weights, kernel)
        if nd:
            mine = comm.rank == 0
            span = (0, nd) if mine else (nd, nd)
            k = nd if mine else 0
            blocks[nf, nf] = _hypre(k, np.arange(k + 1) * nd, np.tile(np.arange(nd), k), D.ravel()[:k * nd], span)
            for i, n in enumerate(fields):
                for vectors, transpose in ((columns[n], False), (rows[n], True)):
                    if not comm.allreduce(int(np.any(vectors))):
                        continue
                    M = _hypre_dense(vectors, span)
                    if transpose:
                        blocks[nf, i] = M.Transpose()
                        blocks[nf, i]._kept = M
                    else:
                        blocks[i, nf] = M
        A = _from_blocks(blocks, nf + (1 if nd else 0))
        return A, {k: M for k, M in blocks.items() if k[0] >= k[1]}, D

    def _dense_parts(self, weights: dict[str, float], kernel: list | None) -> tuple[dict, dict, np.ndarray]:
        """The dense columns and rows of a weighted sum of the forms (per mesh field: its true DOFs x the dense
        unknowns; projected off the gradient kernel) and its dense block (on every rank), with the circuit's entries.
        Collective."""
        fields, nd = self._fields, self._n_dense
        D = np.zeros((nd, nd))
        columns = {n: np.zeros((self.spaces[n].GetTrueVSize(), nd)) for n in fields}   # (rows: transposed)
        rows = {n: np.zeros((self.spaces[n].GetTrueVSize(), nd)) for n in fields}
        for (form, test, trial), op in self.operators.items():
            w = weights.get(form, 0.0)
            if not w or trial is None or (test in self.spaces and trial in self.spaces):
                continue
            for m, value in op.items():
                if test in self.spaces:
                    columns[test][:, self._dense[trial, m]] += w * value
                elif trial in self.spaces:
                    rows[trial][:, self._dense[test, m]] += w * value
                else:
                    D[self._dense[test, m], self._dense[trial, m]] += w * value
        for (form, test, trial), entries in self._stamps.items():
            w = weights.get(form, weights.get(form + "_t", 0.0))
            for r, c, value in entries:
                D[self._dense_index(test, r), self._dense_index(trial, c)] += w * value
        for vectors in (columns, rows) if kernel else ():   # (all the fields at once: a kernel vector (G e, alpha e)
            for j in range(nd):                               # couples two)
                v = sum(self._embed(n, vectors[n][:, j]) for n in fields)
                self._project(kernel, v, None)
                for n in fields:
                    vectors[n][:, j] = v[self._slice(n)]
        return columns, rows, D

    def _product(self, weights: dict[str, float], x: np.ndarray, dense: tuple | None = None,
                 kernel: list | None = None) -> np.ndarray:
        """y = A x for the weighted sum A of the forms (as :meth:`_matrix` makes it), from the operators, without
        making A: the mesh fields' blocks by their HypreParMatrix, the dense parts (``dense``: from
        :meth:`_dense_parts`, else made from ``kernel``) by NumPy. Collective."""
        comm, y = self.model.comm, np.zeros(self._offsets[-1])
        for (form, test, trial), op in self.operators.items():
            w = weights.get(form, 0.0)
            if w and trial is not None and test in self.spaces and trial in self.spaces:
                y[self._slice(test)] += w * _mult(op, x[self._slice(trial)])
        if self._n_dense:
            columns, rows, D = dense if dense is not None else self._dense_parts(weights, kernel)
            od = self._offsets[-2]
            xd = comm.bcast(x[od:].copy() if comm.rank == 0 else None, root=0)
            local = np.zeros(self._n_dense)
            for n in self._fields:
                y[self._slice(n)] += columns[n] @ xd
                local += rows[n].T @ x[self._slice(n)]
            yd = D @ xd + comm.allreduce(local)
            if comm.rank == 0:
                y[od:] += yd
        return y

    def _dense_index(self, name: Any, r: int) -> int:
        """The index in the dense block of a circuit's unknown or of an instance (by its index in its field)."""
        if name == CircuitBlock.NAME:
            return len(self._dense) + r
        return self._dense[name, self.instances[name][r]]

    def _instance(self, material: int) -> tuple[Any, int, int, str, None]:
        """A coil of the circuit: its scalar field (ICOIL: its current; else its voltage), index, vertex load sign, the
        form of its diagonal (C: time-integrated)."""
        for name, materials in self.instances.items():
            if material in materials and name in (F.ICOIL, F.V):
                sign = next(s for d, s in self.formulation.vertex_loads.values() if d == name)
                return name, materials.index(material), sign, "C" if ("C", name, name) in self.forms else "K", None
        raise ModelError(f"circuit: material {material} is not a coil or circuit-coupled conductor of the system")

    def _range(self, name: Any) -> tuple[int, int, int]:
        """A mesh field's true DOFs on this rank: first, end, global size."""
        fes = self.spaces[name]
        first = int(fes.GetMyTDofOffset())
        return first, first + fes.GetTrueVSize(), int(fes.GlobalTrueVSize())

    def _slice(self, name: Any) -> slice:
        i = self._fields.index(name)
        return slice(int(self._offsets[i]), int(self._offsets[i + 1]))

    def _embed(self, name: Any, values: np.ndarray) -> np.ndarray:
        """A mesh field's vector in the system's (zero elsewhere)."""
        out = np.zeros(self._offsets[-1])
        out[self._slice(name)] = values
        return out

    def _linear_solver(self, A: Any, blocks: dict[tuple[int, int], Any], D: np.ndarray, weights: dict[str, float],
                       ess: np.ndarray) -> Any:
        """The Krylov solver of an eliminated matrix: one field, no dense block - CG with hypre's AMS (edge) or
        BoomerAMG (H1); else FGMRES with MFEM's block lower-triangular preconditioner by field (each block eliminated
        as the matrix; the diagonal ones: AMS / BoomerAMG, the dense block inverted exactly).
        AMS: singular unless a mass term (C, M) covers the field's whole domain, else on its block with the diagonal
        scaled by 1 + 1e-4. Collective."""
        comm, kept = self.model.comm, []
        groups = []
        for i, n in enumerate(self._fields):
            lo, hi = self._offsets[i], self._offsets[i + 1]
            B = mfem.HypreParMatrix(blocks[i, i])
            owned(B.EliminateRowsCols(mfem.intArray((ess[(ess >= lo) & (ess < hi)] - lo).tolist())))
            kept.append(B)
            if self.formulation.dof_fields[n].fec is mfem.ND_FECollection:
                # singular (hypre's Poisson correction skipped) unless a mass term covers the field's whole domain:
                # where it has none, AMS's G^T A G has zero rows (MFEM's joule miniapp: the same for its sigma = 0)
                massed = {a for i in self.formulation.integrators
                          if i.form in ("C", "M") and i.test == n and i.trial == n
                          and (weights.get(i.form, 0.0) or weights.get(i.form + "_t", 0.0))   # (Newton: the tangents)
                          for a in self._on(i.domains)}
                singular = not set(self._on(self.formulation.dof_fields[n].domains)) <= massed
                if not singular:   # (the diagonal scaled by 1 + 1e-4: robust on stiff laws - the power law's n = 100)
                    B = mfem.HypreParMatrix(B)
                    local = mfem.SparseMatrix()
                    B.GetDiag(local)   # (a view: the diagonal entries scaled in place)
                    r = np.repeat(np.arange(local.Height()), np.diff(np.asarray(local.GetIArray())))
                    np.asarray(local.GetDataArray())[np.asarray(local.GetJArray()) == r] *= 1.0 + 1e-4
                    kept += [B, local]
                active = np.ones(B.Height(), dtype=bool)
                active[self.inactive[n]] = False
                if comm.allreduce(int(not active.all())):   # (a field on part of the mesh: AMS on its own DOFs,
                    ams = self._ams(B, n, active, singular)      # P AMS P^T - zero on the others, eliminated)
                    ams.SetPrintLevel(0)
                    P = ams._kept[1]
                    Pt = P.Transpose()
                    p = mfem.TripleProductOperator(P, ams, Pt, False, False, False)
                    p._kept = (ams, P, Pt)
                else:
                    p = mfem.HypreAMS(B, self.spaces[n])
                    if singular:
                        p.SetSingularProblem()
            elif self.formulation.dof_fields[n].fec is mfem.RT_FECollection:   # (2D RT: a rotated ND)
                p = mfem.HypreADS(B, self.spaces[n]) if self.model.mesh.Dimension() == 3 else \
                    mfem.HypreAMS(B, self.spaces[n])
            else:
                p = mfem.HypreBoomerAMG(B)
                if self._vdim(n) > 1:   # (the components as a system: byVDIM)
                    p.SetSystemsOptions(self._vdim(n), False)
            if hasattr(p, "SetPrintLevel"):
                p.SetPrintLevel(0)
            LOGGER.debug("Preconditioner of %s: %s.", n.name, type(p).__name__)
            groups.append(p)
        if self._n_dense:
            fixed = ess[ess >= self._offsets[-2]] - self._offsets[-2]
            D = D.copy()
            D[fixed, :] = 0.0
            D[:, fixed] = 0.0
            D[fixed, fixed] = 1.0
            if comm.rank == 0:   # (MFEM's dense inverse of the first rank's block; none on the others)
                dm = mfem.DenseMatrix(np.ascontiguousarray(D))
                inverse = mfem.DenseMatrixInverse(dm)
                inverse._dm = dm
            else:
                inverse = mfem.IdentityOperator(0)
            groups.append(inverse)
        if len(groups) == 1:
            solver, prec = mfem.CGSolver(comm), groups[0]
            if not isinstance(prec, mfem.Solver):   # (an operator: as MFEM's one-block preconditioner)
                offsets = mfem.intArray([0, A.Height()])
                prec = mfem.BlockDiagonalPreconditioner(offsets)
                prec.SetDiagonalBlock(0, groups[0])
                kept += [offsets, groups[0]]
        else:
            offsets = mfem.intArray(self._offsets.tolist())
            prec = mfem.BlockLowerTriangularPreconditioner(offsets)
            for k, g in enumerate(groups):
                prec.SetDiagonalBlock(k, g)
            local = [ess[(ess >= lo) & (ess < hi)] - lo for lo, hi in zip(self._offsets[:-1], self._offsets[1:])]
            for (i, j), M in blocks.items():
                if i > j:   # (the couplings to the earlier blocks, eliminated as the matrix)
                    L = mfem.HypreParMatrix(M)
                    L.EliminateRows(mfem.intArray(local[i].tolist()))
                    owned(L.EliminateCols(mfem.intArray(local[j].tolist())))
                    kept.append(L)
                    prec.SetBlock(i, j, L)
            kept += [offsets, *groups]
            solver = mfem.FGMRESSolver(comm)
            solver.SetKDim(100)
        solver.SetPreconditioner(prec)
        solver.SetOperator(A)
        solver.SetMaxIter(self.max_iter)
        solver.SetPrintLevel(-1)   # (convergence reported by _krylov)
        solver._prec, solver._kept = prec, kept
        return solver

    def _gradient(self, name: Any, order: int) -> tuple[Any, Any, Any]:
        """The discrete gradient from H1 of an order into an edge field's space: the assembled operator (local), the H1
        space and the HypreParMatrix; made once per field and order. Collective."""
        key = (name, order)
        if key not in self._gradients:
            mesh = self.model.mesh
            fec = mfem.H1_FECollection(order, mesh.Dimension())
            h1 = mfem.ParFiniteElementSpace(mesh, fec)
            h1._fec = fec
            grad = mfem.ParDiscreteLinearOperator(h1, self.spaces[name])
            grad.AddDomainInterpolator(mfem.GradientInterpolator())
            grad.Assemble()
            grad.Finalize()
            self._gradients[key] = (grad, h1, grad.ParallelAssemble())
        return self._gradients[key]

    def _ams(self, B: Any, n: Any, active: np.ndarray, singular: bool) -> Any:
        """hypre's AMS on the active true DOFs of an edge field (B restricted to them: P^T B P), from the discrete
        gradient on them and the vertices of their edges (P^T G Q) and those vertices' coordinates: the cost of a
        field on the conductors, not of the whole mesh. Collective."""
        comm, mesh, fes = self.model.comm, self.model.mesh, self.spaces[n]
        grad, h1, G = self._gradient(n, 1)
        # the vertices of the active edges: |G|^T 1_active on the local DOFs, summed on the owners
        edges, ends, touched = mfem.Vector(fes.GetVSize()), mfem.Vector(h1.GetVSize()), mfem.Vector(h1.GetTrueVSize())
        fes.Dof_TrueDof_Matrix().AbsMult(mfem.Vector(active.astype(float)), edges)
        local = mfem.SparseMatrix(grad.SpMat())
        np.abs(np.asarray(local.GetDataArray()), out=np.asarray(local.GetDataArray()))
        local.MultTranspose(edges, ends)
        h1.GetProlongationMatrix().MultTranspose(ends, touched)
        vertices = np.asarray(touched.GetDataArray()) > 0.0
        P, Q = (_selection(mask, comm) for mask in (active, vertices))
        A_sub, G_sub = mfem.RAP(B, P), mfem.RAP(P, G, Q)
        coordinates = mfem.ParGridFunction(h1)
        xyz = np.asarray(mesh.GetVertexArray()).reshape(mesh.GetNV(), -1)
        parts = []
        for d in range(mesh.SpaceDimension()):
            coordinates.Assign(np.ascontiguousarray(xyz[:, d]))
            c = mfem.HypreParVector(Q)   # (Q's domain: the vertices kept)
            c.GetDataArray()[:] = np.asarray(coordinates.ParallelProject().GetDataArray())[vertices]
            parts.append(c)
        ams = mfem.HypreAMS(A_sub, G_sub, *parts)
        for taken in (G_sub, *parts):   # (AMS owns them)
            taken.thisown = False
        if singular:
            ams.SetSingularProblem()
        ams._kept = (A_sub, P, Q)
        return ams

    # ---- the gradient kernel: the right-hand sides (F, the coils' rows and columns) made consistent with it

    def _kernel(self, weights: dict[str, float], ess: np.ndarray, each: tuple = ()) -> list[tuple[Any, ...]]:
        """The discrete gradients in the left kernel of the eliminated step matrix (mesh fields), per edge field: the
        ones a curl-curl block without mass term leaves free (||A^T G e_i|| <= 1e-12 ||D G e_i||, D = |diag A|) and,
        with an H1 field V of the same space (A-V), the coupled vectors (G e_i, beta e_i) (<= 1e-6: the forms'
        different rules). ``each``: weights of other matrices that must leave the vectors free too (the time-harmonic
        real form: K' and C apart - T-phi's (G e_i, c e_i), c the weight of C, is not a kernel of either). A potential
        fixed at one vertex (a vertex constraint: a gauge) counts as free: with it eliminated, the gradient of 1 on its
        whole conductor is a kernel vector that no vertex shows, and the projection off the others would load it.
        Kept per (forms, essential DOFs). Collective.

        Returns:
            Per edge field (G_k^T, M G_k, the solver of L = G_k^T M G_k, kept objects): what :meth:`_project` uses.
        """
        comm = self.model.comm
        edges = [n for n in self._fields if self.formulation.dof_fields[n].fec is mfem.ND_FECollection]
        if not edges:
            return []
        pins = [self._offsets[self._fields.index(c.field)] + c.dofs for c in self.vertex_constraints
                if c.field in self._fields and comm.allreduce(len(c.dofs)) == 1]
        fixed = [self._offsets[self._fields.index(c.field)] + c.dofs for c in self.boundary_conditions
                 if c.field in self._fields]
        none = np.zeros(0, dtype=np.int64)
        ess = np.setdiff1d(ess, np.setdiff1d(np.concatenate([none, *pins]), np.concatenate([none, *fixed])))
        key = repr([sorted(f for f, w in v.items() if w) for v in (weights, *each)]).encode() + ess.tobytes()
        if comm.allreduce(int(key in self._kernels), op=MPI.MIN):
            return self._kernels[key]
        A = self._matrix(weights, dense=False)[0]
        n = A.Height()
        mesh_ess = ess[ess < n]
        owned(A.EliminateRowsCols(mfem.intArray(mesh_ess.tolist())))
        A = A.Transpose()
        diag = mfem.Vector(n)
        A.GetDiag(diag)
        first = comm.scan(n) - n
        span = (first, first + n)
        D2 = _hypre(n, np.arange(n + 1), first + np.arange(n), np.asarray(diag.GetDataArray()) ** 2, span)
        others = []
        for w in each:
            B = self._matrix(w, dense=False)[0]
            owned(B.EliminateRowsCols(mfem.intArray(mesh_ess.tolist())))
            others.append(B.Transpose())
        parts = []
        for name in edges:
            i = self._fields.index(name)
            fes, (lo, hi, _) = self.spaces[name], self._range(name)
            _, h1, G = self._gradient(name, self.order)
            S = _injection(n, self._offsets[i], self._offsets[i + 1], (lo, hi))
            Gf = mfem.ParMult(S, G)
            AG = mfem.ParMult(A, Gf)
            uu, refs = mfem.Vector(), mfem.Vector()
            mfem.ParMult(AG.Transpose(), AG).GetDiag(uu)
            mfem.RAP(D2, Gf).GetDiag(refs)
            uu, r = np.asarray(uu.GetDataArray()).copy(), np.asarray(refs.GetDataArray())
            kernel = (r > 0.0) & (uu <= 1e-24 * r)
            coupled = None
            for v_name in self._fields:   # (A-V: V an H1 field of the gradients' space)
                vf = self.spaces[v_name]
                if (self.formulation.dof_fields[v_name].fec is not mfem.H1_FECollection or vf.GetVDim() != 1
                        or vf.GetTrueVSize() != h1.GetTrueVSize()):
                    continue
                j = self._fields.index(v_name)
                SV = _injection(n, self._offsets[j], self._offsets[j + 1], self._range(v_name)[:2])
                AS = mfem.ParMult(A, SV)
                ww, uw = mfem.Vector(), mfem.Vector()
                mfem.ParMult(AS.Transpose(), AS).GetDiag(ww)
                mfem.ParMult(AG.Transpose(), AS).GetDiag(uw)
                w, c = np.asarray(ww.GetDataArray()).copy(), np.asarray(uw.GetDataArray()).copy()
                alpha = np.divide(-c, w, out=np.zeros_like(w), where=w > 0.0)
                mask = ~kernel & (w > 0.0) & (uu > 0.0) & (uu + 2.0 * alpha * c + alpha ** 2 * w <= 1e-12 * uu)
                if comm.allreduce(int(mask.sum())):
                    coupled = (SV, alpha, mask)
                    kernel = kernel | mask
                break
            for B in others:   # (free in each other matrix too)
                BG = mfem.ParMult(B, Gf)
                bb = mfem.Vector()
                mfem.ParMult(BG.Transpose(), BG).GetDiag(bb)
                bb = np.asarray(bb.GetDataArray()).copy()
                if coupled is not None:
                    SV, alpha, mask = coupled
                    BS = mfem.ParMult(B, SV)
                    sw, sc = mfem.Vector(), mfem.Vector()
                    mfem.ParMult(BS.Transpose(), BS).GetDiag(sw)
                    mfem.ParMult(BG.Transpose(), BS).GetDiag(sc)
                    bb = np.where(mask, bb + 2.0 * alpha * np.asarray(sc.GetDataArray())
                                  + alpha ** 2 * np.asarray(sw.GetDataArray()), bb)
                kernel &= bb <= 1e-12 * r
                if coupled is not None:
                    coupled = (coupled[0], coupled[1], coupled[2] & kernel)
            if comm.allreduce(int(kernel.sum())) == h1.GlobalTrueVSize() and comm.rank == 0 and kernel.any():
                kernel[np.argmax(kernel)] = False   # (every gradient: one left out, the same span - L not singular)
            nk = int(kernel.sum())
            if not comm.allreduce(nk):
                continue
            kfirst = comm.scan(nk) - nk
            indptr = np.concatenate([[0], np.cumsum(kernel)])
            Q = _hypre(len(kernel), indptr, kfirst + np.arange(nk), np.ones(nk), (kfirst, kfirst + nk))
            GQ = mfem.ParMult(G, Q)
            Gk = mfem.ParMult(S, GQ)
            if coupled is not None:
                SV, alpha, mask = coupled
                Qa = _hypre(len(kernel), indptr, kfirst + np.arange(nk), np.where(mask, alpha, 0.0)[kernel],
                            (kfirst, kfirst + nk))
                Gk = owned(mfem.ParAdd(Gk, mfem.ParMult(SV, Qa)))
            if name not in self._edge_mass:
                mass = mfem.ParBilinearForm(fes)
                mass.AddDomainIntegrator(mfem.VectorFEMassIntegrator())
                mass.Assemble()
                mass.Finalize()
                self._edge_mass[name] = mass.ParallelAssemble()
            M = self._edge_mass[name]
            L = mfem.RAP(M, GQ)
            MG = mfem.ParMult(S, mfem.ParMult(M, GQ))
            amg = mfem.HypreBoomerAMG(L)
            amg.SetPrintLevel(0)
            cg = mfem.CGSolver(comm)
            cg.SetPreconditioner(amg)
            cg.SetOperator(L)
            cg.SetRelTol(1e-14)
            cg.SetAbsTol(0.0)
            cg.SetMaxIter(1000)
            cg.SetPrintLevel(-1)   # (a consistent source: below round-off at once)
            parts.append((Gk.Transpose(), MG, cg, (L, amg)))   # (the products are copies: the rest released)
        if len(self._kernels) >= 4:   # (boundary conditions changing from step to step: the oldest dropped)
            self._kernels.pop(next(iter(self._kernels)))
        self._kernels[key] = parts
        return parts

    def _project(self, kernel: list, b: np.ndarray, ess: np.ndarray | None) -> np.ndarray:
        """b -= M G_k L^-1 G_k^T b on the mesh fields' rows (not on the essential rows), in place: b orthogonal to the
        gradient kernel (the M-orthogonal projection off it: no gauge). Collective."""
        n = int(self._offsets[len(self._fields)])
        for GkT, MG, cg, _ in kernel:
            y, psi, c = mfem.Vector(GkT.Height()), mfem.Vector(GkT.Height()), mfem.Vector(n)
            GkT.Mult(mfem.Vector(b[:n]), y)
            psi.Assign(0.0)
            cg.Mult(y, psi)
            MG.Mult(psi, c)
            correction = np.asarray(c.GetDataArray())
            if ess is not None:
                correction[ess[ess < n]] = 0.0
            b[:n] -= correction
        return b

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
                    error = f"MATERIAL {a}: the coefficient {name!r} needs {self._missing(name, p)!r}"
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

    # ---- the values at the quadrature points: the point coefficients, the laws, the output fields

    def _quadrature(self) -> None:
        """The quadrature points: MFEM's QuadratureSpace of order 2 order + mesh order (+ 1 with pyramids; one rule per
        geometry, for every integrator: the A-V gauge pair exact), the
        element of each point, the points of each attribute, their coordinates."""
        mesh = self.model.mesh
        nodes = mesh.GetNodes()
        self._mixed = self.model.comm.allreduce(mesh.GetNumGeometries(mesh.Dimension()), op=MPI.MAX) > 1
        self._qorder = 2 * self.order + (nodes.FESpace().GetMaxElementOrder() if nodes is not None else 1)
        geometries = mfem.GeometryTypeArray()
        mesh.GetGeometries(mesh.Dimension(), geometries)
        if self.model.comm.allreduce(int(mfem.Geometry.PYRAMID in geometries.ToList()), op=MPI.MAX):
            self._qorder += 1   # (the rational pyramid bases: order 2 order + 1 leaves the edge forms singular)
        self._qs = mfem.QuadratureSpace(mesh, self._qorder)
        ne = mesh.GetNE()
        count = {g: mfem.IntRules.Get(g, self._qorder).GetNPoints() for g in geometries.ToList()}
        counts = (np.full(ne, next(iter(count.values()), 0)) if len(count) <= 1 else
                  np.fromiter((count[mesh.GetElementGeometry(e)] for e in range(ne)), np.int64, ne))
        self._point_element = np.repeat(np.arange(ne), counts)
        attribute = self.model._attributes[self._point_element]
        self._points_of = {a: np.flatnonzero(attribute == a) for a in self._attributes}
        if nodes is None:   # (the coordinates as an order-1 H1 grid function: the vertex positions)
            fec = mfem.H1_FECollection(1, mesh.Dimension())
            fes = mfem.ParFiniteElementSpace(mesh, fec, mesh.SpaceDimension(), mfem.Ordering.byVDIM)
            nodes = mfem.ParGridFunction(fes)
            nodes.Assign(np.asarray(mesh.GetVertexArray(), dtype=float).ravel())
            self._kept += [fec, fes, nodes]
        self._coordinates = nodes
        self._X = self._qf(mfem.VectorGridFunctionCoefficient(nodes), mesh.SpaceDimension())
        self._operators: dict[tuple, Any] = {}   # (a field's value / gradient / curl at the points: _point_operator)
        self._jacobians: dict[int, tuple] = {}   # (per element geometry: J, det J, J^-1 at the points)
        self._geometry = np.fromiter((mesh.GetElementGeometry(e) for e in range(ne)), np.int64, ne)
        self._points: dict[str, tuple] = {}
        self._at: dict[tuple, np.ndarray] = {}

    def _qf(self, coefficient: Any, vdim: int) -> np.ndarray:
        """A coefficient at the quadrature points (MFEM's Coefficient::Project; a gradient on a mesh of several element
        geometries - on any rank: MFEM's crashes on the ranks of one geometry too -, the generic projection, point by
        point): shape (points, vdim)."""
        qf = mfem.QuadratureFunction(self._qs, vdim)
        if isinstance(coefficient, mfem.GradientGridFunctionCoefficient) and self._mixed:
            Native.project(coefficient, qf)
        else:
            coefficient.Project(qf)
        return np.asarray(qf.GetDataArray()).reshape(-1, vdim).copy()

    def _at_points(self, a: int, idx: np.ndarray) -> tuple[int, dict[str, Any]]:
        """The formulation's coefficients at some points of an attribute (vectorized: a leading axis of points where
        they vary), with the points ``x``, the coil direction ``T``, the laws' values. Fewer than 4 points are padded
        to 4 (the last repeated): a value is per point exactly when its first axis is the number of points.

        Returns:
            The number of points evaluated (>= 4) and the values.
        """
        idx = np.concatenate([idx, np.repeat(idx[-1:], 4 - len(idx))]) if len(idx) < 4 else idx
        p = {**self._properties(a), "x": self._X[idx]}
        for name, fn in p.items():   # (a property f(x): at all the attribute's points, once)
            if callable(fn):
                key = (a, name)
                if key not in self._at_x:
                    at = self._points_of[a]
                    values = np.asarray(fn(self._X[at].copy()), dtype=float)
                    self._at_x[key] = np.zeros((len(self._X), *values.shape[1:]))
                    self._at_x[key][at] = values
                p[name] = self._at_x[key][idx]
        if a in self._directed:
            p["T"] = self._direction[idx]
        laws = self._laws.get(a, [])
        replaced = {n for law in laws for n in (law.coefficient, law.coefficient + "_t")}
        for name in replaced:
            p.pop(name, None)   # (replaced by the laws: the coefficients made from them wait for them)
        coefficients = self.formulation.coefficients.items()
        for name, fn in coefficients if laws else ():   # (those the laws' inputs read: B reads mu in T-PHI)
            if name not in replaced:
                with contextlib.suppress(KeyError):
                    p[name] = fn(p)
        for law in laws:   # the secant c = y / s I, tangent c + (dy/ds - y / s) / s^2 v v^T
            c, curve = law.coefficient, law.curve
            inputs = [self._law_input(i, p, a, idx) for i in law.inputs]
            v, *rest = [np.broadcast_to(np.asarray(x, dtype=float), (len(idx), 3))
                        for x in (law.variables(*inputs) if law.variables else inputs)]
            s = np.linalg.norm(v, axis=1)
            more = [np.linalg.norm(x, axis=1) for x in rest]
            h = np.where(s > 0.0, 1e-6 * s, 1e-9)
            y = np.asarray(curve(s, *more), dtype=float)
            slope = (np.asarray(curve(s + h, *more), dtype=float) - y) / h
            positive = np.where(s > 0.0, s, 1.0)
            secant = np.where(s > 0.0, y / positive, slope)
            p[c] = secant[:, None, None] * np.eye(3)
            p[c + "_t"] = p[c] + (np.where(s > 0.0, (slope - secant) / positive ** 2, 0.0)[:, None, None]
                                  * v[:, :, None] * v[:, None, :])
        for name, fn in coefficients:
            if name not in p:
                with contextlib.suppress(KeyError):
                    p[name] = fn(p)
        return len(idx), p

    def _law_input(self, name: Any, p: dict[str, Any], a: int, idx: np.ndarray) -> Any:
        """An input of a law at points of an attribute: an output field (points, 3), or a property of the material.

        Raises:
            ModelError: If the material lacks the property.
        """
        if name in self.formulation.outputs:
            return self._output_points(name, p, a, idx)
        if name not in p:
            raise ModelError(f"MATERIAL {a}: a law reads {name!r}, not a property of the material")
        return p[name]

    def _field_at(self, field: Any, operator: str, dt: bool) -> np.ndarray:
        """value / grad / curl of a mesh field's solution (dt: its rate) at all the quadrature points, 3 components
        (2D: a scalar value or curl along z; the curl of A_z: R grad, plus u (0, -1/r) axisymmetric); kept until the
        next update."""
        key = (field, operator, dt)
        if not len(self._point_element):   # (a rank without elements)
            return np.zeros((0, 3))
        if key not in self._at:
            gf = (self.rate if dt else self.solution)[field]
            scalar, sdim = gf.VectorDim() == 1, self.model.mesh.SpaceDimension()
            u = np.asarray(gf.GetDataArray())

            def at(kind: str) -> np.ndarray:   # (the operator made once, then a product)
                if (field, kind) not in self._operators:
                    self._operators[field, kind] = self._point_operator(field, kind)
                return self._operators[field, kind](u)

            if operator == "value":
                v = at("value")
                v = np.pad(v, ((0, 0), (2, 0))) if scalar else v
            elif operator == "grad" or scalar:
                v = at("grad")
                if operator == "curl":
                    v = v[:, :2] @ R.T
                    if self.formulation.axisymmetric:
                        v[:, 1] -= at("value")[:, 0] / self._X[:, 0]
            else:
                v = at("curl")
                v = v if sdim == 3 else np.pad(v, ((0, 0), (2, 0)))
            self._at[key] = np.pad(v, ((0, 0), (0, 3 - v.shape[1])))
        return self._at[key]

    def _output_points(self, field: Any, p: dict[str, Any], a: int, idx: np.ndarray) -> np.ndarray:
        """An output field of the formulation at points of an attribute: the sum of its terms (``coefficient @
        operator(field)``; a scalar unknown: the coefficient times its value), shape (points, 3) (a scalar field:
        (points,))."""
        n = len(idx)
        terms = self.formulation.outputs[field]
        out = np.zeros((n, 3))
        for term in terms.get(self._domain[a], terms.get(None, [])):
            c = term.coefficient
            k = np.asarray(1.0 if c is None else p[c] if isinstance(c, str) else float(c), dtype=float)
            per = k.shape[:1] == (n,)   # (a value per point; else one for all: broadcast)
            rank = k.ndim - per
            if rank:   # (vectors, matrices: 3 components)
                k = np.pad(k, [(0, 0)] * (k.ndim - rank) + [(0, 3 - d) for d in k.shape[k.ndim - rank:]])
            if term.field is None:
                out += k
                continue
            if term.field in self.instances:   # (a scalar unknown: its value on its materials, times the coefficient)
                if a in self.instances[term.field]:
                    state = self.rate if term.dt else self.solution
                    out += k * state[term.field][self.instances[term.field].index(a)]
                continue
            value = self._field_at(term.field, term.operator, term.dt)[idx]
            if rank == 2:
                out += np.einsum("nij,nj->ni" if per else "ij,nj->ni", k, value)
            else:
                out += (k[:, None] if per and rank == 0 else k) * value
        return out.sum(axis=1) if field in self.formulation.scalar_outputs else out

    def _prefetch(self, fields: Any) -> None:
        """The solution's values at the points that some output fields read: collective (MFEM's projections), so on
        every rank, also one without points where they are read. Collective."""
        for term in (t for f in fields for terms in self.formulation.outputs[f].values() for t in terms):
            if term.field is not None and term.field not in self.instances:
                self._field_at(term.field, term.operator, term.dt)

    def _update_points(self) -> None:
        """Set the point coefficients' values from the materials, the points and the solution (the laws); the names of
        those whose values changed (on any rank) in _changed. Collective."""
        self._at, changed = {}, set()
        if not self._points:
            self._changed = set()
            return
        self._prefetch({i for laws in self._laws.values() for law in laws for i in law.inputs
                        if not isinstance(i, str)})
        for a in sorted(set().union(*(entry[2] for entry in self._points.values()))):
            idx = self._points_of[a]
            if not len(idx):
                continue
            n, p = self._at_points(a, idx)
            for name, (shape, qfs, attributes, _) in self._points.items():
                if a not in attributes:
                    continue
                if name not in p:
                    raise ModelError(f"MATERIAL {a}: the coefficient {name!r} needs {self._missing(name, p)!r}")
                v = np.asarray(p[name], dtype=float)
                v = v[:len(idx)] if v.shape[:1] == (n,) else v
                if len(shape) < 2:
                    data = np.asarray(qfs[0].GetDataArray()).reshape(-1, max(1, int(np.prod(shape))))
                    new = np.broadcast_to(v.reshape(-1, max(1, int(np.prod(shape)))), data[idx].shape)
                    if not np.array_equal(data[idx], new):
                        data[idx] = new
                        changed.add(name)
                else:
                    for k, qf in enumerate(qfs):
                        data = np.asarray(qf.GetDataArray())
                        new = np.broadcast_to(v[..., k // shape[0], k % shape[0]], data[idx].shape)
                        if not np.array_equal(data[idx], new):
                            data[idx] = new
                            changed.add(name)
        self._changed = set().union(*self.model.comm.allgather(changed))
    def _outputs(self) -> None:
        """The output fields of the formulation in their L2 grid functions: per attribute its domain's terms at the
        quadrature points, L2-projected element by element. Collective.
        """
        self._at = {}   # (the solution changed)
        self._prefetch(self.formulation.outputs)
        points = {a: (idx, self._at_points(a, idx)[1]) for a, idx in self._points_of.items() if len(idx)}
        for field, qf in self._output_parts.items():
            gf = self.outputs[field]
            data = np.asarray(qf.GetDataArray()).reshape(-1, qf.GetVDim())
            data[:] = 0.0
            for a, (idx, p) in points.items():
                data[idx] = self._output_points(field, p, a, idx)[:len(idx)].reshape(len(idx), -1)
            terms = self.formulation.outputs[field]
            for load in self.body_loads if field == F.JT and not terms.get(None) else ():   # (Jt = Js: stranded)
                values = self._qf(load.coefficient, self._vdim(self.formulation.body_loads[load.field][0]))
                for a in self._set(load.on):
                    if self._domain[a] == Domain.STRANDED_CONDUCTOR and self._domain[a] not in terms and a in points:
                        idx = points[a][0]
                        data[idx, -values.shape[1]:] += values[idx]   # (2D: the out-of-plane component)
            lf, inverse_mass = self._output_forms[field]
            lf.Assemble()
            inverse_mass.Mult(lf, gf)

    # ---- the operators of the points: made once (NumPy), then a product per evaluation (as main's)

    def _point_operator(self, field: Any, kind: str) -> Any:
        """value / grad / curl of a mesh field at the quadrature points as a function of its local DOFs, giving (points,
        components): per element geometry the DOFs of each element (a sparse matrix: the signs, MFEM's DOF
        transformations of tetrahedra, wedges, pyramids from order 2), times the reference shapes at the rule's points,
        mapped by the Jacobians there - H1 values as they are, gradients and edge values by J^-T, face values by
        J / det J, 3D curls by J / det J, 2D curls by 1 / det J -: GridFunction::GetValue / GetGradient / GetCurl."""
        from scipy.sparse import csr_matrix
        mesh, fes = self.model.mesh, self.spaces[field]
        start = np.concatenate([[0], np.cumsum(np.bincount(self._point_element, minlength=mesh.GetNE()))])
        array, transform, parts = mfem.intArray(), mfem.DofTransformation(), []
        for g in np.unique(self._geometry).tolist():
            elems = np.flatnonzero(self._geometry == g)
            rule, fe = mfem.IntRules.Get(g, self._qorder), fes.GetFE(int(elems[0]))
            nq, nd, dim = rule.GetNPoints(), fe.GetDof(), fe.GetDim()
            copies, mapping = 1, "covariant"
            if fe.GetRangeType() == mfem.FiniteElement.SCALAR and kind == "value":
                shape, shapes, copies, mapping = mfem.Vector(nd), np.zeros((nq, nd, 1)), fes.GetVDim(), "none"
                for k in range(nq):
                    fe.CalcShape(rule.IntPoint(k), shape)
                    shapes[k, :, 0] = shape.GetDataArray()
            elif kind == "grad":
                shapes = _table(rule, nd, dim, fe.CalcDShape)
            elif kind == "value":
                shapes = _table(rule, nd, dim, fe.CalcVShape)
                mapping = "covariant" if fe.GetMapType() == mfem.FiniteElement.H_CURL else "contravariant"
            else:
                shapes = _table(rule, nd, 3 if dim == 3 else 1, fe.CalcCurlShape)
                mapping = "contravariant" if dim == 3 else "density"
            dofs, local = np.empty((len(elems), copies * nd), dtype=np.int32), None
            for i, e in enumerate(elems.tolist()):
                fes.GetElementVDofs(e, array, transform)
                dofs[i] = array.ToList()
                if not transform.IsIdentity():   # (the element's DOFs: T^-1 u)
                    if local is None:
                        local = np.broadcast_to(np.eye(nd), (len(elems), nd, nd)).copy()
                    d = mfem.DenseMatrix(nd, nd)
                    d.GetDataArray()[:] = np.eye(nd)
                    transform.TransformDualCols(d)
                    local[i] = d.GetDataArray().T
            sign, dofs = np.where(dofs < 0, -1.0, 1.0), np.where(dofs < 0, -1 - dofs, dofs)
            if local is None:
                entries = (sign.ravel(), dofs.ravel(), np.arange(dofs.size + 1))
            else:
                local *= sign[:, None, :]
                kept = local != 0.0
                entries = (local[kept], np.broadcast_to(dofs[:, None, :], local.shape)[kept],
                           np.concatenate([[0], np.cumsum(kept.sum(axis=2).ravel())]))
            gather = csr_matrix(entries, shape=(dofs.size, fes.GetVSize()))
            parts.append((g, start[elems][:, None] + np.arange(nq), gather, shapes.transpose(1, 0, 2).reshape(nd, -1),
                          copies, mapping))

        def evaluate(u: np.ndarray) -> np.ndarray:
            out = None
            for g, points, gather, shapes, copies, mapping in parts:
                n, nq = points.shape
                v = (gather @ u).reshape(n * copies, -1) @ shapes
                if mapping == "none":
                    v = v.reshape(n, copies, nq).transpose(0, 2, 1)
                else:
                    v, (J, det, inv) = v.reshape(n, nq, -1), self._jacobian(g)
                    if mapping == "covariant":
                        v = np.einsum("epd,epdx->epx", v, inv)
                    elif mapping == "contravariant":
                        v = np.einsum("epxd,epd->epx", J, v) / det[..., None]
                    else:
                        v = v / det[..., None]
                if len(parts) == 1:   # (every point, in order)
                    return np.ascontiguousarray(v).reshape(-1, v.shape[2])
                if out is None:
                    out = np.empty((len(self._point_element), v.shape[2]))
                out[points] = v
            return out

        return evaluate

    def _jacobian(self, g: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The Jacobians at the quadrature points of the elements of a geometry (element, point, x, d) from the mesh
        nodes, their determinants and inverses; made once."""
        if g not in self._jacobians:
            mesh, nodes = self.model.mesh, self._coordinates
            gfes, x, sdim = nodes.FESpace(), np.asarray(nodes.GetDataArray()), mesh.SpaceDimension()
            elems = np.flatnonzero(self._geometry == g)
            rule, ge = mfem.IntRules.Get(g, self._qorder), gfes.GetFE(int(elems[0]))
            gdofs, array = np.empty((len(elems), sdim * ge.GetDof()), dtype=np.int64), mfem.intArray()
            for i, e in enumerate(elems.tolist()):
                gfes.GetElementVDofs(e, array)
                gdofs[i] = array.ToList()
            X = x[gdofs].reshape(len(elems), 1, sdim, ge.GetDof())                  # (element, -, x, node)
            J = X @ _table(rule, ge.GetDof(), ge.GetDim(), ge.CalcDShape)           # (element, point, x, d)
            self._jacobians[g] = (J, np.linalg.det(J), np.linalg.inv(J))
        return self._jacobians[g]

    def _weights(self) -> np.ndarray:
        """The weights of the quadrature points times |det J| (MFEM's QuadratureSpace::GetWeights crashes on a mesh of
        several element geometries)."""
        w = np.zeros(len(self._point_element))
        start = np.concatenate([[0], np.cumsum(np.bincount(self._point_element, minlength=self.model.mesh.GetNE()))])
        for g in np.unique(self._geometry).tolist():
            rule, elems = mfem.IntRules.Get(g, self._qorder), np.flatnonzero(self._geometry == g)
            points = start[elems][:, None] + np.arange(rule.GetNPoints())
            w[points] = np.array([rule.IntPoint(k).weight for k in range(rule.GetNPoints())]) * \
                np.abs(self._jacobian(g)[1])
        return w


def _table(rule: Any, n: int, m: int, fill: Any) -> np.ndarray:
    """A reference table at a rule's points, (points, n, m): fill(point, DenseMatrix(n, m)), e.g. CalcDShape."""
    out = np.zeros((rule.GetNPoints(), n, m))
    for k in range(rule.GetNPoints()):
        d = mfem.DenseMatrix(n, m)
        fill(rule.IntPoint(k), d)
        out[k] = d.GetDataArray()
    return out




def _number(value: Any, t: float) -> float:
    """A number, or a function of time at t."""
    return float(value(t)) if callable(value) else float(value)


def _timed(value: Any) -> bool:
    """Whether a load's value may change with time: a function f(x, t), or an MFEM coefficient."""
    if isinstance(value, mfem.Coefficient | mfem.VectorCoefficient):
        return True
    return callable(value) and len(inspect.signature(value).parameters) == 2


def _hypre(rows: int, indptr: Any, indices: Any, data: Any, span: tuple[int, int]) -> Any:
    """A HypreParMatrix from this rank's rows (CSR, global column indices) and its range of the columns
    (PyMFEM's ToHypreParCSR; the global sizes from the ranks' rows and ranges). Collective."""
    from mfem.common.parcsr_extra import ToHypreParCSR
    from scipy.sparse import csr_matrix
    columns = MPI.COMM_WORLD.allreduce(span[1] - span[0])
    m = csr_matrix((np.asarray(data, dtype=float), np.asarray(indices, dtype=np.int64), np.asarray(indptr)),
                   shape=(rows, columns))
    dtype = "int64" if mfem.sizeof_HYPRE_Int() == 8 else "int32"
    return ToHypreParCSR(m, col_starts=np.array(span, dtype=dtype), assert_non_square_no_col_starts=False)


def _hypre_dense(values: np.ndarray, span: tuple[int, int]) -> Any:
    """A HypreParMatrix of this rank's rows, a few dense columns (their range: span; zeros dropped). Collective."""
    rows, cols = np.nonzero(values)
    indptr = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=len(values)))])
    return _hypre(len(values), indptr, cols, values[rows, cols], span)


def _selection(mask: np.ndarray, comm: Any) -> Any:
    """The injection P (local rows: the mask's entries; columns: the selected ones, numbered over the ranks) of a
    selection of true DOFs: P^T x picks them. Collective."""
    k = int(mask.sum())
    first = comm.scan(k) - k
    indptr = np.concatenate([[0], np.cumsum(mask)]).astype(np.int64)
    return _hypre(len(mask), indptr, first + np.arange(k), np.ones(k), (first, first + k))


def _injection(n: int, lo: int, hi: int, span: tuple[int, int]) -> Any:
    """The injection of a field's true DOFs (their columns: span) in the rows lo..hi of a system of n local rows."""
    indptr = np.concatenate([np.zeros(lo + 1, dtype=np.int64), np.arange(1, hi - lo + 1), np.full(n - hi, hi - lo)])
    return _hypre(n, indptr, span[0] + np.arange(hi - lo), np.ones(hi - lo), span)


def _from_blocks(blocks: dict[tuple[int, int], Any], n: int) -> Any:
    """One HypreParMatrix of n x n blocks (MFEM's HypreParMatrixFromBlocks: a copy; None: zero)."""
    array = mfem.HypreParMatrixArray2D(n, n)
    for i in range(n):
        for j in range(n):
            array[i, j] = blocks.get((i, j))
    return owned(mfem.HypreParMatrixFromBlocks(array))


def _mult(A: Any, x: np.ndarray) -> np.ndarray:
    """A x, NumPy in and out."""
    y = mfem.Vector(A.Height())
    A.Mult(mfem.Vector(x), y)
    return np.asarray(y.GetDataArray()).copy()


def _coefficient(value: Any, vdim: int) -> Any:
    """The MFEM coefficient of a load's value (see pytec3d.loads) with vdim components (1: a scalar coefficient)."""
    if isinstance(value, mfem.Coefficient | mfem.VectorCoefficient):
        return value
    if callable(value):
        td = len(inspect.signature(value).parameters) == 2
        return mfem.jit.scalar(td=td)(value) if vdim == 1 else mfem.jit.vector(shape=(vdim,), td=td)(value)
    v = np.asarray(value, dtype=float)
    return mfem.ConstantCoefficient(float(v)) if vdim == 1 else mfem.VectorConstantCoefficient(mfem.Vector(v))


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
        r, norm = residual(x) if not np.array_equal(x, previous) else (r0, norm0)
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
        return {a: v for a, v in laws.items() if v}
