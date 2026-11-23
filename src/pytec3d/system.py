"""The discrete system of a model: its unknowns, forms, essential DOFs and solution, solved by ``System.solve()``.

* ``System(formulation, order, out_of_plane_length)``: the formulation is an element type of the library (``"Elem8"``
  or 8: 3D A-V with edge A, ``"Elem1"``: 2D axisymmetric A-V, ...: an axisymmetric model is an axisymmetric
  formulation), of finite elements of one ``order``; ``out_of_plane_length`` is ``lz`` of the 2D formulations (the
  length of a planar model, the fraction of the revolution of an axisymmetric one).
* ``load_model(model)``: the model is loaded (Model.load: its materials and coordinate systems frozen), then the block
  layout of its DOF fields (blocks.py), the coefficients of the materials (evaluated once, coefficients.py), the forms
  of their kernels (forms.py), the solution ``x`` (a block vector of true DOFs) and the shared machinery of the solves.
  Loads, boundary conditions and couplings are set on the model after it (selection.py), and may change between the
  steps:

  - essential true DOFs (``essential``): the inactive DOFs of every block (zero: outside the field's regions) and the
    fixed DOFs of the block constraints of the model (``Model.constraint(block).fix_boundary(...)``). Periodicity is
    in the mesh (``Mesh::MakePeriodic``, periodic.py): the spaces, the blocks and the preconditioners see it with no
    constraint;
  - elimination (``eliminate``): MFEM's ``EliminateRowsCols`` (essential rows and columns replaced by the identity)
    and ``EliminateBC`` (the right-hand side corrected by the eliminated columns, set to the essential values on the
    essential rows): the system keeps its size, the solution its essential values;
  - linear solves (``linear_solve``): one field - conjugate gradients preconditioned by hypre: BoomerAMG for the
    H1 / L2 blocks of one field (its components as a system, ordered by nodes as the blocks), AMS for one ND block
    (singular curl-curl when there is no mass term), ADS for one RT block in 3D (with a mass term), AMS for one RT
    block in 2D (MFEM's practice: 2D H(div) is a rotated H(curl)); several fields - FGMRES (right preconditioned:
    the tolerance on the true residual) with the block diagonal preconditioner by field (fieldsplit.py: the same
    preconditioners per field, an exact solve for global fields).

* Time: the state is the solution ``x`` (u), its rates ``v``, ``a`` and the time ``t``; ``solve()`` is a static
  step (v = a = 0), ``solve(dt)`` a transient step of the time scheme (time_scheme.py: theta method for first order
  formulations, Newmark for second order ones). The scheme writes
  v = c_v u + h_v and a = c_a u + h_a with the history h of the state at the start of the step: a step solves
  M a + C v + K u = F, i.e. the effective matrix K + c_v C + c_a M with the right-hand side F - C h_v - M h_a; v and
  a follow from u. Initial conditions: set ``x``, ``v``, ``a`` before the first step; loads and essential values are
  those set on the model when the step is solved (the end of the step).

* Couplings (couplings.py: CP sets, the instances of global fields): with couplings, the systems solve the reduced
  system P^T A P y = P^T b (hypre's RAP), the essential DOFs mapped through P (a fixed member fixes its set) and
  x = P y; without couplings, P is absent and nothing changes.

* ``LinearSystem``: ``solve(dt)`` solves the step's linear system (the matrices assembled once; the right-hand side
  reassembled at every step: element loads). The step matrix - the forms combined by the time scheme, eliminated,
  reduced - and its preconditioner are set up again only when the weights (dt, theta), the essential DOFs or the
  couplings change: the steps of equal dt and the static steps reuse them (only the right-hand side is eliminated).
  Each solve starts from the previous solution, to the residual of a solve from zero (rel_tol times the norm of b in
  the solver's test: preconditioned for CG, true for FGMRES).
* ``NonlinearSystem``: ``solve(dt)`` is MFEM's NewtonSolver on the residual R(u) = K u + C v(u) + M a(u) - F (zero
  on the essential DOFs; the forms at the current state) with the tangent K_t + c_v C_t + c_a M_t (essential rows and
  columns eliminated: the Newton steps keep the essential values), its linear systems solved by the same
  preconditioned CG; ``update(x)`` evaluates the nonlinear laws of the model data at the iterate (laws.py: their
  input fields from u and its rates v(u), a(u)) and re-evaluates the coefficients before each assembly.

Collective: every rank builds and solves the same system.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from . import library
from ._mfem import MPI, int_array, mfem
from .coefficients import Coefficients
from .couplings import prolongation
from .fieldsplit import FieldSplit
from .forms import Forms
from .laws import Laws
from .model import Model
from .quadrature import Quadrature
from .time_scheme import TimeScheme


class SolveError(RuntimeError):
    """A system the solver cannot handle, or a solve that did not converge."""


@dataclass
class SolveInfo:
    converged: bool
    iterations: int
    final_norm: float


def eliminate(A: Any, ess: np.ndarray, x: Any, b: Any) -> Any:
    """Eliminates the essential true DOFs @p ess from A x = b, in place (x holds their values): MFEM's
    EliminateRowsCols and EliminateBC. Returns the eliminated part Ae."""
    ess_list = int_array(ess)
    Ae = A.EliminateRowsCols(ess_list)
    mfem.EliminateBC(A, Ae, ess_list, x, b)
    return Ae


class System:
    """The discrete system of a formulation on a model (see the module documentation); ``solve()`` by the
    subclasses."""

    def __init__(self, formulation: str | int, order: int = 1, out_of_plane_length: float = 1.0,
                 quadrature_order: int | None = None, rel_tol: float = 1e-12, max_iter: int = 2000,
                 print_level: int = 0, theta: float = 1.0, beta: float = 0.25, gamma: float = 0.5,
                 model: Model | None = None, axis: Any = None):
        self.element_type = library.element_type(formulation)
        self.order = int(order)
        self.out_of_plane_length = float(out_of_plane_length)
        self.quadrature_order = quadrature_order
        #: the axis of a 3D axisymmetric formulation (a cylindrical coordinate system; None: the z axis)
        self.axis = axis
        self.rel_tol, self.max_iter, self.print_level = rel_tol, max_iter, print_level
        self.theta, self.beta, self.gamma = theta, beta, gamma
        #: the time order of the formulation
        self.time_order = self.element_type.time_order
        self.model: Model | None = None
        self.info: SolveInfo | None = None
        #: the matrix being solved (the Jacobian of Newton's method: read by the field split's SetOperator)
        self.current_matrix: Any = None
        #: the linear systems' step matrix (reused while it does not change: LinearSystem._step_matrix) and the number
        #: of times it was set up
        self._step_cache: Any = None
        self.setups = 0
        self._coupling: Any = False
        self._coupling_key = 0
        if model is not None:
            self.load_model(model)

    def load_model(self, model: Model, forms: Forms | None = None, comm: Any = None) -> None:
        """Loads @p model (Model.load: its materials are fixed from now on; a model already loaded with the system's
        formulation, order and out-of-plane length is taken as it is; a serial model is distributed over @p comm,
        default COMM_WORLD): the layout, the coefficients and the forms, the state (zero). @p forms: forms built on the
        loaded model. Collective."""
        if self.model is not None:
            raise SolveError("the system has a model already")
        mine = (self.element_type.name, self.order, self.out_of_plane_length)
        if model.loaded is None:
            model.load(self.element_type, self.order, self.out_of_plane_length, comm, self.axis)
        elif (model.loaded.element_type.name, model.loaded.order, model.loaded.out_of_plane_length) != mine:
            raise SolveError(f"the model is loaded with {model.loaded}, the system is {mine}")
        if forms is None:
            forms = self._forms(model, Coefficients(model, Quadrature(model, self.quadrature_order)))
        elif forms.model is not model:
            raise SolveError("the forms are not built on this model")
        self.model = model
        self.layout = model.layout
        self.forms = forms
        comm = model.mesh.GetComm()
        self.comm = comm if hasattr(comm, "allreduce") else MPI.COMM_WORLD
        #: the state: the solution u, its first and second time derivatives (true DOFs of the block vector), the time
        self.x = self.layout.vector()
        self.v = self.layout.vector()
        self.a = self.layout.vector()
        self.t = 0.0

    def _forms(self, model: Model, coefficients: Coefficients) -> Forms:
        return Forms(model, coefficients)

    @classmethod
    def of(cls, target: Model | Forms, **kwargs: Any) -> System:
        """A system of the formulation, order and out-of-plane length a model is loaded with, on the model (@p
        target) or on forms built on it."""
        forms = target if isinstance(target, Forms) else None
        model = target.model if forms is not None else target
        loaded = model.loaded
        if loaded is None:
            raise SolveError("System.of: the model is not loaded")
        system = cls(loaded.element_type.name, loaded.order, loaded.out_of_plane_length, **kwargs)
        system.load_model(model, forms)
        return system

    @property
    def coupling(self) -> Any:
        """The couplings' prolongation (P, local reduced size, kept DOFs mask), None without couplings: made on first
        use and again when couplings are added (they are set after the model is loaded). Collective."""
        key = len(self.model.couplings)
        if self._coupling is False or self._coupling_key != key:
            self._coupling, self._coupling_key = prolongation(self.model), key
        return self._coupling

    def solve(self, dt: float | None = None) -> Any:
        """Solves a static step (@p dt None) or a transient step of @p dt: the solution in ``x`` (returned)."""
        raise NotImplementedError

    # ---- time steps ----------------------------------------------------------------------------------------------

    def scheme(self, dt: float | None) -> TimeScheme:
        """The time scheme of a step: static (@p dt None, or a model of time order 0), else of the model's order."""
        return TimeScheme.make(0.0 if dt is None else dt, self.time_order, dt is not None, self.theta, self.beta,
                               self.gamma)

    def singular(self, scheme: TimeScheme) -> bool:
        """Whether the step's matrix has no mass-type (value-value) term on the blocks of the field (the curl-curl or
        div-div operators alone are singular): for AMS / ADS."""
        weights = self.weights(scheme)
        return not any(self.forms.has_mass(weights, b.index) for b in self.layout.blocks)

    @staticmethod
    def weights(scheme: TimeScheme, tangent: bool = False) -> dict[str, float]:
        """The forms of the step's matrix and their weights: K + c_v C + c_a M (or their tangents)."""
        t = "_t" if tangent else ""
        return {"K" + t: 1.0, "C" + t: scheme.c_v, "M" + t: scheme.c_a}

    def history(self, scheme: TimeScheme) -> tuple[Any, Any]:
        """(h_v, h_a): the parts of v and a given by the state at the start of the step."""
        h_v, h_a = self.layout.vector(), self.layout.vector()
        u, v, a = (w.GetDataArray() for w in (self.x, self.v, self.a))
        h_v.GetDataArray()[:] = scheme.hu_v * u + scheme.hv_v * v + scheme.ha_v * a
        h_a.GetDataArray()[:] = scheme.hu_a * u + scheme.hv_a * v + scheme.ha_a * a
        return h_v, h_a

    def loads(self) -> np.ndarray:
        """The DOF loads of the model (library ``dof_loads``, set by the selections) on the true DOFs of the block
        vector. On a coupled set they are spread over its loaded members (each divided by their number): the reduced
        system gets the given value once per set (a conductor's current set on its elements). Collective."""
        L = np.zeros(self.layout.size)
        mask = np.zeros(self.layout.size)
        for name, load in self.model.loads.items():   # (Model.load_values)
            b = self.layout.block(name)
            tdofs = load.true_dofs()
            values = load.true_values()   # collective: on every rank
            L[b.offset + tdofs] = values[tdofs]
            mask[b.offset + tdofs] = 1.0
        if self.coupling is not None:
            P, n, _ = self.coupling
            m, back, red = self.layout.vector(), self.layout.vector(), mfem.Vector(n)
            m.GetDataArray()[:] = mask
            P.MultTranspose(m, red)
            P.Mult(red, back)
            L /= np.maximum(back.GetDataArray(), 1.0)
        return L

    def rhs(self, scheme: TimeScheme, h_v: Any, h_a: Any) -> Any:
        """F + the DOF loads - C h_v - M h_a."""
        b = self.forms.vector("F")
        data = b.GetDataArray()
        data += self.loads()
        if scheme.c_v:
            data -= self.forms.apply("C", h_v).GetDataArray()
        if scheme.c_a:
            data -= self.forms.apply("M", h_a).GetDataArray()
        return b

    def advance(self, scheme: TimeScheme, h_v: Any, h_a: Any, dt: float | None) -> None:
        """The rates at the end of the step (zero after a static one) and the new time."""
        u = self.x.GetDataArray()
        self.v.GetDataArray()[:] = scheme.c_v * u + h_v.GetDataArray() if not scheme.static else 0.0
        self.a.GetDataArray()[:] = scheme.c_a * u + h_a.GetDataArray() if not scheme.static else 0.0
        self.t += dt or 0.0

    # ---- shared machinery ----------------------------------------------------------------------------------------

    def essential(self) -> tuple[np.ndarray, np.ndarray]:
        """(essential true DOFs of the block vector, increasing, int32; their values): the inactive DOFs (zero) and the
        fixed DOFs of the block constraints (their values win). Collective."""
        layout = self.layout
        idx = [b.offset + b.inactive_tdofs.astype(np.int64) for b in layout.blocks]
        val = [np.zeros(len(b.inactive_tdofs)) for b in layout.blocks]
        for name, bc in self.model.constraints.items():
            b = layout.block(name)
            tdofs = bc.true_dofs()
            true_values = bc.true_values()   # collective: on every rank, with fixed DOFs or not
            idx.append(b.offset + tdofs.astype(np.int64))
            val.append(true_values[tdofs])
        idx_all = np.concatenate(idx) if idx else np.zeros(0, dtype=np.int64)
        val_all = np.concatenate(val) if val else np.zeros(0)
        # the last occurrence of each DOF (np.unique keeps the first: on the reversed arrays)
        keys, first = np.unique(idx_all[::-1], return_index=True)
        return keys.astype(np.int32), val_all[::-1][first]

    def preconditioner(self, A: Any | None = None, singular: bool = True) -> Any:
        """hypre's preconditioner of a single-field system: AMS (one ND block, one RT block in 2D; @p singular: no
        mass term), ADS (one RT block in 3D, with a mass term), BoomerAMG (the H1 / L2 blocks of one field: its
        components as a system). Without @p A: set up by its solver's SetOperator (the Jacobians of Newton's
        method)."""
        blocks = self.layout.blocks
        fields = {b.field.name for b in blocks}
        if len(fields) != 1:
            raise SolveError(f"fields {sorted(fields)}: several fields - the field split (linear_solver)")
        field = blocks[0].field
        if field.fec == "ND":
            ams = mfem.HypreAMS(field.fes) if A is None else mfem.HypreAMS(A, field.fes)
            ams.SetPrintLevel(0)
            if singular:
                ams.SetSingularProblem()
            return ams
        if field.fec == "RT":
            if self.model.mesh.Dimension() == 2:   # 2D H(div): a rotated H(curl), AMS on the RT space
                ams = mfem.HypreAMS(field.fes) if A is None else mfem.HypreAMS(A, field.fes)
                ams.SetPrintLevel(0)
                if singular:
                    ams.SetSingularProblem()
                return ams
            if singular:
                raise SolveError(f"field {field.name}: a div-div system without mass term (ADS needs one)")
            ads = mfem.HypreADS(field.fes) if A is None else mfem.HypreADS(A, field.fes)
            ads.SetPrintLevel(0)
            return ads
        if field.fec in ("H1", "L2", "global"):
            amg = mfem.HypreBoomerAMG() if A is None else mfem.HypreBoomerAMG(A)
            amg.SetPrintLevel(0)
            if len(blocks) > 1 and self.coupling is None:   # the components as a system: equal blocks by nodes
                amg.SetSystemsOptions(len(blocks), True)
            return amg
        raise SolveError(f"field {field.name}: no preconditioner for {field.fec} yet")

    def mixed(self) -> bool:
        """Whether the system has several fields (GMRES with the field split)."""
        return len(self.layout.fields) > 1

    def linear_solver(self, A: Any | None = None, singular: bool = True,
                      weights: dict[str, float] | None = None) -> Any:
        """The Krylov solver of the step's matrix (its preconditioner kept alive by it); without @p A: set up by
        SetOperator. One field: preconditioned CG (@p singular: no mass-type term, for AMS); several: GMRES with the
        field split of the forms of @p weights (their mass terms per field), right preconditioned (FGMRES)."""
        if self.mixed():
            # right preconditioned (FGMRES): the tolerance on the true residual (fields of very different scales)
            prec = FieldSplit(self, weights or {"K": 1.0}, A)
            cg = mfem.FGMRESSolver(self.comm)
            cg.SetKDim(100)
        else:
            prec = self.preconditioner(A, singular)
            cg = mfem.CGSolver(self.comm)
        cg.SetPreconditioner(prec)
        cg.SetRelTol(self.rel_tol)
        cg.SetAbsTol(0.0)
        cg.SetMaxIter(self.max_iter)
        cg.SetPrintLevel(self.print_level)
        if A is not None:
            cg.SetOperator(A)
        cg._prec = prec
        return cg

    def linear_solve(self, A: Any, b: Any, x: Any, singular: bool = True,
                     weights: dict[str, float] | None = None) -> SolveInfo:
        """Solves A x = b (essential DOFs already eliminated; x: the initial guess) with the linear solver."""
        self.current_matrix = A
        self.last_system = (A, b)   # the solved (eliminated) system: its residual checks the solve
        cg = self.linear_solver(A, singular, weights)
        cg.Mult(b, x)
        return SolveInfo(bool(cg.GetConverged()), int(cg.GetNumIterations()), float(cg.GetFinalNorm()))

    def norm(self, v: Any) -> float:
        """The global Euclidean norm of a vector of true DOFs."""
        a = np.asarray(v.GetDataArray())
        return float(np.sqrt(self.comm.allreduce(float(a @ a))))

    def gridfunction(self, block: str, x: Any | None = None) -> Any:
        """A grid function of one block of the solution (or of @p x): its local DOFs from the true DOFs."""
        b = self.layout.block(block)
        data = np.asarray((self.x if x is None else x).GetDataArray())
        gf = mfem.ParGridFunction(b.fes)
        gf.SetFromTrueDofs(mfem.Vector(np.ascontiguousarray(data[b.offset:b.offset + b.size])))
        return gf


class _Reduction:
    """The couplings' reduction of a system: x = P y (see the module documentation)."""

    def __init__(self, system: System, ess: np.ndarray, values: np.ndarray):
        self.P, self.n, _ = system.coupling
        self.layout = system.layout
        e, ev = system.layout.vector(), system.layout.vector()
        e.GetDataArray()[ess] = 1.0
        ev.GetDataArray()[ess] = values
        re, rv = self.restrict(e).GetDataArray(), self.restrict(ev).GetDataArray()
        #: the essential reduced DOFs (a set with a fixed member) and their values (the mean of its fixed members)
        self.ess = np.nonzero(re > 0.5)[0].astype(np.int32)
        self.values = rv[self.ess] / re[self.ess]
        ones = system.layout.vector()
        ones.GetDataArray()[:] = 1.0
        self.counts = self.restrict(ones).GetDataArray().copy()

    def matrix(self, A: Any) -> Any:
        return mfem.RAP(A, self.P)

    def restrict(self, b: Any) -> Any:
        """P^T b."""
        y = mfem.Vector(self.n)
        self.P.MultTranspose(b, y)
        return y

    def guess(self, x: Any) -> Any:
        """The reduced vector of a full one (the mean over each set), its essential values set."""
        y = self.restrict(x)
        y.GetDataArray()[:] /= self.counts
        y.GetDataArray()[self.ess] = self.values
        return y

    def prolong(self, y: Any, x: Any) -> None:
        """x = P y."""
        self.P.Mult(y, x)


class LinearSystem(System):
    """(K + c_v C + c_a M) u = F - C h_v - M h_a (static: K u = F)."""

    def solve(self, dt: float | None = None) -> Any:
        scheme = self.scheme(dt)
        self.forms.update(("F",))           # the loads of this step; the matrices are kept
        h_v, h_a = self.history(scheme)
        b = self.rhs(scheme, h_v, h_a)
        ess, values = self.essential()
        self.x.GetDataArray()[ess] = values
        step = self._step_matrix(scheme, ess, values)
        red = step.reduction
        if red is None:
            mfem.EliminateBC(step.A, step.Ae, step.ess_list, self.x, b)
            x = self.x
        else:
            red = _Reduction(self, ess, values)   # (the essential values of this step)
            b, x = red.restrict(b), red.guess(self.x)
            mfem.EliminateBC(step.A, step.Ae, step.ess_list, x, b)
        self.current_matrix = step.A
        self.last_system = (step.A, b)   # the solved (eliminated) system: its residual checks the solve
        # from the previous step's solution (x: its essential values set), to the target of a solve from zero: MFEM's
        # relative test would refer to the smaller initial residual. Its norm: the preconditioned one for CG (MFEM's
        # CG tests sqrt(r . B r)), the true one for FGMRES (right preconditioned)
        step.solver.iterative_mode = True
        step.solver.SetRelTol(0.0)
        step.solver.SetAbsTol(self.rel_tol * self._reference_norm(step.solver, b))
        step.solver.Mult(b, x)
        s = step.solver
        self.info = SolveInfo(bool(s.GetConverged()), int(s.GetNumIterations()), float(s.GetFinalNorm()))
        if red is not None:
            red.prolong(x, self.x)
        if not self.info.converged:
            raise SolveError(f"the linear solve did not converge: {self.info}")
        self.advance(scheme, h_v, h_a, dt)
        return self.x

    def _reference_norm(self, solver: Any, b: Any) -> float:
        """The norm of @p b in the convergence test of @p solver: sqrt(b . B b) for CG, ||b|| for FGMRES."""
        if not isinstance(solver, mfem.CGSolver):
            return self.norm(b)
        z = mfem.Vector(b.Size())
        solver._prec.Mult(b, z)
        dot = float(np.dot(np.asarray(b.GetDataArray()), np.asarray(z.GetDataArray())))
        return float(np.sqrt(max(self.comm.allreduce(dot), 0.0)))

    def _step_matrix(self, scheme: TimeScheme, ess: np.ndarray, values: np.ndarray) -> _StepMatrix:
        """The step's eliminated (and reduced) matrix with its solver and preconditioner: made again only when what
        defines it changes - the weights of the forms (dt, theta: rounded to 12 digits, the same step to the rounding
        of the step times), the essential DOFs (not their values) or the couplings; else the previous step's, set up
        once (``setups`` counts them). Collective."""
        weights = self.weights(scheme)
        coupling = self.coupling
        key = (tuple((f, float(f"{w:.12g}")) for f, w in weights.items()), ess.tobytes(),
               None if coupling is None else self._coupling_key)
        if self._step_cache is not None and self._step_cache.key == key:
            return self._step_cache
        self._step_cache = None   # (the previous matrix and its preconditioner released first)
        A = self.forms.combined(weights)
        red = None
        if coupling is not None:
            red = _Reduction(self, ess, values)
            A = red.matrix(A)
            ess = red.ess
        ess_list = int_array(ess)
        Ae = A.EliminateRowsCols(ess_list)
        self.current_matrix = A   # (read by the field split when the solver sets its operator)
        solver = self.linear_solver(A, self.singular(scheme), weights)
        self.setups += 1
        self._step_cache = _StepMatrix(key, A, Ae, ess_list, solver, red)
        return self._step_cache


@dataclass
class _StepMatrix:
    """The matrix of a linear system's steps, eliminated (and reduced), its Krylov solver and preconditioner."""

    key: tuple
    A: Any
    Ae: Any
    ess_list: Any
    solver: Any
    reduction: _Reduction | None


class NonlinearSystem(System):
    """MFEM's NewtonSolver on R(u) = K u + C v(u) + M a(u) - F with the tangent K_t + c_v C_t + c_a M_t: converged
    when ||R|| <= newton_rel_tol ||R(u_0)|| or <= newton_abs_tol."""

    def __init__(self, formulation: str | int, order: int = 1, out_of_plane_length: float = 1.0,
                 newton_rel_tol: float = 1e-10, newton_abs_tol: float = 0.0, newton_max_iter: int = 20,
                 **kwargs: Any):
        self.laws: Laws | None = None
        self.newton_rel_tol, self.newton_abs_tol, self.newton_max_iter = newton_rel_tol, newton_abs_tol, newton_max_iter
        self.newton_info: SolveInfo | None = None
        self._step: tuple[TimeScheme, Any, Any] | None = None
        super().__init__(formulation, order, out_of_plane_length, **kwargs)

    def _forms(self, model: Model, coefficients: Coefficients) -> Forms:
        self.laws = Laws(model, coefficients)   # the laws override their coefficients before the forms are built
        return Forms(model, coefficients)

    def update(self, x: Any) -> None:
        """Evaluates the laws at the iterate @p x (with its rates v(x), a(x) of the step) and re-evaluates the
        coefficients before an assembly."""
        if self.laws is not None and self.laws.selections:
            scheme, h_v, h_a = self._step
            u = np.asarray(x.GetDataArray())
            v, a = self.layout.vector(), self.layout.vector()
            v.GetDataArray()[:] = scheme.c_v * u + h_v.GetDataArray()
            a.GetDataArray()[:] = scheme.c_a * u + h_a.GetDataArray()
            self.laws.update((x, v, a))
        self.forms.update()

    def residual(self, x: Any, ess: np.ndarray) -> Any:
        """R(u) = K u + C v(u) + M a(u) - F - the DOF loads, zero on the essential DOFs (the forms as last
        updated)."""
        scheme, h_v, h_a = self._step
        u = x.GetDataArray()
        r = self.forms.vector("F")
        data = r.GetDataArray()
        data += self._loads
        data *= -1.0
        data += self.forms.apply("K", x).GetDataArray()
        for form, c, h in (("C", scheme.c_v, h_v), ("M", scheme.c_a, h_a)):
            if c:
                rate = self.layout.vector()
                rate.GetDataArray()[:] = c * u + h.GetDataArray()
                data += self.forms.apply(form, rate).GetDataArray()
        data[ess] = 0.0
        return r

    def jacobian(self, ess: np.ndarray, reduction: _Reduction | None = None) -> Any:
        """K_t + c_v C_t + c_a M_t (the forms as last updated; reduced by the couplings) with the essential rows and
        columns eliminated."""
        J = self.forms.combined(self.weights(self._step[0], tangent=True))
        if reduction is not None:
            J = reduction.matrix(J)
        J._eliminated = J.EliminateRowsCols(int_array(ess))
        return J

    def solve(self, dt: float | None = None) -> Any:
        scheme = self.scheme(dt)
        h_v, h_a = self.history(scheme)
        self._step = (scheme, h_v, h_a)
        self._loads = self.loads()
        x = self.x
        ess, values = self.essential()
        x.GetDataArray()[ess] = values
        reduction = None if self.coupling is None else _Reduction(self, ess, values)
        unknowns = x if reduction is None else reduction.guess(x)
        # PyMFEM does not keep the operator and the solver of a NewtonSolver alive: held here during the solve
        residual = _Residual(self, ess, reduction)
        solver = self.linear_solver(singular=self.singular(scheme), weights=self.weights(scheme, tangent=True))
        newton = mfem.NewtonSolver(self.comm)
        newton.iterative_mode = True
        newton.SetSolver(solver)
        newton.SetOperator(residual)
        newton.SetRelTol(self.newton_rel_tol)
        newton.SetAbsTol(self.newton_abs_tol)
        newton.SetMaxIter(self.newton_max_iter)
        newton.SetPrintLevel(-1 if not self.print_level else 1)
        newton.Mult(mfem.Vector(), unknowns)
        if reduction is not None:
            reduction.prolong(unknowns, x)
        self.newton_info = SolveInfo(bool(newton.GetConverged()), int(newton.GetNumIterations()),
                                     float(newton.GetFinalNorm()))
        if not self.newton_info.converged:
            raise SolveError(f"Newton did not converge: {self.newton_info}")
        self.advance(scheme, h_v, h_a, dt)
        return x


class _Residual(mfem.Operator):
    """The residual of a nonlinear system as an MFEM operator on its unknowns (the reduced ones with couplings):
    Mult(y) = R(x) (x = P y; the coefficients updated at x), GetGradient(y) = the eliminated tangent at x
    (NewtonSolver calls it after Mult at the same y)."""

    def __init__(self, system: NonlinearSystem, ess: np.ndarray, reduction: _Reduction | None = None):
        mfem.Operator.__init__(self, system.layout.size if reduction is None else reduction.n)
        self.system, self.ess, self.reduction = system, ess, reduction
        self.x = system.layout.vector() if reduction is not None else None
        self.J: Any = None

    def _state(self, y: Any) -> Any:
        if self.reduction is None:
            return y
        self.reduction.prolong(y, self.x)
        return self.x

    def Mult(self, y: Any, r: Any) -> None:
        x = self._state(y)
        self.system.update(x)
        if self.reduction is None:
            r.GetDataArray()[:] = self.system.residual(x, self.ess).GetDataArray()
        else:
            full = self.system.residual(x, np.zeros(0, dtype=np.int32))
            r.GetDataArray()[:] = self.reduction.restrict(full).GetDataArray()
            r.GetDataArray()[self.reduction.ess] = 0.0

    def GetGradient(self, y: Any) -> Any:
        if self.reduction is None:
            self.J = self.system.jacobian(self.ess)   # kept alive while the solver uses it
        else:
            self.J = self.system.jacobian(self.reduction.ess, self.reduction)
        self.system.current_matrix = self.J
        return self.J
