"""The discrete system of a model: its unknowns, forms, essential DOFs and solution, solved by ``System.solve()``.

* ``System(formulation, order, out_of_plane_length)``: the formulation is an element type of the library (``"Elem8"``
  or 8: 3D A-V with edge A, ``"Elem1"``: 2D axisymmetric A-V, ...: an axisymmetric model is an axisymmetric
  formulation), of finite elements of one ``order``; ``out_of_plane_length`` is ``lz`` of the 2D formulations (the
  length of a planar model, the fraction of the revolution of an axisymmetric one).
* ``load_model(model)``: the model is loaded (Model.load: its materials and coordinate systems frozen), then the block
  layout of its DOF fields (_blocks.py), the coefficients of the materials (evaluated once, _coefficients.py), the forms
  of their kernels (_forms.py), the solution ``x`` (a block vector of true DOFs) and the shared machinery of the solves.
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
    the tolerance on the true residual) with the block diagonal preconditioner by field (_fieldsplit.py: the same
    preconditioners per field, an exact solve for global fields).

* Time: the state is the solution ``x`` (u), its rates ``v``, ``a`` and the time ``t``; ``solve()`` is a static
  step (v = a = 0), ``solve(dt)`` a transient step of the time scheme (_time_scheme.py: theta method for first order
  formulations, Newmark for second order ones). The scheme writes
  v = c_v u + h_v and a = c_a u + h_a with the history h of the state at the start of the step: a step solves
  M a + C v + K u = F, i.e. the effective matrix K + c_v C + c_a M with the right-hand side F - C h_v - M h_a; v and
  a follow from u. Initial conditions: set ``x``, ``v``, ``a`` before the first step; loads and essential values are
  those set on the model when the step is solved (the end of the step).

* Couplings (_couplings.py: CP sets, the instances of global fields): with couplings, the systems solve the reduced
  system P^T A P y = P^T b (hypre's RAP), the essential DOFs mapped through P (a fixed member fixes its set) and
  x = P y; without couplings, P is absent and nothing changes.

* ``LinearSystem``: ``solve(dt)`` solves the step's linear system (the matrices assembled once; the right-hand side
  reassembled at every step: element loads). The step matrix - the forms combined by the time scheme, eliminated,
  reduced - and its preconditioner are set up again only when the weights (dt, theta), the essential DOFs or the
  couplings change: the steps of equal dt and the static steps reuse them (only the right-hand side is eliminated).
  Each solve starts from the previous solution (a transient step: extrapolated by its rates, ``System.predict``; not
  by default in Newton's method), to the residual of a solve from zero (rel_tol times the norm of b in the solver's
  test: preconditioned for CG, true for FGMRES).
* ``NonlinearSystem``: ``solve(dt)`` is MFEM's NewtonSolver on the residual R(u) = K u + C v(u) + M a(u) - F (zero
  on the essential DOFs; the forms at the current state) with the tangent K_t + c_v C_t + c_a M_t (essential rows and
  columns eliminated: the Newton steps keep the essential values), its linear systems solved by the same
  preconditioned CG; ``update(x)`` evaluates the nonlinear laws of the model data at the iterate (_laws.py: their
  input fields from u and its rates v(u), a(u)) and re-evaluates the coefficients before each assembly.
  The rate of a law output: where the coefficients of C (M) come from laws of inputs without rates - mu(H) of T-phi,
  C u = int w . B(H(u)) - the residual is the rate of Q(u) = C(u) u by the time scheme, as of the DOFs:
  c_v Q(u) + hu_v Q(u_n) + hv_v Q'_n + ha_v Q''_n (Q'' for M), dB(H)/dt rather than mu_s(H) dH/dt, whose Jacobian is
  c_v C_t (the law's tangent); Q and its rates are kept from step to step (``_outputs``). Where they come from laws
  of rates (sigma(E), E = -dt(A) - grad(V)) the residual is the secant times the rate, C(u) v(u).

Collective: every rank builds and solves the same system.
"""

from __future__ import annotations

import dataclasses
import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np

from . import _library
from ._coefficients import Coefficients
from ._couplings import Coupling
from ._fieldsplit import FieldSplit
from ._forms import Forms
from ._laws import Laws
from ._logging import Log
from ._mfem import MPI, MfemHelpers, mfem
from ._quadrature import Quadrature
from ._time_scheme import TimeScheme
from .errors import SolveError
from .model import Model

#: The log of the systems.
LOGGER = Log.get("pytec3d.system")


@dataclass
class SolveInfo:
    """The outcome of an iterative solve (Krylov or Newton)."""

    #: Whether it converged.
    converged: bool
    #: Its number of iterations.
    iterations: int
    #: The norm of its final residual (in the solver's test).
    final_norm: float


@dataclass
class StepReport:
    """What a step did, for the log and the run summary (``System.report``, made by ``solve``)."""

    #: The time step (None: a static step).
    dt: float | None
    #: The time scheme: "static", "theta = 1", "Newmark beta = 0.25, gamma = 0.5".
    scheme: str
    #: The essential true DOFs (fixed and inactive) of each block, over all the ranks.
    essential: dict[str, int] = dataclasses.field(default_factory=dict)
    #: The number of couplings of DOFs.
    couplings: int = 0
    #: The step matrix: "set up", "reused" (linear systems), "tangent per iteration" (Newton).
    matrix: str = "-"
    #: The start of a transient step: "extrapolated", "previous solution" (extrapolation rejected or off), "-".
    start: str = "-"
    #: The discrete gradients the right-hand sides are made orthogonal to (the gradient kernel; 0: none).
    kernel: int = 0
    #: The number of linear solves.
    linear_solves: int = 0
    #: Their iterations, in all.
    linear_iterations: int = 0
    #: The final norm of the last linear solve (in its test).
    linear_norm: float = float("nan")
    #: Newton's iterates: (||R||, ||du||, linear iterations of the solve before; nan / 0 for the start).
    newton: list[tuple[float, float, int]] = dataclasses.field(default_factory=list)
    #: The tolerance of Newton's test on ||R|| (newton_rel_tol times the largest residual of the analysis, or
    #: newton_abs_tol).
    newton_tolerance: float = float("nan")
    #: Whether the step converged.
    converged: bool = False
    #: The wall time of the phases of the step, by phase (seconds).
    timings: dict[str, float] = dataclasses.field(default_factory=dict)

    @contextmanager
    def timed(self, phase: str) -> Iterator[None]:
        """Add the wall time of a block to a phase.

        Args:
            phase: The phase.
        """
        start = time.perf_counter()
        try:
            yield
        finally:
            self.timings[phase] = self.timings.get(phase, 0.0) + time.perf_counter() - start


class System:
    """The discrete system of a formulation on a model (see the module documentation); ``solve()`` by the
    subclasses.

    Reached from an analysis as ``Solver.system`` (expert use: its forms, matrices, layout and state).
    """

    #: The default of ``extrapolate``.
    EXTRAPOLATE = True

    def __init__(self, formulation: str | int, order: int = 1, out_of_plane_length: float = 1.0,
                 quadrature_order: int | None = None, rel_tol: float = 1e-12, max_iter: int = 2000,
                 print_level: int = 0, theta: float = 1.0, beta: float = 0.25, gamma: float = 0.5,
                 model: Model | None = None, axis: Any = None, extrapolate: bool | None = None) -> None:
        """Create the system of a formulation.

        Args:
            formulation: An element type of the library (``"Elem8"`` or 8).
            order: The order of the finite elements.
            out_of_plane_length: ``lz`` of the 2D formulations (the length of a planar model, the fraction of the
                revolution of an axisymmetric one).
            quadrature_order: The order of the quadrature of the coefficients; default: twice the element order plus
                the mesh order.
            rel_tol: The relative tolerance of the linear solves.
            max_iter: Their maximum number of iterations.
            print_level: MFEM's print level of the solvers (0: silent).
            theta: Of the theta method (first order formulations).
            beta: Of Newmark's method (second order formulations).
            gamma: Of Newmark's method.
            model: A model to load now (see :meth:`load_model`).
            axis: The axis of a 3D axisymmetric formulation (a cylindrical coordinate system; None: the z axis).
            extrapolate: Start a transient step from the state extrapolated to its end (:meth:`predict`), else from
                the previous solution; default: the class's ``EXTRAPOLATE``.

        Raises:
            LibraryError: If the formulation is unknown.
        """
        #: The formulation.
        self.element_type = _library.Library.element_type(formulation)
        #: The order of the finite elements.
        self.order = int(order)
        #: ``lz`` of the 2D formulations.
        self.out_of_plane_length = float(out_of_plane_length)
        #: The order of the quadrature of the coefficients (None: the default).
        self.quadrature_order = quadrature_order
        #: The axis of a 3D axisymmetric formulation (None: the z axis).
        self.axis = axis
        #: The relative tolerance, the maximum number of iterations and the print level of the linear solves.
        self.rel_tol, self.max_iter, self.print_level = rel_tol, max_iter, print_level
        #: The parameters of the time schemes (theta method; Newmark).
        self.theta, self.beta, self.gamma = theta, beta, gamma
        #: Whether a transient step starts from the state extrapolated to its end.
        self.extrapolate = type(self).EXTRAPOLATE if extrapolate is None else bool(extrapolate)
        #: The time order of the formulation.
        self.time_order = self.element_type.time_order
        #: The loaded model (None: not yet).
        self.model: Model | None = None
        #: The outcome of the last linear solve.
        self.info: SolveInfo | None = None
        #: The matrix being solved (the Jacobian of Newton's method: read by the field split's SetOperator).
        self.current_matrix: Any = None
        #: The last solved (eliminated) system (A, b): its residual checks the solve.
        self.last_system: tuple[Any, Any] | None = None
        #: The linear systems' step matrix, reused while it does not change (LinearSystem._step_matrix).
        self._step_cache: Any = None
        #: The number of times a step matrix was set up.
        self.setups = 0
        #: The couplings' prolongation (False: not made yet) and the number of couplings it was made for.
        self._coupling: Any = False
        self._coupling_key = 0
        #: The gradient kernels of the step matrices, by what defines them (:meth:`gradient_kernel`).
        self._kernels: dict[tuple, GradientKernel] = {}
        #: What the last step did (None: no step yet).
        self.report: StepReport | None = None
        if model is not None:
            self.load_model(model)

    def load_model(self, model: Model, forms: Forms | None = None, comm: Any = None) -> None:
        """Load a model into the system: its layout, coefficients and forms, and a zero state. Collective.

        Args:
            model: The model: loaded here (Model.load: its materials are fixed from now on; a serial model is
                distributed), or already loaded with the system's formulation, order and out-of-plane length.
            forms: Forms built on the loaded model; default: made here.
            comm: The communicator a serial model is distributed over; default: COMM_WORLD.

        Raises:
            SolveError: If the system has a model already, the model is loaded with another formulation, or the forms
                are of another model.
        """
        if self.model is not None:
            raise SolveError("the system has a model already")
        mine = (self.element_type.name, self.order, self.out_of_plane_length)
        if model.loaded is None:
            model._load(self.element_type, self.order, self.out_of_plane_length, comm, self.axis)
        elif (model.loaded.element_type.name, model.loaded.order, model.loaded.out_of_plane_length) != mine:
            raise SolveError(f"the model is loaded with {model.loaded}, the system is {mine}")
        if forms is None:
            forms = self._forms(model, Coefficients(model, Quadrature(model, self.quadrature_order)))
        elif forms.model is not model:
            raise SolveError("the forms are not built on this model")
        self.model = model
        #: The block layout of the model.
        self.layout = model._layout
        #: The forms of the model's kernels.
        self.forms = forms
        #: The communicator of the model.
        self.comm = model.comm
        #: The state: the solution u, its first and second time derivatives (block vectors of true DOFs), the time.
        self.x = self.layout.vector()
        self.v = self.layout.vector()
        self.a = self.layout.vector()
        self.t = 0.0

    def _forms(self, model: Model, coefficients: Coefficients) -> Forms:
        """The forms of a loaded model (the nonlinear system registers its laws first)."""
        return Forms(model, coefficients)

    @classmethod
    def of(cls, target: Model | Forms, **kwargs: Any) -> System:
        """A system of the formulation, order and out-of-plane length a model is loaded with.

        Args:
            target: The loaded model, or forms built on it.
            **kwargs: The other arguments of the system.

        Returns:
            The system, the model loaded into it.

        Raises:
            SolveError: If the model is not loaded.
        """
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
        """The couplings' prolongation (P, local reduced size, kept DOFs mask), None without couplings. Collective.

        Made on first use and again when couplings are added (they are set after the model is loaded).
        """
        key = len(self.model._couplings)
        if self._coupling is False or self._coupling_key != key:
            self._coupling, self._coupling_key = Coupling.prolongation(self.model), key
        return self._coupling

    def solve(self, dt: float | None = None) -> Any:
        """Solve a step. Collective.

        Args:
            dt: The time step of a transient step; None: a static step.

        Returns:
            The solution ``x`` (a block vector of true DOFs).
        """
        raise NotImplementedError

    def start_report(self, scheme: TimeScheme, dt: float | None, ess: np.ndarray) -> StepReport:
        """Start the report of a step: its scheme, the essential DOFs of each block, the couplings. Collective.

        Args:
            scheme: The step's time scheme.
            dt: Its time step (None: static).
            ess: Its essential true DOFs of the block vector (increasing).

        Returns:
            The report, also :attr:`report`.
        """
        if scheme.static:
            text = "static"
        elif self.time_order > 1:
            text = f"Newmark beta = {self.beta:g}, gamma = {self.gamma:g}"
        else:
            text = f"theta = {self.theta:g}"
        blocks = self.layout.blocks
        bounds = np.searchsorted(ess, self.layout.offsets)   # (ess increasing: per block, one search)
        counts = self.comm.allreduce(np.diff(bounds).astype(np.int64))
        self.report = StepReport(None if scheme.static else dt, text,
                                 {b.name: int(c) for b, c in zip(blocks, counts)}, len(self.model._couplings))
        return self.report

    # ---- time steps ----------------------------------------------------------------------------------------------

    def scheme(self, dt: float | None) -> TimeScheme:
        """The time scheme of a step: static (dt None, or a formulation of time order 0), else of the formulation's
        order."""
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

    def predict(self, scheme: TimeScheme, dt: float | None) -> None:
        """Move the state to the initial guess of a transient step (``extrapolate``). Collective.

        The state at its start extrapolated to its end by its rates, u_n + dt v_n (+ dt^2 / 2 a_n, second order) -
        the linear extrapolation of the last two solutions for theta = 1; the previous solution after a static step
        (v = a = 0). Before the essential values are set.
        """
        if not self.predicts(scheme, dt):
            return
        u = self.x.GetDataArray()
        u += dt * self.v.GetDataArray()
        if self.time_order > 1:
            u += 0.5 * dt * dt * self.a.GetDataArray()

    def predicts(self, scheme: TimeScheme, dt: float | None) -> bool:
        """Whether ``predict`` moves the state: a transient step with nonzero rates (``extrapolate``). Collective."""
        if not self.extrapolate or scheme.static or not dt:
            return False
        moving = bool(np.any(self.v.GetDataArray()) or (self.time_order > 1 and np.any(self.a.GetDataArray())))
        return bool(self.comm.allreduce(moving, op=MPI.LOR))

    def rhs(self, scheme: TimeScheme, h_v: Any, h_a: Any) -> Any:
        """F - C h_v - M h_a."""
        b = self.forms.vector("F")
        data = b.GetDataArray()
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
        """The essential true DOFs of the block vector and their values. Collective.

        Returns:
            The DOFs (increasing, int32) and their values: the inactive DOFs (zero) and the boundary conditions of
            the model (MFEM's essential DOFs of their boundary attributes, in the order they were set: their values
            win, the later ones over the earlier ones).
        """
        layout = self.layout
        idx = [b.offset + b.inactive_tdofs.astype(np.int64) for b in layout.blocks]
        val = [np.zeros(len(b.inactive_tdofs)) for b in layout.blocks]
        dofs, values = self.model._boundary_conditions.essential()   # (collective: on every rank)
        idx += dofs
        val += values
        idx_all = np.concatenate(idx) if idx else np.zeros(0, dtype=np.int64)
        val_all = np.concatenate(val) if val else np.zeros(0)
        # the last occurrence of each DOF (np.unique keeps the first: on the reversed arrays)
        keys, first = np.unique(idx_all[::-1], return_index=True)
        return keys.astype(np.int32), val_all[::-1][first]

    def preconditioner(self, A: Any | None = None, singular: bool = True) -> Any:
        """hypre's preconditioner of a single-field system.

        Args:
            A: The matrix; None: set up by its solver's SetOperator (the Jacobians of Newton's method).
            singular: No mass term (AMS: SetSingularProblem).

        Returns:
            AMS (one ND block, one RT block in 2D), ADS (one RT block in 3D, with a mass term) or BoomerAMG (the
            H1 / L2 blocks of one field: its components as a system).

        Raises:
            SolveError: If the system has several fields, or a 3D RT field has no mass term.
        """
        blocks = self.layout.blocks
        fields = {b.field.name for b in blocks}
        if len(fields) != 1:
            raise SolveError(f"fields {sorted(fields)}: several fields - the field split (linear_solver)")
        field = blocks[0].field
        LOGGER.debug("Preconditioner of the field %s (%s, %s): %s.", field.name, field.fec,
                     "no mass term" if singular else "a mass term",
                     {"ND": "AMS", "RT": "AMS" if self.model.mesh.Dimension() == 2 else "ADS"}.get(field.fec,
                                                                                               "BoomerAMG"))
        if field.fec == "ND":
            ams =mfem.HypreAMS(field.fes) if A is None else mfem.HypreAMS(A, field.fes)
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

    def gradient_kernel(self, A: Any, ess: np.ndarray, weights: dict[str, float]) -> GradientKernel:
        """The gradient kernel of an eliminated step matrix, made on the first matrix of its kind and kept. Collective.

        Which discrete gradients are in the kernel depends on the essential DOFs (their rows are the identity) and on
        which forms the matrix has (a mass term removes the gradients of its region) - not on the values: dt, theta,
        the laws' coefficients (curl grad = 0 whatever nu; the coupled A-V vectors (G e_i, -e_i) hold for any dt and
        sigma). The steps of a transient, the static steps and the Newton iterations of a set of fixed DOFs share one.

        Args:
            A: The eliminated matrix, or a function making it (called only when none is kept).
            ess: The essential DOFs.
            weights: The forms of the matrix and their weights (K alone, K + C, ...).

        Returns:
            The kernel (the oldest of more than four dropped).
        """
        forms = tuple(sorted({f[0] for f, w in weights.items() if w}))
        key = (np.asarray(ess, dtype=np.int64).tobytes(), forms)
        kernel = self._kernels.get(key)
        if kernel is None:
            if len(self._kernels) >= 4:     # (boundary conditions changing from step to step: the oldest dropped)
                self._kernels.pop(next(iter(self._kernels)))
            start = time.perf_counter()
            kernel = self._kernels[key] = GradientKernel(self, A() if callable(A) else A)
            if kernel.size:
                LOGGER.info("Gradient kernel of the step matrix (%s): %s discrete gradients, the right-hand sides "
                            "are made orthogonal to them (%.2f s).", " + ".join(forms), f"{kernel.size:,}",
                            time.perf_counter() - start)
            else:
                LOGGER.debug("No gradient kernel in the step matrix (%s) (%.2f s).", " + ".join(forms),
                             time.perf_counter() - start)
        return kernel

    def mixed(self) -> bool:
        """Whether the system has several fields (GMRES with the field split)."""
        return len(self.layout.fields) > 1

    def linear_solver(self, A: Any | None = None, singular: bool = True,
                      weights: dict[str, float] | None = None) -> Any:
        """The Krylov solver of a step's matrix, its preconditioner kept alive by it.

        Args:
            A: The matrix; None: set up by SetOperator.
            singular: One field: no mass-type term (AMS).
            weights: Several fields: the forms of the matrix and their weights (their mass terms per field).

        Returns:
            One field: preconditioned CG; several: FGMRES (right preconditioned: the tolerance on the true residual)
            with the field split.
        """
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
        """Solve A x = b with the linear solver (essential DOFs already eliminated). Collective.

        Args:
            A: The matrix.
            b: The right-hand side.
            x: The initial guess; the solution on return.
            singular: See :meth:`linear_solver`.
            weights: See :meth:`linear_solver`.

        Returns:
            The outcome of the solve.
        """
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
        """A grid function of one block of a vector: its local DOFs from the true DOFs.

        Args:
            block: The block's name.
            x: A block vector of true DOFs; default: the solution.

        Returns:
            The ParGridFunction (a new one).
        """
        b = self.layout.block(block)
        data = np.asarray((self.x if x is None else x).GetDataArray())
        gf = mfem.ParGridFunction(b.fes)
        gf.SetFromTrueDofs(mfem.Vector(np.ascontiguousarray(data[b.offset:b.offset + b.size])))
        return gf


class _Reduction:
    """The couplings' reduction of a system: x = P y (see the module documentation)."""

    def __init__(self, system: System, ess: np.ndarray, values: np.ndarray) -> None:
        """The reduction of a system with couplings, for some essential DOFs. Collective.

        Args:
            system: The system (its couplings' prolongation).
            ess: The essential true DOFs of the block vector.
            values: Their values.
        """
        #: The prolongation and the local reduced size.
        self.P, self.n, _ = system.coupling
        #: The block layout.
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
        #: The number of members of each reduced DOF.
        self.counts = self.restrict(ones).GetDataArray().copy()

    def matrix(self, A: Any) -> Any:
        """P^T A P (hypre's RAP)."""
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
        """Solve a step (see :meth:`System.solve`).

        Raises:
            SolveError: If the linear solve does not converge.
        """
        scheme = self.scheme(dt)
        ess, values = self.essential()
        report = self.start_report(scheme, dt, ess)
        with report.timed("loads"):
            self.forms.update(("F",))           # the loads of this step; the matrices are kept
            h_v, h_a = self.history(scheme)
            b = self.rhs(scheme, h_v, h_a)
        if self.predicts(scheme, dt):
            self.predict(scheme, dt)
            report.start = "extrapolated"
        elif not scheme.static:
            report.start = "previous solution"
        self.x.GetDataArray()[ess] = values
        setups = self.setups
        with report.timed("step matrix"):
            step = self._step_matrix(scheme, ess, values)
        report.matrix = "set up" if self.setups != setups else "reused"
        red = step.reduction
        with report.timed("elimination"):
            if red is None:
                mfem.EliminateBC(step.A, step.Ae, step.ess_list, self.x, b)
                x = self.x
            else:
                red = _Reduction(self, ess, values)   # (the essential values of this step)
                b, x = red.restrict(b), red.guess(self.x)
                mfem.EliminateBC(step.A, step.Ae, step.ess_list, x, b)
        if red is None:   # the right-hand side made consistent with the gradient kernel of the matrix
            with report.timed("gradient kernel"):
                kernel = self.gradient_kernel(step.A, ess, self.weights(scheme))
                kernel.clean(b, step.ess_list)
            report.kernel = kernel.size
        self.current_matrix = step.A
        self.last_system = (step.A, b)
        # from the previous step's solution (extrapolated, x: its essential values set), to the target of a solve from
        # zero: MFEM's relative test would refer to the smaller initial residual. Its norm: the preconditioned one for
        # CG (MFEM's CG tests sqrt(r . B r)), the true one for FGMRES (right preconditioned)
        with report.timed("linear solve"):
            step.solver.iterative_mode = True
            step.solver.SetRelTol(0.0)
            step.solver.SetAbsTol(self.rel_tol * self._reference_norm(step.solver, b, step.ess_list))
            step.solver.Mult(b, x)
        s = step.solver
        self.info = SolveInfo(bool(s.GetConverged()), int(s.GetNumIterations()), float(s.GetFinalNorm()))
        report.linear_solves, report.linear_iterations = 1, self.info.iterations
        report.linear_norm, report.converged = self.info.final_norm, self.info.converged
        if red is not None:
            red.prolong(x, self.x)
        if not self.info.converged:
            raise SolveError(f"the linear solve did not converge: {self.info}")
        self.advance(scheme, h_v, h_a, dt)
        return self.x

    def _reference_norm(self, solver: Any, b: Any, ess: Any = None) -> float:
        """The norm of a right-hand side on its free rows in the convergence test of a solver. Collective.

        Args:
            solver: The Krylov solver.
            b: The eliminated right-hand side.
            ess: The eliminated rows (they hold the fixed values, of another scale): excluded.

        Returns:
            sqrt(b . B b) for CG (B its preconditioner), ||b|| for FGMRES.
        """
        free = mfem.Vector(b.Size())
        free.GetDataArray()[:] = b.GetDataArray()
        if ess is not None and ess.Size():
            free.GetDataArray()[np.asarray(ess.GetDataArray())] = 0.0
        if not isinstance(solver, mfem.CGSolver):
            return self.norm(free)
        z = mfem.Vector(b.Size())
        solver._prec.Mult(free, z)
        dot = float(np.dot(np.asarray(free.GetDataArray()), np.asarray(z.GetDataArray())))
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
        ess_list = MfemHelpers.int_array(ess)
        Ae = A.EliminateRowsCols(ess_list)
        self.current_matrix = A   # (read by the field split when the solver sets its operator)
        solver = self.linear_solver(A, self.singular(scheme), weights)
        self.setups += 1
        self._step_cache = _StepMatrix(key, A, Ae, ess_list, solver, red)
        return self._step_cache


@dataclass
class _StepMatrix:
    """The matrix of a linear system's steps, eliminated (and reduced), its Krylov solver and preconditioner."""

    #: What defines it: the weights of the forms, the essential DOFs, the couplings.
    key: tuple
    #: The eliminated (reduced) matrix.
    A: Any
    #: Its eliminated part.
    Ae: Any
    #: Its essential DOFs, as an mfem.intArray.
    ess_list: Any
    #: Its Krylov solver (with its preconditioner).
    solver: Any
    #: The couplings' reduction (None: none).
    reduction: _Reduction | None


class GradientKernel:
    """The discrete gradients in the kernel of an (eliminated) step matrix A and the consistency of its right-hand
    sides with them.

    A curl-curl block without mass term somewhere (magnetostatics; the air of an eddy-current problem) is singular:
    the gradients G phi of the H1 functions phi living there (their edges free, no mass term on them) are in its
    kernel. Krylov solves of A x = b converge only when b is orthogonal to them, G^T b = 0 - not the case for a source
    that is not discretely solenoidal (cell-wise Js, a Biot-Savart field): CG diverges. No gauge: the right-hand side is
    made consistent, b -= M G_k L^-1 G_k^T b with L = G_k^T M G_k (M the unit mass of the edge space, G_k the
    gradients of the kernel; the L2 projection of the source off them - the gradient part of its Helmholtz
    decomposition, which induces no field).

    With a scalar potential on the conductors (A-V: V an H1 field of the same space as the gradients), the kernel has
    coupled vectors too: A + grad(psi), V - psi / dt leave sigma (dA/dt + grad V) and curl A unchanged - the gauge of
    A in the conductors, which a single fixed V does not remove. b must be orthogonal to the left kernel (of A^T;
    the A-V matrices are not symmetric): y_i = (G e_i, beta e_i), beta = -1 here. A source reaching the conductors'
    gradients (a coil one cell away) is inconsistent with them.

    Per edge (ND) field: G the discrete gradient H1 -> ND of the field's order (MFEM's GradientInterpolator), the
    kernel columns i found from A^T itself: ||A^T G e_i|| ~ 0 (no essential edge, no mass term, no coupling), or
    ||A^T G e_i + beta_i A^T S_V e_i|| ~ 0 with the best beta_i (a scalar H1 field V of the same space); L solved by
    CG + BoomerAMG. The correction acts on the rows of the edge field. Built once per step matrix; nothing when the
    matrix has no such kernel."""

    #: A discrete gradient is in the kernel of a matrix when ||A G e_i|| <= KERNEL_TOL ||D G e_i|| (D: |diag A|).
    KERNEL_TOL: ClassVar[float] = 1e-12
    #: A coupled kernel vector (G e_i, alpha e_i): ||A G e_i + alpha A S_V e_i|| <= COUPLED_TOL ||A G e_i|| (the two
    #: terms come from different forms, integrated by different rules: 1e-8 seen).
    COUPLED_TOL: ClassVar[float] = 1e-6

    def __init__(self, system: System, A: Any) -> None:
        """Find the gradient kernel of an eliminated step matrix. Collective.

        Args:
            system: The system (its layout and model).
            A: The eliminated (not reduced) step matrix.
        """
        #: Per edge field: (G_k^T, M G_k on the system's rows, the solver of L, the objects kept alive).
        self.parts: list[tuple[Any, ...]] = []
        #: The number of discrete gradients in the kernel, over all the ranks and edge fields.
        self.size = 0
        layout, model, comm = system.layout, system.model, system.comm
        n = A.Height()
        # the consistency of A x = b: b orthogonal to the kernel of A^T (the left kernel: the A-V matrices are not
        # symmetric, their V rows carry 1 / dt) - found on A^T
        A = A.Transpose()
        diag = mfem.Vector(n)
        A.GetDiag(diag)
        d2 = np.asarray(diag.GetDataArray()) ** 2
        first = comm.scan(n) - n
        D2 = MfemHelpers.hypre_csr(comm, np.arange(n + 1), first + np.arange(n), d2, n)
        for name, field in layout.fields.items():
            if field.fec != "ND":
                continue
            block = layout.field_blocks(name)[0]
            h1c = mfem.H1_FECollection(model.order, model.mesh.Dimension())
            h1 = mfem.ParFiniteElementSpace(model.mesh, h1c)
            grad = mfem.ParDiscreteLinearOperator(h1, block.fes)
            grad.AddDomainInterpolator(mfem.GradientInterpolator())
            grad.Assemble()
            grad.Finalize()
            G = grad.ParallelAssemble()                     # block true DOFs x H1 true DOFs
            S = MfemHelpers.injection(comm, n, block.offset, block.offset + block.size)
            Gf = mfem.ParMult(S, G)                         # system x H1
            AG = mfem.ParMult(A, Gf)
            norms, refs = mfem.Vector(), mfem.Vector()
            AtA = mfem.ParMult(AG.Transpose(), AG)
            AtA.GetDiag(norms)
            mfem.RAP(D2, Gf).GetDiag(refs)
            a, r = np.asarray(norms.GetDataArray()), np.asarray(refs.GetDataArray())
            kernel = (r > 0.0) & (a <= self.KERNEL_TOL ** 2 * r)
            coupled = self._coupled(system, A, AG, h1, kernel, a, comm, n)
            if coupled is not None:
                kernel = kernel | coupled[2]
            nk = int(kernel.sum())
            total = comm.allreduce(nk)
            if not total:
                continue
            self.size += total
            kfirst = comm.scan(nk) - nk
            columns = kfirst + np.arange(nk)
            Q = MfemHelpers.hypre_csr(comm, np.concatenate([[0], np.cumsum(kernel)]), columns, np.ones(nk), nk)
            GQ = mfem.ParMult(G, Q)                         # block x kernel
            Gk = mfem.ParMult(S, GQ)                        # system x kernel: the gradients
            keep = [Q]
            if coupled is not None:                         # + alpha e_i on the scalar potential's rows
                SV, alpha, mask = coupled
                values = np.where(mask[kernel], alpha[kernel], 0.0)
                rows = np.concatenate([[0], np.cumsum(kernel)])
                Qa = MfemHelpers.hypre_csr(comm, rows, columns, values, nk)
                Gk = mfem.ParAdd(Gk, mfem.ParMult(SV, Qa))
                keep += [Qa, SV]
            mass = mfem.ParBilinearForm(block.fes)
            mass.AddDomainIntegrator(mfem.VectorFEMassIntegrator())
            mass.Assemble()
            mass.Finalize()
            M = mass.ParallelAssemble()
            L = mfem.RAP(M, GQ)
            MG = mfem.ParMult(S, mfem.ParMult(M, GQ))       # system x kernel (the edge field's rows)
            GkT = Gk.Transpose()                            # kernel x system
            amg = mfem.HypreBoomerAMG(L)
            amg.SetPrintLevel(0)
            cg = mfem.CGSolver(comm)
            cg.SetPreconditioner(amg)
            cg.SetOperator(L)
            cg.SetRelTol(1e-14)
            cg.SetAbsTol(0.0)
            cg.SetMaxIter(1000)
            cg.SetPrintLevel(0)
            self.parts.append((GkT, MG, cg, (L, amg, M, mass, grad, h1, h1c, G, S, GQ, Gk, keep)))

    @classmethod
    def _coupled(cls, system: System, A: Any, AG: Any, h1: Any, plain: np.ndarray, uu: np.ndarray, comm: Any,
                 n: int) -> tuple[Any, np.ndarray, np.ndarray] | None:
        """The coupled kernel columns (G e_i, alpha_i e_i) with a scalar H1 field V of the gradients' space.

        Args:
            system: The system.
            A: The transposed step matrix.
            AG: A G.
            h1: The H1 space of the gradients.
            plain: The plain kernel columns (excluded).
            uu: ||A G e_i||^2.
            comm: The communicator.
            n: The local size of the system.

        Returns:
            (S_V, alpha, mask): V's injection, the best alpha_i and the coupled columns; None if there are none.
        """
        layout = system.layout
        for name, field in layout.fields.items():
            blocks = layout.field_blocks(name)
            if field.fec != "H1" or len(blocks) != 1 or blocks[0].size != h1.GetTrueVSize():
                continue
            if blocks[0].fes.GetMaxElementOrder() != h1.GetMaxElementOrder():
                continue
            b = blocks[0]
            SV = MfemHelpers.injection(comm, n, b.offset, b.offset + b.size)
            AS = mfem.ParMult(A, SV)
            ww, uw = mfem.Vector(), mfem.Vector()
            mfem.ParMult(AS.Transpose(), AS).GetDiag(ww)
            mfem.ParMult(AG.Transpose(), AS).GetDiag(uw)
            w, c = np.asarray(ww.GetDataArray()).copy(), np.asarray(uw.GetDataArray()).copy()
            alpha = np.divide(-c, w, out=np.zeros_like(w), where=w > 0.0)
            residual = uu + 2.0 * alpha * c + alpha ** 2 * w
            mask = ~plain & (w > 0.0) & (uu > 0.0) & (residual <= cls.COUPLED_TOL ** 2 * uu)
            if comm.allreduce(int(mask.sum())):
                return SV, alpha, mask
        return None

    def clean(self, b: Any, ess_list: Any) -> None:
        """Make a right-hand side orthogonal to the kernel gradients, in place. Collective.

        Args:
            b: The eliminated right-hand side (its essential rows hold the fixed values: kept).
            ess_list: The essential DOFs, as an mfem.intArray.
        """
        if not self.parts:
            return
        ess = np.asarray(ess_list.GetDataArray()) if ess_list.Size() else np.zeros(0, dtype=np.int32)
        for GkT, MG, cg, _ in self.parts:
            y = mfem.Vector(GkT.Height())
            GkT.Mult(b, y)
            psi = mfem.Vector(GkT.Height())
            psi.Assign(0.0)
            cg.Mult(y, psi)
            c = mfem.Vector(b.Size())
            MG.Mult(psi, c)
            correction = np.asarray(c.GetDataArray())
            correction[ess] = 0.0
            b.GetDataArray()[:] -= correction


class NonlinearSystem(System):
    """MFEM's NewtonSolver on R(u) = K u + C v(u) + M a(u) - F with the tangent K_t + c_v C_t + c_a M_t: converged
    when ||R|| <= newton_rel_tol times the largest residual of the analysis so far (``max_residual``: of the steps
    before, of this step's start - the previous solution with the step's essential values; a transient step starts
    from it extrapolated with ``extrapolate=True``, ``System.predict``, when that lowers the residual) or <=
    newton_abs_tol: the test of pyTEC3D 0.5 (libMesh's relative residual tolerance), which a step near steady state,
    of a small residual, does not hold to round-off."""

    #: not by default: Newton (undamped) may diverge from the extrapolated state where it converges from the previous
    #: one (bean_slab, a power law of exponent 100 at the field reversal: MFEM aborts on the NaN), though it saves a
    #: quarter to a third of the iterations elsewhere
    EXTRAPOLATE = False

    def __init__(self, formulation: str | int, order: int = 1, out_of_plane_length: float = 1.0,
                 newton_rel_tol: float = 1e-10, newton_abs_tol: float = 0.0, newton_max_iter: int = 20,
                 **kwargs: Any) -> None:
        """Create the nonlinear system of a formulation.

        Args:
            formulation: See :class:`System`.
            order: See :class:`System`.
            out_of_plane_length: See :class:`System`.
            newton_rel_tol: Newton's relative tolerance (to the largest residual of the analysis so far).
            newton_abs_tol: Newton's absolute tolerance.
            newton_max_iter: Newton's maximum number of iterations.
            **kwargs: The other arguments of :class:`System`.
        """
        #: The nonlinear laws of the model data (registered when the model is loaded).
        self.laws: Laws | None = None
        #: Newton's tolerances and maximum number of iterations.
        self.newton_rel_tol, self.newton_abs_tol, self.newton_max_iter = newton_rel_tol, newton_abs_tol, newton_max_iter
        #: The outcome of the last Newton solve.
        self.newton_info: SolveInfo | None = None
        #: The step being solved: its scheme and history (h_v, h_a).
        self._step: tuple[TimeScheme, Any, Any] | None = None
        #: The forms (C, M) whose residual is the rate of a law output (see the module).
        self.output_rates: tuple[str, ...] = ()
        #: The largest residual norm of the analysis so far: the reference of the relative test.
        self.max_residual = 0.0
        #: Per output-rate form, Q(u_n), Q'_n, Q''_n at the start of the step (None: from the state at the first
        #: step).
        self._outputs: dict[str, list[Any]] | None = None
        super().__init__(formulation, order, out_of_plane_length, **kwargs)

    def _forms(self, model: Model, coefficients: Coefficients) -> Forms:
        """The forms of a loaded model, its laws registered first: they override their coefficients."""
        self.laws = Laws(model, coefficients)
        return Forms(model, coefficients)

    def load_model(self, model: Model, forms: Forms | None = None, comm: Any = None) -> None:
        """Load a model (see :meth:`System.load_model`), then find its output-rate forms.

        Raises:
            SolveError: See :meth:`System.load_model`; also if a form has law coefficients of inputs with and
                without rates.
        """
        super().load_model(model, forms, comm)
        self.output_rates = self._output_rate_forms()

    def _output_rate_forms(self) -> tuple[str, ...]:
        """The forms (C, M) whose law coefficients are all of laws of inputs without rates (H, B, Jt = curl(T)): their
        residual is the rate of the law output. A form with coefficients of both kinds is not supported."""
        if self.laws is None or not self.laws.selections:
            return ()
        etype = self.model.element_type
        # (replaced coefficient, region attribute) -> whether the law there reads rates
        reads_rates: dict[tuple[str, int], bool] = {}
        for law in self.laws.selections:
            rates = any(t.operand is not None and t.operand.dt > 0
                        for name in law.inputs for r in law.regions
                        for t in etype.law_input(name).terms.get(r.domain, ()))
            for c, tangent in law.coefficients.items():
                for name in (c, c + "_t") if tangent else (c,):
                    reads_rates.update({(name, r.attribute): rates for r in law.regions})
        out = []
        for form in ("C", "M"):
            if form not in etype.forms():
                continue
            kinds = set()
            for term in etype.form_terms(form):
                for r in (r for r in self.model._regions if r.domain in term.domains):
                    leaves = self.forms.coefficients.closure(etype, term.coeff, r)[1]
                    kinds |= {reads_rates[(n, r.attribute)] for n in leaves if (n, r.attribute) in reads_rates}
            if len(kinds) > 1:
                raise SolveError(f"{etype.name} {form}: coefficients of laws of inputs with and without rates")
            if kinds == {False}:
                out.append(form)
        return tuple(out)

    @staticmethod
    def _rate_coefficients(scheme: TimeScheme, order: int) -> tuple[float, float, float, float]:
        """(c, hu, hv, ha) of the first (order 1) or second rate of the time scheme."""
        if order == 1:
            return scheme.c_v, scheme.hu_v, scheme.hv_v, scheme.ha_v
        return scheme.c_a, scheme.hu_a, scheme.hv_a, scheme.ha_a

    def _output_history(self) -> dict[str, list[Any]]:
        """Q(u_n), Q'_n, Q''_n of the output-rate forms: kept from the previous step, else (the first step) from the
        state: Q = C(u) u, its rates C_t(u) v and C_t(u) a (the law at the state)."""
        if self._outputs is None:
            self.laws.update((self.x, self.v, self.a))
            self.forms.update()
            self._outputs = {form: [self.forms.apply(form, self.x), self.forms.apply(form + "_t", self.v),
                                    self.forms.apply(form + "_t", self.a)] for form in self.output_rates}
        return self._outputs

    def _store_outputs(self, scheme: TimeScheme) -> None:
        """Q(u), Q', Q'' at the end of the step (the forms at the solution: NewtonSolver's last residual is at its
        final iterate); Q' = Q'' = 0 after a static step, as v and a."""
        if not self.output_rates:
            return
        old = self._outputs
        new = {}
        for form in self.output_rates:
            q = self.forms.apply(form, self.x)
            rates = []
            for order in (1, 2):
                r = self.layout.vector()
                if not scheme.static:
                    c, hu, hv, ha = self._rate_coefficients(scheme, order)
                    Q, Qv, Qa = (w.GetDataArray() for w in old[form])
                    r.GetDataArray()[:] = c * q.GetDataArray() + hu * Q + hv * Qv + ha * Qa
                rates.append(r)
            new[form] = [q, *rates]
        self._outputs = new

    def update(self, x: Any) -> None:
        """Evaluate the laws at an iterate and re-evaluate the coefficients, before an assembly. Collective.

        Args:
            x: The iterate (its rates v(x), a(x) by the step's scheme).
        """
        if self.laws is not None and self.laws.selections:
            scheme, h_v, h_a = self._step
            u = np.asarray(x.GetDataArray())
            v, a = self.layout.vector(), self.layout.vector()
            v.GetDataArray()[:] = scheme.c_v * u + h_v.GetDataArray()
            a.GetDataArray()[:] = scheme.c_a * u + h_a.GetDataArray()
            self.laws.update((x, v, a))
        self.forms.update()

    def residual(self, x: Any, ess: np.ndarray) -> Any:
        """The residual R(u) = K u + C v(u) + M a(u) - F (the forms as last updated). Collective.

        Args:
            x: The iterate u.
            ess: The essential DOFs: zero there.

        Returns:
            R, a block vector of true DOFs.
        """
        scheme, h_v, h_a = self._step
        u = x.GetDataArray()
        r = self.forms.vector("F")
        data = r.GetDataArray()
        data *= -1.0
        data += self.forms.apply("K", x).GetDataArray()
        for form, c, h, order in (("C", scheme.c_v, h_v, 1), ("M", scheme.c_a, h_a, 2)):
            if not c:
                continue
            if form in self.output_rates:   # the rate of Q(u) = C(u) u by the time scheme
                _, hu, hv, ha = self._rate_coefficients(scheme, order)
                Q, Qv, Qa = (w.GetDataArray() for w in self._outputs[form])
                data += c * self.forms.apply(form, x).GetDataArray() + hu * Q + hv * Qv + ha * Qa
                continue
            rate = self.layout.vector()
            rate.GetDataArray()[:] = c * u + h.GetDataArray()
            data += self.forms.apply(form, rate).GetDataArray()
        data[ess] = 0.0
        return r

    def jacobian(self, ess: np.ndarray, reduction: _Reduction | None = None) -> Any:
        """The tangent K_t + c_v C_t + c_a M_t (the forms as last updated), essential rows and columns eliminated.
        Collective.

        Args:
            ess: The essential DOFs (reduced ones with a reduction).
            reduction: The couplings' reduction (None: none).

        Returns:
            The HypreParMatrix (its eliminated part kept with it).
        """
        J = self.forms.combined(self.weights(self._step[0], tangent=True))
        if reduction is not None:
            J = reduction.matrix(J)
        J._eliminated = J.EliminateRowsCols(MfemHelpers.int_array(ess))
        return J

    def solve(self, dt: float | None = None) -> Any:
        """Solve a step by Newton's method (see :meth:`System.solve`).

        Raises:
            SolveError: If Newton does not converge.
        """
        start_time = time.perf_counter()
        scheme = self.scheme(dt)
        x = self.x
        ess, values = self.essential()
        report = self.start_report(scheme, dt, ess)
        report.matrix = "tangent per iteration"
        h_v, h_a = self.history(scheme)
        if self.output_rates and not scheme.static:
            self._output_history()
        self._step = (scheme, h_v, h_a)
        reduction = None if self.coupling is None else _Reduction(self, ess, values)
        # PyMFEM does not keep the operator and the solver of a NewtonSolver alive: held here during the solve
        residual = _Residual(self, ess, reduction)
        if not scheme.static:
            report.start = "previous solution"
        if self.predicts(scheme, dt):
            # the residual at the previous solution, the start without extrapolation, enters the reference of the
            # test (a better guess is not held to a stricter test); the extrapolated state is kept only if its residual
            # is finite and smaller (a steep law - a power law of high exponent - may overflow beyond the previous
            # state), and stays out of the reference
            x.GetDataArray()[ess] = values
            previous = np.array(x.GetDataArray(), copy=True)
            norms = []
            for k in range(2):
                if k:
                    self.predict(scheme, dt)
                    x.GetDataArray()[ess] = values
                start = x if reduction is None else reduction.guess(x)
                r = mfem.Vector(start.Size())
                residual.record = not k
                residual.Mult(start, r)
                norms.append(self.norm(r))
            residual.record = True
            if not np.isfinite(norms[1]) or norms[1] >= norms[0]:
                x.GetDataArray()[:] = previous
                LOGGER.debug("Extrapolated start rejected: ||R|| %.3e, at the previous solution %.3e.", norms[1],
                             norms[0])
            else:
                report.start = "extrapolated"
        x.GetDataArray()[ess] = values
        unknowns = x if reduction is None else reduction.guess(x)
        solver = self.linear_solver(singular=self.singular(scheme), weights=self.weights(scheme, tangent=True))
        residual.watch(solver, report)
        newton = mfem.NewtonSolver(self.comm)
        newton.iterative_mode = True
        newton.SetSolver(solver)
        newton.SetOperator(residual)
        # ||R|| <= newton_rel_tol max(||R(u_0)||, the largest residual of the analysis so far) or <= newton_abs_tol
        newton.SetRelTol(self.newton_rel_tol)
        newton.SetAbsTol(max(self.newton_abs_tol, self.newton_rel_tol * self.max_residual))
        newton.SetMaxIter(self.newton_max_iter)
        newton.SetPrintLevel(-1 if not self.print_level else 1)
        reference = self.max_residual
        newton_start = time.perf_counter()
        report.timings["start"] = newton_start - start_time   # (the first phase of the table)
        newton.Mult(mfem.Vector(), unknowns)
        # the linear solves: Newton's time but the residuals and the tangents (the preconditioners' set up included)
        report.timings["linear solves"] = (time.perf_counter() - newton_start - report.timings.get("residuals", 0.0)
                                           - report.timings.get("tangents", 0.0))
        if reduction is not None:
            reduction.prolong(unknowns, x)
        self.newton_info = SolveInfo(bool(newton.GetConverged()), int(newton.GetNumIterations()),
                                     float(newton.GetFinalNorm()))
        report.linear_solves = len(report.newton) - 1
        report.linear_iterations = sum(k for _, _, k in report.newton)
        report.linear_norm = float(solver.GetFinalNorm()) if report.linear_solves else float("nan")
        report.converged = self.newton_info.converged
        first = report.newton[0][0] if report.newton else 0.0
        report.newton_tolerance = max(self.newton_abs_tol, self.newton_rel_tol * max(reference, first))
        if not self.newton_info.converged:
            raise SolveError(f"Newton did not converge: {self.newton_info}")
        self._store_outputs(scheme)
        self.advance(scheme, h_v, h_a, dt)
        return x


class _Residual(mfem.Operator):
    """The residual of a nonlinear system as an MFEM operator on its unknowns (the reduced ones with couplings):
    Mult(y) = R(x) (x = P y; the coefficients updated at x), GetGradient(y) = the eliminated tangent at x
    (NewtonSolver calls it after Mult at the same y)."""

    def __init__(self, system: NonlinearSystem, ess: np.ndarray, reduction: _Reduction | None = None) -> None:
        """The residual of a step of a nonlinear system.

        Args:
            system: The system.
            ess: The essential true DOFs of the block vector.
            reduction: The couplings' reduction (None: none).
        """
        mfem.Operator.__init__(self, system.layout.size if reduction is None else reduction.n)
        #: The system.
        self.system = system
        #: The essential true DOFs.
        self.ess = ess
        #: The couplings' reduction.
        self.reduction = reduction
        #: The full state of a reduced iterate.
        self.x = system.layout.vector() if reduction is not None else None
        #: The last tangent (kept alive while the solver uses it).
        self.J: Any = None
        #: Whether the residual norms enter the system's max_residual.
        self.record = True
        #: The essential DOFs as an mfem.intArray.
        self.ess_list = MfemHelpers.int_array(ess)
        #: The linear solver of Newton's iterations and the step report receiving the iterates (None: not watched).
        self.solver: Any = None
        self.report: StepReport | None = None
        #: The previous iterate (the step norms).
        self.previous: np.ndarray | None = None

    def watch(self, solver: Any, report: StepReport) -> None:
        """Record Newton's iterates from now on: at every residual, ||R||, ||du|| and the linear iterations.

        Args:
            solver: The linear solver of Newton's iterations.
            report: The step report.
        """
        self.solver, self.report = solver, report

    def Mult(self, y: Any, r: Any) -> None:
        """r = R(x), x = P y; the coefficients updated at x (MFEM's interface). Collective."""
        start = time.perf_counter()
        self._residual(y, r)
        report = self.report
        if not self.record and report is None:
            return
        norm = self.system.norm(r)
        if self.record:
            self.system.max_residual = max(self.system.max_residual, norm)
        if report is None:
            return
        y_data = np.asarray(y.GetDataArray())
        if self.previous is None:
            report.newton.append((norm, float("nan"), 0))
            self.previous = y_data.copy()
        else:
            self.previous -= y_data   # (the step: one global reduction)
            d = float(np.sqrt(self.system.comm.allreduce(float(self.previous @ self.previous))))
            report.newton.append((norm, d, int(self.solver.GetNumIterations())))
            self.previous[:] = y_data
            if Log.enabled(logging.DEBUG):
                k, (norm, step, its) = len(report.newton) - 1, report.newton[-1]
                LOGGER.debug("Newton iterate %d: ||R|| %.3e, ||du|| %.3e, %d linear iterations.", k, norm, step, its)
        report.timings["residuals"] = report.timings.get("residuals", 0.0) + time.perf_counter() - start

    def _residual(self, y: Any, r: Any) -> None:
        """r = R(x), x = P y; the coefficients updated at x. Collective."""
        if self.reduction is None:
            x = y
        else:
            self.reduction.prolong(y, self.x)
            x = self.x
        self.system.update(x)
        if self.reduction is None:
            r.GetDataArray()[:] = self.system.residual(x, self.ess).GetDataArray()
            # without the part of the loads in the gradient kernel of the Jacobian (an inconsistent source: no iterate
            # removes it, and the curl-curl Newton steps break PCG down), as the linear systems' right-hand sides
            system, weights = self.system, self.system.weights(self.system._step[0], tangent=True)
            kernel = system.gradient_kernel(lambda: system.jacobian(self.ess), self.ess, weights)
            kernel.clean(r, self.ess_list)
            if self.report is not None:
                self.report.kernel = kernel.size
        else:
            full = self.system.residual(x, np.zeros(0, dtype=np.int32))
            r.GetDataArray()[:] = self.reduction.restrict(full).GetDataArray()
            r.GetDataArray()[self.reduction.ess] = 0.0

    def GetGradient(self, y: Any) -> Any:
        """The eliminated tangent at x (MFEM's interface: called after Mult at the same y). Collective."""
        start = time.perf_counter()
        if self.reduction is None:
            self.J = self.system.jacobian(self.ess)   # kept alive while the solver uses it
        else:
            self.J = self.system.jacobian(self.reduction.ess, self.reduction)
        self.system.current_matrix = self.J
        if self.report is not None:
            self.report.timings["tangents"] = self.report.timings.get("tangents", 0.0) + time.perf_counter() - start
        return self.J

