"""The parts of Newton's method of ``NonlinearSystem`` (system.py). Internal to pyTEC3D.

* ``Residual``: the residual of a step as the MFEM operator NewtonSolver iterates on: ``Mult`` = R(u) (the laws and
  coefficients updated at u, the gradient kernel's part of the loads removed), ``GetGradient`` = the eliminated
  tangent; it records Newton's iterates into the step report.
* ``OutputRates``: the forms (C, M) whose residual is the rate of a law output, Q(u) = C(u) u, by the time scheme
  (``c Q(u) + hu Q(u_n) + hv Q'_n + ha Q''_n``), with Q and its rates kept from step to step.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any

import numpy as np

from ._logging import Log
from ._mfem import MfemHelpers, mfem
from ._run_log import StepReport
from ._time_scheme import TimeScheme
from .errors import SolveError

if TYPE_CHECKING:
    from .system import NonlinearSystem

#: The log of the systems.
LOGGER = Log.get("pytec3d.system")


class Residual(mfem.Operator):
    """The residual of a nonlinear system as an MFEM operator on its unknowns: Mult(x) = R(x) (the coefficients
    updated at x), GetGradient(x) = the eliminated tangent at x (NewtonSolver calls it after Mult at the same x)."""

    def __init__(self, system: NonlinearSystem, ess: np.ndarray, record: bool = True) -> None:
        """The residual of a step of a nonlinear system.

        Args:
            system: The system.
            ess: The essential true DOFs of the block vector.
            record: Whether the residual norms enter the system's ``max_residual``.
        """
        mfem.Operator.__init__(self, system.layout.size)
        #: The system.
        self.system = system
        #: The essential true DOFs.
        self.ess = ess
        #: The last tangent (kept alive while the solver uses it).
        self.J: Any = None
        #: Whether the residual norms enter the system's max_residual.
        self.record = record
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
        """r = R(x) at x = y; the coefficients updated at x (MFEM's interface). Collective."""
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

    def _residual(self, x: Any, r: Any) -> None:
        """r = R(x); the coefficients updated at x. Collective."""
        system = self.system
        system.update(x)
        r.GetDataArray()[:] = system.residual(x, self.ess).GetDataArray()
        # without the part of the loads in the gradient kernel of the Jacobian (an inconsistent source: no iterate
        # removes it, and the curl-curl Newton steps break PCG down), as the linear systems' right-hand sides
        weights = system.weights(system.step_state[0], tangent=True)
        kernel = system.gradient_kernel(lambda: system.jacobian(self.ess), self.ess, weights)
        kernel.clean(r, self.ess_list)
        if self.report is not None:
            self.report.kernel = kernel.size

    def GetGradient(self, y: Any) -> Any:
        """The eliminated tangent at x (MFEM's interface: called after Mult at the same y). Collective."""
        start = time.perf_counter()
        self.J = self.system.jacobian(self.ess)   # kept alive while the solver uses it
        self.system.current_matrix = self.J
        if self.report is not None:
            self.report.timings["tangents"] = self.report.timings.get("tangents", 0.0) + time.perf_counter() - start
        return self.J


class OutputRates:
    """The forms (C, M) whose law coefficients are all of laws of inputs without rates (H, B, Jt = curl(T): mu(H) of
    T-phi, C u = int w . B(H(u))): their residual is the rate of the law output Q(u) = C(u) u by the time scheme -
    dB(H)/dt rather than mu_s(H) dH/dt, whose Jacobian is c_v C_t (the law's tangent). Q and its rates are kept from
    step to step. Where the coefficients come from laws of rates (sigma(E), E = -dt(A) - grad(V)) the residual is the
    secant times the rate, C(u) v(u): no output rate."""

    def __init__(self, system: NonlinearSystem) -> None:
        """Find the output-rate forms of a loaded nonlinear system.

        Args:
            system: The system, its model loaded.

        Raises:
            SolveError: If a form has law coefficients of inputs with and without rates.
        """
        #: The system.
        self.system = system
        #: The output-rate forms.
        self.forms: tuple[str, ...] = self._find()
        #: Per form, Q(u_n), Q'_n, Q''_n at the start of the step (None: from the state at the first step).
        self.history: dict[str, list[Any]] | None = None

    def _find(self) -> tuple[str, ...]:
        """The forms whose law coefficients are all of laws of inputs without rates."""
        system = self.system
        laws = system.laws
        if laws is None or not laws.selections:
            return ()
        etype = system.model.element_type
        # (replaced coefficient, region attribute) -> whether the law there reads rates
        reads_rates: dict[tuple[str, int], bool] = {}
        for law in laws.selections:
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
                for r in (r for r in system.model._regions if r.domain in term.domains):
                    leaves = system.forms.coefficients.closure(etype, term.coeff, r)[1]
                    kinds |= {reads_rates[(n, r.attribute)] for n in leaves if (n, r.attribute) in reads_rates}
            if len(kinds) > 1:
                raise SolveError(f"{etype.name} {form}: coefficients of laws of inputs with and without rates")
            if kinds == {False}:
                out.append(form)
        return tuple(out)

    @staticmethod
    def _coefficients(scheme: TimeScheme, order: int) -> tuple[float, float, float, float]:
        """(c, hu, hv, ha) of the first (order 1) or second rate of the time scheme."""
        if order == 1:
            return scheme.c_v, scheme.hu_v, scheme.hv_v, scheme.ha_v
        return scheme.c_a, scheme.hu_a, scheme.hv_a, scheme.ha_a

    def start(self, scheme: TimeScheme) -> None:
        """Before a step: Q(u_n), Q'_n, Q''_n kept from the previous step, else (the first transient step) from the
        state - Q = C(u) u, its rates C_t(u) v and C_t(u) a (the law at the state)."""
        if not self.forms or scheme.static or self.history is not None:
            return
        system = self.system
        system.laws.update((system.x, system.v, system.a))
        system.forms.update()
        apply = system.forms.apply
        self.history = {form: [apply(form, system.x), apply(form + "_t", system.v), apply(form + "_t", system.a)]
                        for form in self.forms}

    def rate(self, form: str, scheme: TimeScheme, order: int, x: Any) -> np.ndarray:
        """The rate of Q at an iterate: c Q(x) + hu Q(u_n) + hv Q'_n + ha Q''_n (the forms as last updated).

        Args:
            form: The output-rate form.
            scheme: The step's time scheme.
            order: 1 (C, v) or 2 (M, a).
            x: The iterate.

        Returns:
            The rate (local true DOFs).
        """
        c, hu, hv, ha = self._coefficients(scheme, order)
        Q, Qv, Qa = (w.GetDataArray() for w in self.history[form])
        return c * self.system.forms.apply(form, x).GetDataArray() + hu * Q + hv * Qv + ha * Qa

    def store(self, scheme: TimeScheme) -> None:
        """After a step: Q(u), Q', Q'' at its solution (the forms at the solution: NewtonSolver's last residual is at
        its final iterate); Q' = Q'' = 0 after a static step, as v and a."""
        if not self.forms:
            return
        system = self.system
        new = {}
        for form in self.forms:
            q = system.forms.apply(form, system.x)
            rates = []
            for order in (1, 2):
                r = system.layout.vector()
                if not scheme.static:
                    c, hu, hv, ha = self._coefficients(scheme, order)
                    Q, Qv, Qa = (w.GetDataArray() for w in self.history[form])
                    r.GetDataArray()[:] = c * q.GetDataArray() + hu * Q + hv * Qv + ha * Qa
                rates.append(r)
            new[form] = [q, *rates]
        self.history = new
