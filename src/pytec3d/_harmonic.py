"""The time-harmonic solve of a linear system: (K + j omega C - omega^2 M) U = F, the phasors of a sinusoidal steady
state at one frequency (u(t) = Re(U e^(j omega t))).

Solved in real form, the unknowns [U_r; U_i]::

    [ K'  -wC ] [U_r]   [F]
    [ wC   K' ] [U_i] = [0]        K' = K - w^2 M

by FGMRES with the block diagonal preconditioner diag(P, P), P the system's own preconditioner of the real matrix
K' + wC (AMS, AMG, the field split): for symmetric positive semi-definite K and C (no M), the eigenvalues of
(K + jwC)(K + wC)^-1 lie on the segment from 1 to j (|lambda| >= 1/sqrt(2)), so the iterations hardly grow with the
frequency or the mesh. The loads F are the amplitudes of the analysis data now (phase 0: a cosine), the
essential values those of the real part (the imaginary part fixed to zero on the same DOFs); the circuit's sources the
same. The right-hand sides are made consistent with the gradient kernel of K' + wC.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ._logging import Log
from ._mfem import MfemHelpers, mfem
from .errors import SolveError

LOGGER = Log.get(__name__)


@dataclass(frozen=True)
class HarmonicSolution:
    """The phasors of a time-harmonic solve: u(t) = Re((real + j imag) e^(j omega t)), true DOFs of this rank."""

    #: The frequency (Hz).
    frequency: float
    #: The real part of the phasor of the unknowns (the block vector's local true DOFs).
    real: np.ndarray
    #: Its imaginary part.
    imag: np.ndarray
    #: FGMRES iterations.
    iterations: int

    @property
    def omega(self) -> float:
        """The angular frequency (rad/s)."""
        return 2.0 * np.pi * self.frequency

    @property
    def phasor(self) -> np.ndarray:
        """The complex phasor of the unknowns."""
        return self.real + 1j * self.imag


class _RealForm(mfem.Operator):
    """y = [[K', -wC], [wC, K']] x on the free rows; the identity on the essential rows (of both parts)."""

    def __init__(self, K: Any, C: Any | None, omega: float, ess: np.ndarray) -> None:
        self.n = K.Height()
        mfem.Operator.__init__(self, 2 * self.n)
        self.K, self.C, self.omega, self.ess = K, C, omega, ess
        self._t = mfem.Vector(self.n)

    def Mult(self, x: Any, y: Any) -> None:   # noqa: N802 (MFEM's interface)
        n, w = self.n, self.omega
        X, Y = np.asarray(x.GetDataArray()), y.GetDataArray()
        xr, xi = mfem.Vector(X[:n].copy()), mfem.Vector(X[n:].copy())
        yr, yi = mfem.Vector(n), mfem.Vector(n)
        self.K.Mult(xr, yr)
        self.K.Mult(xi, yi)
        Y[:n], Y[n:] = yr.GetDataArray(), yi.GetDataArray()
        if self.C is not None:
            self.C.Mult(xi, self._t)
            t = np.asarray(self._t.GetDataArray()).copy()
            t[self.ess] = 0.0
            Y[:n] -= w * t
            self.C.Mult(xr, self._t)
            t = np.asarray(self._t.GetDataArray()).copy()
            t[self.ess] = 0.0
            Y[n:] += w * t


class _BlockDiagonal(mfem.Solver):
    """diag(P, P): the real preconditioner on each part."""

    def __init__(self, P: Any, n: int) -> None:
        mfem.Solver.__init__(self, 2 * n)
        self.P, self.n = P, n

    def SetOperator(self, op: Any) -> None:   # noqa: N802
        """Nothing: made for one matrix."""

    def Mult(self, x: Any, y: Any) -> None:   # noqa: N802
        n = self.n
        X, Y = np.asarray(x.GetDataArray()), y.GetDataArray()
        for part in (slice(0, n), slice(n, 2 * n)):
            a, b = mfem.Vector(X[part].copy()), mfem.Vector(n)
            b.Assign(0.0)
            self.P.Mult(a, b)
            Y[part] = b.GetDataArray()


def solve(system: Any, frequency: float) -> HarmonicSolution:
    """The time-harmonic solve of a linear system at a frequency (see the module documentation). Collective.

    Raises:
        SolveError: If FGMRES does not converge.
    """
    omega = 2.0 * np.pi * float(frequency)
    forms = system.forms
    ess, values = system.essential()
    ess_list = MfemHelpers.int_array(ess)
    forms.update(("F",))
    b = forms.vector("F")
    stiffness = {"K": 1.0, "M": -omega * omega}
    real = {**stiffness, "C": omega}
    has_c = forms.has("C")
    K = forms.combined(stiffness)
    C = forms.combined({"C": 1.0}) if has_c else None
    S = forms.combined(real)
    n = K.Height()
    xr = mfem.Vector(n)
    xr.Assign(0.0)
    xr.GetDataArray()[ess] = values
    br, bi = mfem.Vector(n), mfem.Vector(n)
    br.GetDataArray()[:] = b.GetDataArray()
    bi.Assign(0.0)
    if C is not None:   # the fixed real values through -wC into the imaginary rows
        t = mfem.Vector(n)
        C.Mult(xr, t)
        bi.GetDataArray()[:] -= omega * np.asarray(t.GetDataArray())
    Ke = K.EliminateRowsCols(ess_list)
    mfem.EliminateBC(K, Ke, ess_list, xr, br)
    if C is not None:
        C.EliminateRowsCols(ess_list)
        bi.GetDataArray()[ess] = 0.0
    S.EliminateRowsCols(ess_list)
    system.current_matrix = S   # (the field split reads it)
    kernel = system.gradient_kernel(S, ess, real)
    kernel.clean(br, ess_list)
    kernel.clean(bi, ess_list)
    singular = not any(forms.has_mass(real, blk.index) for blk in system.layout.blocks)
    inner = system.linear_solver(S, singular, real)
    P = inner._prec
    A = _RealForm(K, C, omega, ess)
    B = mfem.Vector(2 * n)
    B.GetDataArray()[:n], B.GetDataArray()[n:] = br.GetDataArray(), bi.GetDataArray()
    X = mfem.Vector(2 * n)
    X.Assign(0.0)
    X.GetDataArray()[:n] = xr.GetDataArray()
    prec = _BlockDiagonal(P, n)
    gmres = mfem.FGMRESSolver(system.comm)
    gmres.SetKDim(200)
    gmres.SetRelTol(system.rel_tol)
    gmres.SetAbsTol(0.0)
    gmres.SetMaxIter(system.max_iter)
    gmres.SetPrintLevel(system.print_level)
    gmres.SetPreconditioner(prec)
    gmres.SetOperator(A)
    gmres.Mult(B, X)
    iterations = int(gmres.GetNumIterations())
    if not gmres.GetConverged():
        raise SolveError(f"the time-harmonic solve did not converge ({iterations} iterations, final norm "
                         f"{gmres.GetFinalNorm():.3e})")
    LOGGER.info("Time-harmonic solve at f = %g Hz: %d FGMRES iterations.", frequency, iterations)
    data = np.asarray(X.GetDataArray())
    system._kept_harmonic = (K, C, S, inner, prec, gmres, A)   # (hypre objects released with the system)
    return HarmonicSolution(float(frequency), data[:n].copy(), data[n:].copy(), iterations)
