"""Block preconditioning of mixed systems: several fields (A and V, T and PHI, A and the circuit scalars VOLT, EMF).

A system of several fields is solved by FGMRES (the couplings of the fields are not symmetric in general; right
preconditioned: the tolerance on the true residual) with a block diagonal preconditioner by field (``FieldSplit``):

* each field's diagonal block A_ff = S_f^T A S_f is taken from the system's matrix (full, or reduced by the couplings;
  essential DOFs already eliminated: their identity rows stay) with S_f the injection of the field's DOFs (a hypre
  matrix, hypre's RAP);
* its preconditioner is that of a single field: AMS (ND; singular when the field has no mass-type term on its
  diagonal; with one - usually on the conductors only, a curl-curl block singular in the air -, AMS works on the block
  plus a small unit mass, ``AMS_REGULARIZATION`` of the block's largest diagonal entry: an SPD preconditioner of the
  exact block, ``ams``), ADS (RT in 3D; AMS in 2D), BoomerAMG (H1 - its components as a system -, L2), and an exact dense solve for
  a global field (one unknown per instance: a few, gathered on every rank);
* MFEM's BlockDiagonalPreconditioner applies them on the fields' contiguous ranges of the vector.

As an MFEM Solver, ``SetOperator`` rebuilds it for a new matrix (the Jacobians of Newton's method: the matrix itself
is read from the system, PyMFEM handing a plain Operator).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._mfem import hypre_csr, int_array, mfem


def field_ranges(system: Any) -> list[tuple[str, int, int]]:
    """(field, local start, local end) of each field in the system's vector (reduced by the couplings if any)."""
    layout = system.layout
    kept = None if system.coupling is None else system.coupling[2]
    out, start = [], 0
    for name in layout.fields:
        blocks = layout.field_blocks(name)
        lo, hi = blocks[0].offset, blocks[-1].offset + blocks[-1].size
        n = hi - lo if kept is None else int(kept[lo:hi].sum())
        out.append((name, start, start + n))
        start += n
    return out


def _injection(comm: Any, n: int, lo: int, hi: int) -> Any:
    """S: the injection of the local rows lo..hi of a vector of local size n (distributed CSR, hypre)."""
    m = hi - lo
    m_first = comm.scan(m) - m
    rows = np.arange(n)
    inside = (rows >= lo) & (rows < hi)
    return hypre_csr(comm, np.concatenate([[0], np.cumsum(inside)]), m_first + rows[inside] - lo, np.ones(m), m)


#: the unit mass added to the matrix AMS works on (an ND block with a mass term), relative to its largest diagonal
AMS_REGULARIZATION = 1e-4


def _unit_mass(system: Any, field: Any, ess: np.ndarray) -> Any:
    """The unit mass matrix of an ND field (true DOFs) with the essential rows and columns @p ess (field-local)
    eliminated; cached per field and essential set."""
    cache = system.__dict__.setdefault("_ams_masses", {})
    key = (field.name, ess.tobytes())
    if key not in cache:
        for k in [k for k in cache if k[0] == field.name]:   # (the field's previous essential set)
            del cache[k]
        form = mfem.ParBilinearForm(field.fes)
        form.AddDomainIntegrator(mfem.VectorFEMassIntegrator())
        form.Assemble()
        form.Finalize()
        M = form.ParallelAssemble()
        M.EliminateRowsCols(int_array(ess.astype(np.int32)))
        cache[key] = (form, M)
    return cache[key][1]


def _largest_diagonal(comm: Any, A: Any) -> float:
    from ._mfem import MPI
    d = mfem.Vector(A.Height())
    A.GetDiag(d)
    a = np.abs(np.asarray(d.GetDataArray()))
    return comm.allreduce(float(a.max(initial=0.0)), op=MPI.MAX)


def ams(system: Any, field: Any, A: Any, singular: bool) -> tuple[Any, list[Any]]:
    """hypre's AMS for the ND block @p A of @p field (its true DOFs; essential rows: identity): on A itself when
    @p singular (SetSingularProblem), else on A plus the regularizing unit mass (see the module documentation; not when
    couplings reduce the field). Returns it and the objects to keep alive."""
    keep: list[Any] = []
    target = A
    layout = system.layout
    blocks = layout.field_blocks(field.name)
    lo, hi = blocks[0].offset, blocks[-1].offset + blocks[-1].size
    reduced = system.coupling is not None and not np.all(system.coupling[2][lo:hi])
    if not singular and not reduced:
        ess = system.essential()[0].astype(np.int64)
        ess = ess[(ess >= lo) & (ess < hi)] - lo
        M = _unit_mass(system, field, ess)
        comm = system.comm
        alpha = AMS_REGULARIZATION * _largest_diagonal(comm, A) / max(_largest_diagonal(comm, M), 1e-300)
        target = mfem.Add(1.0, A, alpha, M)
        keep += [M, target]
    solver = mfem.HypreAMS(target, field.fes)
    solver.SetPrintLevel(0)
    if singular:
        solver.SetSingularProblem()
    keep.append(solver)
    return solver, keep


class _DenseSolve(mfem.Solver):
    """The exact inverse of a small distributed matrix (a global field's block: a few instances), gathered on every
    rank: its columns by products with unit vectors."""

    def __init__(self, A: Any, comm: Any):
        n = A.Height()
        mfem.Solver.__init__(self, n)
        self.comm, self.n = comm, n
        self.counts = comm.allgather(n)
        self.first = int(np.sum(self.counts[:comm.rank]))
        total = int(np.sum(self.counts))
        dense = np.zeros((total, total))
        e, col = mfem.Vector(n), mfem.Vector(n)
        for j in range(total):
            e.Assign(0.0)
            if self.first <= j < self.first + n:
                e.GetDataArray()[j - self.first] = 1.0
            A.Mult(e, col)
            dense[:, j] = np.concatenate(comm.allgather(col.GetDataArray().copy()))
        self.inverse = np.linalg.inv(dense) if total else dense

    def SetOperator(self, op: Any) -> None:
        pass

    def Mult(self, x: Any, y: Any) -> None:
        full = np.concatenate(self.comm.allgather(np.asarray(x.GetDataArray()).copy()))
        y.GetDataArray()[:] = (self.inverse @ full)[self.first:self.first + self.n]


class FieldSplit(mfem.Solver):
    """The block diagonal preconditioner by field of a system's matrix (see the module documentation)."""

    def __init__(self, system: Any, weights: dict[str, float], A: Any | None = None):
        self.ranges = field_ranges(system)
        mfem.Solver.__init__(self, self.ranges[-1][2])
        self.system, self.weights = system, weights
        self.comm = system.comm
        self._keep: list[Any] = []
        if A is not None:
            self.setup(A)

    def SetOperator(self, op: Any) -> None:
        self.setup(self.system.current_matrix)

    def setup(self, A: Any) -> None:
        self._keep_ams: list[Any] = []
        layout = self.system.layout
        offsets = int_array([r[1] for r in self.ranges] + [self.ranges[-1][2]])
        bdp = mfem.BlockDiagonalPreconditioner(offsets)
        keep: list[Any] = [offsets, A]
        n = A.Height()
        for k, (name, lo, hi) in enumerate(self.ranges):
            S = _injection(self.comm, n, lo, hi)
            Aff = mfem.RAP(A, S)
            field = layout.fields[name]
            blocks = layout.field_blocks(name)
            singular = not any(self.system.forms.has_mass(self.weights, b.index) for b in blocks)
            solver = self._solver(field, blocks, Aff, singular)
            bdp.SetDiagonalBlock(k, solver)
            keep += [S, Aff, solver]
        self.bdp = bdp
        self._keep = keep

    def _solver(self, field: Any, blocks: list[Any], A: Any, singular: bool) -> Any:
        fec = field.fec
        if fec == "global":
            return _DenseSolve(A, self.comm)
        if fec == "ND":
            solver, keep = ams(self.system, field, A, singular)
            self._keep_ams += keep
            return solver
        if fec == "RT" and self.system.model.mesh.Dimension() == 2:
            solver = mfem.HypreAMS(A, field.fes)
            solver.SetPrintLevel(0)
            if singular:
                solver.SetSingularProblem()
            return solver
        if fec == "RT":
            ads = mfem.HypreADS(A, field.fes)
            ads.SetPrintLevel(0)
            return ads
        amg = mfem.HypreBoomerAMG(A)
        amg.SetPrintLevel(0)
        if len(blocks) > 1 and self.system.coupling is None:
            amg.SetSystemsOptions(len(blocks), True)
        return amg

    def Mult(self, x: Any, y: Any) -> None:
        self.bdp.Mult(x, y)


__all__ = ["FieldSplit", "field_ranges"]
