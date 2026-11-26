"""Block preconditioning of mixed systems: several fields (A and V, T and PHI, A and the circuit scalars VOLT, EMF).

A system of several fields is solved by FGMRES (the couplings of the fields are not symmetric in general; right
preconditioned: the tolerance on the true residual) with a block diagonal preconditioner by field (``FieldSplit``):

* each field's diagonal block A_ff = S_f^T A S_f is taken from the system's matrix (its
  essential DOFs already eliminated: their identity rows stay) with S_f the injection of the field's DOFs (a hypre
  matrix, hypre's RAP);
* its preconditioner is that of a single field: AMS (ND; singular when the field has no mass-type term on its
  diagonal; with one - usually on the conductors only, a curl-curl block singular in the air -, AMS works on the block
  with its diagonal scaled by 1 + ``FieldSplit.AMS_REGULARIZATION``: an SPD preconditioner of the exact block), ADS
  (RT in 3D; AMS in 2D), BoomerAMG (H1 - its components as a system -, L2); the consecutive dense fields - the
  scalar DOFs (one unknown per instance) and the circuit's unknowns - together one block, solved exactly (a few
  unknowns, gathered on every rank: the circuit's rows alone are singular, its voltage sources' and coils' KVL rows
  have no diagonal of their own);
* MFEM's BlockDiagonalPreconditioner applies them on the fields' contiguous ranges of the vector.

As an MFEM Solver, ``SetOperator`` rebuilds it for a new matrix (the Jacobians of Newton's method: the matrix itself
is read from the system, PyMFEM handing a plain Operator).
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar

import numpy as np

from ._logging import Log
from ._mfem import MfemHelpers, mfem

#: The log of the field split.
LOGGER = Log.get("pytec3d.fieldsplit")


class FieldSplit(mfem.Solver):
    """The block diagonal preconditioner by field of a system's matrix (see the module documentation)."""

    #: The relative diagonal regularization of the matrix AMS works on (an ND block with a mass term on part of the
    #: domain).
    AMS_REGULARIZATION: ClassVar[float] = 1e-4

    def __init__(self, system: Any, weights: dict[str, float], A: Any | None = None) -> None:
        """Create the preconditioner of a system. Collective.

        Args:
            system: The system (its layout, forms and current matrix).
            weights: The forms of the step's matrix and their weights (``{"K": 1, "C": c_v, ...}``): a field whose
                diagonal has no mass-type term is singular for AMS.
            A: The matrix to precondition now; default: set by the Krylov solver (``SetOperator``).
        """
        #: (field, local start, local end) of each field in the system's vector.
        self.ranges = self.field_ranges(system)
        #: The preconditioner's blocks: (fields, local start, local end) - the consecutive dense fields merged.
        self.groups = self.dense_groups(system, self.ranges)
        mfem.Solver.__init__(self, self.ranges[-1][2])
        #: The system.
        self.system = system
        #: The weights of the forms of its step's matrix.
        self.weights = weights
        #: Its communicator.
        self.comm = system.comm
        #: The matrix the preconditioner is made for.
        self._matrix: Any = None
        #: MFEM's block diagonal preconditioner.
        self.bdp: Any = None
        #: The MFEM objects the preconditioner refers to (PyMFEM does not keep them alive).
        self._kept: list[Any] = []
        if A is not None:
            self.setup(A)

    @staticmethod
    def field_ranges(system: Any) -> list[tuple[str, int, int]]:
        """The ranges of the fields in a system's vector.

        Args:
            system: The system.

        Returns:
            (field, local start, local end) of each field.
        """
        layout = system.layout
        out = []
        for name in layout.fields:
            blocks = layout.field_blocks(name)
            out.append((name, blocks[0].offset, blocks[-1].offset + blocks[-1].size))
        return out

    @staticmethod
    def dense_groups(system: Any, ranges: list[tuple[str, int, int]]) -> list[tuple[tuple[str, ...], int, int]]:
        """The blocks of the preconditioner: one per field, the consecutive dense ones (scalar DOFs, the circuit)
        merged into one.

        Args:
            system: The system.
            ranges: The fields' ranges (:meth:`field_ranges`).

        Returns:
            (fields, local start, local end) of each block.
        """
        dense = {name for name, f in system.layout.fields.items() if f.fec in ("scalar", "circuit")}
        out: list[tuple[tuple[str, ...], int, int]] = []
        for name, lo, hi in ranges:
            if out and name in dense and out[-1][0][-1] in dense:
                out[-1] = (out[-1][0] + (name,), out[-1][1], hi)
            else:
                out.append(((name,), lo, hi))
        return out

    def SetOperator(self, op: Any) -> None:
        """Rebuild the preconditioner for the system's current matrix, if it changed (MFEM's interface)."""
        A = self.system.current_matrix
        if A is not self._matrix:   # (the solver sets the operator the preconditioner was just made for: once)
            self.setup(A)

    def setup(self, A: Any) -> None:
        """Build the preconditioner of a matrix: one solver per field diagonal block. Collective.

        Args:
            A: The system's matrix (a HypreParMatrix).
        """
        self._matrix = A
        layout = self.system.layout
        offsets = MfemHelpers.int_array([g[1] for g in self.groups] + [self.groups[-1][2]])
        bdp = mfem.BlockDiagonalPreconditioner(offsets)
        kept: list[Any] = [offsets, A]
        n = A.Height()
        chosen = []
        for k, (names, lo, hi) in enumerate(self.groups):
            S = MfemHelpers.injection(self.comm, n, lo, hi)
            Aff = mfem.RAP(A, S)
            field = layout.fields[names[0]]
            blocks = [b for name in names for b in layout.field_blocks(name)]
            singular = not any(self.system.forms.has_mass(self.weights, b.index) for b in blocks)
            solver = self._solver(field, blocks, Aff, singular, kept)
            bdp.SetDiagonalBlock(k, solver)
            kept += [S, Aff, solver]
            chosen.append(("+".join(names), field.fec, type(solver).__name__, singular))
        self.bdp = bdp
        self._kept = kept
        if Log.enabled(logging.DEBUG):
            LOGGER.debug("Field split preconditioner: %s.", "; ".join(
                f"{name} ({fec}) {solver}{' singular' if singular and fec == 'ND' else ''}"
                for name, fec, solver, singular in chosen))

    def Mult(self, x: Any, y: Any) -> None:
        """Apply the preconditioner: y = B x (MFEM's interface)."""
        self.bdp.Mult(x, y)

    def _solver(self, field: Any, blocks: list[Any], A: Any, singular: bool, kept: list[Any]) -> Any:
        """The preconditioner of one field's diagonal block.

        Args:
            field: The field's layout (its collection and space).
            blocks: Its blocks.
            A: Its diagonal block.
            singular: Whether the block has no mass-type term (AMS: SetSingularProblem).
            kept: The objects to keep alive, extended.

        Returns:
            A dense solve (scalar DOFs, the circuit), AMS (ND; RT in 2D), ADS (RT in 3D) or BoomerAMG (H1, L2).
        """
        fec = field.fec
        if fec in ("scalar", "circuit"):
            return _DenseSolve(A, self.comm)
        if fec == "ND":
            return self._ams(field, A, singular, kept)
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
        if len(blocks) > 1:
            amg.SetSystemsOptions(len(blocks), True)
        return amg

    def _ams(self, field: Any, A: Any, singular: bool, kept: list[Any]) -> Any:
        """hypre's AMS for an ND block.

        Args:
            field: The field's layout (its space).
            A: The block (its true DOFs; essential rows: identity).
            singular: Work on A itself (SetSingularProblem), else on a copy of A with its diagonal scaled by
                1 + :attr:`AMS_REGULARIZATION` (SPD where the curl-curl block has no mass term; no assembly; the
                exact block is solved).
            kept: The objects to keep alive, extended.

        Returns:
            The AMS solver.
        """
        target = A
        if not singular:
            target = mfem.HypreParMatrix(A)
            local = mfem.SparseMatrix()
            target.GetDiag(local)   # (a view of the rank's diagonal block: its diagonal entries scaled in place)
            rows = np.repeat(np.arange(local.Height()), np.diff(np.asarray(local.GetIArray())))
            values = np.asarray(local.GetDataArray())
            values[np.asarray(local.GetJArray()) == rows] *= 1.0 + self.AMS_REGULARIZATION
            kept += [target, local]
            LOGGER.debug("AMS of %s on its block with the diagonal scaled by 1 + %g (a mass term on part of the "
                         "domain).", field.name, self.AMS_REGULARIZATION)
        solver = mfem.HypreAMS(target, field.fes)
        solver.SetPrintLevel(0)
        if singular:
            solver.SetSingularProblem()
        kept.append(solver)
        return solver


class _DenseSolve(mfem.Solver):
    """The exact inverse of a small distributed matrix (a scalar DOF block: a few instances), gathered on every
    rank: its columns by products with unit vectors."""

    def __init__(self, A: Any, comm: Any) -> None:
        """Invert a small distributed matrix. Collective.

        Args:
            A: The matrix (an Operator: only its products are used).
            comm: Its communicator.
        """
        n = A.Height()
        mfem.Solver.__init__(self, n)
        #: The communicator.
        self.comm = comm
        #: The local size.
        self.n = n
        #: The first global row of this rank.
        self.first = int(np.sum(comm.allgather(n)[:comm.rank]))
        total = comm.allreduce(n)
        dense = np.zeros((total, total))
        e, col = mfem.Vector(n), mfem.Vector(n)
        for j in range(total):
            e.Assign(0.0)
            if self.first <= j < self.first + n:
                e.GetDataArray()[j - self.first] = 1.0
            A.Mult(e, col)
            dense[:, j] = np.concatenate(comm.allgather(col.GetDataArray().copy()))
        #: The inverse of the whole matrix, on every rank.
        self.inverse = np.linalg.inv(dense) if total else dense

    def SetOperator(self, op: Any) -> None:
        """Nothing: the inverse is made for one matrix (MFEM's interface)."""

    def Mult(self, x: Any, y: Any) -> None:
        """y = A^-1 x (MFEM's interface). Collective."""
        full = np.concatenate(self.comm.allgather(np.asarray(x.GetDataArray()).copy()))
        y.GetDataArray()[:] = (self.inverse @ full)[self.first:self.first + self.n]
