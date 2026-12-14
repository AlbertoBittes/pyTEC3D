"""PyMFEM (parallel) and MPI, imported in one place, and MFEM data as NumPy arrays. Internal.

MPI (mpi4py) is imported before ``mfem.par``, so that it is initialised first. ``CSR``: MFEM's tables (``Table``) as
compressed sparse rows of NumPy arrays (no Python loop over entities); :func:`attribute_marker`; :func:`true_dofs`;
:func:`rebalance`; :func:`owned`.
"""

from __future__ import annotations

import ctypes
import importlib
import os
import sys
from typing import Any

import numpy as np

if sys.platform == "win32":
    # One hypre thread per MPI rank: MSYS2's hypre is built with OpenMP (conda-forge's on Linux is not), and the sparse
    # add of hypre < 3.0 writes out of bounds when a rank has fewer nonzero rows than threads. libgomp reads the
    # variable when it is loaded, from the C environ, which Windows makes at the first getenv only (else ignored).
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    ctypes.CDLL("ucrtbase").getenv(b"OMP_NUM_THREADS")

from mpi4py import MPI  # noqa: F401  # isort: skip  (re-exported; initialised before mfem.par)

import mfem.par as mfem  # isort: skip

if sys.platform == "win32":   # (for this thread whatever the variable, or libgomp loaded before)
    hypre = ctypes.CDLL(os.path.join(importlib.import_module("mfem._par").__path__[0], "libHYPRE.dll"))
    hypre.hypre_SetNumThreads(1)


def owned(M: Any) -> Any:
    """A matrix PyMFEM returns from a C++ function that made it new, but does not own - ParAdd, EliminateRowsCols,
    EliminateCols, HypreParMatrixFromBlocks: freed with its Python object from here on (else never)."""
    M.thisown = True
    return M


class CSR:
    """Rows of entries (vertices, DOFs) in compressed sparse row format."""

    def __init__(self, indptr: np.ndarray, indices: np.ndarray) -> None:
        """Create the rows.

        Args:
            indptr: Shape (n + 1,): the first entry of each row, then the number of entries.
            indices: The entries, row after row.
        """
        #: Shape (n + 1,): the first entry of each row, then the number of entries.
        self.indptr = np.asarray(indptr, dtype=np.int64)
        #: The entries, row after row.
        self.indices = np.asarray(indices, dtype=np.int64)
        #: The number of rows.
        self.n = len(self.indptr) - 1
        #: The number of entries of each row.
        self.sizes = np.diff(self.indptr)
        #: The row of each entry.
        self.rows = np.repeat(np.arange(self.n), self.sizes)

    @classmethod
    def of_table(cls, table: Any) -> CSR:
        """The rows of an MFEM Table (a copy; MFEM's orientation encoding of the entries removed).

        Args:
            table: The mfem.Table.

        Returns:
            Its rows.
        """
        n = table.Size()
        indptr = cls._ints(table.GetI(), n + 1)
        indices = cls._ints(table.GetJ(), int(indptr[-1]) if n else 0)
        return cls(indptr, np.where(indices >= 0, indices, -1 - indices))

    @classmethod
    def of_pairs(cls, rows: np.ndarray, entries: np.ndarray, n: int) -> CSR:
        """The rows of (row, entry) pairs.

        Args:
            rows: The row of each pair.
            entries: The entry of each pair.
            n: The number of rows.

        Returns:
            The rows, their entries in the order of the pairs.
        """
        order = np.argsort(rows, kind="stable")
        counts = np.bincount(rows, minlength=n) if len(rows) else np.zeros(n, dtype=np.int64)
        return cls(np.concatenate([[0], np.cumsum(counts)]), np.asarray(entries)[order])

    @staticmethod
    def ranges(starts: np.ndarray, lengths: np.ndarray) -> np.ndarray:
        """The concatenation of the ranges range(s, s + l).

        Args:
            starts: The start of each range.
            lengths: The length of each range.

        Returns:
            The concatenated ranges (int64).
        """
        lengths = np.asarray(lengths, dtype=np.int64)
        total = int(lengths.sum())
        if total == 0:
            return np.zeros(0, dtype=np.int64)
        offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]])
        return np.repeat(np.asarray(starts, dtype=np.int64) - offsets, lengths) + np.arange(total)

    def entries(self, rows_mask: np.ndarray) -> np.ndarray:
        """The entries of the selected rows, with repetitions.

        Args:
            rows_mask: Mask of the rows.

        Returns:
            Their entries.
        """
        return self.indices[np.asarray(rows_mask, dtype=bool)[self.rows]]

    def all(self, entry_mask: np.ndarray) -> np.ndarray:
        """The rows all of whose entries (at least one) are selected."""
        count = np.bincount(self.rows, weights=np.asarray(entry_mask, dtype=float)[self.indices], minlength=self.n)
        return (self.sizes > 0) & (count == self.sizes)

    def any(self, entry_mask: np.ndarray) -> np.ndarray:
        """The rows with a selected entry."""
        return np.bincount(self.rows, weights=np.asarray(entry_mask, dtype=float)[self.indices], minlength=self.n) > 0

    @staticmethod
    def _ints(ptr: Any, n: int) -> np.ndarray:
        """A copy of n ints at a SWIG pointer (int *), as int64."""
        if n <= 0:
            return np.zeros(0, dtype=np.int64)
        return np.ctypeslib.as_array((ctypes.c_int * n).from_address(int(ptr))).astype(np.int64)


def attribute_marker(attributes: Any, n: int) -> mfem.intArray:
    """The marker (size n) of some attributes: 1 for each of them in 1..n, 0 for the others."""
    return mfem.intArray(np.isin(np.arange(1, n + 1), np.asarray(attributes)).astype(int).tolist())


def true_dofs(fes: Any, elements: np.ndarray) -> np.ndarray:
    """The true DOFs of a parallel space (one component) on some local elements (a mask): those of MFEM's element DOF
    tables, over the ranks (summed on their owners by the prolongation's transpose, in magnitude: at hanging
    nodes its entries have both signs). Collective.

    Returns:
        One boolean per local true DOF.
    """
    x = np.zeros(fes.GetVSize())
    x[CSR.of_table(fes.GetElementToDofTable()).entries(elements)] = 1.0
    t = mfem.Vector(fes.GetTrueVSize())
    fes.Dof_TrueDof_Matrix().AbsMultTranspose(mfem.Vector(x), t)
    return np.asarray(t.GetDataArray()) > 0.0


def rebalance(mesh: Any, gridfunctions: Any) -> None:
    """Rebalance a distributed non-conforming mesh and carry grid functions (one component) and their spaces to it: the
    DOF values of each element moved with it, as an order-0 field. (MFEM 4.10's own transfer is wrong for edge and
    face elements: their DOF numbers are sent with the orientation's encoding.) Collective."""
    def of_elements(fes: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:   # (place by element, DOF, orientation)
        table = fes.GetElementToDofTable()
        starts = CSR._ints(table.GetI(), table.Size() + 1)
        dofs = CSR._ints(table.GetJ(), int(starts[-1]))
        place = np.arange(len(dofs)) + np.repeat(width * np.arange(table.Size()) - starts[:-1], np.diff(starts))
        return place, np.where(dofs < 0, -1 - dofs, dofs), np.where(dofs < 0, -1.0, 1.0)

    def transform(fes: Any, values: Any, inverse: bool) -> None:
        """Order-2 edge elements with triangular faces: their values on the faces by MFEM's transformation."""
        if not fes.FEColl().Name().startswith("ND") or fes.FEColl().GetOrder() < 2:
            return
        rows = values.GetDataArray().reshape(-1, width)
        for e in range(mesh.GetNE()):
            if (t := fes.GetElementDofTransformation(e)) is not None:
                v = mfem.Vector(rows[e, :t.Size()].copy())
                (t.InvTransformPrimal if inverse else t.TransformPrimal)(v)
                rows[e, :t.Size()] = v.GetDataArray()

    width = mesh.GetComm().allreduce(max(int(CSR.of_table(gf.ParFESpace().GetElementToDofTable()).sizes.max(initial=1))
                                         for gf in gridfunctions), op=MPI.MAX)
    fec = mfem.L2_FECollection(0, mesh.Dimension())
    l2 = mfem.ParFiniteElementSpace(mesh, fec, width, mfem.Ordering.byVDIM)
    moved = [mfem.ParGridFunction(l2) for _ in gridfunctions]
    for gf, values in zip(gridfunctions, moved, strict=True):
        values.Assign(0.0)
        place, dofs, sign = of_elements(gf.ParFESpace())
        values.GetDataArray()[place] = sign * gf.GetDataArray()[dofs]
        transform(gf.ParFESpace(), values, True)
    mesh.Rebalance()
    l2.Update()
    for gf, values in zip(gridfunctions, moved, strict=True):
        values.Update()
        gf.ParFESpace().Update(False)
        gf.Update()
        gf.Assign(0.0)
        transform(gf.ParFESpace(), values, False)
        place, dofs, sign = of_elements(gf.ParFESpace())
        gf.GetDataArray()[dofs] = sign * values.GetDataArray()[place]
