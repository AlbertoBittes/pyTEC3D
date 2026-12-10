"""PyMFEM (parallel) and MPI, imported in one place, and MFEM data as NumPy arrays. Internal.

MPI (mpi4py) is imported before ``mfem.par``, so that it is initialised first. ``CSR``: MFEM's tables (``Table``) as
compressed sparse rows of NumPy arrays (no Python loop over entities); :func:`attribute_marker`; :func:`true_dofs`.
"""

from __future__ import annotations

import ctypes
import os
import sys
from typing import Any

import numpy as np

if sys.platform == "win32":
    # MSYS2's hypre is built with OpenMP (conda-forge's on Linux is not), and its sparse add and product read out of
    # bounds when a rank has fewer nonzero rows than threads: one thread per MPI rank, unless the user sets it. Before
    # mfem.par, whose DLLs read the variable when they are loaded.
    os.environ.setdefault("OMP_NUM_THREADS", "1")

from mpi4py import MPI  # noqa: F401  # isort: skip  (re-exported; initialised before mfem.par)

import mfem.par as mfem  # isort: skip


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
    tables, over the ranks (summed on their owners by the prolongation's transpose). Collective.

    Returns:
        One boolean per local true DOF.
    """
    x = np.zeros(fes.GetVSize())
    x[CSR.of_table(fes.GetElementToDofTable()).entries(elements)] = 1.0
    t = mfem.Vector(fes.GetTrueVSize())
    fes.GetProlongationMatrix().MultTranspose(mfem.Vector(x), t)
    return np.asarray(t.GetDataArray()) > 0.0
