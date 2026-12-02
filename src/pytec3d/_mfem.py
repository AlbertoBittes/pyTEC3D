"""PyMFEM (parallel) and MPI, imported in one place, and the conversions to MFEM types shared by the modules.
Internal to pyTEC3D.

MPI (mpi4py) is imported before ``mfem.par``, so that it is initialised first.
"""

from __future__ import annotations

import os
import sys
from typing import Any, ClassVar

import numpy as np

if sys.platform == "win32":
    # MSYS2's hypre is built with OpenMP (conda-forge's on Linux is not), and its sparse add and product read out of
    # bounds when a rank has fewer nonzero rows than threads: one thread per MPI rank, unless the user sets it. Before
    # mfem.par, whose DLLs read the variable when they are loaded.
    os.environ.setdefault("OMP_NUM_THREADS", "1")

from mpi4py import MPI  # noqa: F401  # isort: skip  (re-exported; initialised before mfem.par)

import mfem.par as mfem  # isort: skip


class MfemHelpers:
    """Conversions of NumPy arrays to MFEM types: never instantiated, its methods are class methods."""

    #: The integer type of hypre's global indices (HYPRE_BigInt: this hypre is built without 64-bit integers).
    _HYPRE_INT: ClassVar[str] = "int32"

    @classmethod
    def hypre_csr(cls, comm: Any, row_ptr: np.ndarray, cols: np.ndarray, data: np.ndarray,
                  n_cols: int) -> mfem.HypreParMatrix:
        """A distributed hypre matrix from this rank's rows in CSR format. Collective.

        The column partition is that of the rows: the ranks' columns one after the other.

        Args:
            comm: The MPI communicator of the matrix.
            row_ptr: Shape (n + 1,): the CSR row pointers of this rank's n rows.
            cols: The global column index of each entry.
            data: The value of each entry.
            n_cols: The number of columns owned by this rank.

        Returns:
            The matrix. It keeps a reference to the three arrays, which hypre uses without copying them.
        """
        n = len(row_ptr) - 1
        first, cfirst = comm.scan(n) - n, comm.scan(n_cols) - n_cols
        matrix = mfem.HypreParMatrix(
            comm, n, comm.allreduce(n), comm.allreduce(n_cols),
            [np.ascontiguousarray(row_ptr, dtype=np.int32), np.ascontiguousarray(cols, dtype=cls._HYPRE_INT),
             np.ascontiguousarray(data, dtype=float), np.array([first, first + n], dtype=cls._HYPRE_INT),
             np.array([cfirst, cfirst + n_cols], dtype=cls._HYPRE_INT)])
        matrix._arrays = (row_ptr, cols, data)
        return matrix

    @classmethod
    def injection(cls, comm: Any, n: int, lo: int, hi: int) -> mfem.HypreParMatrix:
        """The injection S of a range of the local rows of a distributed vector: S y puts y in rows lo..hi. Collective.

        Args:
            comm: The MPI communicator.
            n: The local size of the vector.
            lo: The first local row of the range.
            hi: The end of the range (excluded).

        Returns:
            S, of shape (n, hi - lo) locally: one unit entry per row of the range.
        """
        m = hi - lo
        m_first = comm.scan(m) - m
        rows = np.arange(n)
        inside = (rows >= lo) & (rows < hi)
        return cls.hypre_csr(comm, np.concatenate([[0], np.cumsum(inside)]), m_first + rows[inside] - lo,
                             np.ones(m), m)

    @classmethod
    def int_array(cls, values: Any) -> mfem.intArray:
        """An mfem.intArray of integer values, filled through its zero-copy view.

        Args:
            values: Array-like of integers, of any shape (flattened).

        Returns:
            The array, a copy of the values.
        """
        flat = np.asarray(values).reshape(-1)
        out = mfem.intArray(int(flat.size))
        if flat.size:
            out.GetDataArray()[:] = flat
        return out

    @classmethod
    def attribute_marker(cls, attributes: Any, n: int) -> mfem.intArray:
        """The marker of a set of (element or boundary) attributes: 1 for each one of them, 0 for the others.

        Args:
            attributes: Array-like of attribute numbers; those out of 1..n are ignored.
            n: The number of attributes of the mesh: the size of the marker.

        Returns:
            Shape (n,): the marker of attributes 1..n.
        """
        marker = np.zeros(n, dtype=np.int32)
        wanted = np.asarray(attributes, dtype=np.int64).reshape(-1)
        wanted = wanted[(wanted >= 1) & (wanted <= n)]
        marker[wanted - 1] = 1
        return cls.int_array(marker)
