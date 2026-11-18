"""PyMFEM (parallel) and MPI, imported in one place."""

from __future__ import annotations

from mpi4py import MPI  # noqa: F401  (MPI must be initialised before mfem.par)

import mfem.par as mfem  # noqa: E402

__all__ = ["MPI", "mfem"]
