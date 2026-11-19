"""PyMFEM (parallel) and MPI, imported in one place."""

from __future__ import annotations

from mpi4py import MPI  # noqa: F401  (MPI must be initialised before mfem.par)

import mfem.par as mfem  # noqa: E402



def ext():
    """The compiled extension (python/ext/mfem_ext.cpp)."""
    try:
        from pytec3d import _mfem_ext as module
    except ImportError:
        import _mfem_ext as module  # development build outside the package
    return module


__all__ = ["MPI", "ext", "mfem"]
