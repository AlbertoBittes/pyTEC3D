"""PyMFEM (parallel) and MPI, imported in one place."""

from __future__ import annotations

from mpi4py import MPI  # noqa: F401  (MPI must be initialised before mfem.par)

import mfem.par as mfem  # noqa: E402



#: the integer type of hypre's global indices (HYPRE_BigInt: this hypre is built without 64-bit integers)
HYPRE_INT = "int32"


def int_array(values) -> "mfem.intArray":
    """An mfem.intArray of integer values, filled through its zero-copy view (no Python list)."""
    import numpy as np
    v = np.asarray(values).reshape(-1)
    out = mfem.intArray(int(v.size))
    if v.size:
        out.GetDataArray()[:] = v
    return out


def attribute_marker(attributes, n: int) -> "mfem.intArray":
    """The marker (1 / 0 per attribute 1..n) of a collection of attribute numbers."""
    import numpy as np
    m = np.zeros(n, dtype=np.int32)
    a = np.asarray(list(attributes) if not hasattr(attributes, "__array__") else attributes, dtype=np.int64).reshape(-1)
    a = a[(a >= 1) & (a <= n)]
    m[a - 1] = 1
    return int_array(m)


def int_values(a) -> "np.ndarray":
    """A NumPy copy of an mfem.intArray (from its zero-copy view)."""
    import numpy as np
    return np.array(a.GetDataArray(), dtype=np.int64) if a.Size() else np.zeros(0, dtype=np.int64)


def ext():
    """The compiled extension (python/ext/mfem_ext.cpp)."""
    try:
        from pytec3d import _mfem_ext as module
    except ImportError:
        import _mfem_ext as module  # development build outside the package
    return module


__all__ = ["HYPRE_INT", "MPI", "attribute_marker", "ext", "int_array", "int_values", "mfem"]
