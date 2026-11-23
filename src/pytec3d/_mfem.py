"""PyMFEM (parallel) and MPI, imported in one place."""

from __future__ import annotations

from mpi4py import MPI  # noqa: F401  (MPI must be initialised before mfem.par)

import mfem.par as mfem  # noqa: E402



#: the integer type of hypre's global indices (HYPRE_BigInt: this hypre is built without 64-bit integers)
HYPRE_INT = "int32"


def hypre_csr(comm, row_ptr, cols, data, n_cols: int):
    """A distributed hypre matrix from this rank's rows in CSR (@p row_ptr, global column indices @p cols, @p data),
    @p n_cols local columns (the column partition: the ranks' columns one after the other). Collective."""
    import numpy as np
    n = len(row_ptr) - 1
    first, cfirst = comm.scan(n) - n, comm.scan(n_cols) - n_cols
    A = mfem.HypreParMatrix(comm, n, comm.allreduce(n), comm.allreduce(n_cols),
                            [np.ascontiguousarray(row_ptr, dtype=np.int32), np.ascontiguousarray(cols, dtype=HYPRE_INT),
                             np.ascontiguousarray(data, dtype=float), np.array([first, first + n], dtype=HYPRE_INT),
                             np.array([cfirst, cfirst + n_cols], dtype=HYPRE_INT)])
    A._arrays = (row_ptr, cols, data)
    return A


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


def set_attributes(mesh, attributes) -> None:
    """Sets the attribute of every element of @p mesh (one int per element), then MFEM's attribute list
    (SetAttributes: collective on a ParMesh - every rank calls it). PyMFEM's attribute array is a copy: the elements
    whose attribute changes are set one by one (SetAttribute, ~0.4 us each)."""
    import numpy as np
    new = np.asarray(attributes, dtype=np.int32).reshape(-1)
    if new.size != mesh.GetNE():
        raise ValueError(f"set_attributes: {new.size} attributes for {mesh.GetNE()} elements")
    current = np.asarray(mesh.GetAttributeArray(), dtype=np.int32).reshape(-1) if new.size else new
    for e in np.nonzero(current != new)[0].tolist():
        mesh.SetAttribute(e, int(new[e]))
    mesh.SetAttributes()


__all__ = ["HYPRE_INT", "MPI", "attribute_marker", "hypre_csr", "int_array", "int_values", "mfem", "set_attributes"]
