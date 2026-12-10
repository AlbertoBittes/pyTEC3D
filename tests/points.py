"""Test helpers: a grid function at a point over the ranks (MFEM's FindPoints), norms over the ranks."""

import numpy as np

from pytec3d._mfem import MPI, mfem

MU0 = 4e-7 * np.pi


def at(gf, point, kind="value"):
    """A grid function at a point: ``"value"`` (scalar or vector), ``"curl"`` or ``"gradient"``; the first rank that
    holds the point gives it. Collective."""
    mesh = gf.ParFESpace().GetParMesh()
    _, ids, ips = mesh.FindPoints(np.array([point], dtype=float), False)
    value = None
    if ids[0] >= 0:
        T = mesh.GetElementTransformation(ids[0])
        T.SetIntPoint(ips[0])
        if kind == "value" and gf.VectorDim() == 1:
            value = gf.GetValue(T, ips[0])
        else:
            v = mfem.Vector()
            {"value": lambda: gf.GetVectorValue(T, ips[0], v), "curl": lambda: gf.GetCurl(T, v),
             "gradient": lambda: gf.GetGradient(T, v)}[kind]()
            value = v.GetDataArray().copy()
    return next(v for v in MPI.COMM_WORLD.allgather(value) if v is not None)


def norm(a):
    """The 2-norm of distributed arrays (grid functions or NumPy arrays)."""
    a = np.asarray(a.GetDataArray() if hasattr(a, "GetDataArray") else a)
    return float(np.sqrt(MPI.COMM_WORLD.allreduce(float(a @ a))))
