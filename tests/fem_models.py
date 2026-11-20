"""Small MFEM models for the tests of pytec3d.fem (the compiled extension is needed to set the element attributes)."""

import numpy as np
import pytest

pytest.importorskip("mfem.par")
pytest.importorskip("mpi4py")
from pytec3d.fem._mfem import MPI, ext, mfem  # noqa: E402
from pytec3d.fem.model import Model  # noqa: E402

try:
    ext()
except ImportError:
    pytest.skip("the compiled extension _mfem_ext is not importable", allow_module_level=True)


def cartesian_model(dim, element_type, orders=(1, 1), domains=("NON_CONDUCTING", "SOLID_CONDUCTOR"), data=None,
                    rotations=None, n=2, periodic=None):
    """n x n (x n) cells of the unit square (cube): TYPE 2 (the second domain) on the elements with x < 0.5, TYPE 1
    elsewhere; MATERIAL and CONSTANT = TYPE. @p rotations: a function of the element centres -> (ne, 3, 3) element
    rotations. @p periodic(serial mesh) -> serial mesh: a periodic identification (periodic.py). Boundary attributes
    (MFEM's Cartesian meshes): 2D 1 y = 0, 2 x = 1, 3 y = 1, 4 x = 0; 3D 1 z = 0, 2 y = 0, 3 x = 1, 4 y = 1, 5 x = 0,
    6 z = 1."""
    if dim == 3:
        serial = mfem.Mesh.MakeCartesian3D(n, n, n, mfem.Element.HEXAHEDRON, 1.0, 1.0, 1.0)
    else:
        serial = mfem.Mesh.MakeCartesian2D(n, n, mfem.Element.QUADRILATERAL, True, 1.0, 1.0)
    if periodic is not None:
        serial = periodic(serial)
    mesh = mfem.ParMesh(MPI.COMM_WORLD, serial)
    ne = mesh.GetNE()
    centres = element_centres(mesh)
    types = np.where(centres[:, 0] < 0.5, 2, 1)
    ids = {"TYPE": types, "MATERIAL": types, "CONSTANT": types, "COORDINATE_SYSTEM": np.zeros(ne, dtype=int)}
    rows = {str(k + 1): {"element_type": element_type, "domain": d, "order": p}
            for k, (d, p) in enumerate(zip(domains, orders))}
    return Model(mesh, ids, {"element_types": rows, **(data or {})},
                 element_rotations=None if rotations is None else rotations(centres))


def element_centres(mesh):
    """The centres of the local elements of a mesh (element transformations: right on periodic meshes too)."""
    out = np.zeros((mesh.GetNE(), 3))
    c = mfem.Vector(mesh.SpaceDimension())
    for e in range(mesh.GetNE()):
        mesh.GetElementCenter(e, c)
        out[e, : mesh.SpaceDimension()] = c.GetDataArray()
    return out


class _Scalar(mfem.PyCoefficient):
    def __init__(self, f):
        super().__init__()
        self.f = f

    def EvalValue(self, x):
        return self.f(np.asarray(x))


class _Vector(mfem.VectorPyCoefficient):
    def __init__(self, f, dim):
        super().__init__(dim)
        self.f = f

    def EvalValue(self, x):
        return self.f(np.asarray(x))


def project(forms, fields):
    """The true DOF block vector of the given fields: name -> function of x (a 3-vector for vector fields; H1
    components take their entry)."""
    x = forms.layout.vector()
    data = x.GetDataArray()
    dim = forms.dim
    for b in forms.layout.blocks:
        f = fields.get(b.field.name)
        if f is None:
            continue
        gf = mfem.ParGridFunction(b.fes)
        if b.field.fec in ("ND", "RT"):
            gf.ProjectCoefficient(_Vector(lambda p, f=f: f(p)[:dim], dim))
        else:
            k = "xyz".index(b.component) if b.component else None
            gf.ProjectCoefficient(_Scalar(lambda p, f=f, k=k: f(p) if k is None else f(p)[k]))
        data[b.offset:b.offset + b.size] = gf.GetTrueDofs().GetDataArray()
    return x


def true_dot(a, b):
    return MPI.COMM_WORLD.allreduce(float(np.dot(a.GetDataArray(), b.GetDataArray())))


def form_value(A, x, y):
    """y^T A x (global)."""
    Ax = mfem.Vector(A.Height())
    A.Mult(x, Ax)
    return true_dot(y, Ax)
