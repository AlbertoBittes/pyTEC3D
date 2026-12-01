"""Small MFEM models for the tests of pytec3d."""

import copy

import numpy as np
import pytest

pytest.importorskip("mfem.par")
pytest.importorskip("mpi4py")
from pytec3d._mfem import MPI, mfem  # noqa: E402
from pytec3d.model import Model  # noqa: E402


def cartesian_model(dim, element_type=None, order=1, domains=("NON_CONDUCTING", "SOLID_CONDUCTOR"), data=None,
                    n=2, periodic=None, vertices=None, lz=1.0, frame=None, axis=None):
    """n x n (x n) cells of the unit square (cube): MATERIAL 2 (the second domain) on the elements with x < 0.5,
    MATERIAL 1 elsewhere (the domains added to the materials of @p data). Loaded with the formulation @p element_type
    (None: not loaded), @p order and the out-of-plane length @p lz. @p frame: a coordinate system
    (pytec3d.coordinate_system dict) given to every element (selection.set_coordinate_system). @p vertices(points
    (nv, dim)) -> points: maps the vertices of the serial mesh; @p periodic(model): periodic boundaries set on the
    model before it is loaded (periodic.PeriodicBoundary). Boundary attributes (MFEM's Cartesian meshes): 2D 1 y = 0,
    2 x = 1, 3 y = 1, 4 x = 0; 3D 1 z = 0, 2 y = 0, 3 x = 1, 4 y = 1, 5 x = 0, 6 z = 1."""
    if dim == 3:
        serial = mfem.Mesh.MakeCartesian3D(n, n, n, mfem.Element.HEXAHEDRON, 1.0, 1.0, 1.0)
    else:
        serial = mfem.Mesh.MakeCartesian2D(n, n, mfem.Element.QUADRILATERAL, True, 1.0, 1.0)
    if vertices is not None:
        x = np.asarray(serial.GetVertexArray(), dtype=float).reshape(serial.GetNV(), -1)[:, :dim]
        moved = mfem.Vector(np.ascontiguousarray((vertices(x) - x).T).reshape(-1))   # by nodes
        serial.MoveVertices(moved)
    mesh = serial   # a serial model, distributed when loaded
    centres = element_centres(mesh)
    data = copy.deepcopy(data or {})
    materials = data.setdefault("materials", {})
    for k, d in enumerate(domains):
        materials.setdefault(str(k + 1), {}).setdefault("domain", d)
    model = Model(mesh, data, materials=np.where(centres[:, 0] < 0.5, 2, 1))
    if periodic is not None:
        periodic(model)
    if frame is not None:
        from pytec3d import selection
        selection.select_all(model, "elem")
        selection.set_coordinate_system(model, frame)
    if element_type is not None:
        model._load(element_type, order, lz, axis=axis)
    return model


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


def fix(model, block, attributes, value):
    """Fix a field or block on boundary attributes (selection.set_boundary_condition); a function of one point (its
    coordinates) is vectorized here for the tests' point-wise exact solutions."""
    from pytec3d import selection as sel
    if callable(value):
        pointwise = value

        def value(points, f=pointwise):
            return np.array([f(p) for p in points])
    sel.set_boundary_condition(model, block, value, boundary=list(attributes))


def project(forms, fields):
    """The true DOF block vector of the given fields: name -> function of x (a 3-vector for vector fields; H1
    components take their entry: the cylindrical components r, phi, z of a 3D axisymmetric type the projections on
    e_r, e_phi and the axis of the formulation)."""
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
            axis = forms.model.loaded.axis if forms.model.element_type.axisymmetric and dim == 3 else None
            gf.ProjectCoefficient(_Scalar(lambda p, f=f, c=b.component, a=axis: _component(f(p), c, p, a)))
        data[b.offset:b.offset + b.size] = b.restrict(gf.GetTrueDofs())   # (a reduced field: its unknowns)
    return x


def _component(value, label, p, axis=None):
    if not label:
        return value
    if axis is not None:   # cylindrical components about the axis (origin, direction)
        origin, a = axis
        d = np.asarray(p, dtype=float) - origin
        radial = d - np.dot(d, a) * a
        e_r = radial / np.linalg.norm(radial)
        e = {"r": e_r, "phi": np.cross(a, e_r), "z": a}[label]
        return float(np.dot(value, e))
    return value["xyz".index(label)]


def true_dot(a, b):
    return MPI.COMM_WORLD.allreduce(float(np.dot(a.GetDataArray(), b.GetDataArray())))


def form_value(A, x, y):
    """y^T A x (global)."""
    Ax = mfem.Vector(A.Height())
    A.Mult(x, Ax)
    return true_dot(y, Ax)


def step(system, dt=None):
    """Solve a static step (dt None: at the current time) or a transient step of dt, by the system's time_step."""
    if dt is None:
        system.time_step.update(transient_effects=False, time=system.time)
    else:
        system.time_step.update(transient_effects=True, time=system.time + dt)
    return system.solve()
