"""Output fields at the quadrature points (pytec3d._outputs), from fields the spaces represent exactly."""

import numpy as np
import pytest
from fem_models import cartesian_model, h1_vector_potential, project

from pytec3d._coefficients import Coefficients
from pytec3d._forms import Forms
from pytec3d._outputs import Outputs
from pytec3d.formulations import AV

pytest.importorskip("numba")

MU0 = 4e-7 * np.pi
MUR = np.diag([1.0, 2.0, 4.0])


def _rotation_field(p):
    return np.array([-p[1], p[0], 0.0]) / 2.0   # curl = (0, 0, 1)


def _setup(dim, element_type, data, **kw):
    model = cartesian_model(dim, element_type, data=data, **kw)
    forms = Forms(model, Coefficients(model))
    return model, forms, Outputs(model._layout, forms.coefficients)


@pytest.mark.parametrize("element_type", ["H1", AV(dim=3)])   # nodal (test-only type), edge A
def test_flux_density_field_strength_and_electric_field(element_type):
    element_type = h1_vector_potential() if element_type == "H1" else element_type
    data = {"materials": {"1": {"mur": MUR.tolist()}, "2": {"mur": MUR.tolist(), "rho": 1e-7}}}
    model, forms, outputs = _setup(3, element_type, data)
    etype = model.element_type
    a = project(forms, {"A": _rotation_field})
    zero = model._layout.vector()
    q = outputs.quadrature
    B = outputs.field(etype, "B", tuple(model._regions), (a, zero, zero))
    assert np.allclose(B, [0.0, 0.0, 1.0])
    air = tuple(r for r in model._regions if r.domain == "NON_CONDUCTING")
    H = outputs.field(etype, "H", air, (a, zero, zero))
    in_air = np.isin(model._attributes[q.element], [r.attribute for r in air])
    assert np.allclose(H[in_air], [0.0, 0.0, 1.0 / (MU0 * MUR[2, 2])]) and np.allclose(H[~in_air], 0.0)
    # E = -dt(A) - grad(V) in the conductor: the rate of A is the rotation field, V = 0
    E = outputs.field(etype, "E", tuple(model._regions), (zero, a, zero))
    conductor = ~in_air
    expected = -np.array([_rotation_field(p) for p in q.coordinates[conductor]]).reshape(-1, 3)
    assert np.allclose(E[conductor], expected) and np.allclose(E[in_air], 0.0)


def test_axisymmetric_flux_density_and_coefficient_terms():
    """A_z = r (order 2): B = (0, -dA_z/dr - A_z / r, 0) = (0, -2, 0); Jt = Js in a stranded conductor."""
    data = {"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0}}}
    model, forms, outputs = _setup(2, AV(dim=2, axisymmetric=True), data, order=2,
                                   domains=("NON_CONDUCTING", "STRANDED_CONDUCTOR"))
    etype = model.element_type
    u = project(forms, {"A": lambda p: np.array([0.0, 0.0, p[0]])})
    zero = model._layout.vector()
    assert np.allclose(outputs.field(etype, "B", tuple(model._regions), (u, zero, zero)), [0.0, -2.0, 0.0])
    js = model.array("Js")
    js[:] = np.arange(js.size, dtype=float).reshape(js.shape)
    forms.coefficients.update()
    jt = outputs.field(etype, "Jt", tuple(model._regions), (u, zero, zero))
    q = outputs.quadrature
    conductor = np.isin(model._attributes[q.element], [r.attribute for r in model._regions
                                                     if r.domain == "STRANDED_CONDUCTOR"])
    assert np.allclose(jt[conductor], js[q.element[conductor]]) and np.allclose(jt[~conductor], 0.0)


@pytest.mark.parametrize("vertices", [None, lambda x: x + 0.1 * x[:, [1, 2, 0]] ** 2])
def test_projection_recovers_its_space(vertices):
    """The element-wise L2 projection of the point values of a field of the projection's space gives back its DOFs:
    affine elements (a cube) and curved ones (distorted vertices: per-element masses)."""
    from pytec3d._coefficients import Coefficients
    from pytec3d._mfem import mfem
    from pytec3d._outputs import Projection
    model = cartesian_model(3, AV(dim=3), order=2, domains=("NON_CONDUCTING",) * 2,
                            data={"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0}}}, vertices=vertices)
    coefficients = Coefficients(model)
    projection = Projection(model, coefficients)
    gf = mfem.ParGridFunction(projection.l2)
    rng = np.random.default_rng(3)
    gf.GetDataArray()[:] = rng.standard_normal(gf.Size())
    qf = mfem.QuadratureFunction(coefficients.quadrature.space, 1)
    mfem.GridFunctionCoefficient(gf).Project(qf)
    dofs = projection.project(np.asarray(qf.GetDataArray()).reshape(-1, 1))
    assert np.allclose(dofs[0], gf.GetDataArray(), atol=1e-10)
