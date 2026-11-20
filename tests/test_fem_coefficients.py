"""The coefficients of the kernels (pytec3d.fem.coefficients): levels, rotations, MFEM coefficients."""

import numpy as np
import pytest
from fem_models import cartesian_model

from pytec3d.fem import library
from pytec3d.fem._mfem import mfem
from pytec3d.fem.coefficients import Coefficients
from pytec3d.fem.model import ModelError

pytest.importorskip("numba")

MU0 = 4e-7 * np.pi
MUR = np.diag([1.0, 2.0, 4.0])
RHO = np.array([[1.0, 0.2, 0.0], [0.2, 2.0, 0.1], [0.0, 0.1, 3.0]]) * 1e-7
DATA = {"materials": {"1": {"mur": MUR.tolist()}, "2": {"mur": MUR.tolist(), "rho": RHO.tolist()}}}


def _rz(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _setup(rotations=None, element_type=6, domains=("NON_CONDUCTING", "SOLID_CONDUCTOR"), data=DATA):
    model = cartesian_model(3, element_type, domains=domains, data=data, rotations=rotations)
    return model, Coefficients(model), library.element_type(element_type)


def _local(model, regions):
    """The local elements of the regions (a rank may have none)."""
    return np.nonzero(np.isin(model.attributes, [r.attribute for r in regions]))[0]


def _at(model, coeffs, coeff, e, k, shape):
    """An MFEM coefficient at the k-th point of the rule of local element e."""
    geom = model.regions[model.attributes[e] - 1].geometry
    ip = coeffs.quadrature.rule(geom).IntPoint(k)
    T = model.mesh.GetElementTransformation(e)
    T.SetIntPoint(ip)
    if not shape:
        return coeff.Eval(T, ip)
    if len(shape) == 1:
        v = mfem.Vector(shape[0])
        coeff.Eval(v, T, ip)
        return np.array(v.GetDataArray())
    m = mfem.DenseMatrix(shape[0])
    coeff.Eval(m, T, ip)
    return np.array([[m[i, j] for j in range(shape[1])] for i in range(shape[0])])


def test_quadrature_matches_the_quadrature_space():
    model, coeffs, _ = _setup()
    q = coeffs.quadrature
    assert [q.space.Offset(e) for e in range(model.mesh.GetNE() + 1)] == q.offsets.tolist()
    assert q.coordinates.min() > 0.0 and q.coordinates.max() < 1.0


def test_region_values_rotate_parameters_before_the_expressions():
    R = _rz(0.3)
    model, coeffs, etype = _setup(rotations=lambda c: np.tile(R, (len(c), 1, 1)))
    solid = [r for r in model.regions if r.domain == "SOLID_CONDUCTOR"]
    nu = coeffs.value(etype, "nu", model.regions)
    assert nu.level == "region"
    nu_global = R @ np.linalg.inv(MU0 * MUR) @ R.T
    for r in model.regions:
        if len(_local(model, [r])):   # a region without local elements has no rotation on this rank
            assert np.allclose(nu.region_values[r.attribute], nu_global)
    # the global z column of the rotated conductivity, not the rotated local column
    sz = coeffs.value(etype, "sigma[:, 2]", solid)
    c = coeffs.mfem(nu)
    c2 = coeffs.mfem(nu, lambda a: a[:, :2, :2])
    if not len(_local(model, solid)):
        return
    assert np.allclose(sz.region_values[solid[0].attribute], (R @ np.linalg.inv(RHO) @ R.T)[:, 2])
    e = int(_local(model, solid)[0])
    assert np.allclose(_at(model, coeffs, c, e, 0, (3, 3)), nu_global)
    # a transform (the in-plane block of the tensor) on the region values
    assert np.allclose(_at(model, coeffs, c2, e, 0, (2, 2)), nu_global[:2, :2])


def test_varying_coordinate_systems_and_coordinates_are_point_values():
    model, coeffs, etype = _setup(rotations=lambda c: np.array([_rz(np.pi * y) for y in c[:, 1]]))
    nu = coeffs.value(etype, "nu", model.regions)
    assert nu.level == "point"
    q = coeffs.quadrature
    R = model.element_rotations[q.element]
    expected = np.einsum("nij,jk,nlk->nil", R, np.linalg.inv(MU0 * MUR), R)
    assert np.allclose(nu.points, expected)
    c = coeffs.mfem(nu)
    e = model.mesh.GetNE() - 1
    assert np.allclose(_at(model, coeffs, c, e, 2, (3, 3)), expected[q.offsets[e] + 2])
    # the coordinates of the points
    xm = coeffs.value(etype, "x * mu0", model.regions)
    assert xm.level == "point" and np.allclose(xm.points, q.coordinates[:, 0] * MU0)
    assert np.isclose(_at(model, coeffs, coeffs.mfem(xm), e, 1, ()), q.coordinates[q.offsets[e] + 1, 0] * MU0)


def test_element_loads_follow_the_model_arrays():
    model, coeffs, etype = _setup(domains=("NON_CONDUCTING", "STRANDED_CONDUCTOR"))
    conductor = [r for r in model.regions if r.domain == "STRANDED_CONDUCTOR"]
    js = coeffs.value(etype, "Js", conductor)
    c = coeffs.mfem(js)
    loads = model.array("elem", "Js")
    loads[:] = np.arange(loads.size, dtype=float).reshape(loads.shape)
    coeffs.update()
    q = coeffs.quadrature
    inside = np.isin(model.attributes[q.element], [r.attribute for r in conductor])
    assert np.allclose(js.points[inside], loads[q.element[inside]])
    assert np.allclose(js.points[~inside], 0.0)
    for e in _local(model, conductor)[-1:]:
        assert np.allclose(_at(model, coeffs, c, int(e), 0, (3,)), loads[e])


def test_overrides_replace_an_expression_on_their_regions():
    model, coeffs, etype = _setup()
    solid = [r for r in model.regions if r.domain == "SOLID_CONDUCTOR"]
    law = np.zeros((coeffs.quadrature.size, 3, 3))
    law[:] = 5.0 * np.eye(3)
    coeffs.set_override("nu", law, solid)
    nu_t = coeffs.value(etype, "nu_t", model.regions)   # nu_t = nu: the law's value in the conductor only
    q = coeffs.quadrature
    in_solid = np.isin(model.attributes[q.element], [r.attribute for r in solid])
    assert nu_t.level == "point"
    assert np.allclose(nu_t.points[in_solid], 5.0 * np.eye(3))
    assert np.allclose(nu_t.points[~in_solid], np.linalg.inv(MU0 * MUR))


def test_undefined_parameter():
    model, coeffs, etype = _setup(data={"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0}}})
    with pytest.raises(ModelError, match="'rho' is undefined"):
        coeffs.value(etype, "sigma", [r for r in model.regions if r.domain == "SOLID_CONDUCTOR"])
