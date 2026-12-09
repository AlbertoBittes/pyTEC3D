"""The coefficients of the kernels (pytec3d._coefficients): levels, rotations, MFEM coefficients."""

import numpy as np
import pytest
from fem_models import cartesian_model

from pytec3d import _library
from pytec3d._coefficients import Coefficients
from pytec3d._mfem import mfem
from pytec3d.errors import ModelError
from pytec3d.formulations import AV

pytest.importorskip("numba")

MU0 = 4e-7 * np.pi
MUR = np.diag([1.0, 2.0, 4.0])
RHO = np.array([[1.0, 0.2, 0.0], [0.2, 2.0, 0.1], [0.0, 0.1, 3.0]]) * 1e-7
DATA = {"materials": {"1": {"mur": MUR.tolist()}, "2": {"mur": MUR.tolist(), "rho": RHO.tolist()}}}


def _rz(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


#: a cylindrical frame about the z axis through (-1, -1): its rotation varies with the element centre
CYLINDER = {"type": "z_axis_cylindrical", "origin": [-1.0, -1.0, 0.0]}


def _setup(frame=None, element_type=AV(dim=3),  # noqa: B008 (a frozen value)
           domains=("NON_CONDUCTING", "SOLID_CONDUCTOR"), data=DATA):
    model = cartesian_model(3, element_type, domains=domains, data=data, frame=frame)
    return model, Coefficients(model), _library.Library.element_type(element_type)


def _local(model, regions):
    """The local elements of the regions (a rank may have none)."""
    return np.nonzero(np.isin(model._attributes, [r.attribute for r in regions]))[0]


def _at(model, coeffs, coeff, e, k, shape):
    """An MFEM coefficient at the k-th point of the rule of local element e."""
    geom = model.mesh.GetElementGeometry(e)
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
    """A Cartesian frame (one rotation): region values, the properties rotated before the expressions."""
    R = _rz(0.3)
    model, coeffs, etype = _setup(frame={"type": "cartesian", "matrix": R.tolist()})
    solid = [r for r in model._regions if r.domain == "SOLID_CONDUCTOR"]
    nu = coeffs.value(etype, "nu", model._regions)
    assert nu.level == "region"
    nu_global = R @ np.linalg.inv(MU0 * MUR) @ R.T
    for r in model._regions:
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
    """A cylindrical frame: one rotation per element, at its centre (the element values on its points)."""
    from pytec3d.coordinate_system import CoordinateSystem
    model, coeffs, etype = _setup(frame=CYLINDER)
    nu = coeffs.value(etype, "nu", model._regions)
    assert nu.level == "point"
    q = coeffs.quadrature
    centres = model._spaces.element_centres()
    R = CoordinateSystem.from_dict(CYLINDER).local_to_global_matrices(centres)[q.element]
    expected = np.einsum("nij,jk,nlk->nil", R, np.linalg.inv(MU0 * MUR), R)
    assert np.allclose(nu.points, expected)
    c = coeffs.mfem(nu)
    e = model.mesh.GetNE() - 1
    assert np.allclose(_at(model, coeffs, c, e, 2, (3, 3)), expected[q.offsets[e] + 2])
    # the coordinates of the points
    xm = coeffs.value(etype, "x * mu0", model._regions)
    assert xm.level == "point" and np.allclose(xm.points, q.coordinates[:, 0] * MU0)
    assert np.isclose(_at(model, coeffs, coeffs.mfem(xm), e, 1, ()), q.coordinates[q.offsets[e] + 1, 0] * MU0)


def test_frames_of_element_selections():
    """One material in two frames (the legs and a corner of a square coil): a Cartesian system on the elements at
    y < 0.5, a cylindrical one on the others - one rotation per element; the other material stays global (a region
    value). Frames are analysis data: set before loading, refused after, not model data."""
    from pytec3d import selection as sel
    from pytec3d.coordinate_system import CoordinateSystem
    from pytec3d.model import Model
    model = cartesian_model(3, domains=("NON_CONDUCTING", "SOLID_CONDUCTOR"), data=DATA)
    turned = {"type": "cartesian", "angles": [30.0, 0.0, 0.0]}
    sel.select_attribute(model, 2)
    sel.select_position(model, 1, (0.0, 0.5), mode="r")
    sel.set_coordinate_system(model, turned)
    sel.select_attribute(model, 2)
    sel.select_position(model, 1, (0.5, 1.0), mode="r")
    sel.set_coordinate_system(model, CYLINDER)
    model._load(AV(dim=3), 1, 1.0)
    coeffs = Coefficients(model)
    etype = _library.Library.element_type(AV(dim=3))
    solid = [r for r in model._regions if r.domain == "SOLID_CONDUCTOR"]
    air = [r for r in model._regions if r.domain == "NON_CONDUCTING"]
    assert coeffs.value(etype, "nu", air).level == "region"
    nu = coeffs.value(etype, "nu", solid)
    assert nu.level == "point"
    q = coeffs.quadrature
    centres = model._spaces.element_centres()
    R = np.tile(np.eye(3), (model.mesh.GetNE(), 1, 1))
    low = (model.materials == 2) & (centres[:, 1] < 0.5)
    high = (model.materials == 2) & (centres[:, 1] > 0.5)
    R[low] = CoordinateSystem.from_dict(turned).local_to_global_cart
    R[high] = CoordinateSystem.from_dict(CYLINDER).local_to_global_matrices(centres[high])
    inside = model.materials[q.element] == 2
    expected = np.einsum("nij,jk,nlk->nil", R, np.linalg.inv(MU0 * MUR), R)[q.element]
    assert np.allclose(nu.points[inside], expected[inside])
    with pytest.raises(ModelError, match="fixed once the model is loaded"):
        sel.set_coordinate_system(model, CYLINDER)
    with pytest.raises(ModelError, match="orientation"):
        Model.check_data({"materials": {}, "coordinate_systems": {"1": CYLINDER}})
    with pytest.raises(ModelError, match="orientation"):
        Model.check_data({"materials": {"1": {"coordinate_system": 1}}})


def test_frames_follow_the_refinement():
    model = cartesian_model(3, AV(dim=3), data=DATA, frame=CYLINDER)
    model.refine(nonconforming=False)
    assert model._frames.size == model.mesh.GetNE() and np.all(model._frames == 1)


def test_numbers_in_a_curvilinear_frame():
    """The scalar properties of a material in a cylindrical frame: region values (numbers do not rotate)."""
    coil = {"mur": MUR.tolist(), "cross_section": 0.5, "turns": 10.0, "resistance": 2.0, "symmetry": 1.0,
            "T": [0.0, 1.0, 0.0]}
    data = {"materials": {"1": {"mur": MUR.tolist()}, "2": coil}}
    model, coeffs, etype = _setup(frame=CYLINDER, domains=("NON_CONDUCTING", "STRANDED_COIL"), data=data)
    regions = [r for r in model._regions if r.domain == "STRANDED_COIL"]
    density = coeffs.value(etype, "turns / (cross_section * resistance)", regions)
    assert density.level == "region"
    assert all(np.isclose(v, 10.0) for v in density.region_values.values())


def test_element_loads_follow_the_model_arrays():
    model, coeffs, etype = _setup(domains=("NON_CONDUCTING", "STRANDED_CONDUCTOR"))
    conductor = [r for r in model._regions if r.domain == "STRANDED_CONDUCTOR"]
    js = coeffs.value(etype, "Js", conductor)
    c = coeffs.mfem(js)
    loads = model.array("Js")
    loads[:] = np.arange(loads.size, dtype=float).reshape(loads.shape)
    coeffs.update()
    q = coeffs.quadrature
    inside = np.isin(model._attributes[q.element], [r.attribute for r in conductor])
    assert np.allclose(js.points[inside], loads[q.element[inside]])
    assert np.allclose(js.points[~inside], 0.0)
    for e in _local(model, conductor)[-1:]:
        assert np.allclose(_at(model, coeffs, c, int(e), 0, (3,)), loads[e])


def test_element_loads_in_the_material_frame():
    """An azimuthal coil current given in cylindrical components ([0, J, 0]): the global J e_phi of each element, at its
    centre, re-rotated at every update."""
    from pytec3d.coordinate_system import CoordinateSystem
    model, coeffs, etype = _setup(frame=CYLINDER, domains=("NON_CONDUCTING", "STRANDED_CONDUCTOR"))
    conductor = [r for r in model._regions if r.domain == "STRANDED_CONDUCTOR"]
    js = coeffs.value(etype, "Js", conductor)
    loads = model.array("Js")
    loads[:] = [0.0, 2.0, 0.0]
    coeffs.update()
    q = coeffs.quadrature
    inside = np.isin(model._attributes[q.element], [r.attribute for r in conductor])
    R = CoordinateSystem.from_dict(CYLINDER).local_to_global_matrices(model._spaces.element_centres())
    assert np.allclose(js.points[inside], 2.0 * R[q.element[inside], :, 1])   # 2 e_phi at the element centre
    loads[:] = [0.0, 0.0, 3.0]                                               # a later step: along the axis
    coeffs.update()
    assert np.allclose(js.points[inside], [0.0, 0.0, 3.0])


def test_overrides_replace_an_expression_on_their_regions():
    model, coeffs, etype = _setup()
    solid = [r for r in model._regions if r.domain == "SOLID_CONDUCTOR"]
    law = np.zeros((coeffs.quadrature.size, 3, 3))
    law[:] = 5.0 * np.eye(3)
    coeffs.set_override("nu", law, solid)
    nu_t = coeffs.value(etype, "nu_t", model._regions)   # nu_t = nu: the law's value in the conductor only
    q = coeffs.quadrature
    in_solid = np.isin(model._attributes[q.element], [r.attribute for r in solid])
    assert nu_t.level == "point"
    assert np.allclose(nu_t.points[in_solid], 5.0 * np.eye(3))
    assert np.allclose(nu_t.points[~in_solid], np.linalg.inv(MU0 * MUR))


def test_undefined_parameter():
    model, coeffs, etype = _setup(data={"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0}}})
    with pytest.raises(ModelError, match="'rho' is undefined"):
        coeffs.value(etype, "sigma", [r for r in model._regions if r.domain == "SOLID_CONDUCTOR"])
