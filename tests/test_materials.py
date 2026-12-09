"""Typed materials (pytec3d.materials): validation, the model data round trip, orientations as element frames, the
computed coil direction."""

import numpy as np
import pytest
from fem_models import cartesian_model

from pytec3d import _library, geometry
from pytec3d._coefficients import Coefficients
from pytec3d._mfem import MPI
from pytec3d.errors import ModelError
from pytec3d.formulations import AV
from pytec3d.materials import (
    Azimuthal,
    BHCurve,
    Coil,
    ComputedDirection,
    Conductor,
    CutLayer,
    Cylindrical,
    Law,
    Magnet,
    MagneticMaterial,
    Material,
    Rotation,
    TerminalConductor,
    Winding,
)
from pytec3d.periodic import Periodic
from pytec3d.system import LinearSystem

pytest.importorskip("numba")

MU0 = 4e-7 * np.pi
RHO = np.array([[1.0, 0.2, 0.0], [0.2, 2.0, 0.1], [0.0, 0.1, 3.0]]) * 1e-7


def test_materials_validate_and_round_trip():
    coil = Coil(turns=2000, cross_section=0.04, resistance=20.0, volume=0.1, symmetry=12,
                direction=Azimuthal(axis=(0, 1, 0)))
    iron = MagneticMaterial(mu_r=1000.0, bh=BHCurve([0.0, 100.0, 1e4], [0.0, 1.0, 1.8]))
    materials = [Material(), Material(mu_r=[1.0, 2.0, 3.0], orientation=Rotation.about(0.3)), iron,
                 Magnet(magnetization=[0.0, 0.0, 1e5]), Winding(), Conductor(rho=RHO, orientation=Cylindrical()),
                 TerminalConductor(rho=1e-7), coil, CutLayer(),
                 Conductor(rho=1.0, law=Law("power_law", {"J": [0.0, 1.0], "E": [0.0, 2.0]})),
                 Coil(turns=10, cross_section=1.0, resistance=1.0, direction=ComputedDirection(cut=3))]
    for m in materials:
        law = m.nonlinear_law()
        back = Material.from_data(m.to_data(), None if law is None else law.entries())
        assert type(back) is type(m) and back.to_data() == m.to_data()
    assert coil.to_data()["T"] == [0.0, 1.0, 0.0] and coil.to_data()["orientation"]["kind"] == "cylindrical"
    assert Material(mu_r=[1.0, 2.0, 3.0]).mu_r == np.diag([1.0, 2.0, 3.0]).tolist()
    assert [e["type"] for e in iron.nonlinear_law().entries()] == ["bh_curve", "bh_curve_h"]   # (the formulation picks)
    with pytest.raises(ValueError, match="rho"):
        Conductor()
    with pytest.raises(ValueError, match="turns"):
        Coil(turns=0, cross_section=1.0, resistance=1.0)
    with pytest.raises(ValueError, match="orientation"):
        Coil(turns=1, cross_section=1.0, resistance=1.0, direction=Azimuthal(), orientation=Rotation())
    with pytest.raises(ValueError, match="not both"):
        ComputedDirection(entry=1, exit=2, cut=3)
    with pytest.raises(ValueError, match="orthonormal"):
        Rotation(np.diag([1.0, 2.0, 1.0]))
    with pytest.raises(ValueError, match="increasing"):
        BHCurve([0.0, 1.0], [1.0, 0.0])
    with pytest.raises(ModelError, match="unknown property"):
        Material.from_data({"domain": "SOLID_CONDUCTOR", "rho": 1.0, "sigma": 2.0})


def test_assign_gives_the_model_data():
    model = cartesian_model(3, domains=("NON_CONDUCTING", "SOLID_CONDUCTOR"))
    iron = MagneticMaterial(mu_r=100.0, bh=BHCurve([0.0, 1.0], [0.0, 1.0]))
    model.assign({1: iron, 2: Conductor(rho=2e-8)})
    assert model.data["materials"]["2"] == {"domain": "SOLID_CONDUCTOR", "mur": 1.0, "rho": 2e-8}
    assert len(model.data["nonlinear_laws"]["1"]) == 2
    assert model.material(1) == iron and model.material(2) == Conductor(rho=2e-8)
    assert sorted(r.domain for r in model._regions) == ["SOFT_MAGNETIC", "SOLID_CONDUCTOR"]
    model.assign({1: Material()})
    assert "nonlinear_laws" not in model.data
    with pytest.raises(ModelError, match="a pytec3d.materials material"):
        model.assign({1: {"domain": "NON_CONDUCTING"}})
    with pytest.raises(ModelError, match="no entry"):
        model.material(7)
    model._load(AV(dim=3), 1, 1.0)
    with pytest.raises(ModelError):
        model.assign({1: Material()})


def test_an_orientation_is_the_frame_of_its_material():
    """A cylindrical orientation about z through (-1, -1) gives the material's elements the frames of the old
    z_axis_cylindrical coordinate system: one rotation per element at its centre; a Rotation, one region value."""
    from pytec3d.coordinate_system import CoordinateSystem
    model = cartesian_model(3, domains=("NON_CONDUCTING", "SOLID_CONDUCTOR"))
    model.assign({1: Material(orientation=Rotation.about(0.5)),
                  2: Conductor(rho=RHO, orientation=Cylindrical(origin=(-1.0, -1.0, 0.0)))})
    model._load(AV(dim=3), 1, 1.0)
    coeffs = Coefficients(model)
    etype = _library.Library.element_type(AV(dim=3))
    solid = [r for r in model._regions if r.material == 2]
    sigma = coeffs.value(etype, "sigma", solid)
    assert sigma.level == "point"
    q = coeffs.quadrature
    old = {"type": "z_axis_cylindrical", "origin": [-1.0, -1.0, 0.0]}
    R = CoordinateSystem.from_dict(old).local_to_global_matrices(model._spaces.element_centres())[q.element]
    inside = model.materials[q.element] == 2
    expected = np.einsum("nij,jk,nlk->nil", R, np.linalg.inv(RHO), R)
    assert np.allclose(sigma.points[inside], expected[inside])
    kind, rotation = coeffs._frame([r for r in model._regions if r.material == 1][0])
    assert kind == "constant" and np.allclose(rotation, geometry.rotation(0.5))


TH = np.pi / 2


def _quarter(p):
    """The unit cube as a quarter annulus about z: r = 1 + x, phi = 90 degrees y."""
    r, phi = 1.0 + p[:, 0], TH * p[:, 1]
    return np.stack([r * np.cos(phi), r * np.sin(phi), p[:, 2]], axis=1)


def _coil_model(direction, periodic):
    """The quarter annulus, the coil (MATERIAL 2) at r < 1.5, air outside; closed by periodicity if asked."""
    model = cartesian_model(3, None, n=4, vertices=_quarter, domains=("NON_CONDUCTING", "STRANDED_COIL"))
    model.set_materials(np.where(geometry.radius(model.elements.positions) < 1.5, 2, 1))
    if periodic:
        cut = model.vertices.where(lambda p: np.isclose(geometry.angle(p), 0.0, atol=1e-9))
        model.make_periodic(Periodic.rotation(TH, axis=geometry.Z), on=cut)
    if direction.cut is not None:   # the cut at 45 degrees, oriented towards +phi (from the elements below it)
        m = model.materials
        model.set_materials(np.where((m == 2) & (geometry.angle(model.elements.positions) < TH / 2), 3, m))
        on = model.vertices.where(lambda p: np.isclose(geometry.angle(p), TH / 2, atol=1e-9)
                                  & (geometry.radius(p) < 1.5 + 1e-9))
        model.generate_boundary(direction.cut, on=on, outward_from=[3])
        model.set_materials(m)
    model.assign({1: Material(), 2: Coil(turns=10, cross_section=0.5, resistance=1.0, volume=1.0, direction=direction)})
    return model


@pytest.mark.parametrize(("direction", "periodic"), [(ComputedDirection(entry=2, exit=4), False),
                                                     (ComputedDirection(cut=30), True)])
def test_computed_coil_direction(direction, periodic):
    """The electrokinetic solve gives the toroidal direction (exactly, on this mesh): between the electrodes phi = 0
    and phi = 90 degrees of an open coil, and around a coil closed by periodicity, across its cut at 45 degrees. The
    coil's T at the points (coil_n = turns / S T) is it made discretely solenoidal: int T . grad v = 0 for the H1
    functions v of the coil (v = 0 on electrodes)."""
    from pytec3d._coil_direction import CoilDirection
    system = LinearSystem(AV(dim=3), order=1)
    system.load_model(_coil_model(direction, periodic))
    model = system.model
    coil = model.materials == 2
    t = CoilDirection(2, direction).directions(model)
    e = geometry.azimuthal(model._spaces.element_centres()[coil])
    worst = MPI.COMM_WORLD.allreduce(float(np.abs(np.einsum("ni,ni->n", t[coil], e) - 1.0).max(initial=0.0)),
                                     op=MPI.MAX)
    assert worst < 1e-8
    assert np.allclose(np.linalg.norm(t[~coil], axis=1), 0.0)
    coefficients = system.forms.coefficients
    q = coefficients.quadrature
    value = coefficients.value(model.element_type, "coil_n", [r for r in model._regions if r.material == 2])
    inside = model.materials[q.element] == 2
    T = value.points[inside] / 20.0
    assert np.abs(T - t[q.element][inside]).max(initial=0.0) < 1e-3   # (t, nearly solenoidal already)
    # int T . grad v = 0: the discrete divergence of T on the coil's H1 functions, through the forms' points
    from pytec3d._mfem import mfem
    fes = model._spaces.space("h1", 1)
    grad = np.zeros((q.size, 3))
    v = model._spaces.gridfunction(fes)
    rng = np.random.default_rng(1 + MPI.COMM_WORLD.rank)
    v.Distribute(mfem.Vector(rng.random(fes.GetTrueVSize())))   # (a conforming function: its true DOFs)
    qf = mfem.QuadratureFunction(q.space, 3)
    mfem.GradientGridFunctionCoefficient(v).Project(qf)
    grad[:] = np.asarray(qf.GetDataArray()).reshape(-1, 3)
    if direction.cut is None:   # (v = 0 on the electrodes: the field there is not solenoidal, its current enters)
        return system.close()
    w = q.weights()
    div = MPI.COMM_WORLD.allreduce(float((w[inside] * np.einsum("ni,ni->n", T, grad[inside])).sum()))
    scale = MPI.COMM_WORLD.allreduce(float((w[inside] * np.linalg.norm(grad[inside], axis=1)).sum()))
    assert abs(div) < 1e-10 * scale
    system.close()


def test_computed_direction_errors():
    with pytest.raises(ModelError, match="no boundary attribute"):
        LinearSystem(AV(dim=3), order=1).load_model(_coil_model(ComputedDirection(entry=2, exit=40), False))
    with pytest.raises(ModelError, match="vanishes"):   # (both electrodes on one face: no current)
        LinearSystem(AV(dim=3), order=1).load_model(_coil_model(ComputedDirection(entry=2, exit=2), False))
