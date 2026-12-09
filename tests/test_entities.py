"""Selections as values (pytec3d.entities), the geometry helpers, the periodic transforms and the commands with explicit
targets (Model, System)."""

import numpy as np
import pytest
from fem_models import cartesian_model

from pytec3d import geometry
from pytec3d._mfem import MPI
from pytec3d.entities import Entities
from pytec3d.errors import ModelError
from pytec3d.formulations import AV
from pytec3d.periodic import Periodic
from pytec3d.system import LinearSystem

MUR = np.eye(3)


def _count(n):
    return MPI.COMM_WORLD.allreduce(int(n))


# ---- the sets -------------------------------------------------------------------------------------------------------


def test_queries_and_operators():
    """2 x 2 x 2 hexahedra of the unit cube: MATERIAL 2 for x < 0.5."""
    model = cartesian_model(3, n=2)
    elements = model.elements
    assert len(elements) == 8 and elements.kind == "elements"
    left = elements.attribute(2)
    right = elements.attribute(1)
    assert len(left) == 4 and np.all(left.positions[:, 0] < 0.5)
    assert ~left == right and left | right == elements and not (left & right)
    assert (elements - left) == right and (left ^ elements) == right
    assert elements.where(lambda p: p[:, 2] > 0.5) & left == left.where(lambda p: p[:, 2] > 0.5)
    assert len(elements.attribute([1, 2])) == 8 and len(elements.attribute((2, 5))) == 4
    with pytest.raises(ValueError):
        left.mask[0] = True                          # immutable
    bottom = model.boundary.attribute(1)             # z = 0
    assert len(bottom) == 4 and len(bottom.vertices()) == 9
    assert bottom.vertices().boundary() == bottom    # the faces whose vertices all are on z = 0
    assert len(bottom.vertices().boundary(all_vertices=False)) == 4 + 4 * 2 - 0  # (+ the side faces touching z = 0)
    assert len(left.vertices()) == 18 and left.vertices().elements() == left
    corner = model.vertices.nearest([1.0, 1.0, 1.0])
    assert len(corner) == 1 and np.allclose(corner.positions, [1.0, 1.0, 1.0])
    assert np.allclose(model.vertices.lowest().positions, [0.0, 0.0, 0.0])
    assert repr(left) == "Entities(elements: 4 of 8 local)"
    with pytest.raises(ModelError):
        model.vertices.attribute(1)                  # vertices have no attributes
    with pytest.raises(ValueError):
        _ = left | bottom                            # another kind


def test_geometry_helpers():
    p = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, -3.0]])
    assert np.allclose(geometry.radius(p, axis=geometry.Z), [1.0, 2.0, 0.0])
    assert np.allclose(geometry.angle(p[:2]), [0.0, np.pi / 2])
    assert np.isclose(geometry.angle([[0.0, 0.0, -1.0]], axis=geometry.Y)[0], np.pi / 2)  # about y: towards -z
    assert np.allclose(geometry.azimuthal(p[:2]), [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    assert np.allclose(geometry.rotation(np.pi / 2) @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    assert np.allclose(geometry.distance(p), [1.0, 2.0, 3.0])
    assert np.allclose(geometry.axial(p, axis=[0.0, 0.0, 2.0]), [0.0, 0.0, -3.0])


def test_attributes_sets_and_generated_boundaries():
    model = cartesian_model(3, n=2)
    top_left = model.boundary.attribute(6).where(lambda p: p[:, 0] < 0.5)          # z = 1, x < 0.5
    model.set_attribute(7, on=top_left)
    assert len(model.boundary.attribute(7)) == 2 and len(model.boundary.attribute(6)) == 2
    model.add_set("left", on=model.elements.attribute(2))
    model.add_boundary_set("sides", [2, 3, 4, 5])
    assert model.sets()["left"].tolist() == [2] and model.sets(boundary=True)["sides"].tolist() == [2, 3, 4, 5]
    assert model.elements.in_set("left") == model.elements.attribute(2)
    with pytest.raises(ModelError):
        model.elements.in_set("nothing")
    interface = model.generate_boundary(9, around=model.elements.attribute(2), other=[1])
    assert len(interface) == 4 and np.allclose(interface.positions[:, 0], 0.5)
    assert len(model.boundary.attribute(9)) == 4
    model.remove_set("left")
    assert "left" not in model.sets()


def test_a_set_belongs_to_its_mesh():
    model = cartesian_model(3, n=3)
    old = model.vertices.where(lambda p: np.isclose(p[:, 0], 0.0))
    assert model.make_periodic(Periodic.translation([1.0, 0.0, 0.0]), on=old) == 16
    with pytest.raises(ModelError):
        _ = old | model.vertices
    with pytest.raises(ValueError):
        model.make_periodic(Periodic.translation([0.0, 1.0]), on=model.elements)   # the masters are vertices


def test_periodic_transforms():
    t = Periodic.translation([1.0, 2.0])
    assert t.vector == (1.0, 2.0, 0.0) and np.allclose(t(np.zeros((1, 3))), [[1.0, 2.0, 0.0]])
    r = Periodic.rotation(np.pi / 2, axis=[0.0, 0.0, 2.0], origin=[1.0, 0.0, 0.0])
    assert np.allclose(r(np.array([[2.0, 0.0, 5.0]])), [[1.0, 1.0, 5.0]])


# ---- the commands of a system ---------------------------------------------------------------------------------------


def _parabola(p):
    return p[0] * (1.0 - p[0])


def test_planar_potential_by_sets():
    """2D planar A_z = x (1 - x) on the unit square (-d2A/dx2 = Js / nu0 = 2): fixed on the whole boundary by a set,
    Js loaded on the elements by sets, read back by values and integrate."""
    nu0 = 1.0 / (4e-7 * np.pi)
    data = {"materials": {"1": {"mur": MUR.tolist()}, "2": {"mur": MUR.tolist()}}}
    model = cartesian_model(2, AV(dim=2), order=2, domains=("STRANDED_CONDUCTOR",) * 2, data=data, n=4)
    system = LinearSystem.of(model)
    system.fix("A_z", lambda p: p[:, 0] * (1.0 - p[:, 0]), on=system.boundary)
    system.load("Js", [0.0, 0.0, 2.0 * nu0], on=1)                 # material 1 (an attribute)
    system.load("Js", [0.0, 0.0, 2.0 * nu0], on=system.elements.attribute(2))
    system.time_step["transient_effects"] = False
    system.solve()
    assert np.allclose(system.values("Js", on=1, component=2), 2.0 * nu0)
    a = system.probe("A", [[0.5, 0.3, 0.0], [0.25, 0.7, 0.0]], component=2)
    assert np.allclose(a, [0.25, 0.1875], rtol=1e-8)
    area = system.integrate(lambda v: np.ones(len(v["A"])), fields=("A",))
    assert np.isclose(area, 1.0)
    left = system.integrate("A", on=system.elements.attribute(2), component=2)
    assert np.isclose(left, 1.0 / 12.0, rtol=1e-8)                  # int_0^0.5 x (1 - x) dx
    assert np.isclose(system.average("A", component=2), 1.0 / 6.0, rtol=1e-8)
    assert np.isclose(system.average("Jt", on=[1, 2], component="magnitude"), 2.0 * nu0)
    with pytest.raises(ModelError):
        system.fix("A_z", 0.0, on=system.boundary.where(lambda p: p[:, 0] < 0.3))   # part of attributes
    with pytest.raises(ValueError):
        system.fix("A_z", 0.0)


def test_cyclic_sector_by_rotation():
    """test_system.test_cyclic_sector with the new API: the masters a vertex set, Periodic.rotation, the conditions on
    a boundary set (r = 1, 2) found by the geometry helpers."""
    theta = np.pi / 6

    def sector(p):
        r, phi = 1.0 + p[:, 0], theta * p[:, 1]
        return np.stack([r * np.cos(phi), r * np.sin(phi), p[:, 2]], axis=1)

    def periodic(model):
        cut = model.vertices.where(lambda p: np.isclose(geometry.angle(p), 0.0, atol=1e-9))
        assert model.make_periodic(Periodic.rotation(theta, axis=geometry.Z), on=cut) == 16

    def exact(p):
        r = geometry.radius(p)
        return (r / 3 + 2 / (3 * r))[:, None] * geometry.azimuthal(p)

    data = {"materials": {"1": {"mur": MUR.tolist()}, "2": {"mur": MUR.tolist()}}}
    model = cartesian_model(3, AV(dim=3), order=2, domains=("NON_CONDUCTING",) * 2, data=data, n=3, vertices=sector,
                            periodic=periodic)
    system = LinearSystem.of(model)
    rings = system.boundary.where(lambda p: np.abs(geometry.radius(p) - 1.5) > 0.45)   # r = 1 and r = 2
    assert sorted(set(rings.unique_attributes().tolist())) == [3, 5]
    system.fix("A", exact, on=rings)
    system.time_step["transient_effects"] = False
    system.solve()
    rng = np.random.default_rng(0)
    r, phi, z = 1.1 + 0.8 * rng.random(20), theta * rng.random(20), rng.random(20)
    B = system.probe("B", np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1))
    assert np.abs(B - [0.0, 0.0, 2.0 / 3.0]).max() <= 1e-3 * 2.0 / 3.0


def test_entities_of_a_distributed_model():
    """On the loaded (distributed) model each rank holds its own entities; collective counts and picks agree."""
    data = {"materials": {"1": {"mur": MUR.tolist()}, "2": {"mur": MUR.tolist()}}}
    model = cartesian_model(3, AV(dim=3), domains=("NON_CONDUCTING",) * 2, data=data, n=2)
    system = LinearSystem.of(model)
    assert system.elements.count() == 8 == _count(len(system.elements))
    assert system.elements.attribute(2).count() == 4
    ground = system.elements.attribute(2).vertices().lowest()
    assert _count(len(ground)) == 1
    assert isinstance(ground, Entities) and ground.kind == "vertices"
