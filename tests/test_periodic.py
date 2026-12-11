"""Periodic boundaries (Model.make_periodic, PeriodicBoundary): the master vertices identified with their images (a
translation, a rotation) on the serial model; attributes, boundary elements and attribute sets carried; a field
periodic through the cut."""

import numpy as np
import pytest
from points import at

from pytec3d import AV, Domain, Field, LinearSystem, Material, Model, PeriodicBoundary
from pytec3d._mfem import mfem
from pytec3d.errors import ModelError


def square():
    """3 x 3 quadrilaterals of the unit square (at least three across the period); attribute 2 on x < 0.5."""
    model = Model(mfem.Mesh.MakeCartesian2D(3, 3, mfem.Element.QUADRILATERAL, True, 1.0, 1.0))
    model.set_attribute(model.select(where=lambda p: p[:, 0] < 0.5), 2)
    model.materials = {a: Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)}) for a in (1, 2)}
    return model


def test_translation():
    """y = 0 (the masters) -> y = 1: 4 vertices identified, the sets and boundary elements kept; A_z(x) = x (1 - x)
    fixed on x = 0, 1 only: periodic in y."""
    model = square()
    model.add_set("left", [2])
    nbe = model.mesh.GetNBE()
    bottom = model.select(where=lambda p: np.isclose(p[:, 1], 0.0), kind="vertices")
    assert model.make_periodic(PeriodicBoundary("translation", (0.0, 1.0)), bottom) == 4
    assert model.mesh.GetNV() == 16 - 4 and model.mesh.GetNBE() == nbe
    assert np.array_equal(model.sets()["left"], [2]) and len(bottom) == 4   # (evaluated again: the masters kept)
    model.add_set("all", [1, 2])
    model.add_set("sides", [2, 4], boundary=True)
    system = LinearSystem(model, AV(dim=2, order=2))
    system.rel_tol = 1e-12   # (exact to round-off: a tight solve)
    system.body_load(Field.JS, "all", 2.0 / (4e-7 * np.pi))
    system.boundary_condition(Field.A, "sides", 0.0)
    system.step(1.0, static=True)
    for p in ([0.3, 0.1], [0.3, 0.9], [0.7, 0.5]):
        assert at(system.solution[Field.A], p) == pytest.approx(p[0] * (1 - p[0]), rel=1e-9)


def test_rotation():
    """180 degrees about the centre of the unit square, axis z: y = 0 -> y = 1 reversed."""
    model = square()
    bottom = model.select(where=lambda p: np.isclose(p[:, 1], 0.0), kind="vertices")
    assert model.make_periodic(PeriodicBoundary("rotation", (0.0, 0.0, 1.0), np.pi, (0.5, 0.5, 0.0)), bottom) == 4


def test_errors():
    model = square()
    bottom = model.select(where=lambda p: np.isclose(p[:, 1], 0.0), kind="vertices")
    with pytest.raises(ModelError, match="no vertex at their image"):
        model.make_periodic(PeriodicBoundary("translation", (0.0, 0.7)), bottom)
    with pytest.raises(ModelError, match="no master vertex"):
        model.make_periodic(PeriodicBoundary("translation", (0.0, 1.0)), bottom - bottom)
    LinearSystem(model, AV(dim=2))
    with pytest.raises(ModelError, match="serial model"):
        model.make_periodic(PeriodicBoundary("translation", (0.0, 1.0)), bottom)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
