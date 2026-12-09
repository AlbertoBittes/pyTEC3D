"""Periodic boundaries (pytec3d.periodic.PeriodicBoundary): the selected vertices identified with their images
(a translation, a rotation in a cylindrical system) on the serial model; the element arrays, the attributes, the
boundary elements and the attribute sets carried."""

import numpy as np
import pytest
from fem_models import cartesian_model

pytest.importorskip("mfem.par")
from pytec3d import selection as sel  # noqa: E402
from pytec3d.errors import ModelError
from pytec3d.formulations import AV
from pytec3d.periodic import PeriodicBoundary  # noqa: E402


def _dofs(model, order):
    """The H1 DOFs of the serial model (every rank holds all of it: no sum over the ranks)."""
    return model._spaces.space("h1", order).GetNDofs()


def _select_y(model, y):
    sel.select_position(model, 1, (y - 1e-9, y + 1e-9), location="vertex")


def test_translation_carries_the_arrays():
    model = cartesian_model(2, n=3)              # at least three elements across the period
    model.add_array("w", np.arange(model.mesh.GetNE(), dtype=float))
    sel.select_attribute(model, 2)                              # x < 0.5: its interface and a set, carried
    sel.set_attribute_set(model, "left")
    sel.generate_boundary(model, 7, other="interior")
    sel.set_attribute_set(model, "interface", location="boundary")
    nbe = model.mesh.GetNBE()
    _select_y(model, 0.0)
    boundary = PeriodicBoundary(model, dy=1.0)   # y = 0 (masters) -> y = 1
    assert boundary.pairs == 4
    assert _dofs(model, 2) == 7 * 6              # the H1_2 nodes: the top row identified with the bottom one
    assert np.array_equal(model.array("w"), np.arange(model.mesh.GetNE()))   # carried, element by element
    assert model.mesh.GetNBE() == nbe
    assert sel.attribute_sets(model)["left"].tolist() == [2]
    assert sel.attribute_sets(model, "boundary")["interface"].tolist() == [7]
    assert not sel.selected(model, "vertex").size                          # the selection cleared


def test_rotation_in_a_cylindrical_system():
    """180 degrees about the centre of the unit square: y = 0 -> y = 1 reversed (3 x 3 cells: at least three across
    the period)."""
    model = cartesian_model(2, n=3)
    _select_y(model, 0.0)
    boundary = PeriodicBoundary(model, dy=180.0, coordinate_system={"type": "z_axis_cylindrical",
                                                                    "origin": [0.5, 0.5, 0.0]})
    assert boundary.pairs == 4 and _dofs(model, 1) == 16 - 4


def test_errors():
    model = cartesian_model(2)
    _select_y(model, 0.0)
    with pytest.raises(ModelError, match="no vertex at their image"):
        PeriodicBoundary(model, dy=0.7)
    sel.unselect_all(model)
    with pytest.raises(ModelError, match="no master vertex"):
        PeriodicBoundary(model, dy=1.0)
    loaded = cartesian_model(2, AV(dim=2))
    with pytest.raises(ModelError, match="serial model, before it is loaded"):
        PeriodicBoundary(loaded, dy=1.0)
