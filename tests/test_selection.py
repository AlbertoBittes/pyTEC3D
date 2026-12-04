"""Selections: select, the modes, NSLE / ESLN, the external boundary and the values on a selection."""

import numpy as np
import pytest
from grids import hex20, quad4

from pytec3d import mesh, selection
from pytec3d.errors import MissingArrayError

N = 4


@pytest.fixture
def grid():
    """4 x 4 squares on |x|, |y| < 1; cell array K = 0 ... 15."""
    grid = quad4(N)
    mesh.add_array(grid, "K", "elem", values=np.arange(N * N, dtype=float))
    mesh.add_array(grid, "F", "node", components=3, values=mesh.points(grid))
    mesh.add_array(grid, "S", "node")
    return grid


def test_select_by_value(grid):
    selection.select(grid, "K", 3, location="elem")
    assert selection.selected_ids(grid, "elem").tolist() == [3]
    selection.select(grid, "K", (2, 4), location="elem")  # an inclusive range
    assert selection.selected_ids(grid, "elem").tolist() == [2, 3, 4]
    selection.select(grid, "K", [1, 9, 99], location="elem")
    assert selection.selected_ids(grid, "elem").tolist() == [1, 9]
    selection.select(grid, "ID", np.array([5, 7]), location="elem")
    assert selection.selected_ids(grid, "elem").tolist() == [5, 7]


def test_select_component_and_magnitude(grid):
    xyz = mesh.points(grid)
    selection.select(grid, "F", (0.4, 2.0), component=1)
    assert np.array_equal(selection.selected_ids(grid), np.flatnonzero(xyz[:, 1] > 0.4))
    selection.select(grid, "F", (0.0, 0.6), component="magnitude")
    assert np.array_equal(selection.selected_ids(grid), np.flatnonzero(np.linalg.norm(xyz, axis=1) <= 0.6))


def test_modes(grid):
    selection.select(grid, "K", (0, 5), location="elem")
    selection.select(grid, "K", (8, 9), location="elem", mode="a")
    assert selection.selected_ids(grid, "elem").tolist() == [0, 1, 2, 3, 4, 5, 8, 9]
    selection.select(grid, "K", (4, 8), location="elem", mode="r")
    assert selection.selected_ids(grid, "elem").tolist() == [4, 5, 8]
    selection.select(grid, "K", 5, location="elem", mode="u")
    assert selection.selected_ids(grid, "elem").tolist() == [4, 8]
    selection.inv(grid, "elem")
    assert selection.selection_mask(grid, "elem").sum() == N * N - 2
    selection.select_all(grid)
    assert selection.selection_mask(grid).all() and selection.selection_mask(grid, "elem").all()
    selection.unselect_all(grid, "node")
    assert not selection.selection_mask(grid).any() and selection.selection_mask(grid, "elem").all()


def test_select_position(grid):
    selection.select_pos(grid, 0, (-1.01, -0.99))
    assert np.array_equal(selection.selected_ids(grid), np.flatnonzero(np.isclose(mesh.points(grid)[:, 0], -1)))


def test_nsle_and_esln(grid):
    selection.select(grid, "ID", 0, location="elem")
    selection.nsle(grid)
    points = selection.selected_ids(grid)
    assert np.array_equal(points, np.sort(mesh.cell_connectivity(grid)[1].reshape(-1, 4)[0]))
    selection.unselect_all(grid, "elem")
    selection.esln(grid)  # the cells with all their points selected
    assert selection.selected_ids(grid, "elem").tolist() == [0]
    selection.esln(grid, all_nodes=False)  # with one of them
    assert selection.selected_ids(grid, "elem").size == 4


def test_external_boundary_2d(grid):
    selection.select_all(grid)
    selection.nsel_ext(grid)
    on_boundary = np.abs(mesh.points(grid)[:, :2]).max(axis=1) > 1 - 1e-9
    assert np.array_equal(selection.selection_mask(grid), on_boundary)


def test_external_boundary_3d():
    grid = hex20(2)
    selection.select_all(grid)
    selection.nsel_ext(grid)
    on_boundary = np.abs(mesh.points(grid)).max(axis=1) > 1 - 1e-9
    assert np.array_equal(selection.selection_mask(grid), on_boundary)


def test_external_boundary_of_a_part(grid):
    inside = np.abs(mesh.cell_centroids(grid)).max(axis=1) < 0.5
    selection.select(grid, "ID", np.flatnonzero(inside), location="elem")
    selection.nsel_ext(grid)
    r = np.abs(mesh.points(grid)[:, :2]).max(axis=1)
    assert np.array_equal(selection.selection_mask(grid), np.isclose(r, 0.5))


def test_values_on_a_selection(grid):
    selection.select(grid, "ID", [2, 5, 7])
    selection.set_value_on_selection(grid, "S", 4.0)
    assert np.flatnonzero(mesh.array_values(grid, "S", "node") == 4.0).tolist() == [2, 5, 7]
    selection.set_value_on_selection(grid, "S", [1.0, 2.0, 3.0])  # in increasing id order
    assert selection.get_selection_values(grid, "S").tolist() == [1.0, 2.0, 3.0]
    selection.set_value_on_selection(grid, "F", [1.0, 2.0, 3.0], component=None)
    assert np.array_equal(mesh.array_values(grid, "F", "node")[[2, 5, 7]], np.tile([1.0, 2.0, 3.0], (3, 1)))
    selection.set_value_on_selection(grid, "F", 9.0, 1)
    assert mesh.array_values(grid, "F", "node")[5].tolist() == [1.0, 9.0, 3.0]


def test_errors(grid):
    with pytest.raises(MissingArrayError):
        selection.select(grid, "NOTHING", 1)
    with pytest.raises(ValueError, match="mode"):
        selection.select(grid, "S", 0, mode="x")
    with pytest.raises(ValueError, match="range"):
        selection.select(grid, "S", (1, 2, 3))
    with pytest.raises(ValueError, match="shape"):
        selection.apply_mask(grid, [True])
    selection.select(grid, "ID", [0, 1])
    with pytest.raises(ValueError, match="one per selected"):
        selection.set_value_on_selection(grid, "S", [1.0, 2.0, 3.0])
