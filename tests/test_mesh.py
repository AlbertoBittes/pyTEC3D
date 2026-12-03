"""The mesh module: geometry, arrays, the types the solver views, files."""

import numpy as np
import pytest
from grids import grid_of, hex20, quad4, quad8
from vtkmodules.vtkCommonDataModel import VTK_HEXAHEDRON, VTK_QUAD, VTK_QUADRATIC_HEXAHEDRON, VTK_TETRA

from pytec3d import mesh
from pytec3d.errors import MissingArrayError

CUBE = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=float)


def test_sizes_and_centroids():
    grid = quad4(4)
    assert np.allclose(mesh.cell_sizes(grid), 0.25)
    centroids = mesh.cell_centroids(grid)
    assert np.allclose(centroids[0], [-0.75, -0.75, 0]) and np.allclose(centroids.mean(axis=0), 0)
    assert mesh.cell_sizes(hex20(2)).sum() == pytest.approx(8.0)
    tet = grid_of(CUBE[[0, 1, 3, 4]], VTK_TETRA, [[0, 1, 2, 3]])
    assert mesh.cell_sizes(tet) == pytest.approx([1 / 6])


def test_size_of_an_inverted_cell_is_positive():
    grid = grid_of(CUBE, VTK_HEXAHEDRON, [[4, 5, 6, 7, 0, 1, 2, 3]])
    assert mesh.cell_sizes(grid) == pytest.approx([1.0])


def test_cell_types_and_connectivity():
    grid = hex20(2)
    assert (mesh.cell_types(grid) == VTK_QUADRATIC_HEXAHEDRON).all() and mesh.cell_types(grid).size == 8
    assert (mesh.cell_dimensions(grid) == 3).all() and (mesh.cell_dimensions(quad4(2)) == 2).all()
    assert (mesh.cell_types(quad4(2)) == VTK_QUAD).all()
    offsets, connectivity = mesh.cell_connectivity(grid)
    assert np.array_equal(offsets, 20 * np.arange(9)) and connectivity.max() == grid.GetNumberOfPoints() - 1


def test_arrays():
    grid = quad4(2)
    array = mesh.add_array(grid, "X", "node", components=3, fill=2.0)
    assert (mesh.array_values(grid, "X", "node") == 2.0).all()
    assert mesh.add_array(grid, "X", "node", components=3, fill=5.0) is array  # kept
    mesh.add_array(grid, "X", "node", fill=5.0, replace=True)
    assert mesh.array_values(grid, "X", "node").shape == (grid.GetNumberOfPoints(),)
    mesh.array_values(grid, "X", "node")[0] = 7.0  # a view, not a copy
    assert grid.GetPointData().GetArray("X").GetValue(0) == 7.0
    with pytest.raises(ValueError, match="shape"):
        mesh.add_array(grid, "Y", "elem", values=np.zeros(3))
    with pytest.raises(MissingArrayError):
        mesh.array_values(grid, "X", "elem")
    assert mesh.remove_array(grid, "X") and not mesh.remove_array(grid, "X")


def test_update_grid():
    grid = quad8(2)
    mesh.update_grid(grid, ["AVA2D_nodal"])
    assert np.isnan(mesh.array_values(grid, "_A", "node")).all()  # free
    assert (mesh.array_values(grid, "TYPE", "elem") == 1).all()
    assert mesh.array_values(grid, "TYPE", "elem").dtype == np.int32
    mesh.array_values(grid, "_A", "node")[0] = 1.0
    mesh.update_grid(grid, ["AVA2D_nodal"])  # kept
    assert mesh.array_values(grid, "_A", "node")[0].tolist() == [1.0] * 3
    mesh.update_grid(grid, ["AVA2D_nodal"], reset=True)
    assert np.isnan(mesh.array_values(grid, "_A", "node")).all()
    mesh.update_grid(grid, ["TPHI2D_edge"])  # the arrays of the other element types are removed
    assert grid.GetPointData().GetArray("_A") is None and grid.GetPointData().GetArray("_T") is not None


def test_id_arrays_must_hold_integers():
    grid = quad4(2)
    mesh.add_array(grid, "TYPE", "elem", values=np.array([1.0, 2.0, 3.0, 4.0]))
    mesh.normalize_types(grid)
    assert mesh.array_values(grid, "TYPE", "elem").dtype == np.int32
    mesh.add_array(grid, "TYPE", "elem", values=np.array([1.0, 2.5, 3.0, 4.0]), replace=True)
    with pytest.raises(ValueError, match="integers"):
        mesh.normalize_types(grid)


@pytest.mark.parametrize("binary", [True, False])
def test_file_round_trip(tmp_path, binary):
    grid = hex20(2)
    mesh.update_grid(grid, ["AVA3D_edge"])
    mesh.array_values(grid, "TYPE", "elem")[:] = np.arange(8)
    path = tmp_path / "mesh.vtu"
    mesh.save_mesh(grid, path, binary=binary)
    read = mesh.read_mesh(path)
    assert np.array_equal(mesh.points(read), mesh.points(grid))
    assert np.array_equal(mesh.cell_connectivity(read)[1], mesh.cell_connectivity(grid)[1])
    assert np.array_equal(mesh.array_values(read, "TYPE", "elem"), np.arange(8))
    with pytest.raises(FileNotFoundError):
        mesh.read_mesh(tmp_path / "none.vtu")


def test_location_names():
    for location in ("node", "elem"):
        assert mesh.check_location(location) == location
    with pytest.raises(ValueError):
        mesh.check_location("face")
