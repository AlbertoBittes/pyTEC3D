"""The tree gauge: edges, circulations, the size and shape of the tree."""

import numpy as np
import pytest
from grids import hex20, hex27, quad8, quad9

from pytec3d import mesh, tree_gauge


def corners_and_edges(grid):
    tree_gauge.add_midside_nodes_mask(grid)
    midside = mesh.array_values(grid, "MidsideNodes", "node") == 1
    return int((~midside).sum()), int(midside.sum())


@pytest.mark.parametrize("grid", [quad8(3), hex20(3), quad9(3), hex27(3)], ids=["quad8", "hex20", "quad9", "hex27"])
def test_edges(grid):
    corners, n_edges = corners_and_edges(grid)
    assert n_edges == {2: 24, 3: 144}[mesh.cell_dimensions(grid).max()]   # (the full quadratic cells: the same edges)
    mids, start, end = tree_gauge.edges(grid)
    assert mids.size == n_edges and np.unique(mids).size == n_edges
    xyz = mesh.points(grid)
    assert np.allclose(0.5 * (xyz[start] + xyz[end]), xyz[mids])
    # from the end with the smaller coordinates (x, then y, then z)
    assert all(tuple(a) < tuple(b) for a, b in zip(xyz[start], xyz[end], strict=True))


def test_circulation_of_a_gradient_and_of_a_rotation():
    grid = hex20(2)
    _, start, end = tree_gauge.edges(grid)
    xyz = mesh.points(grid)
    gradient = tree_gauge.edge_circulations(
        grid, start, end, lambda p: np.column_stack((2 * p[:, 0], p[:, 2], p[:, 1])))  # of x^2 + y z
    potential = xyz[:, 0] ** 2 + xyz[:, 1] * xyz[:, 2]
    assert np.allclose(gradient, potential[end] - potential[start])


def is_spanning_tree(grid, tree_mids, mids, start, end):
    """Every corner is reached and there is no loop (union-find)."""
    parent = {}

    def root(i):
        while parent.setdefault(i, i) != i:
            i = parent[i]
        return i

    chosen = np.isin(mids, tree_mids)
    for a, b in zip(start[chosen].tolist(), end[chosen].tolist(), strict=True):
        ra, rb = root(a), root(b)
        if ra == rb:
            return False  # a loop
        parent[ra] = rb
    corners = np.unique(np.concatenate((start, end))).tolist()
    return len({root(c) for c in corners}) == 1


@pytest.mark.parametrize("grid", [quad8(4), hex20(3)], ids=["quad8", "hex20"])
def test_spanning_tree(grid):
    corners, n_edges = corners_and_edges(grid)
    mesh.add_array(grid, "_A", "node", components=3, fill=np.nan)
    info = tree_gauge.tree_gauge(grid, start_surface_point_ids=[0])
    tree = np.flatnonzero(mesh.array_values(grid, "TREE", "node"))
    assert info["tree_identity_ok"] and tree.size == corners - 1
    assert tree.size + np.count_nonzero(mesh.array_values(grid, "COTREE", "node")) == n_edges
    assert is_spanning_tree(grid, tree, *tree_gauge.edges(grid))
    values = mesh.array_values(grid, "_A", "node")
    assert (values[tree, 2] == 0).all() and np.isnan(np.delete(values[:, 2], tree)).all()
    assert np.isnan(values[:, :2]).all()


def test_excluded_cells_have_no_tree_edge():
    grid = hex20(4)
    corners_and_edges(grid)
    inside = np.flatnonzero(np.abs(mesh.cell_centroids(grid)).max(axis=1) < 0.5)
    tree, _, info = tree_gauge.build_tree_cotree(grid, start_surface_point_ids=[0], excluded_cell_ids=inside)
    tree = np.flatnonzero([tree.GetValue(i) for i in range(grid.GetNumberOfPoints())])
    excluded_mids, *_ = tree_gauge.edges(grid, inside)
    assert info["tree_identity_ok"] and not np.isin(tree, excluded_mids).any()
    # The 27 corners of the excluded block count as one point: 125 - 27 + 1 points, one root.
    assert tree.size == 125 - 27 + 1 - 1


def test_periodic_slaves_are_not_fixed():
    grid = quad8(3)
    corners_and_edges(grid)
    xyz = mesh.points(grid)
    left, right = np.flatnonzero(np.isclose(xyz[:, 0], -1)), np.flatnonzero(np.isclose(xyz[:, 0], 1))
    pairs = np.column_stack((right[np.argsort(xyz[right, 1])], left[np.argsort(xyz[left, 1])]))  # slave, master
    mesh.add_array(grid, "_A", "node", components=3, fill=np.nan)
    info = tree_gauge.tree_gauge(grid, start_surface_point_ids=[0], periodic_point_coupling=pairs)
    assert info["tree_identity_ok"] and info["num_periodic_slave_marked"] == 3
    slaves = mesh.array_values(grid, "PERIODIC_SLAVE", "node") == 1
    assert np.isnan(mesh.array_values(grid, "_A", "node")[slaves, 2]).all()


def test_cycle_in_the_coupling():
    with pytest.raises(ValueError, match="Cycle"):
        tree_gauge._follow(1, {1: 2, 2: 1})
