"""Boundary conditions and couplings of the solver, on problems with an exact answer (needs the solver)."""

import numpy as np
import pytest
from grids import hex20, quad8

pytest.importorskip("pytec3d_solver.pytec3d_solver")

from pytec3d import Solver, mesh  # noqa: E402
from pytec3d.coordinate_system import rotation_coefficients_from_angles  # noqa: E402

B = np.array([0.3, -0.5, 0.8])  # the uniform field, A = B x r / 2


def air(formulation, order=1):
    return {"element_types": {"1": {"element_type": formulation, "option1": "NON_CONDUCTING", "option2": order,
                                    "option3": 0}},
            "materials": {"1": {"mur": np.eye(3).tolist()}}}


def solve(solver):
    solver.time_step.update(time=1.0, transient_effects=False)
    solver.load_model_into_solver()
    solver.solve()


@pytest.mark.parametrize("rotated", [False, True])
def test_dirichlet_values(tmp_path, monkeypatch, rotated):
    """A uniform field from A on the outer faces, given in the global frame or in a random frame at each node."""
    monkeypatch.chdir(tmp_path)
    grid = hex20(2)
    with Solver.from_grid(grid, mesh_name="dirichlet") as solver:
        solver.model.data = air("AVA3D_nodal", 2)
        solver.model.update_grid()
        xyz = mesh.points(grid)
        outer = np.abs(xyz).max(axis=1) > 1 - 1e-9
        a = 0.5 * np.cross(B, xyz)
        if rotated:
            angles = np.random.default_rng(0).uniform(-180, 180, (len(xyz), 3))
            mesh.array_values(grid, "node_angles", "node")[:] = angles
            frames = rotation_coefficients_from_angles(angles).reshape(-1, 3, 3)  # local to global
            a = np.einsum("nji,nj->ni", frames, a)
        mesh.array_values(grid, "_A", "node")[outer] = a[outer]
        solve(solver)
        assert np.allclose(mesh.array_values(grid, "A", "node"), 0.5 * np.cross(B, xyz), atol=1e-9)
        assert np.allclose(mesh.array_values(grid, "B", "elem"), B, atol=1e-9)


def test_edge_dirichlet_values(tmp_path, monkeypatch):
    """The same field with edge elements: the circulations on the edges of the outer faces."""
    from pytec3d import tree_gauge

    monkeypatch.chdir(tmp_path)
    grid = hex20(2)
    with Solver.from_grid(grid, mesh_name="edge") as solver:
        solver.model.data = air("AVA3D_edge")
        solver.model.update_grid()
        tree_gauge.add_midside_nodes_mask(grid)
        edges, start, end = tree_gauge.edges(grid)
        outer = np.abs(mesh.points(grid)).max(axis=1) > 1 - 1e-9
        on_face = outer[edges]
        values = tree_gauge.edge_circulations(grid, start, end, lambda p: 0.5 * np.cross(B, p))
        mesh.array_values(grid, "_A", "node")[edges[on_face], 2] = values[on_face]
        tree_gauge.tree_gauge(grid, start_surface_point_ids=np.flatnonzero(outer))
        mesh.array_values(grid, "_A", "node")[edges[on_face], 2] = values[on_face]
        solve(solver)
        assert np.allclose(mesh.array_values(grid, "B", "elem"), B, atol=1e-9)


def test_periodic_coupling(tmp_path, monkeypatch):
    """Left and right sides coupled: the solution is the same on both, and depends on y only."""
    monkeypatch.chdir(tmp_path)
    grid = quad8(4)
    with Solver.from_grid(grid, mesh_name="periodic") as solver:
        solver.model.data = air("AVA2D_nodal", 2)
        solver.model.update_grid()
        xyz = mesh.points(grid)
        left, right = np.flatnonzero(np.isclose(xyz[:, 0], -1)), np.flatnonzero(np.isclose(xyz[:, 0], 1))
        order = np.arange(1, left.size + 1)
        cp = mesh.array_values(grid, "CP_0", "node")
        cp[left[np.argsort(xyz[left, 1])]] = order
        cp[right[np.argsort(xyz[right, 1])]] = order
        solver.model.add_dof_couplings({k: ["A"] for k in order.tolist()})
        a = mesh.array_values(grid, "_A", "node")
        a[np.isclose(xyz[:, 1], -1), 2] = 0.0
        a[np.isclose(xyz[:, 1], 1), 2] = 2.0
        mesh.array_values(grid, "Js", "elem")[:] = 0.0
        # The corners of the two sides are prescribed: only the points between them are coupled.
        free = ~(np.isclose(np.abs(xyz[:, 1]), 1))
        cp[~free] = 0
        solve(solver)
        az = mesh.array_values(grid, "A", "node")[:, 2]
        assert np.allclose(az, xyz[:, 1] + 1.0, atol=1e-9)
        assert np.allclose(mesh.array_values(grid, "B", "elem")[:, 0], 1.0, atol=1e-9)


def test_coupled_points_share_one_unknown(tmp_path, monkeypatch):
    """The points of a line coupled to one value: they float together at the value that balances the field."""
    monkeypatch.chdir(tmp_path)
    grid = quad8(4)
    with Solver.from_grid(grid, mesh_name="coupled") as solver:
        solver.model.data = air("AVA2D_nodal", 2)
        solver.model.update_grid()
        xyz = mesh.points(grid)
        middle = np.isclose(xyz[:, 1], 0)
        mesh.array_values(grid, "CP_0", "node")[middle] = 1
        solver.model.add_dof_couplings({1: ["A"]})
        a = mesh.array_values(grid, "_A", "node")
        a[np.isclose(xyz[:, 1], -1), 2] = 0.0
        a[np.isclose(xyz[:, 1], 1), 2] = 2.0
        solve(solver)
        az = mesh.array_values(grid, "A", "node")[:, 2]
        assert np.ptp(az[middle]) == 0 and az[middle][0] == pytest.approx(1.0)
