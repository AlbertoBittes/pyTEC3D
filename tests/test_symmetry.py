"""pc_type "auto": LDL^T of a symmetric matrix, LU of any other; the same solution (needs the installed solver)."""

import numpy as np
import pytest
from grids import hex20

pytest.importorskip("pytec3d_solver.pytec3d_solver")

from pytec3d import Solver, mesh, tree_gauge  # noqa: E402


def solve(tmp_path, monkeypatch, pc_type, formulation):
    """A conducting cube in a uniform field that rises in 1 ms; the factorization report and the solution."""
    monkeypatch.chdir(tmp_path)
    grid = hex20(4)
    with Solver.from_grid(grid, mesh_name="symmetry") as solver:
        row = {"element_type": formulation, "option1": "NON_CONDUCTING", "option2": 1, "option3": 0}
        mur = {"mur": np.eye(3).tolist()}
        solver.model.data = {
            "element_types": {"1": row, "2": row | {"option1": "SOLID_CONDUCTOR"}},
            "materials": {"1": mur, "2": mur | {"rho": (1e-8 * np.eye(3)).tolist()}},
        }
        solver.model.update_grid()
        inside = np.abs(mesh.cell_centroids(grid)).max(axis=1) < 0.5
        mesh.array_values(grid, "TYPE", "elem")[:] = np.where(inside, 2, 1)
        mesh.array_values(grid, "MATERIAL", "elem")[:] = np.where(inside, 2, 1)
        outer = np.abs(mesh.points(grid)).max(axis=1) > 1 - 1e-9
        tree_gauge.add_midside_nodes_mask(grid)
        edges, start, end = tree_gauge.edges(grid)
        # the edges of the outer faces (their midside points are on the faces too)
        on_face = outer[start] & outer[end] & outer[edges]
        field = tree_gauge.edge_circulations(
            grid, start, end, lambda p: 0.5 * np.column_stack((-p[:, 1], p[:, 0], np.zeros(len(p)))))
        mesh.array_values(grid, "_A", "node")[edges[on_face], 2] = field[on_face]
        tree_gauge.tree_gauge(grid, start_surface_point_ids=np.flatnonzero(outer),
                              # A, V-A is free by a gradient in the conductor too, A*-A is not
                              excluded_cell_ids=np.flatnonzero(inside) if formulation == "AA3D_edge" else None)
        if formulation == "AVA3D_edge":  # V is free by a constant
            mesh.array_values(grid, "_V", "node")[np.abs(mesh.points(grid)).max(axis=1) < 1e-9] = 0.0
        solver.solver_settings = {"linear": {"pc_type": pc_type}}
        solver.load_model_into_solver()
        solver.time_step.update(time=1e-3, theta=1.0, transient_effects=True)
        solver.solve()
        assert solver.steps[-1]["true_residual"] < 1e-8
        return solver.steps[-1]["report"]["factorization"], mesh.array_values(grid, "B", "elem").copy()


def test_symmetric_matrix(tmp_path, monkeypatch):
    ldlt, b = solve(tmp_path, monkeypatch, "auto", "AA3D_edge")
    lu, b_lu = solve(tmp_path, monkeypatch, "lu", "AA3D_edge")
    assert ldlt["symmetric"] and not lu["symmetric"]  # an explicit choice is kept
    assert ldlt["factor_entries"] < 0.7 * lu["factor_entries"]
    assert ldlt["flops"] < 0.7 * lu["flops"]
    assert np.allclose(b, b_lu, rtol=0, atol=1e-10 * np.abs(b_lu).max())


def test_nonsymmetric_matrix(tmp_path, monkeypatch):
    """The transient A-V equations are not symmetric."""
    report, _ = solve(tmp_path, monkeypatch, "auto", "AVA3D_edge")
    assert not report["symmetric"]
