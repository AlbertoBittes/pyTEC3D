"""MUMPS options: out of core when a factorization does not fit in memory, block low-rank (needs the installed
solver)."""

import numpy as np
import pytest

pytest.importorskip("pytec3d_solver.pytec3d_solver")

from grids import hex20  # noqa: E402

from pytec3d import Solver, mesh, tree_gauge  # noqa: E402


def solve(tmp_path, monkeypatch, petsc_options=None, linear=None):
    """A coil in a cube of 16^3 cells, AVA3D_edge, static: about 13 MB of factors in core, 4 MB out of core.

    Returns B, the factorization report, and the report of a second solve with the default settings.
    """
    tmp_path.mkdir()
    monkeypatch.chdir(tmp_path)
    grid = hex20(16)
    solver = Solver.from_grid(grid, mesh_name="ooc")
    row = {"element_type": "AVA3D_edge", "option1": "NON_CONDUCTING", "option2": 1, "option3": 0}
    solver.model.data = {
        "element_types": {"1": row, "2": row | {"option1": "STRANDED_CONDUCTOR"}},
        "materials": {"1": {"mur": np.eye(3).tolist()}, "2": {"mur": np.eye(3).tolist()}},
        "constants": {},
    }
    solver.model.update_grid()
    coil = np.all(np.abs(mesh.cell_centroids(grid)[:, :2]) < 0.3, axis=1)
    for name in ("TYPE", "MATERIAL"):
        mesh.array_values(grid, name, "elem")[:] = np.where(coil, 2, 1)
    mesh.array_values(grid, "Js", "elem")[coil, 2] = 1e6
    xyz = mesh.points(grid)
    boundary = np.any(np.isclose(np.abs(xyz), 1.0), axis=1)
    tree_gauge.add_midside_nodes_mask(grid)
    edges, start, end = tree_gauge.edges(grid)
    mesh.array_values(grid, "_A", "node")[edges[boundary[edges] & boundary[start] & boundary[end]], 2] = 0.0
    tree_gauge.tree_gauge(grid, start_surface_point_ids=np.flatnonzero(boundary))
    solver.time_step.update(time=1.0, transient_effects=False)
    solver.solver_settings = {"petsc_options": petsc_options or {}, "linear": linear or {}}
    solver.load_model_into_solver()
    with solver:
        solver.solve()
        report = solver.steps[-1]["report"]["factorization"]
        b = mesh.array_values(grid, "B", "elem").copy()
        # other settings: in core again
        solver.solver_settings = {}
        solver.solve()
        again = solver.steps[-1]["report"]["factorization"]
    return b, report, again


def test_out_of_core_after_running_out_of_memory(tmp_path, monkeypatch):
    b_in_core, in_core, _ = solve(tmp_path / "in", monkeypatch, {})
    # a cap of 8 MB a process: too little in core, enough with the factors on disk
    b, out_of_core, again = solve(tmp_path / "out", monkeypatch, {"-mat_mumps_icntl_23": "8"})
    assert in_core["status"] == 0 and in_core["memory_max_mb"] > 8
    assert out_of_core["status"] == 0 and out_of_core["memory_max_mb"] <= 8
    assert again["memory_max_mb"] == in_core["memory_max_mb"]
    np.testing.assert_allclose(b, b_in_core, rtol=0, atol=1e-10 * np.abs(b_in_core).max())
    assert not any(p.is_file() for p in (tmp_path / "out").iterdir() if "mumps" in p.name.lower())


def test_block_low_rank(tmp_path, monkeypatch):
    b_exact, *_ = solve(tmp_path / "exact", monkeypatch)
    b_blr, *_ = solve(tmp_path / "blr", monkeypatch, linear={"block_low_rank": True})
    gmres = {"block_low_rank": True, "ksp_type": "gmres", "relative_tolerance": 1e-12, "absolute_tolerance": 1e-30}
    b_gmres, *_ = solve(tmp_path / "gmres", monkeypatch, linear=gmres)
    scale = np.abs(b_exact).max()
    # compressed factors: close, not exact; GMRES corrects them
    assert 1e-14 * scale < np.abs(b_blr - b_exact).max() < 1e-5 * scale
    np.testing.assert_allclose(b_gmres, b_exact, rtol=0, atol=1e-10 * scale)


def test_block_low_rank_needs_mumps():
    from pytec3d import solver as solver_module
    from pytec3d.errors import ValidationError
    from pytec3d.validation import check_solver_settings

    settings = {**solver_module.DEFAULT_SOLVER_SETTINGS}
    settings["linear"] = {**settings["linear"], "block_low_rank": True, "factor_solver_type": None}
    with pytest.raises(ValidationError, match="block_low_rank needs factor_solver_type 'mumps'"):
        check_solver_settings(settings)
    settings["linear"]["block_low_rank"] = "yes"
    with pytest.raises(ValidationError, match="block_low_rank"):
        check_solver_settings(settings)
