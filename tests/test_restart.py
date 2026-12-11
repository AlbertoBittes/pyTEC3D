"""Restart files and in-memory states (needs the installed solver)."""

import importlib.util
import os

import numpy as np
import pytest

pytest.importorskip("pytec3d_solver.pytec3d_solver")

from pytec3d import ConvergenceError, Solver, SolverStateError, mesh  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIELDS = (("A", "node"), ("B", "node"), ("H", "node"), ("B", "elem"), ("H", "elem"), ("Jt", "elem"))


def make_solver(law, theta):
    """A square conductor (eddy currents) in air driven by A on the boundary; optionally with a B-H curve."""
    path = os.path.join(ROOT, "conda", "tests", "test_square_conductor.py")
    spec = importlib.util.spec_from_file_location("square_conductor", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    grid, _ = module.build_grid()
    solver = Solver.from_grid(grid, mesh_name="restart")
    row = {"element_type": "AVA2D_nodal", "option2": 1, "option3": 0}
    solver.model.data = {
        "element_types": {"1": row | {"option1": "NON_CONDUCTING"}, "2": row | {"option1": "SOLID_CONDUCTOR"}},
        "materials": {"1": {"mur": np.eye(3).tolist()},
                      "2": {"mur": np.eye(3).tolist(), "rho": (1e-6 * np.eye(3)).tolist()}},
        "constants": {"1": {"thickness": 1.0}},
    }
    solver.model.update_grid()
    if law:
        solver.model.set_nonlinear_law(2, "bh_curve", H=[0.0, 1e4, 2e5, 1e6], B=[0.0, 1.0, 1.8, 2.9])
    centroids = mesh.cell_centroids(grid)
    inside = (np.abs(centroids[:, 0]) < 0.2) & (np.abs(centroids[:, 1]) < 0.2)
    mesh.array_values(grid, "TYPE", "elem")[:] = np.where(inside, 2, 1)
    mesh.array_values(grid, "MATERIAL", "elem")[:] = np.where(inside, 2, 1)
    solver.time_step.update(transient_effects=True, theta=theta)
    solver.load_model_into_solver()
    return solver


def step(solver, t):
    grid = solver.model.mesh
    xy = np.array([grid.GetPoint(i) for i in range(grid.GetNumberOfPoints())])
    boundary = np.isclose(np.abs(xy[:, 0]), 1) | np.isclose(np.abs(xy[:, 1]), 1)
    mesh.array_values(grid, "_A", "node")[boundary, 2] = 0.5 * np.sin(60.0 * t) * xy[boundary, 0]
    solver.time_step["time"] = t
    solver.solve()


def results(solver):
    return {f: np.array(mesh.array_values(solver.model.mesh, *f), copy=True) for f in FIELDS}


def assert_same(a, b, tolerance=1e-9):
    for f in FIELDS:
        scale = np.abs(a[f]).max()
        assert np.abs(a[f] - b[f]).max() <= tolerance * scale, f


@pytest.mark.parametrize("theta", [1.0, 0.5])
@pytest.mark.parametrize("law", [False, True])
def test_restart_file(tmp_path, monkeypatch, law, theta):
    monkeypatch.chdir(tmp_path)
    with make_solver(law, theta) as solver:
        for i in range(1, 4):
            step(solver, i * 1e-3)
        saved = results(solver)
        solver.write_output()
        solver.save_restart("state.vtu")
        for i in range(4, 7):
            step(solver, i * 1e-3)
        expected, index = results(solver), solver.steps[-1]["index"]

    solver = Solver()
    with solver:
        solver.read_restart("state.vtu")
        assert solver.time_step["time"] == pytest.approx(3e-3)
        assert solver.time_step["theta"] == theta
        assert_same(saved, results(solver), 0.0)  # the arrays of the file are kept
        for i in range(4, 7):
            step(solver, i * 1e-3)
        assert_same(expected, results(solver))
        assert solver.steps[-1]["index"] == index
        solver.write_output()
    assert sorted(f for f in os.listdir("output") if "_out_" in f) == ["restart_out_1.vtu", "restart_out_2.vtu"]
    with open("output/restart_steps.csv", encoding="utf-8") as handle:
        assert len(handle.read().splitlines()) == 1 + 6 + 3

    # The state is in the restart file only.
    other = Solver()
    with other, pytest.raises(ValueError, match="no state"):
        other.read_restart("output/restart_out_2.vtu")


@pytest.mark.parametrize("law", [False, True])
def test_go_back_and_shorten_the_step(tmp_path, monkeypatch, law):
    monkeypatch.chdir(tmp_path)
    with make_solver(law, 0.5) as solver:
        for i in range(1, 4):
            step(solver, i * 1e-3)
        step(solver, 3.5e-3)
        step(solver, 4e-3)
        expected = results(solver)
    with make_solver(law, 0.5) as solver:
        for i in range(1, 4):
            step(solver, i * 1e-3)
        before, state = results(solver), solver.get_state()
        step(solver, 4e-3)
        solver.set_state(state)
        assert_same(before, results(solver), 0.0)
        step(solver, 3.5e-3)
        step(solver, 4e-3)
        assert_same(expected, results(solver))
        # The same step again as a whole: the matrix is not the one of the shorter steps.
        solver.set_state(state)
        step(solver, 4e-3)
        whole = results(solver)
        solver.set_state(state)
        step(solver, 4e-3)
        assert_same(whole, results(solver))


def test_go_back_after_a_failure(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with make_solver(True, 1.0) as solver:
        step(solver, 1e-3)
        step(solver, 2e-3)
        expected = results(solver)
    with make_solver(True, 1.0) as solver:
        step(solver, 1e-3)
        state = solver.get_state()
        solver.solver_settings = {"nonlinear": {"max_iterations": 1} | dict.fromkeys(
            ("relative_residual_tolerance", "absolute_residual_tolerance", "relative_step_tolerance",
             "absolute_step_tolerance"), 1e-30)}
        with pytest.raises(ConvergenceError):
            step(solver, 2e-3)
        solver.save_restart("failed.vtu")  # the user decides what to do with it
        solver.set_state(state)
        solver.solver_settings = {}
        step(solver, 2e-3)
        assert_same(expected, results(solver))


def test_errors(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with make_solver(False, 1.0) as solver:
        with pytest.raises(SolverStateError, match="Nothing"):
            solver.save_restart()
        state = solver.get_state()
        solver.load_model_into_solver()
        with pytest.raises(SolverStateError, match="not of this"):
            solver.set_state(state)
