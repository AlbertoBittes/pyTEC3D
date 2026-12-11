"""A failed linear solve raises ConvergenceError (needs the installed solver)."""

import importlib.util
import os

import numpy as np
import pytest

pytest.importorskip("pytec3d_solver.pytec3d_solver")

from pytec3d import ConvergenceError, Solver, mesh  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make_solver(tmp_path, monkeypatch, settings, law=False):
    """The square conductor of conda/tests, loaded; optionally with a B-H curve."""
    monkeypatch.chdir(tmp_path)
    path = os.path.join(ROOT, "conda", "tests", "test_square_conductor.py")
    spec = importlib.util.spec_from_file_location("square_conductor", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    grid, xy = module.build_grid()
    solver = Solver.from_grid(grid, mesh_name="failure")
    row = {"element_type": "AVA2D_nodal", "option1": "NON_CONDUCTING", "option2": 1, "option3": 0}
    solver.model.data = {
        "element_types": {"1": row | ({"option1": "SOFT_MAGNETIC"} if law else {}),
                          "2": row | {"option1": "STRANDED_CONDUCTOR"}},
        "materials": {"1": {"mur": np.eye(3).tolist()}, "2": {"mur": np.eye(3).tolist()}},
        "constants": {"1": {"thickness": 1.0}},
    }
    solver.model.update_grid()
    if law:
        solver.model.set_nonlinear_law(1, "bh_curve", H=[0.0, 1000.0, 100000.0], B=[0.0, 1.0, 2.0])
    centroids = mesh.cell_centroids(grid)
    inside = (np.abs(centroids[:, 0]) < 0.2) & (np.abs(centroids[:, 1]) < 0.2)
    mesh.array_values(grid, "TYPE", "elem")[:] = np.where(inside, 2, 1)
    mesh.array_values(grid, "MATERIAL", "elem")[:] = np.where(inside, 2, 1)
    mesh.array_values(grid, "Js", "elem")[inside, 2] = 1e6
    boundary = np.isclose(np.abs(xy[:, 0]), 1) | np.isclose(np.abs(xy[:, 1]), 1)
    mesh.array_values(grid, "_A", "node")[boundary, 2] = 0.0
    solver.time_step.update(time=1.0, transient_effects=False)
    solver.solver_settings = settings
    solver.load_model_into_solver()
    return solver


GMRES = {"linear": {"ksp_type": "gmres", "pc_type": "none", "max_iterations": 3}}
# Out of core, to a folder that does not exist: MUMPS cannot write the factors (a cap of the memory, ICNTL(23), is no
# longer a failure: the factorization is done again out of core, and this model fits in 1 MB on disk).
FAILING_FACTORIZATION = {"petsc_options": {"-mat_mumps_icntl_22": "1", "-mat_mumps_ooc_tmpdir": "/nonexistent/folder"}}


def test_unconverged_linear_solve(tmp_path, monkeypatch):
    with make_solver(tmp_path, monkeypatch, GMRES) as solver:
        with pytest.raises(ConvergenceError, match="DIVERGED_ITS"):
            solver.solve()
        assert len(solver.steps) == 1  # the failed step is recorded


def test_solve_again_after_a_failure(tmp_path, monkeypatch):
    with make_solver(tmp_path, monkeypatch, GMRES) as solver:
        with pytest.raises(ConvergenceError):
            solver.solve()
        solver.solver_settings = {}
        solver.solve()  # same time, direct solver
        assert solver.steps[-1]["true_residual"] < 1e-8


@pytest.mark.parametrize("law", [False, True])
def test_failed_factorization(tmp_path, monkeypatch, law):
    with make_solver(tmp_path, monkeypatch, FAILING_FACTORIZATION, law=law) as solver:
        with pytest.raises(ConvergenceError, match="MUMPS"):
            solver.solve()
        # The options of PETSc are global: dropping them also cleans up for the next test. The solve then recovers.
        solver.solver_settings = {}
        solver.solve()
        assert solver.steps[-1]["report"]["factorization"]["status"] == 0


@pytest.mark.parametrize("law", [False, True])
def test_good_solve(tmp_path, monkeypatch, law):
    with make_solver(tmp_path, monkeypatch, {}, law=law) as solver:
        solver.solve()
