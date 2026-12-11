"""The history of a law under dt() (T-phi with a B-H curve) is the same on 1 and 4 threads (needs the solver).

The first session of a process sets its number of threads: each run has its own process.
"""

import os
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("pytec3d_solver.pytec3d_solver")


def run(n_threads, path):
    """An iron conductor (T-phi) in a field that rises; the status vectors and the fields after 3 steps."""
    from grids import quad8

    from pytec3d import Solver, mesh

    grid = quad8(12)
    with Solver.from_grid(grid, mesh_name="threads", num_threads=n_threads) as solver:
        row = {"element_type": "TPHI2D_edge", "option1": "NON_CONDUCTING", "option2": 1, "option3": 0}
        solver.model.data = {
            "element_types": {"1": row, "2": row | {"option1": "SOLID_CONDUCTOR"}},
            "materials": {"1": {"mur": np.eye(3).tolist()},
                          "2": {"mur": np.eye(3).tolist(), "rho": (1e-6 * np.eye(3)).tolist()}},
        }
        solver.model.update_grid()
        solver.model.set_nonlinear_law(2, "bh_curve_h", H=[0.0, 1e4, 2e5, 1e6], B=[0.0, 1.0, 1.8, 2.9])
        xyz = mesh.points(grid)
        inside = np.abs(mesh.cell_centroids(grid)[:, :2]).max(axis=1) < 0.5
        mesh.array_values(grid, "TYPE", "elem")[:] = np.where(inside, 2, 1)
        mesh.array_values(grid, "MATERIAL", "elem")[:] = np.where(inside, 2, 1)
        midside = np.ones(len(xyz), dtype=bool)
        midside[mesh.cell_connectivity(grid)[1].reshape(-1, 8)[:, :4]] = False
        r = np.abs(xyz[:, :2]).max(axis=1)
        mesh.array_values(grid, "_T", "node")[np.isclose(r, 0.5) & midside, 2] = 0.0
        mesh.array_values(grid, "_PHI", "node")[(r < 0.5 - 1e-9) & ~midside] = 0.0
        outer = np.isclose(r, 1.0) & ~midside
        solver.load_model_into_solver()
        for i in range(1, 4):
            mesh.array_values(grid, "_PHI", "node")[outer] = -3e4 * i * xyz[outer, 1]
            solver.time_step.update(time=1e-3 * i, transient_effects=True, theta=1.0)
            solver.solve()
        state = solver.get_state()._vectors
        np.savez(path, rates=state["LAW_RATES"], sizes=state["LAW_SIZES"], **{
            f"{name}_{where}": mesh.array_values(grid, name, where)
            for name, where in (("T", "node"), ("PHI", "node"), ("B", "elem"), ("Jt", "elem"))})


def test_threads(tmp_path):
    results = []
    for n in (1, 4):
        code = (f"import sys; sys.path.insert(0, {os.path.dirname(__file__)!r}); "
                f"import test_threads as t; t.run({n}, 'r{n}.npz')")
        done = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True)
        assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
        results.append(np.load(tmp_path / f"r{n}.npz"))
    one, four = results
    assert one["sizes"].any() and np.abs(one["rates"]).max() > 0  # the history exists
    assert np.array_equal(one["sizes"], four["sizes"])
    for name in one.files:
        scale = np.abs(one[name]).max()
        assert np.abs(one[name] - four[name]).max() <= 1e-9 * scale, name
