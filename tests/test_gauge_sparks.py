"""The tree gauge makes A large on some edges where B = 0, with a source that is exactly solenoidal (needs the solver).

A column magnetized along z, its field closed outside the model: B = mu0 M in the column, 0 in the air. The tree starts
from the face x = -1: its branches are the lines along x. An edge that joins two branches behind the column, in the air,
carries the whole flux between the two. It is a gradient: it goes away when a gradient is taken from A.
"""

import numpy as np
import pytest

pytest.importorskip("pytec3d_solver.pytec3d_solver")

from grids import box  # noqa: E402

from pytec3d import Solver, mesh, tree_gauge  # noqa: E402

MU0 = 4e-7 * np.pi


@pytest.mark.parametrize("formulation", ["AVA3D_edge", "AA3D_edge"])
def test_sparks_are_a_gradient(tmp_path, monkeypatch, formulation):
    monkeypatch.chdir(tmp_path)
    m, n = 1e6, 10
    grid = box(*[np.linspace(-1.0, 1.0, n + 1)] * 2, np.linspace(0.0, 0.2, 2))
    with Solver.from_grid(grid, mesh_name="sparks") as solver:
        row = {"element_type": formulation, "option1": "NON_CONDUCTING", "option2": 1, "option3": 0}
        mur = {"mur": np.eye(3).tolist()}
        solver.model.data = {"element_types": {"1": row, "2": row | {"option1": "HARD_MAGNETIC"}},
                             "materials": {"1": mur, "2": mur | {"M": [0.0, 0.0, m]}}}
        solver.model.update_grid()
        column = np.abs(mesh.cell_centroids(grid)[:, :2]).max(axis=1) < 0.4
        for name in ("TYPE", "MATERIAL"):
            mesh.array_values(grid, name, "elem")[:] = np.where(column, 2, 1)
        tree_gauge.add_midside_nodes_mask(grid)
        xyz = mesh.points(grid)
        face = np.flatnonzero(np.isclose(xyz[:, 0], -1.0))
        mesh.array_values(grid, "_A", "node")[face, 2] = 0.0
        tree_gauge.tree_gauge(grid, start_surface_point_ids=face)
        solver.load_model_into_solver()
        solver.time_step.update(time=1.0, transient_effects=False)
        solver.solve()
        b = mesh.array_values(grid, "B", "elem")
        assert np.allclose(b[column], [0.0, 0.0, MU0 * m], atol=1e-9)
        assert np.abs(b[~column]).max() < 1e-9

        mids, start, end = tree_gauge.edges(grid)
        values = np.einsum("ij,ij->i", mesh.array_values(grid, "A", "node")[mids], xyz[end] - xyz[start])
        tree = mesh.array_values(grid, "TREE", "node")[mids] == 1
        strip = MU0 * m * 0.8 * 0.2  # the flux between two branches of the tree
        behind = xyz[mids, 0] > 0.4 + 1e-9
        assert np.abs(values[tree]).max() < 1e-9 * strip
        assert np.abs(values[behind]).max() == pytest.approx(strip, rel=1e-6)

        # the nearest A without the gradient: what is left is the smooth potential of the flux
        nodes, index = np.unique(np.concatenate((start, end)), return_inverse=True)
        gradient = np.zeros((mids.size, nodes.size))
        rows = np.arange(mids.size)
        gradient[rows, index[: mids.size]] -= 1.0
        gradient[rows, index[mids.size :]] += 1.0
        smooth = values - gradient @ np.linalg.lstsq(gradient, values, rcond=None)[0]
        assert np.abs(smooth[behind]).max() < 0.3 * strip
