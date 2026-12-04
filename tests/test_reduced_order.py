"""Reduced order (solver_settings["reduced_order"]) against the full order (needs the installed solver)."""

import numpy as np
import pytest

pytest.importorskip("pytec3d_solver.pytec3d_solver")

from test_restart import FIELDS, make_solver, step  # noqa: E402

from pytec3d import mesh  # noqa: E402

# A static first step, then transient steps of shrinking dt (each a new K_eff for the full order).
TIMES = np.cumsum([0.0, 1e-3, 9e-4, 8e-4, 7e-4, 6e-4, 5e-4, 4e-4])


def run(tmp_path, monkeypatch, reduced):
    tmp_path.mkdir()
    monkeypatch.chdir(tmp_path)
    solver = make_solver(law=False, theta=1.0)
    solver.solver_settings = {"reduced_order": reduced}
    fields, paths = [], []
    with solver:
        for k, t in enumerate(TIMES):
            solver.time_step["transient_effects"] = k > 0
            step(solver, t if k else 1e-6)
            fields.append({f: np.array(mesh.array_values(solver.model.mesh, *f), copy=True) for f in FIELDS})
            paths.append(solver.steps[-1]["report"]["reduced_order"]["reduced"])
    return fields, paths


def largest_difference(a, b):
    return max(np.abs(x[f] - y[f]).max() / np.abs(y[f]).max() for x, y in zip(a, b) for f in FIELDS)


@pytest.mark.parametrize("check_residual", [True, False])
def test_reduced_order_matches_full_order(tmp_path, monkeypatch, check_residual):
    full, _ = run(tmp_path / "full", monkeypatch, {"enabled": False})
    reduced, paths = run(tmp_path / "reduced", monkeypatch, {"enabled": True, "check_residual": check_residual})
    # The static step and the first transient step in full order, the others on the basis.
    assert paths == [False, False] + [True] * (len(TIMES) - 2)
    # Unchecked: no enrichment, the basis of the first transient step only.
    assert largest_difference(reduced, full) < (1e-6 if check_residual else 1e-2)
