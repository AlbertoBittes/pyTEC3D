"""solve(output_fields=False) and compute_output_fields() give the same fields as solve() (needs the solver)."""

import numpy as np
import pytest

pytest.importorskip("pytec3d_solver.pytec3d_solver")

from test_solve_failure import make_solver  # noqa: E402

from pytec3d import SolverStateError, mesh  # noqa: E402

FIELDS = (("A", "node"), ("B", "node"), ("H", "node"), ("B", "elem"), ("H", "elem"), ("Jt", "elem"))


def fields(solver):
    return {f: mesh.array_values(solver.model.mesh, *f).copy() for f in FIELDS}


@pytest.mark.parametrize("law", [False, True])
def test_fields_after_the_solve(tmp_path, monkeypatch, law):
    with make_solver(tmp_path, monkeypatch, {}, law=law) as solver:
        solver.solve()
        expected = fields(solver)
        ranges = solver.steps[-1]["report"]["law_ranges"]
    with make_solver(tmp_path, monkeypatch, {}, law=law) as solver:
        with pytest.raises(SolverStateError, match="solve first"):
            solver.compute_output_fields()
        solver.solve(output_fields=False)
        now = fields(solver)
        assert np.array_equal(now["A", "node"], expected["A", "node"])
        assert not now["B", "elem"].any() and not now["B", "node"].any()
        with pytest.raises(SolverStateError, match="compute_output_fields"):
            solver.write_output()
        with pytest.raises(SolverStateError, match="compute_output_fields"):
            solver.save_restart()
        solver.compute_output_fields()
        assert all(np.array_equal(v, expected[k]) for k, v in fields(solver).items())
        assert solver.steps[-1]["report"]["law_ranges"] == ranges and bool(ranges) == law
        assert len(solver.steps) == 1
        assert solver.write_output()


def test_not_after_going_back(tmp_path, monkeypatch):
    with make_solver(tmp_path, monkeypatch, {}) as solver:
        solver.solve()
        state = solver.get_state()
        solver.time_step["time"] = 2.0
        solver.solve(output_fields=False)
        solver.set_state(state)
        with pytest.raises(SolverStateError, match="solve first"):
            solver.compute_output_fields()
        assert solver.write_output()  # the fields of the state are back
