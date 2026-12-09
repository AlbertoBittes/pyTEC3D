"""The log (pytec3d._logging, _report, _run_log): tables, the level, the log file, the step records and the CSV."""

import logging

import pytest
from fem_models import cartesian_model

import pytec3d
from pytec3d import selection as sel
from pytec3d._logging import Log
from pytec3d._mfem import MPI
from pytec3d._report import Table
from pytec3d.formulations import AV
from pytec3d.system import LinearSystem

pytest.importorskip("numba")


def test_table_text():
    table = Table("Title").header(["Name", "Value"]).row(["a", 1.5]).section("Part").row(["long name", "text"])
    lines = str(table).splitlines()
    assert lines[1].startswith("| Title") and len({len(line) for line in lines}) == 1   # framed, one width
    assert "|   1.5 |" in str(table)                            # numbers right-aligned
    assert "| text  |" in str(table)                           # text left-aligned


def test_set_log_level():
    level = logging.getLogger(Log.ROOT).level
    try:
        pytec3d.set_log_level("DEBUG")
        assert Log.enabled(logging.DEBUG)
        pytec3d.set_log_level(logging.WARNING)
        assert not Log.enabled(logging.INFO)
        with pytest.raises(ValueError, match="unknown log level"):
            pytec3d.set_log_level("LOUD")
    finally:
        pytec3d.set_log_level(level)


def test_log_file_steps_and_csv(tmp_path):
    path = MPI.COMM_WORLD.bcast(str(tmp_path / "run.log"))
    data = {"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0}}}
    with LinearSystem(AV(dim=2), order=1, log_file=path) as system:
        model = system.load_model(cartesian_model(2, domains=("NON_CONDUCTING",) * 2, data=data, n=4))
        sel.set_boundary_condition(model, "A_z", 0.0, boundary=4)      # x = 0
        sel.set_boundary_condition(model, "A_z", 1.0, boundary=2)      # x = 1
        system.time_step.update(transient_effects=False, time=0.0)
        system.solve()
        system.time_step.update(transient_effects=True, time=1.0)
        system.solve()
        steps = system.steps
        assert [s["scheme"] for s in steps] == ["static", "theta = 1"]
        assert [s["matrix"] for s in steps] == ["set up", "set up"]   # (K, then K + C / dt)
        assert all(s["converged"] and s["linear_iterations"] >= 0 for s in steps)
        assert system.log_file is not None and str(system.log_file) == path
    if MPI.COMM_WORLD.Get_rank() == 0:
        text = (tmp_path / "run.log").read_text()
        for title in ("| Run ", "| Analysis", "| Mesh", "| Model: materials", "| Fields", "Step 1 solved",
                      "Run summary", "Run totals"):
            assert title in text
        rows = (tmp_path / "run_steps.csv").read_text().splitlines()
        assert len(rows) == 3 and rows[0].startswith("index,time,dt")
