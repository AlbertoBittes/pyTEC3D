"""The cut of a 2D T-phi conductor: its constraints, and the current it carries (exact: I = V S / rho)."""

import importlib.util

import numpy as np
import pytest
from grids import quad8

from pytec3d import Model, Solver, cut, mesh, selection

RHO, HALF = 2e-6, 0.25
N = 8  # cells of 0.25 m: the conductor |x|, |y| < 0.25, the strip x > 0.25, 0 < y < 0.25


def distort(grid):
    """Move the corner points of the air, and the midside points with them: the crossing edges of the strip then have
    both orientations (the solver orients an edge by x first)."""
    xyz = mesh.points(grid)
    rng = np.random.default_rng(1)
    offsets, connectivity = mesh.cell_connectivity(grid)
    cells = connectivity.reshape(-1, 8)
    corner = np.zeros(len(xyz), dtype=bool)
    corner[cells[:, :4]] = True
    moved = corner & (np.abs(xyz[:, :2]).max(axis=1) < 0.99) & (np.abs(xyz[:, :2]).max(axis=1) > HALF + 1e-9)
    xyz[moved, 0] += rng.uniform(-0.05, 0.05, int(moved.sum()))
    for k in range(4):
        xyz[cells[:, 4 + k]] = 0.5 * (xyz[cells[:, k]] + xyz[cells[:, (k + 1) % 4]])


def make_model(model):
    """TYPE 1 air, 2 conductor, 3 strip; the gauges of the conductor. Returns the selection of the cut."""
    grid = model.mesh
    air = {"element_type": "TPHI2D_edge", "option1": "NON_CONDUCTING", "option2": 1, "option3": 0}
    model.data = {
        "element_types": {"1": air, "2": air | {"option1": "SOLID_CONDUCTOR"}, "3": air | {"option1": "CUT_LAYER"}},
        "materials": {"1": {"mur": np.eye(3).tolist()},
                      "2": {"mur": np.eye(3).tolist(), "rho": (RHO * np.eye(3)).tolist()}},
    }
    model.update_grid()
    xyz = mesh.points(grid)
    offsets, connectivity = mesh.cell_connectivity(grid)
    lattice = (np.arange(N * N) // N, np.arange(N * N) % N)  # x and y index of each cell
    conductor = np.isin(lattice[0], (3, 4)) & np.isin(lattice[1], (3, 4))
    strip = (lattice[0] > 4) & (lattice[1] == 4)
    types = np.where(conductor, 2, np.where(strip, 3, 1))
    mesh.array_values(grid, "TYPE", "elem")[:] = types
    mesh.array_values(grid, "MATERIAL", "elem")[:] = np.where(conductor, 2, 1)
    r = np.abs(xyz[:, :2]).max(axis=1)
    surface, inside = np.isclose(r, HALF), r < HALF - 1e-9
    midside = np.ones(len(xyz), dtype=bool)
    midside[connectivity.reshape(-1, 8)[:, :4]] = False
    mesh.array_values(grid, "_T", "node")[surface & midside, 2] = 0.0
    mesh.array_values(grid, "_PHI", "node")[inside & ~midside] = 0.0
    cells = np.flatnonzero(strip)
    lower = connectivity.reshape(-1, 8)[cells][:, :2].ravel()  # the corners of the side y = 0
    return cells, np.unique(lower)


@pytest.fixture
def model():
    grid = quad8(N)
    distort(grid)
    return Model.from_grid(grid, mesh_name="cut")


def select_cut(model, cells, points):
    selection.select(model.mesh, selection.ID, cells, location="elem")
    selection.select(model.mesh, selection.ID, points)


def test_constraints(model):
    cells, points = make_model(model)
    select_cut(model, cells, points)
    the_cut = cut.cut(model)
    assert the_cut.crossing.size == cells.size + 1
    assert set(the_cut.sign) == {1.0, -1.0}  # the distorted mesh has both orientations
    t = mesh.array_values(model.mesh, "_T", "node")[:, 2]
    assert np.isnan(t[the_cut.crossing]).all() and (t[the_cut.planar] == 0.0).all()
    cp = mesh.array_values(model.mesh, "CP_0", "node")
    assert (cp[the_cut.crossing] == 1).all() and (cp[points] == 2).all() and np.sum(cp == 3) == points.size
    assert model.data["dof_couplings"] == {str(k): ["T"] for k in (1, 2, 3)}


def test_imposed_current_constraints(model):
    select_cut(model, *make_model(model))
    the_cut = cut.cut(model, current=5.0)
    t = mesh.array_values(model.mesh, "_T", "node")[:, 2]
    assert np.array_equal(t[the_cut.crossing], 5.0 * the_cut.sign)
    assert the_cut.coupling_id is None and not model.data["dof_couplings"]


def test_the_next_cut_takes_the_next_ids(model):
    select_cut(model, *make_model(model))
    model.add_dof_couplings({4: ["PHI"]})
    assert cut.cut(model).coupling_id == 5


def test_errors(model):
    cells, points = make_model(model)
    grid = model.mesh
    with pytest.raises(ValueError, match="no cells"):
        cut.cut(model, cell_ids=[], face_point_ids=points)
    with pytest.raises(ValueError, match="CUT_LAYER"):
        cut.cut(model, cell_ids=[0], face_point_ids=points)
    selection.select_all(grid)
    with pytest.raises(ValueError, match="No edge"):  # the points of both faces
        cut.cut(model, cell_ids=cells)
    with pytest.raises(ValueError, match="one cell thick"):  # a part of the face
        cut.cut(model, cell_ids=cells, face_point_ids=points[:1])
    mesh.array_values(grid, "TYPE", "elem")[cells[-1]] = 1
    with pytest.raises(ValueError, match="without T"):  # the cut stops in the air
        cut.cut(model, cell_ids=cells[:-1], face_point_ids=points)
    mesh.array_values(grid, "TYPE", "elem")[cells[-1]] = 3
    cut.cut(model, cell_ids=cells, face_point_ids=points)
    with pytest.raises(ValueError, match="another coupling_array"):
        cut.cut(model, cell_ids=cells, face_point_ids=points)


@pytest.mark.skipif(importlib.util.find_spec("pytec3d_solver") is None, reason="needs the solver")
@pytest.mark.parametrize("drive", ["current", "voltage"])
def test_current(tmp_path, monkeypatch, drive):
    """Steady state: the imposed current is the net current; a voltage V drives V S / rho."""
    monkeypatch.chdir(tmp_path)
    grid = quad8(N)
    distort(grid)
    with Solver.from_grid(grid, mesh_name="cut") as solver:
        cells, points = make_model(solver.model)
        select_cut(solver.model, cells, points)
        wanted = 1000.0
        the_cut = cut.cut(solver.model, current=wanted if drive == "current" else None)
        if drive == "voltage":
            selection.select(grid, selection.ID, the_cut.crossing[0])
            section = (2 * HALF) ** 2
            selection.set_value_on_selection(grid, "VLTG", the_cut.sign[0] * wanted * RHO / section)
        solver.load_model_into_solver()
        solver.time_step.update(time=1e6, theta=1.0, transient_effects=True)
        solver.solve()
        wire = mesh.array_values(grid, "TYPE", "elem") == 2
        net = mesh.array_values(grid, "Jt", "elem")[wire, 2] @ mesh.cell_sizes(grid)[wire]
        assert net == pytest.approx(wanted, rel=1e-6)


@pytest.mark.skipif(importlib.util.find_spec("pytec3d_solver") is None, reason="needs the solver")
@pytest.mark.parametrize("drive", ["current", "voltage"])
@pytest.mark.parametrize("n", [3, 15])
def test_power_law_current(tmp_path, monkeypatch, n, drive):
    """Steady state of a nonlinear conductor: E and J are uniform, on the E-J curve."""
    monkeypatch.chdir(tmp_path)
    grid = quad8(N)
    distort(grid)
    jc, ec = 1e4, 1e-4
    j_table = np.concatenate(([0.0], jc * np.geomspace(1e-2, 3.0, 800)))
    table = np.column_stack((j_table, 1e-12 * j_table + ec * (j_table / jc) ** n))
    section, j_wanted = (2 * HALF) ** 2, 1.1 * jc
    e_wanted = np.interp(j_wanted, *table.T)
    with Solver.from_grid(grid, mesh_name="cut") as solver:
        cells, points = make_model(solver.model)
        solver.model.set_nonlinear_law(2, "power_law", J=table[:, 0], E=table[:, 1])
        select_cut(solver.model, cells, points)
        the_cut = cut.cut(solver.model, current=j_wanted * section if drive == "current" else None)
        if drive == "voltage":
            selection.select(grid, selection.ID, the_cut.crossing[0])
            selection.set_value_on_selection(grid, "VLTG", the_cut.sign[0] * e_wanted)
        solver.solver_settings = {"nonlinear": {"require_residual_reduction": True, "max_iterations": 200,
                                                "absolute_residual_tolerance": 1e-16,
                                                "relative_residual_tolerance": 1e-12, "absolute_step_tolerance": 1e-30,
                                                "relative_step_tolerance": 1e-12}}
        solver.load_model_into_solver()
        for k in range(1, 5):
            solver.time_step.update(time=k * 1e9, theta=1.0, transient_effects=True)
            solver.solve()
        wire = mesh.array_values(grid, "TYPE", "elem") == 2
        assert np.allclose(mesh.array_values(grid, "Jt", "elem")[wire, 2], j_wanted, rtol=1e-4)
        assert np.allclose(mesh.array_values(grid, "E", "elem")[wire, 2], e_wanted, rtol=1e-3)
