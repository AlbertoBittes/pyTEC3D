"""The solver (pytec3d.solver): load_model, the time step of main's API, probes and integrals (selection.py)."""

import numpy as np
import pytest
from fem_models import cartesian_model

from pytec3d import selection as sel
from pytec3d.errors import ModelError
from pytec3d.solver import Solver

pytest.importorskip("numba")

AIR = {"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0}}}
MU0 = 4e-7 * np.pi


def _potential(solver):
    """A_z = 0 at x = 0, 1 at x = 1 on the loaded model (boundary attributes 4 and 2): A_z = x, B = (0, -1, 0)."""
    sel.set_boundary_condition(solver, "A_z", 0.0, boundary=4)
    sel.set_boundary_condition(solver, "A_z", 1.0, boundary=2)


def _solved(lz=1.0, order=2):
    solver = Solver("Elem0", order=order, out_of_plane_length=lz)
    solver.load_model(cartesian_model(2, domains=("NON_CONDUCTING",) * 2, data=AIR, n=4))
    _potential(solver)
    solver.time_step["transient_effects"] = False
    solver.time_step["time"] = 0.5
    solver.solve()
    return solver


def test_time_step_static_and_transient():
    solver = _solved()
    assert solver.time == 0.5   # a static step: the time becomes the step's
    solver.time_step.update(transient_effects=True, time=0.75)
    solver.solve()              # a transient step from 0.5 to 0.75 (no conductor: the same field)
    assert np.isclose(solver.time, 0.75)
    with pytest.raises(ModelError, match="must be later"):
        solver.solve()          # to 0.75 again
    solver.time_step["dt"] = 1.0
    with pytest.raises(ModelError, match="unknown keys"):
        solver.solve()


def test_probes():
    solver = _solved()
    points = np.array([[0.1, 0.2, 0.0], [0.55, 0.9, 0.0], [0.97, 0.03, 0.0], [2.0, 0.5, 0.0]])
    a = sel.get_values_at(solver, "A_z", points)                      # a block: on its own space
    assert np.allclose(a[:3], points[:3, 0]) and np.isnan(a[3])         # NaN outside the mesh
    assert np.allclose(sel.get_values_at(solver, "A", points[:3]), np.stack([0 * points[:3, 0]] * 2
                                                                             + [points[:3, 0]], axis=1))
    assert np.allclose(sel.get_values_at(solver, "B", points[:3], component=1), -1.0)   # an output field
    assert np.allclose(sel.get_values_at(solver, "H", points[:3], component="magnitude"), 1 / MU0)


def test_probes_on_a_mixed_mesh():
    """Output fields of a mesh of quadrilaterals (x < 0.5) and triangles (the L2 projections of several element
    geometries)."""
    from pytec3d._mfem import mfem
    from pytec3d.model import Model
    mesh = mfem.Mesh(2, 9, 6, 0, 2)
    for y in (0.0, 0.5, 1.0):
        for x in (0.0, 0.5, 1.0):
            mesh.AddVertex([x, y])
    mesh.AddQuad([0, 1, 4, 3], 2)
    mesh.AddQuad([3, 4, 7, 6], 2)
    for tri in ([1, 2, 5], [1, 5, 4], [4, 5, 8], [4, 8, 7]):
        mesh.AddTriangle(tri, 1)
    mesh.FinalizeMesh()
    model = Model(mesh, AIR)
    for x, attribute in ((0.0, 4), (1.0, 2)):   # (MFEM's generated boundary: attribute 1) the sides x = 0, x = 1
        sel.select_position(model, 0, (x - 1e-9, x + 1e-9), location="boundary")
        sel.set_attribute(model, attribute, location="boundary")
    solver = Solver("Elem0", order=2)
    solver.load_model(model)
    _potential(solver)
    solver.time_step["transient_effects"] = False
    solver.solve()
    points = np.array([[0.2, 0.3, 0.0], [0.8, 0.6, 0.0]])
    assert np.allclose(sel.get_values_at(solver, "B", points), [[0.0, -1.0, 0.0]] * 2)


def test_outputs_follow_the_loads_of_each_step():
    """Jt of a stranded conductor is its Js: the value set before each step."""
    solver = Solver("Elem0", order=1)
    data = {"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0}}}
    model = solver.load_model(cartesian_model(2, domains=("NON_CONDUCTING", "STRANDED_CONDUCTOR"), data=data, n=4))
    sel.select_all(model)
    sel.nsel_ext(model)
    sel.set_boundary_condition(model, "A", 0.0)
    solver.time_step["transient_effects"] = False
    point = np.array([[0.25, 0.5, 0.0]])
    for js in (1.0, 3.0):
        sel.select(model, "MATERIAL", 2, location="elem")
        sel.set_load(model, "Js", [0.0, 0.0, js])
        solver.solve()
        assert np.allclose(sel.get_values_at(solver, "Jt", point, component=2), js)


@pytest.mark.parametrize("lz", [1.0, 0.25])
def test_integrals(lz):
    """Over the selected elements, with the out-of-plane length: int B_y = -lz (area 1), int B.H = lz / mu0; over x <
    0.5 only half."""
    solver = _solved(lz=lz)
    model = solver.model
    sel.select_all(model, "elem")
    assert np.isclose(sel.integrate(solver, "B", component=1), -lz)
    assert np.allclose(sel.integrate(solver, "B"), [0.0, -lz, 0.0])
    energy = sel.integrate(solver, lambda v: (v["B"] * v["H"]).sum(axis=1), fields=("B", "H"))
    assert np.isclose(energy, lz / MU0)
    sel.select(model, "MATERIAL", 2, location="elem")                  # x < 0.5
    assert np.isclose(sel.integrate(solver, "A_z"), lz * 0.125)         # int_0^0.5 x dx


def test_options_and_model_state():
    with pytest.raises(ModelError, match="nonlinear analysis"):
        Solver("Elem0", newton_max_iter=3).load_model(cartesian_model(2, data=AIR))
    solver = Solver("Elem0")
    with pytest.raises(ModelError, match="no model loaded"):
        solver.solve()
    model = cartesian_model(2, domains=("NON_CONDUCTING",) * 2, data=AIR)
    assert not model.distributed
    solver.load_model(model)
    assert model.distributed and model.loaded.element_type.name == "Elem0"
    with pytest.raises(ModelError, match="has a model already"):
        solver.load_model(model)


def test_probes_of_cylindrical_components():
    """An H1 field of a 3D axisymmetric type (cylindrical components about z) probed in Cartesian components: the
    field A = e_phi = (-y, x, 0) / r (A_phi = 1: in the space) at points off the axis."""
    from fem_models import project

    from pytec3d._system import LinearSystem
    model = cartesian_model(3, 7, domains=("NON_CONDUCTING",) * 2, data=AIR, vertices=lambda x: x + [1.0, 0.5, 0.0])
    system = LinearSystem.of(model)
    e_phi = lambda p: np.array([-p[1], p[0], 0.0]) / np.hypot(p[0], p[1])   # noqa: E731
    system.x.GetDataArray()[:] = project(system.forms, {"A": e_phi}).GetDataArray()
    points = np.array([[1.2, 0.7, 0.3], [1.9, 1.4, 0.8]])
    assert np.allclose(sel.get_values_at(system, "A", points), [e_phi(p) for p in points])
