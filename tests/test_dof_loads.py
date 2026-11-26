"""Loads and values concentrated on DOFs (pytec3d._dof_loads, selection.set_point_load / set_dof_value): the old AMPS
and CURR - at vertices of an H1 field, at instances of scalar DOFs - and fixed scalar DOFs; exact solves, serial and
parallel."""

import numpy as np
import pytest
from fem_models import cartesian_model

from pytec3d import selection as sel
from pytec3d._mfem import MPI, mfem
from pytec3d.errors import ModelError
from pytec3d.solver import Solver

pytest.importorskip("numba")

MU0 = 4e-7 * np.pi
RHO = 2e-6
#: A stranded coil: 10 turns over a cross-section 0.5, resistance 2, current along z
COIL = {"mur": 1.0, "cross_section": 0.5, "turns": 10.0, "resistance": 2.0, "symmetry": 1.0, "T": [0.0, 0.0, 1.0]}


def _max_error(gf, exact):
    """max |gf - exact| at the nodes (exact: a function of a point)."""
    class _Exact(mfem.PyCoefficient):
        def EvalValue(self, p):
            return exact(p)

    e = mfem.ParGridFunction(gf.ParFESpace())
    e.ProjectCoefficient(_Exact())
    e -= gf
    return e.ComputeMaxError(mfem.ConstantCoefficient(0.0))


def _static(solver):
    solver.time_step["transient_effects"] = False
    solver.solve()


def _scalar(solver, name):
    """The unknowns of a scalar DOF field (one per instance), from the first rank."""
    system = solver.system
    b = system.layout.block(name)
    return MPI.COMM_WORLD.bcast(np.asarray(system.x.GetDataArray())[b.offset:b.offset + b.size].copy(), root=0)


def test_amps_at_vertices():
    """AMPS at the vertices of the face x = 0 of a conductor cube (2 x 2 x 2 cells), each the share of a uniform
    current density j (its tributary area: the consistent nodal load), grounded at x = 1: V = j rho (1 - x) exactly.
    On the loaded (distributed) model: a vertex shared by ranks counted once. Removed: no current."""
    j = 3.0e6
    data = {"materials": {"1": {"mur": 1.0, "rho": RHO}, "2": {"mur": 1.0, "rho": RHO}}}
    solver = Solver("Elem8", order=1)
    solver.load_model(cartesian_model(3, domains=("SOLID_CONDUCTOR",) * 2, data=data, n=2))
    sel.set_boundary_condition(solver, "A", [0.0, 0.0, 0.0], boundary=[1, 2, 3, 4, 5, 6])
    sel.set_boundary_condition(solver, "V", 0.0, boundary=3)
    sel.select_position(solver, 0, (-1e-9, 1e-9), location="vertex")
    x = sel.positions(solver, "vertex")[sel.selected(solver, "vertex")]
    share = np.prod(np.where(np.isclose(x[:, 1:], 0.0) | np.isclose(x[:, 1:], 1.0), 0.25, 0.5), axis=1)
    sel.set_point_load(solver, "AMPS", j * share)
    _static(solver)
    assert _max_error(solver.system.gridfunction("V"), lambda p: j * RHO * (1.0 - p[0])) < 1e-9 * j * RHO
    sel.set_point_load(solver, "AMPS", None)
    _static(solver)
    assert _max_error(solver.system.gridfunction("V"), lambda p: 0.0) < 1e-12
    solver.close()


def _coil_solver(**kw):
    data = {"materials": {"1": {"mur": 1.0}, "2": COIL}}
    solver = Solver("Elem0", order=1)
    solver.load_model(cartesian_model(2, domains=("NON_CONDUCTING", "STRANDED_COIL"), data=data, n=4))
    sel.set_boundary_condition(solver, "A_z", 0.0, boundary=[1, 2, 3, 4])
    return solver


def test_curr_drives_a_coil():
    """CURR at the coil (material 2), static: VOLT = CURR R / symmetry, EMF = 0; the field of its current."""
    current = 5.0
    solver = _coil_solver()
    sel.set_point_load(solver, "CURR", current, material=2)
    _static(solver)
    assert np.allclose(_scalar(solver, "VOLT"), [current * COIL["resistance"] / COIL["symmetry"]])
    assert np.allclose(_scalar(solver, "EMF"), [0.0], atol=1e-12)
    B = sel.get_values_at(solver, "B", np.array([[0.5, 0.5]]))
    assert np.abs(B).max() > 0.0
    solver.close()


def test_dof_value_drives_a_coil():
    """VOLT fixed at the coil (a voltage drive), static: Jt = turns / (S R) (VOLT - EMF), EMF = 0."""
    U = 4.0
    solver = _coil_solver()
    sel.set_dof_value(solver, "VOLT", U, material=2)
    _static(solver)
    assert np.allclose(_scalar(solver, "VOLT"), [U])
    jt = sel.get_values_at(solver, "Jt", np.array([[0.25, 0.5]]))
    assert np.isclose(float(np.ravel(jt)[-1]), COIL["turns"] / (COIL["cross_section"] * COIL["resistance"]) * U)
    sel.set_dof_value(solver, "VOLT", None, material=2)   # freed: no drive, no current
    _static(solver)
    assert np.allclose(_scalar(solver, "VOLT"), [0.0], atol=1e-12)
    solver.close()


def test_amps_of_a_circuit_coupled_conductor():
    """AMPS at a 2D circuit-coupled conductor (material 2, x < 0.5), static: its net current, int Jt_z dA = -AMPS
    (MAPDL's F,AMPS: the current into the terminal; the simple suite's coil_2D_avolt cases agree with MAPDL so)."""
    current = 7.0
    data = {"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0, "rho": RHO}}}
    solver = Solver("Elem0", order=1)
    solver.load_model(cartesian_model(2, domains=("NON_CONDUCTING", "CIRCUIT_COUPLED_CONDUCTOR"), data=data, n=4))
    sel.set_boundary_condition(solver, "A_z", 0.0, boundary=[1, 2, 3, 4])
    sel.set_point_load(solver, "AMPS", current, material=2)
    _static(solver)
    sel.select_attribute(solver, 2)
    assert np.isclose(sel.integrate(solver, "Jt", component=2), -current, rtol=1e-9)
    solver.close()


def test_errors():
    solver = _coil_solver()
    with pytest.raises(ModelError, match="no point load 'X'"):
        sel.set_point_load(solver, "X", 1.0, material=2)
    with pytest.raises(ModelError, match="material=None is not one of its instances"):
        sel.set_point_load(solver, "CURR", 1.0)
    with pytest.raises(ModelError, match="material=1 is not one of its instances"):
        sel.set_point_load(solver, "CURR", 1.0, material=1)
    with pytest.raises(ModelError, match="a number at an instance"):
        sel.set_point_load(solver, "CURR", [1.0, 2.0], material=2)
    with pytest.raises(ModelError, match="not a scalar DOF field"):
        sel.set_dof_value(solver, "A", 1.0, material=2)
    solver.close()
    data = {"materials": {"1": {"mur": 1.0, "rho": RHO}, "2": {"mur": 1.0, "rho": RHO}}}
    model = cartesian_model(3, 8, domains=("SOLID_CONDUCTOR",) * 2, data=data, n=2)
    sel.select_position(model, 0, (-1e-9, 1e-9), location="vertex")
    with pytest.raises(ModelError, match="at the selected vertices, not material="):
        sel.set_point_load(model, "AMPS", 1.0, material=2)
    n = len(sel.selected(model, "vertex"))   # (the local vertices: 9 serial, a share of them per rank)
    with pytest.raises(ModelError, match=f"for {n} vertices"):
        sel.set_point_load(model, "AMPS", np.ones(n + 2))


def test_t_fixed_on_the_conductor_in_a_static_step():
    """T-phi with a conductor (x < 0.5) in the uniform field H0 e_z (PHI = -H0 z on the box): a static step with T = 0
    on the conductor's elements (location="elem": every edge DOF of their closure) gives PHI = -H0 z exactly; freed,
    a transient step converges."""
    H0 = 1.0e3
    data = {"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0, "rho": RHO}}}
    solver = Solver("Elem12", order=1)
    solver.load_model(cartesian_model(3, domains=("NON_CONDUCTING", "SOLID_CONDUCTOR"), data=data, n=2))
    sel.set_boundary_condition(solver, "PHI", lambda x: -H0 * x[:, 2], boundary=[1, 2, 3, 4, 5, 6])
    sel.select_attribute(solver, 2)
    sel.set_dof_value(solver, "T", 0.0, location="elem")
    _static(solver)
    system = solver.system
    assert _max_error(system.gridfunction("PHI"), lambda p: -H0 * p[2]) < 1e-9 * H0
    t = system.gridfunction("T")
    assert MPI.COMM_WORLD.allreduce(float(np.abs(t.GetDataArray()).max(initial=0.0)), op=MPI.MAX) < 1e-12
    sel.set_dof_value(solver, "T", None, location="elem")
    sel.set_boundary_condition(solver, "PHI", lambda x: -2 * H0 * x[:, 2], boundary=[1, 2, 3, 4, 5, 6])
    solver.time_step.update(time=solver.time + 1e-3, theta=1.0, transient_effects=True)
    solver.solve()
    assert system.info.converged
    solver.close()


def test_a_vertex_gauge_and_element_values():
    """Edge A-V, a conductor (x < 0.5): V = 0 at one vertex of the conductor (location="vertex", the old point gauge)
    in a transient step; then V fixed to a function on the conductor's elements: its interpolation at their nodes."""
    data = {"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0, "rho": RHO}}}
    solver = Solver("Elem8", order=1)
    solver.load_model(cartesian_model(3, domains=("NON_CONDUCTING", "SOLID_CONDUCTOR"), data=data, n=2))
    sel.set_boundary_condition(solver, "A", lambda x: np.stack([-x[:, 1], x[:, 0], 0 * x[:, 0]], axis=1),
                               boundary=[1, 2, 3, 4, 5, 6])
    sel.select_position(solver, 0, (-1e-9, 1e-9), location="vertex")
    sel.select_position(solver, 1, (-1e-9, 1e-9), mode="r", location="vertex")
    sel.select_position(solver, 2, (-1e-9, 1e-9), mode="r", location="vertex")   # the vertex (0, 0, 0)
    sel.set_dof_value(solver, "V", 0.0, location="vertex")
    solver.time_step.update(time=1e-3, theta=1.0, transient_effects=True)
    solver.solve()
    assert solver.system.info.converged
    v0 = sel.get_values_at(solver, "V", np.array([[0.0, 0.0, 0.0]]))
    assert abs(float(np.ravel(v0)[0])) < 1e-12
    sel.select_attribute(solver, 2)
    sel.set_dof_value(solver, "V", lambda x: 1.0 + x[:, 0] + 2 * x[:, 1], location="elem")
    dofs, values = solver.model._dof_values.essential()
    n = MPI.COMM_WORLD.allreduce(len(dofs))
    assert n == 18   # the 2 x 3 x 3 vertices of the conductor's closure (order 1: V's DOFs; the gauge among them)
    assert np.all(values >= 1.0 - 1e-12) and np.all(values <= 1.0 + 0.5 + 2.0 + 1e-12)
    solver.close()


def test_dof_value_errors():
    data = {"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0, "rho": RHO}}}
    model = cartesian_model(3, 8, domains=("NON_CONDUCTING", "SOLID_CONDUCTOR"), data=data, n=2)
    sel.select_all(model)
    with pytest.raises(ModelError, match="H1 fields"):
        sel.set_dof_value(model, "A", [0.0, 0.0, 0.0], location="vertex")
    with pytest.raises(ModelError, match="location None"):
        sel.set_dof_value(model, "V", 0.0, location="edge")
    with pytest.raises(ModelError, match="not material="):
        sel.set_dof_value(model, "V", 0.0, material=2, location="elem")
    solver = _coil_solver()
    with pytest.raises(ModelError, match="fixed at an instance"):
        sel.set_dof_value(solver, "VOLT", 1.0, location="elem")
    solver.close()
    sel.select_attribute(model, 2)
    sel.set_dof_value(model, "A", 0.0, location="elem")
    model.refine(nonconforming=False)
    with pytest.raises(ModelError, match="set it again"):
        model._dof_values.essential()


def test_dof_values_from_a_grid_function():
    """location="elem" with a grid function of the field's space: its DOFs on the elements' closure."""
    data = {"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0, "rho": RHO}}}
    model = cartesian_model(3, 8, domains=("NON_CONDUCTING", "SOLID_CONDUCTOR"), data=data, n=2)
    block = model._layout.block("A")
    gf = mfem.ParGridFunction(block.fes)
    gf.GetDataArray()[:] = np.arange(gf.Size(), dtype=float) + 1.0
    t = mfem.Vector(block.fes.GetTrueVSize())
    gf.GetTrueDofs(t)
    sel.select_attribute(model, 2)
    sel.set_dof_value(model, "A", gf, location="elem")
    dofs, values = model._dof_values.essential()
    assert MPI.COMM_WORLD.allreduce(len(dofs)) > 0   # (a rank may own none of them)
    assert np.allclose(values, np.asarray(t.GetDataArray())[dofs - block.offset])
