"""Loads and values concentrated on DOFs (pytec3d._dof_loads, selection.set_point_load / set_dof_value): the old AMPS
and U - at vertices of an H1 field, at instances of scalar DOFs - and fixed scalar DOFs; exact solves, serial and
parallel."""

import numpy as np
import pytest
from fem_models import cartesian_model

from pytec3d import selection as sel
from pytec3d._mfem import MPI, mfem
from pytec3d.errors import ModelError
from pytec3d.formulations import AV, TPhi
from pytec3d.system import LinearSystem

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


def _static(system):
    system.time_step["transient_effects"] = False
    system.solve()


def _scalar(system, name):
    """The unknowns of a scalar DOF field (one per instance), from the first rank."""
    b = system.layout.block(name)
    return MPI.COMM_WORLD.bcast(np.asarray(system.x.GetDataArray())[b.offset:b.offset + b.size].copy(), root=0)


def test_amps_at_vertices():
    """AMPS at the vertices of the face x = 0 of a conductor cube (2 x 2 x 2 cells), each the share of a uniform
    current density j (its tributary area: the consistent nodal load), grounded at x = 1: V = j rho (1 - x) exactly.
    On the loaded (distributed) model: a vertex shared by ranks counted once. Removed: no current."""
    j = 3.0e6
    data = {"materials": {"1": {"mur": 1.0, "rho": RHO}, "2": {"mur": 1.0, "rho": RHO}}}
    system = LinearSystem(AV(dim=3), order=1)
    system.load_model(cartesian_model(3, domains=("SOLID_CONDUCTOR",) * 2, data=data, n=2))
    sel.set_boundary_condition(system, "A", [0.0, 0.0, 0.0], boundary=[1, 2, 3, 4, 5, 6])
    sel.set_boundary_condition(system, "V", 0.0, boundary=3)
    sel.select_position(system, 0, (-1e-9, 1e-9), location="vertex")
    x = sel.positions(system, "vertex")[sel.selected(system, "vertex")]
    share = np.prod(np.where(np.isclose(x[:, 1:], 0.0) | np.isclose(x[:, 1:], 1.0), 0.25, 0.5), axis=1)
    sel.set_point_load(system, "AMPS", j * share)
    _static(system)
    assert _max_error(system.gridfunction("V"), lambda p: j * RHO * (1.0 - p[0])) < 1e-9 * j * RHO
    sel.set_point_load(system, "AMPS", None)
    _static(system)
    assert _max_error(system.gridfunction("V"), lambda p: 0.0) < 1e-12
    system.close()


def _coil_system(**kw):
    data = {"materials": {"1": {"mur": 1.0}, "2": COIL}}
    system = LinearSystem(AV(dim=2), order=1)
    system.load_model(cartesian_model(2, domains=("NON_CONDUCTING", "STRANDED_COIL"), data=data, n=4))
    sel.set_boundary_condition(system, "A_z", 0.0, boundary=[1, 2, 3, 4])
    return system


def test_current_drives_a_coil():
    """The coil's current ICOIL fixed (material 2), static: Jt = turns / S ICOIL in the coil; the field of its
    current."""
    current = 5.0
    system = _coil_system()
    system.fix("ICOIL", current, instance=2)
    _static(system)
    assert np.allclose(_scalar(system, "ICOIL"), [current])
    jt = system.probe("Jt", np.array([[0.25, 0.5]]), component=2)
    assert np.isclose(jt[0], COIL["turns"] / COIL["cross_section"] * current)
    assert np.abs(system.probe("B", np.array([[0.5, 0.5]]))).max() > 0.0
    system.close()


def test_voltage_drives_a_coil():
    """The terminal voltage U at the coil (a point load on its voltage equation R ICOIL + EMF = U), static: EMF = 0,
    ICOIL = U / R; removed: no drive, no current."""
    U = 4.0
    system = _coil_system()
    system.point_load("U", U, instance=2)
    _static(system)
    assert np.allclose(_scalar(system, "ICOIL"), [U / COIL["resistance"]])
    assert np.isclose(system.integrate("emf_density"), 0.0, atol=1e-12)
    system.point_load("U", None, instance=2)
    _static(system)
    assert np.allclose(_scalar(system, "ICOIL"), [0.0], atol=1e-12)
    system.close()


def test_amps_of_a_circuit_coupled_conductor():
    """AMPS at a 2D circuit-coupled conductor (material 2, x < 0.5), static: its net current, int Jt_z dA = -AMPS
    (MAPDL's F,AMPS: the current into the terminal; the simple suite's coil_2D_avolt cases agree with MAPDL so)."""
    current = 7.0
    data = {"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0, "rho": RHO}}}
    system = LinearSystem(AV(dim=2), order=1)
    system.load_model(cartesian_model(2, domains=("NON_CONDUCTING", "CIRCUIT_COUPLED_CONDUCTOR"), data=data, n=4))
    sel.set_boundary_condition(system, "A_z", 0.0, boundary=[1, 2, 3, 4])
    sel.set_point_load(system, "AMPS", current, material=2)
    _static(system)
    sel.select_attribute(system, 2)
    assert np.isclose(sel.integrate(system, "Jt", component=2), -current, rtol=1e-9)
    system.close()


def test_errors():
    system = _coil_system()
    with pytest.raises(ModelError, match="no point load 'X'"):
        sel.set_point_load(system, "X", 1.0, material=2)
    with pytest.raises(ModelError, match="material=None is not one of its instances"):
        sel.set_point_load(system, "U", 1.0)
    with pytest.raises(ModelError, match="material=1 is not one of its instances"):
        sel.set_point_load(system, "U", 1.0, material=1)
    with pytest.raises(ModelError, match="a number at an instance"):
        sel.set_point_load(system, "U", [1.0, 2.0], material=2)
    with pytest.raises(ModelError, match="not a scalar DOF field"):
        sel.set_dof_value(system, "A", 1.0, material=2)
    system.close()
    data = {"materials": {"1": {"mur": 1.0, "rho": RHO}, "2": {"mur": 1.0, "rho": RHO}}}
    model = cartesian_model(3, AV(dim=3), domains=("SOLID_CONDUCTOR",) * 2, data=data, n=2)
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
    system = LinearSystem(TPhi(dim=3), order=1)
    system.load_model(cartesian_model(3, domains=("NON_CONDUCTING", "SOLID_CONDUCTOR"), data=data, n=2))
    sel.set_boundary_condition(system, "PHI", lambda x: -H0 * x[:, 2], boundary=[1, 2, 3, 4, 5, 6])
    sel.select_attribute(system, 2)
    sel.set_dof_value(system, "T", 0.0, location="elem")
    _static(system)
    assert _max_error(system.gridfunction("PHI"), lambda p: -H0 * p[2]) < 1e-9 * H0
    t = system.gridfunction("T")
    assert MPI.COMM_WORLD.allreduce(float(np.abs(t.GetDataArray()).max(initial=0.0)), op=MPI.MAX) < 1e-12
    sel.set_dof_value(system, "T", None, location="elem")
    sel.set_boundary_condition(system, "PHI", lambda x: -2 * H0 * x[:, 2], boundary=[1, 2, 3, 4, 5, 6])
    system.time_step.update(time=system.time + 1e-3, theta=1.0, transient_effects=True)
    system.solve()
    assert system.info.converged
    system.close()


def test_a_vertex_gauge_and_element_values():
    """Edge A-V, a conductor (x < 0.5): V = 0 at one vertex of the conductor (location="vertex", the old point gauge)
    in a transient step; then V fixed to a function on the conductor's elements: its interpolation at their nodes."""
    data = {"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0, "rho": RHO}}}
    system = LinearSystem(AV(dim=3), order=1)
    system.load_model(cartesian_model(3, domains=("NON_CONDUCTING", "SOLID_CONDUCTOR"), data=data, n=2))
    sel.set_boundary_condition(system, "A", lambda x: np.stack([-x[:, 1], x[:, 0], 0 * x[:, 0]], axis=1),
                               boundary=[1, 2, 3, 4, 5, 6])
    sel.select_position(system, 0, (-1e-9, 1e-9), location="vertex")
    sel.select_position(system, 1, (-1e-9, 1e-9), mode="r", location="vertex")
    sel.select_position(system, 2, (-1e-9, 1e-9), mode="r", location="vertex")   # the vertex (0, 0, 0)
    sel.set_dof_value(system, "V", 0.0, location="vertex")
    system.time_step.update(time=1e-3, theta=1.0, transient_effects=True)
    system.solve()
    assert system.info.converged
    v0 = sel.get_values_at(system, "V", np.array([[0.0, 0.0, 0.0]]))
    assert abs(float(np.ravel(v0)[0])) < 1e-12
    sel.select_attribute(system, 2)
    sel.set_dof_value(system, "V", lambda x: 1.0 + x[:, 0] + 2 * x[:, 1], location="elem")
    dofs, values = system.model._dof_values.essential()
    n = MPI.COMM_WORLD.allreduce(len(dofs))
    assert n == 18   # the 2 x 3 x 3 vertices of the conductor's closure (order 1: V's DOFs; the gauge among them)
    assert np.all(values >= 1.0 - 1e-12) and np.all(values <= 1.0 + 0.5 + 2.0 + 1e-12)
    system.close()


def test_dof_value_errors():
    data = {"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0, "rho": RHO}}}
    model = cartesian_model(3, AV(dim=3), domains=("NON_CONDUCTING", "SOLID_CONDUCTOR"), data=data, n=2)
    sel.select_all(model)
    with pytest.raises(ModelError, match="H1 fields"):
        sel.set_dof_value(model, "A", [0.0, 0.0, 0.0], location="vertex")
    with pytest.raises(ModelError, match="location None"):
        sel.set_dof_value(model, "V", 0.0, location="edge")
    with pytest.raises(ModelError, match="not material="):
        sel.set_dof_value(model, "V", 0.0, material=2, location="elem")
    system = _coil_system()
    with pytest.raises(ModelError, match="fixed at an instance"):
        sel.set_dof_value(system, "ICOIL", 1.0, location="elem")
    system.close()
    sel.select_attribute(model, 2)
    sel.set_dof_value(model, "A", 0.0, location="elem")
    model.refine(nonconforming=False)
    with pytest.raises(ModelError, match="set it again"):
        model._dof_values.essential()


def test_dof_values_from_a_grid_function():
    """location="elem" with a grid function of the field's space: its DOFs on the elements' closure."""
    data = {"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0, "rho": RHO}}}
    model = cartesian_model(3, AV(dim=3), domains=("NON_CONDUCTING", "SOLID_CONDUCTOR"), data=data, n=2)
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
