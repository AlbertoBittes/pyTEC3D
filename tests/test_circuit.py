"""Circuits connecting the model's coils and conductors (pytec3d.circuit): modified nodal analysis with the scalar
DOFs - current and voltage sources, resistors, coils in series and in parallel, an inductor's transient, a
time-integrated formulation; serial and parallel."""

import numpy as np
import pytest
from fem_models import cartesian_model

from pytec3d import selection as sel
from pytec3d.circuit import Circuit
from pytec3d.errors import ModelError
from pytec3d.solver import Solver

pytest.importorskip("numba")

#: Two stranded coils of resistances 2 and 6 (materials 2: x < 0.5, 3: x > 0.5, y > 0.5 - each its own cross-section:
#: the coil kernels scale with the coil's area over it), the air material 1
COIL = {"mur": 1.0, "cross_section": 0.5, "turns": 10.0, "symmetry": 1.0, "T": [0.0, 0.0, 1.0]}
R2, R3 = 2.0, 6.0


def _solver(circuit, formulation="Elem0", two_coils=False):
    coil3 = {**COIL, "resistance": R3, "cross_section": 0.25, "domain": "STRANDED_COIL"}
    data = {"materials": {"1": {"mur": 1.0}, "2": {**COIL, "resistance": R2}, "3": coil3}}
    model = cartesian_model(2, domains=("NON_CONDUCTING", "STRANDED_COIL"), data=data, n=4)
    if two_coils:
        sel.select_position(model, 0, (0.5, 1.0))
        sel.select_position(model, 1, (0.5, 1.0), mode="r")
        sel.set_attribute(model, 3)
    circuit.attach(model)
    solver = Solver(formulation, order=1)
    solver.load_model(model)
    sel.set_boundary_condition(solver, "A_z", 0.0, boundary=[1, 2, 3, 4])
    return solver


def _static(solver):
    solver.time_step["transient_effects"] = False
    solver.solve()


def test_current_source_through_a_coil():
    """A current source I through coil 2 (static): the coil's current I, VOLT = I R / symmetry = phi_1."""
    current = 5.0
    circuit = Circuit().current_source((0, 1), current).coil(2, (1, 0))
    solver = _solver(circuit)
    _static(solver)
    v = circuit.values(solver)
    assert np.isclose(v["currents"]["coil_2"], current)
    assert np.isclose(v["potentials"][1], current * R2)
    solver.close()


def test_voltage_source_resistor_and_coil():
    """U through an external resistor and coil 2 (static, EMF = 0): I = U / (R + R2)."""
    U, R = 10.0, 3.0
    circuit = Circuit().voltage_source((1, 0), U, name="U").resistor((1, 2), R).coil(2, (2, 0))
    solver = _solver(circuit)
    _static(solver)
    v = circuit.values(solver)
    current = U / (R + R2)
    assert np.isclose(v["currents"]["coil_2"], current)
    assert np.isclose(v["currents"]["U"], -current)   # (from + to - through the source: against its current)
    assert np.isclose(v["potentials"][2], current * R2)
    circuit.set_source("U", 2 * U)                     # a later step: twice the voltage
    _static(solver)
    assert np.isclose(circuit.values(solver)["currents"]["coil_2"], 2 * current)
    solver.close()


@pytest.mark.parametrize("connection", ["series", "parallel"])
def test_two_coils(connection):
    """Coils 2 and 3 driven by U (static): in series one current U / (R2 + R3), in parallel U / R2 and U / R3."""
    U = 12.0
    circuit = Circuit().voltage_source((1, 0), U)
    if connection == "series":
        circuit.coil(2, (1, 2)).coil(3, (2, 0))
    else:
        circuit.coil(2, (1, 0)).coil(3, (1, 0))
    solver = _solver(circuit, two_coils=True)
    _static(solver)
    i = circuit.values(solver)["currents"]
    if connection == "series":
        assert np.isclose(i["coil_2"], U / (R2 + R3)) and np.isclose(i["coil_3"], U / (R2 + R3))
    else:
        assert np.isclose(i["coil_2"], U / R2) and np.isclose(i["coil_3"], U / R3)
    solver.close()


def test_inductor_transient():
    """U switched on an R-L loop, one backward Euler step dt: L (I1 - 0) / dt + R I1 = U."""
    U, R, L, dt = 5.0, 2.0, 0.3, 0.1
    circuit = Circuit().voltage_source((1, 0), U).resistor((1, 2), R).inductor((2, 0), L, name="L")
    solver = _solver(circuit)
    solver.time_step.update(time=dt, theta=1.0, transient_effects=True)
    solver.solve()
    assert np.isclose(circuit.values(solver)["currents"]["L"], U * dt / (L + R * dt))
    solver.close()


def test_time_integrated_formulation():
    """A transient step of a coil driven by a current source: the time-integrated type (Elem2: its unknowns the time
    integrals of the voltages) gives the field of Elem0."""
    fields = []
    for formulation in ("Elem0", "Elem2"):
        circuit = Circuit().current_source((0, 1), 3.0).coil(2, (1, 0))
        solver = _solver(circuit, formulation)
        solver.time_step.update(time=0.01, theta=1.0, transient_effects=True)
        solver.solve()
        fields.append(sel.get_values_at(solver, "A", np.array([[0.25, 0.5], [0.75, 0.25]])))
        assert np.isclose(circuit.values(solver)["currents"]["coil_2"], 3.0)
        solver.close()
    assert np.allclose(fields[0], fields[1], rtol=1e-8, atol=1e-14)


def test_errors():
    with pytest.raises(ModelError, match="no ground"):
        _solver(Circuit().coil(2, (1, 2)))
    with pytest.raises(ModelError, match="connected already"):
        Circuit().coil(2, (1, 0)).coil(2, (2, 0), name="again")
    with pytest.raises(ModelError, match="two different nodes"):
        Circuit().resistor((1, 1), 1.0)
    with pytest.raises(ModelError, match="positive"):
        Circuit().resistor((1, 0), 0.0)
    with pytest.raises(ModelError, match="material 1 is an instance of 0"):
        solver = _solver(Circuit().voltage_source((1, 0), 1.0).coil(1, (1, 0)))
        _static(solver)
    circuit = Circuit().voltage_source((1, 0), 1.0, name="U").coil(2, (1, 0))
    with pytest.raises(ModelError, match="not a source"):
        circuit.set_source("coil_2", 1.0)
    solver = _solver(circuit)
    with pytest.raises(ModelError, match="fixed once the model is loaded"):
        circuit.attach(solver.model)
    solver.close()
