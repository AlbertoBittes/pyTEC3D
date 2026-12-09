"""Circuits connecting the model's coils and conductors (pytec3d.circuit): modified nodal analysis with the scalar
DOFs - current and voltage sources, resistors, coils in series and in parallel, an inductor's transient, a
time-integrated formulation; serial and parallel."""

import numpy as np
import pytest
from fem_models import cartesian_model

from pytec3d import selection as sel
from pytec3d.circuit import Circuit
from pytec3d.errors import ModelError
from pytec3d.formulations import AV
from pytec3d.system import LinearSystem

pytest.importorskip("numba")

#: Two stranded coils of resistances 2 and 6 (materials 2: x < 0.5, 3: x > 0.5, y > 0.5 - each its own cross-section:
#: the coil kernels scale with the coil's area over it), the air material 1
COIL = {"mur": 1.0, "cross_section": 0.5, "turns": 10.0, "symmetry": 1.0, "T": [0.0, 0.0, 1.0]}
R2, R3 = 2.0, 6.0


def _system(circuit, formulation=AV(dim=2), two_coils=False):  # noqa: B008 (a frozen value)
    coil3 = {**COIL, "resistance": R3, "cross_section": 0.25, "domain": "STRANDED_COIL"}
    data = {"materials": {"1": {"mur": 1.0}, "2": {**COIL, "resistance": R2}, "3": coil3}}
    model = cartesian_model(2, domains=("NON_CONDUCTING", "STRANDED_COIL"), data=data, n=4)
    if two_coils:
        sel.select_position(model, 0, (0.5, 1.0))
        sel.select_position(model, 1, (0.5, 1.0), mode="r")
        sel.set_attribute(model, 3)
    circuit.attach(model)
    system = LinearSystem(formulation, order=1)
    system.load_model(model)
    sel.set_boundary_condition(system, "A_z", 0.0, boundary=[1, 2, 3, 4])
    return system


def _static(system):
    system.time_step["transient_effects"] = False
    system.solve()


def test_current_source_through_a_coil():
    """A current source I through coil 2 (static): the coil current ICOIL = I, its terminal voltage phi_1 = I R."""
    current = 5.0
    circuit = Circuit().current_source((0, 1), current).coil(2, (1, 0))
    system = _system(circuit)
    _static(system)
    v = circuit.values(system)
    assert np.isclose(v["currents"]["coil_2"], current)
    assert np.isclose(v["potentials"][1], current * R2)
    system.close()


def test_voltage_source_resistor_and_coil():
    """U through an external resistor and coil 2 (static, EMF = 0): I = U / (R + R2)."""
    U, R = 10.0, 3.0
    circuit = Circuit().voltage_source((1, 0), U, name="U").resistor((1, 2), R).coil(2, (2, 0))
    system = _system(circuit)
    _static(system)
    v = circuit.values(system)
    current = U / (R + R2)
    assert np.isclose(v["currents"]["coil_2"], current)
    assert np.isclose(v["currents"]["U"], -current)   # (from + to - through the source: against its current)
    assert np.isclose(v["potentials"][2], current * R2)
    circuit.set_source("U", 2 * U)                     # a later step: twice the voltage
    _static(system)
    assert np.isclose(circuit.values(system)["currents"]["coil_2"], 2 * current)
    system.close()


@pytest.mark.parametrize("connection", ["series", "parallel"])
def test_two_coils(connection):
    """Coils 2 and 3 driven by U (static): in series one current U / (R2 + R3), in parallel U / R2 and U / R3."""
    U = 12.0
    circuit = Circuit().voltage_source((1, 0), U)
    if connection == "series":
        circuit.coil(2, (1, 2)).coil(3, (2, 0))
    else:
        circuit.coil(2, (1, 0)).coil(3, (1, 0))
    system = _system(circuit, two_coils=True)
    _static(system)
    i = circuit.values(system)["currents"]
    if connection == "series":
        assert np.isclose(i["coil_2"], U / (R2 + R3)) and np.isclose(i["coil_3"], U / (R2 + R3))
    else:
        assert np.isclose(i["coil_2"], U / R2) and np.isclose(i["coil_3"], U / R3)
    system.close()


def test_source_switches_mode():
    """A switchable source on coil 2 (static): current driven (I fixed: phi_1 = I R2), then voltage driven (I = U / R2),
    then current driven again - its current the one it delivers; the time-integrated formulation
    (AV(dim=2, time_integrated=True)) agrees on the transient step after the switch."""
    circuit = Circuit().source((1, 0), current=5.0, name="supply").coil(2, (1, 0))
    system = _system(circuit)
    _static(system)
    v = circuit.values(system)
    assert np.isclose(v["currents"]["coil_2"], 5.0) and np.isclose(v["potentials"][1], 5.0 * R2)
    assert np.isclose(v["currents"]["supply"], 5.0)
    circuit.set_voltage("supply", 8.0)
    _static(system)
    v = circuit.values(system)
    assert np.isclose(v["currents"]["coil_2"], 8.0 / R2) and np.isclose(v["currents"]["supply"], 8.0 / R2)
    coil = system.coil(2)
    assert np.isclose(coil.current, 4.0) and np.isclose(coil.voltage, 8.0) and abs(coil.emf) < 1e-12
    assert np.isclose(coil.resistance, R2) and coil.linkage != 0.0
    circuit.set_current("supply", 1.5)
    _static(system)
    assert np.isclose(circuit.values(system)["currents"]["coil_2"], 1.5)
    system.close()
    currents = []
    for formulation in (AV(dim=2), AV(dim=2, time_integrated=True)):
        circuit = Circuit().source((1, 0), voltage=8.0, name="supply").coil(2, (1, 0))
        system = _system(circuit, formulation)
        system.time_step.update(time=0.01, theta=1.0, transient_effects=True)
        system.solve()
        currents.append(circuit.values(system)["currents"]["coil_2"])
        coil = system.coil(2)                  # the terminal voltage: R I + EMF = the source's, EMF > 0
        assert np.isclose(coil.voltage, 8.0, rtol=1e-8) and coil.emf > 0.0 and np.isclose(coil.current, currents[-1])
        system.close()
    assert np.isclose(currents[0], currents[1], rtol=1e-8)
    with pytest.raises(ModelError, match="one of them"):
        Circuit().source((1, 0))
    with pytest.raises(ModelError, match="not a switchable source"):
        Circuit().voltage_source((1, 0), 1.0, name="U").set_current("U", 1.0)


def test_inductor_transient():
    """U switched on an R-L loop, one backward Euler step dt: L (I1 - 0) / dt + R I1 = U."""
    U, R, L, dt = 5.0, 2.0, 0.3, 0.1
    circuit = Circuit().voltage_source((1, 0), U).resistor((1, 2), R).inductor((2, 0), L, name="L")
    system = _system(circuit)
    system.time_step.update(time=dt, theta=1.0, transient_effects=True)
    system.solve()
    assert np.isclose(circuit.values(system)["currents"]["L"], U * dt / (L + R * dt))
    system.close()


def test_time_integrated_formulation():
    """A transient step of a coil driven by a current source: the time-integrated formulation (its unknowns the time
    integrals of the voltages) gives the field of AV(dim=2)."""
    fields = []
    for formulation in (AV(dim=2), AV(dim=2, time_integrated=True)):
        circuit = Circuit().current_source((0, 1), 3.0).coil(2, (1, 0))
        system = _system(circuit, formulation)
        system.time_step.update(time=0.01, theta=1.0, transient_effects=True)
        system.solve()
        fields.append(sel.get_values_at(system, "A", np.array([[0.25, 0.5], [0.75, 0.25]])))
        assert np.isclose(circuit.values(system)["currents"]["coil_2"], 3.0)
        system.close()
    assert np.allclose(fields[0], fields[1], rtol=1e-8, atol=1e-14)


def test_errors():
    with pytest.raises(ModelError, match="no ground"):
        _system(Circuit().coil(2, (1, 2)))
    with pytest.raises(ModelError, match="connected already"):
        Circuit().coil(2, (1, 0)).coil(2, (2, 0), name="again")
    with pytest.raises(ModelError, match="two different nodes"):
        Circuit().resistor((1, 1), 1.0)
    with pytest.raises(ModelError, match="positive"):
        Circuit().resistor((1, 0), 0.0)
    with pytest.raises(ModelError, match="material 1 is an instance of 0"):
        system = _system(Circuit().voltage_source((1, 0), 1.0).coil(1, (1, 0)))
        _static(system)
    circuit = Circuit().voltage_source((1, 0), 1.0, name="U").coil(2, (1, 0))
    with pytest.raises(ModelError, match="not a source"):
        circuit.set_source("coil_2", 1.0)
    system = _system(circuit)
    with pytest.raises(ModelError, match="fixed once the model is loaded"):
        circuit.attach(system.model)
    system.close()
