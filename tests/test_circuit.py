"""Circuits connecting the coils and conductors (pytec3d.circuit): modified nodal analysis with the scalar unknowns -
current and voltage sources, resistors, coils in series and in parallel, a switchable source, an inductor's
transient, the time-integrated formulation; serial and parallel."""

import numpy as np
import pytest
from points import at

from pytec3d import AV, Domain, Field, LinearSystem, Material, Model, StrandedCoil
from pytec3d._mfem import mfem
from pytec3d.circuit import Circuit
from pytec3d.errors import ModelError

#: Two stranded coils of resistances 2 and 6: material 2 on x < 0.5 (cross-section 0.5), material 3 on x, y > 0.5
#: (0.25); air elsewhere.
R2, R3 = 2.0, 6.0


def coil_system(circuit, formulation=None, two_coils=False):
    model = Model(mfem.Mesh.MakeCartesian2D(4, 4, mfem.Element.QUADRILATERAL, True, 1.0, 1.0))
    model.set_attribute(model.select(where=lambda p: p[:, 0] < 0.5), 2)
    if two_coils:
        model.set_attribute(model.select(where=lambda p: (p[:, 0] > 0.5) & (p[:, 1] > 0.5)), 3)
    coil = {"mur": np.eye(3), "turns": 10.0, "symmetry": 1.0, "T": [0.0, 0.0, 1.0]}
    model.materials = {1: Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)}),
                       2: StrandedCoil(properties={**coil, "cross_section": 0.5, "resistance": R2}),
                       3: StrandedCoil(properties={**coil, "cross_section": 0.25, "resistance": R3})}
    model.add_set("boundary", [1, 2, 3, 4], boundary=True)
    system = LinearSystem(model, formulation or AV(dim=2), circuit=circuit)
    system.boundary_condition(Field.A, "boundary", 0.0)
    return system


def test_current_source_through_a_coil():
    """A current source I through coil 2 (static): the coil current ICOIL = I, its terminal voltage phi_1 = I R."""
    circuit = Circuit().current_source((0, 1), 5.0).coil(2, (1, 0))
    system = coil_system(circuit)
    system.step(1.0, static=True)
    v = circuit.values(system)
    assert v["currents"]["coil_2"] == pytest.approx(5.0) and v["potentials"][1] == pytest.approx(5.0 * R2)
    assert system.solution[Field.ICOIL][0] == pytest.approx(5.0)


def test_voltage_source_resistor_and_coil():
    """U through an external resistor and coil 2 (static, EMF = 0): I = U / (R + R2); twice U at a later step."""
    U, R = 10.0, 3.0
    circuit = Circuit().voltage_source((1, 0), U, name="U").resistor((1, 2), R).coil(2, (2, 0))
    system = coil_system(circuit)
    system.step(1.0, static=True)
    v = circuit.values(system)
    current = U / (R + R2)
    assert v["currents"]["coil_2"] == pytest.approx(current)
    assert v["currents"]["U"] == pytest.approx(-current)   # (from + to - through the source: against its current)
    assert v["potentials"][2] == pytest.approx(current * R2)
    circuit.set_source("U", lambda t: U * t)                # (a function of time: 2 U at t = 2)
    system.step(2.0, static=True)
    assert circuit.values(system)["currents"]["coil_2"] == pytest.approx(2 * current)


@pytest.mark.parametrize("connection", ["series", "parallel"])
def test_two_coils(connection):
    """Coils 2 and 3 driven by U (static): in series one current U / (R2 + R3), in parallel U / R2 and U / R3."""
    U = 12.0
    circuit = Circuit().voltage_source((1, 0), U)
    if connection == "series":
        circuit.coil(2, (1, 2)).coil(3, (2, 0))
    else:
        circuit.coil(2, (1, 0)).coil(3, (1, 0))
    system = coil_system(circuit, two_coils=True)
    system.step(1.0, static=True)
    i = circuit.values(system)["currents"]
    expected = (U / (R2 + R3),) * 2 if connection == "series" else (U / R2, U / R3)
    assert (i["coil_2"], i["coil_3"]) == pytest.approx(expected)


def test_source_switches_mode():
    """A switchable source on coil 2 (static): current driven (phi_1 = I R2), voltage driven (I = U / R2), current
    driven again."""
    circuit = Circuit().source((1, 0), current=5.0, name="supply").coil(2, (1, 0))
    system = coil_system(circuit)
    system.step(1.0, static=True)
    v = circuit.values(system)
    assert v["currents"]["coil_2"] == pytest.approx(5.0) and v["potentials"][1] == pytest.approx(5.0 * R2)
    assert v["currents"]["supply"] == pytest.approx(5.0)
    circuit.set_voltage("supply", 8.0)
    system.step(1.0, static=True)
    v = circuit.values(system)
    assert v["currents"]["coil_2"] == pytest.approx(8.0 / R2) and v["currents"]["supply"] == pytest.approx(8.0 / R2)
    circuit.set_current("supply", 1.5)
    system.step(1.0, static=True)
    assert circuit.values(system)["currents"]["coil_2"] == pytest.approx(1.5)


def test_inductor_transient():
    """U switched on an R-L loop, one backward Euler step dt: L (I1 - 0) / dt + R I1 = U."""
    U, R, L, dt = 5.0, 2.0, 0.3, 0.1
    circuit = Circuit().voltage_source((1, 0), U).resistor((1, 2), R).inductor((2, 0), L, name="L")
    system = coil_system(circuit)
    system.step(dt)
    assert circuit.values(system)["currents"]["L"] == pytest.approx(U * dt / (L + R * dt))


@pytest.mark.parametrize("drive", ["current", "voltage"])
def test_time_integrated_formulation(drive):
    """A transient step of coil 2 driven by a source: the time-integrated formulation (its unknowns the time integrals
    of the voltages) gives the field and the current of AV(dim=2)."""
    results = []
    for formulation in (AV(dim=2), AV(dim=2, time_integrated=True)):
        circuit = Circuit().source((1, 0), **{drive: 3.0}).coil(2, (1, 0))
        system = coil_system(circuit, formulation)
        system.step(0.01)
        results.append([at(system.solution[Field.A], p) for p in ([0.25, 0.5], [0.75, 0.25])]
                       + [circuit.values(system)["currents"]["coil_2"]])
    assert results[1] == pytest.approx(results[0], rel=1e-8)


def test_errors():
    with pytest.raises(ModelError, match="connected already"):
        Circuit().coil(2, (1, 0)).coil(2, (2, 0), name="again")
    with pytest.raises(ModelError, match="two different nodes"):
        Circuit().resistor((1, 1), 1.0)
    with pytest.raises(ModelError, match="positive"):
        Circuit().resistor((1, 0), 0.0)
    with pytest.raises(ModelError, match="one of them"):
        Circuit().source((1, 0))
    with pytest.raises(ModelError, match="not a switchable source"):
        Circuit().voltage_source((1, 0), 1.0, name="U").set_current("U", 1.0)
    with pytest.raises(ModelError, match="not a source"):
        Circuit().voltage_source((1, 0), 1.0).coil(2, (1, 0)).set_source("coil_2", 1.0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
