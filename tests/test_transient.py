"""Time (pytec3d.transient): the schemes as objects, the time histories of the analysis data, System.step and
System.march; serial and parallel."""

import numpy as np
import pytest
from fem_models import cartesian_model

from pytec3d import selection as sel
from pytec3d.circuit import Circuit
from pytec3d.formulations import AV
from pytec3d.transient import (
    BackwardEuler,
    CrankNicolson,
    Newmark,
    Ramp,
    Sine,
    Static,
    Step,
    Table,
    Theta,
    TimeFunction,
)


def test_histories():
    ramp = Ramp(1.0, 3.0)
    assert [ramp(t) for t in (0.0, 2.0, 5.0)] == [0.0, 0.5, 1.0]
    assert Step(1.0)(0.5) == 0.0 and Step(1.0)(1.0) == 1.0
    table = Table([0.0, 1.0, 2.0], [0.0, 10.0, 0.0])
    assert table(0.5) == 5.0 and table(3.0) == 0.0
    vector = Table([0.0, 1.0], [[0.0, 0.0, 0.0], [2.0, 4.0, 6.0]])
    assert np.allclose(vector(0.5), [1.0, 2.0, 3.0])
    assert np.isclose(Sine(2.0, 50.0, offset=1.0)(1 / 200), 3.0)
    assert np.allclose((ramp * [0.0, 0.0, 4.0])(2.0), [0.0, 0.0, 2.0])
    assert (2.0 * ramp + 1.0)(2.0) == 2.0 and (ramp - ramp)(2.5) == 0.0 and (-ramp)(5.0) == -1.0
    assert np.isclose((ramp * Sine(1.0, 0.125))(2.0), 0.5)
    f = (ramp * (lambda p: p[:, 0]))(2.0)   # a function of the coordinates, scaled
    assert np.allclose(f(np.array([[2.0, 0.0], [4.0, 1.0]])), [1.0, 2.0])
    assert TimeFunction(lambda t: t * t)(3.0) == 9.0
    with pytest.raises(ValueError, match="increasing"):
        Table([1.0, 0.0], [0.0, 1.0])
    with pytest.raises(ValueError, match="after"):
        Ramp(1.0, 1.0)


def test_schemes():
    assert BackwardEuler() == Theta(1.0) and CrankNicolson().time_step() == {"transient_effects": True, "theta": 0.5}
    assert Static().time_step() == {"transient_effects": False}
    assert Newmark().time_step()["beta"] == 0.25
    with pytest.raises(ValueError, match="theta"):
        Theta(0.0)


R, L, DT = 2.0, 0.3, 0.05


def _rl_system(circuit):
    pytest.importorskip("numba")
    from pytec3d.system import LinearSystem
    data = {"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0, "cross_section": 0.5, "turns": 10.0, "symmetry": 1.0,
                                                   "T": [0.0, 0.0, 1.0], "resistance": 1.0}}}
    model = cartesian_model(2, domains=("NON_CONDUCTING", "STRANDED_COIL"), data=data, n=4)
    circuit.attach(model)
    system = LinearSystem(AV(dim=2), order=1, log_file=False)
    system.load_model(model)
    sel.set_boundary_condition(system, "A_z", 0.0, boundary=[1, 2, 3, 4])
    return system


def test_march_with_a_source_history():
    """An R-L loop driven by U(t) = Sine (a history of the source), marched with backward Euler: the inductor current
    follows the recursion L (I_k - I_k-1) / dt + R I_k = U(t_k), U evaluated at the end of each step."""
    U = Sine(amplitude=5.0, frequency=2.0)
    circuit = Circuit().source((1, 0), voltage=0.0, name="U").resistor((1, 2), R).inductor((2, 0), L, name="L")
    circuit.set_voltage("U", U)
    system = _rl_system(circuit)
    expected, current = [], 0.0
    times = DT * np.arange(1, 9)
    for t in system.march(times, BackwardEuler()):
        current = (L * current / DT + U(t)) / (L / DT + R)
        expected.append(current)
        assert np.isclose(circuit.values(system)["currents"]["L"], current)
    assert np.isclose(system.time, times[-1])
    circuit.set_voltage("U", 1.0)                           # a plain value replaces the history
    system.step(system.time + DT)
    assert np.isclose(circuit.values(system)["currents"]["L"], (L * current / DT + 1.0) / (L / DT + R))
    system.step(system.time + 1.0, Static())                # static: U / R
    assert np.isclose(circuit.values(system)["currents"]["L"], 1.0 / R)
    system.close()


def test_point_load_and_fix_histories():
    """A history on a point load (the coil's U) and on a fixed DOF (the coil current) is re-applied at each step's
    end; a plain value at the same target replaces it."""
    system = _rl_system(Circuit().coil(2, (1, 0)).resistor((1, 0), 1e9))   # (an open circuit: the coil alone)
    system.fix("ICOIL", Ramp(0.0, 2.0) * 4.0, instance=2)
    system.time_step["transient_effects"] = False
    for t in system.march([1.0, 2.0, 3.0]):
        assert np.isclose(system.coil(2).current, 4.0 * min(t / 2.0, 1.0))
    system.fix("ICOIL", 1.0, instance=2)
    system.step(4.0)
    assert np.isclose(system.coil(2).current, 1.0)
    system.close()


def test_harmonic_rl_circuit():
    """An R-L loop driven by U at f: the phasor I = U / (R + j omega L); set_phase shows Re(I e^(j phi))."""
    U, f = 5.0, 3.0
    circuit = Circuit().voltage_source((1, 0), U, name="U").resistor((1, 2), R).inductor((2, 0), L, name="L")
    system = _rl_system(circuit)
    solution = system.solve_harmonic(f)
    expected = U / (R + 2j * np.pi * f * L)
    current = system.phasor(lambda: circuit.values(system)["currents"]["L"])
    assert np.isclose(current, expected, rtol=1e-8)
    system.set_phase(0.7)
    assert np.isclose(circuit.values(system)["currents"]["L"], (expected * np.exp(0.7j)).real, rtol=1e-8)
    assert solution.frequency == f and system.harmonic is solution
    system.step(1.0, Static())                              # a step: back to the time domain
    assert system.harmonic is None
    with pytest.raises(ValueError, match="positive"):
        system.solve_harmonic(0.0)
    system.close()


def test_harmonic_coil_emf_is_j_omega_linkage():
    """A stranded coil (its own inductance through the field) driven by a voltage phasor: U = R I + EMF with
    EMF = j omega linkage, and the complex system's residual vanishes."""
    U, f = 10.0, 50.0
    circuit = Circuit().voltage_source((1, 0), U).coil(2, (1, 0))
    system = _rl_system(circuit)
    system.solve_harmonic(f)
    current, emf, linkage = (system.phasor(lambda name=name: getattr(system.coil(2), name))
                             for name in ("current", "emf", "linkage"))
    assert np.isclose(emf, 2j * np.pi * f * linkage, rtol=1e-6)
    assert np.isclose(1.0 * current + emf, U, rtol=1e-6)     # (R = 1)
    assert abs(emf) > 1e-3 * U and abs(current.imag) > 1e-6 * abs(current)   # (an inductive coil: lagging)
    system.close()


def test_nonlinear_system_has_no_harmonic_solve():
    pytest.importorskip("numba")
    from pytec3d.errors import SolveError
    from pytec3d.system import NonlinearSystem
    with pytest.raises(SolveError, match="linear systems only"):
        NonlinearSystem(AV(dim=2), log_file=False).solve_harmonic(50.0)
