# =====================================================================================================================
# coil_2D_harmonic - the coil of coil_2D_avoltemf at a sinusoidal steady state: its impedance against the frequency
# =====================================================================================================================
#
# What this example shows
# -----------------------
# The stranded coil and passive ring of coil_2D_avoltemf (read that macro first) fed by a sinusoidal voltage, solved
# directly for the steady state at each frequency of a sweep: a time-harmonic analysis. Every quantity is a phasor,
# u(t) = Re(U e^(j omega t)); the system solves (K + j omega C) U = F at one frequency, without time steps. It shows:
#   * LinearSystem.harmonic(frequency, phase): the phasors of the unknowns (the analysis data: a constant value is an
#     amplitude at phase 0 - here the supply's voltage; a function of time g(t) is read as its waveform, so
#     cos(omega t + a) has the phase a) and the state at one phase angle of the period (its outputs, the output
#     files at that instant); another phase at the same frequency reuses the phasors;
#   * the phasor of a result (a coil's current, an integral): the result read at the phases 0 and 90 degrees,
#     Q = q(0) - j q(90);
#   * the coil's impedance Z = U / I = R + j omega L(f): the passive ring (its time constant about 1 s) adds a loss
#     resistance and lowers the inductance around 0.1 - 1 Hz, then shields as a short-circuited turn.
#
# Geometry, mesh, materials: as coil_2D_avoltemf (axisymmetric about y; coil 23 - N = 1000, S = 0.04 m^2, R = 50 Ohm;
# passive ring 24, rho = 1e-8 Ohm m; air 21). Formulation: AV(dim=2, axisymmetric=True), order 2.
# Boundary conditions: A_z = 0 on the external boundary. Supply: 10 kV amplitude (phase 0).
# Results: the impedance and the ring current per frequency (printed); output/coil_2D_harmonic (ParaView): the state
# at phase 0 and 90 degrees of the last frequency.
#
# How to run:  cd examples/coil_2D_harmonic && python macro.py        (in parallel: mpiexec -n 2 python macro.py)
# =====================================================================================================================


import os

import numpy as np

from pytec3d import AV, Domain, Field, LinearSystem, Material, Model, StrandedCoil
from pytec3d.circuit import Circuit

HERE = os.path.dirname(os.path.abspath(__file__))
AIR = 21
COIL = 23
PASSIVE = 24
U = 1e4

# 1. The model, its materials and the circuit: a voltage supply on the coil's terminals
model = Model.read(os.path.join(HERE, "coil_2D_harmonic.mesh"))
coil = StrandedCoil()
coil.properties = {"mur": np.eye(3), "turns": 1000, "cross_section": 0.04, "resistance": 50.0, "radius": 0.5,
                   "symmetry": 1.0, "T": [0.0, 0.0, 1.0]}
passive = Material(Domain.SOLID_CONDUCTOR)
passive.properties = {"mur": np.eye(3), "rho": 1e-8 * np.eye(3)}
air = Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)})
model.materials = {AIR: air, COIL: coil, PASSIVE: passive}
circuit = Circuit()
circuit.source((1, 0), voltage=U, name="supply")
circuit.coil(COIL, (1, 0), name="coil")

# 2. The system and the boundary condition
system = LinearSystem(model, AV(dim=2, axisymmetric=True, order=2), circuit=circuit)
model.add_set("outer", [1], boundary=True)
system.boundary_condition(Field.A, "outer", 0.0)

# 3. The frequency sweep: one time-harmonic solve per frequency (the second phase reuses it). A quantity linear in the
#    state has the phasor q(0) - j q(90 degrees): the coil current (its branch of the circuit) gives Z = U / I; the
#    ring's net hoop current through its cross-section (z = -phi: along +phi is negative)
for f in (0.01, 0.1, 1.0, 10.0, 100.0):
    system.harmonic(f)
    current_0 = circuit.values(system)["currents"]["coil"]
    ring_0 = system.integrate(Field.JT, model.select(attribute=PASSIVE), dl=False)[2]
    system.harmonic(f, phase=np.pi / 2)
    current_90 = circuit.values(system)["currents"]["coil"]
    ring_90 = system.integrate(Field.JT, model.select(attribute=PASSIVE), dl=False)[2]
    current = current_0 - 1j * current_90
    ring = ring_0 - 1j * ring_90
    Z = U / current
    if model.comm.rank == 0:
        print(f"f = {f:6g} Hz: |I| = {abs(current):9.4g} A, Z = {Z.real:9.5g} + j {Z.imag:9.5g} Ohm "
              f"(L = {Z.imag / (2 * np.pi * f):.5g} H), ring |I| = {abs(ring):9.4g} A")

# the state at two instants of the last period: the output files (cycle 0: phase 0, cycle 1: phase 90 degrees)
system.harmonic(100.0, phase=0.0)
system.write("coil_2D_harmonic")
system.harmonic(100.0, phase=np.pi / 2)
system.write("coil_2D_harmonic")
