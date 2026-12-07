# =====================================================================================================================
# coil_2D_harmonic - the coil of coil_2D_avoltemf at a sinusoidal steady state: its impedance against the frequency
# =====================================================================================================================
#
# What this example shows
# -----------------------
# The stranded coil and passive ring of coil_2D_avoltemf (read that macro first) fed by a sinusoidal voltage, solved
# directly for the steady state at each frequency of a sweep: a time-harmonic analysis. Every quantity is a phasor,
# u(t) = Re(U e^(j omega t)); the system solves (K + j omega C) U = F at one frequency, without time steps. It shows:
#   * LinearSystem.solve_harmonic(frequency): the phasors of the unknowns (the analysis data now: amplitudes at phase
#     0 - here the supply's voltage);
#   * System.phasor(quantity): the phasor of a result (a coil's current, an integral) - the result read at the phases
#     0 and -90 degrees;
#   * System.set_phase(angle): the state at one instant of the period (the output files at that instant);
#   * the coil's impedance Z = U / I = R + j omega L(f): the passive ring (its time constant about 1 s) adds a loss
#     resistance and lowers the inductance around 0.1 - 1 Hz, then shields as a short-circuited turn.
#
# Geometry, mesh, materials: as coil_2D_avoltemf (axisymmetric about y; coil 23 - N = 1000, S = 0.04 m^2, R = 50 Ohm;
# passive ring 24, rho = 1e-8 Ohm m; air 21). Formulation: AV(dim=2, axisymmetric=True) = Elem1, order 2.
# Boundary conditions: A_z = 0 on the external boundary. Supply: 10 kV amplitude (phase 0).
# Results: the impedance and the ring current per frequency (printed); output/coil_2D_harmonic (ParaView): the state
# at phase 0 and 90 degrees of the last frequency.
#
# How to run:  cd examples/coil_2D_harmonic && python macro.py        (in parallel: mpiexec -n 2 python macro.py)
# =====================================================================================================================

import os

import numpy as np

from pytec3d.circuit import Circuit
from pytec3d.formulations import AV
from pytec3d.materials import Coil, Conductor, Material
from pytec3d.model import Model
from pytec3d.system import LinearSystem

HERE = os.path.dirname(os.path.abspath(__file__))
COIL, PASSIVE, AIR = 23, 24, 21
U = 1e4

# ---------------------------------------------------------------------------------------------------------------------
# 1. The model, its materials and the circuit: a voltage supply on the coil's terminals
# ---------------------------------------------------------------------------------------------------------------------
model = Model.read(os.path.join(HERE, "coil_2D_harmonic_000000.mfem_root"))
model.assign({
    AIR: Material(),
    COIL: Coil(turns=1000, cross_section=0.04, resistance=50.0, radius=0.5, direction=(0.0, 0.0, 1.0)),
    PASSIVE: Conductor(rho=1e-8),
})
circuit = Circuit().voltage_source((1, 0), U, name="supply").coil(COIL, (1, 0))
circuit.attach(model)

# ---------------------------------------------------------------------------------------------------------------------
# 2. The system and the boundary condition
# ---------------------------------------------------------------------------------------------------------------------
system = LinearSystem(AV(dim=2, axisymmetric=True), order=2)
system.load_model(model)
system.fix("A", 0.0, on=1)
comm = system.model.comm

# ---------------------------------------------------------------------------------------------------------------------
# 3. The frequency sweep: one time-harmonic solve per frequency; the coil current phasor gives Z = U / I; the ring
#    current: the integral of its hoop current density over the cross-section (z = -phi: along +phi is negative)
# ---------------------------------------------------------------------------------------------------------------------
for f in (0.01, 0.1, 1.0, 10.0, 100.0):
    system.solve_harmonic(f)
    current = system.phasor(lambda: system.coil(COIL).current)
    ring = system.phasor(lambda: system.average("Jt", on=PASSIVE, component=2) * 0.04)
    Z = U / current
    if comm.rank == 0:
        print(f"f = {f:6g} Hz: |I| = {abs(current):9.4g} A, Z = {Z.real:9.5g} + j {Z.imag:9.5g} Ohm "
              f"(L = {Z.imag / (2 * np.pi * f):.5g} H), ring |I| = {abs(ring):9.4g} A")

# the state at two instants of the last period: the output files (cycle 0: phase 0, cycle 1: phase 90 degrees)
for angle in (0.0, np.pi / 2):
    system.set_phase(angle)
    system.write_output(os.path.join("output", "coil_2D_harmonic"))
system.close()
