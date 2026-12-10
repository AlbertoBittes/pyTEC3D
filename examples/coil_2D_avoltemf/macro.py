# =====================================================================================================================
# coil_2D_avoltemf - 2D axisymmetric stranded coil fed through its terminals, facing a passive ring
# =====================================================================================================================
#
# What this example shows
# -----------------------
# A 2D axisymmetric transient analysis of a multi-turn STRANDED COIL fed through its terminals, facing a passive
# massive ring. A stranded coil is a winding of many thin turns: no eddy currents flow inside it, and its current
# density is uniform, J = (N / S) I T, with N turns, S the winding cross-section, T the winding direction and I the coil
# current. I is not imposed point by point: it follows from the circuit equation of the coil,
#       U = R I + EMF,      EMF = d(Psi)/dt (the voltage induced by the flux linked with the winding),
# solved with the field, with U the voltage on its terminals. I is the scalar unknown ICOIL of the coil's material,
# the current of its branch in a circuit (pytec3d.circuit). It shows:
#   * the properties of a stranded coil (cross_section, turns, radius, resistance, symmetry, T);
#   * a supply in a circuit, current driven in step 1 and voltage driven in step 2 (its mode switches between steps);
#   * the coil's current (its unknown), EMF (the integral of the EMF density) and terminal voltage;
#   * a passive SOLID_CONDUCTOR: a massive ring without terminal (no scalar unknown in 2D), shorted by construction.
# Read coil_2D_avolt first: the model, the system and the boundary condition are set the same way.
#
# Geometry and mesh: axisymmetric about the y axis (x = r, y = z), 0 <= r <= 1 m, -1 <= z <= 1 m, 800 quadrilaterals.
#   * 23 - the coil at r = 0.5 m, z = -0.5 m; 24 - the passive ring at r = 0.5 m, z = +0.5 m; both 0.2 m x 0.2 m;
#   * 21 - air. Boundary attribute 1: the external boundary.
#
# Model data
#   * 21: NON_CONDUCTING, mur = 1
#   * 23: STRANDED_COIL, mur = 1; cross_section S = 0.04 m^2, turns N = 1000, radius = 0.5 m (the mean radius: the
#     coil volume is 2 pi radius S), resistance R = 50 Ohm, symmetry = 1 (the whole coil is modelled), T = (0, 0, 1)
#     the winding direction (z: out of plane, the hoop direction - pyTEC3D's z is -phi)
#   * 24: SOLID_CONDUCTOR, mur = 1, rho = 1e-8 Ohm m
# Formulation: AV(dim=2, axisymmetric=True) (2D axisymmetric A-V, the current ICOIL of the stranded coils),
# order 2.
#
# Boundary conditions: A_z = 0 on the external boundary.
# Loads and time history (theta = 0.5, dt = 1e-5 s):
#   * step 1: the supply drives the coil current 100 A (the voltage needed to drive it is computed);
#   * step 2: the supply drives 10 kV (the current follows from U = R I + EMF).
# Results: output/coil_2D_avoltemf (ParaView: A_z, ICOIL, B, H, Jt); the coil current, terminal
# voltage, EMF and the current of the passive ring are printed.
#
# How to run:  cd examples/coil_2D_avoltemf && python macro.py        (in parallel: mpiexec -n 2 python macro.py)
# =====================================================================================================================


import os

import numpy as np

from pytec3d import AV, Domain, Field, LinearSystem, Material, Model, StrandedCoil
from pytec3d.circuit import Circuit

HERE = os.path.dirname(os.path.abspath(__file__))
AIR = 21
COIL = 23
PASSIVE = 24

# 1. The model and its materials (2D: the coil's direction is out of plane)
model = Model.read(os.path.join(HERE, "coil_2D_avoltemf.mesh"))
coil = StrandedCoil()
coil.properties = {"mur": np.eye(3), "turns": 1000, "cross_section": 0.04, "resistance": 50.0, "radius": 0.5,
                   "symmetry": 1.0, "T": [0.0, 0.0, 1.0]}
passive = Material(Domain.SOLID_CONDUCTOR)
passive.properties = {"mur": np.eye(3), "rho": 1e-8 * np.eye(3)}
air = Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)})
model.materials = {AIR: air, COIL: coil, PASSIVE: passive}

# 2. The coil in a circuit: a supply on its terminals (current or voltage driven: its mode switches between the steps)
circuit = Circuit()
circuit.source((1, 0), current=0.0, name="supply")
circuit.coil(COIL, (1, 0), name="coil")

# 3. The system and the boundary condition
system = LinearSystem(model, AV(dim=2, axisymmetric=True, order=2), circuit=circuit)
model.add_set("outer", [1], boundary=True)
system.boundary_condition(Field.A, "outer", 0.0)

# 4. Crank-Nicolson, dt = 1e-5 s: current driven (100 A), then voltage driven (10 kV). The coil's current (its branch
#    in the circuit), EMF (the integral of its EMF density: N / S dA/dt . T over its volume) and terminal voltage
#    U = R I + EMF (the potential of its node 1, the other grounded); the current of the passive ring (z = -phi)
circuit.set_current("supply", 100.0)
system.step(1e-5, theta=0.5)
system.write("coil_2D_avoltemf")
values = circuit.values(system)
emf = system.integrate(Field.EMF_DENSITY, model.select(attribute=COIL))
ring = system.integrate(Field.JT, model.select(attribute=PASSIVE), dl=False)[2]
if model.comm.rank == 0:
    print(f"step 1, t = 1e-05 s: coil I = {values['currents']['coil']:.6g} A, U = {values['potentials'][1]:.6g} V, "
          f"EMF = {emf:.6g} V; passive ring {ring:.6g} A")

circuit.set_voltage("supply", 1e4)
system.step(2e-5, theta=0.5)
system.write("coil_2D_avoltemf")
values = circuit.values(system)
emf = system.integrate(Field.EMF_DENSITY, model.select(attribute=COIL))
ring = system.integrate(Field.JT, model.select(attribute=PASSIVE), dl=False)[2]
if model.comm.rank == 0:
    print(f"step 2, t = 2e-05 s: coil I = {values['currents']['coil']:.6g} A, U = {values['potentials'][1]:.6g} V, "
          f"EMF = {emf:.6g} V; passive ring {ring:.6g} A")
