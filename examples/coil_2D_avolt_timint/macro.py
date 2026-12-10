# =====================================================================================================================
# coil_2D_avolt_timint - coil_2D_avolt with the time-integrated terminal voltage
# =====================================================================================================================
#
# What this example shows
# -----------------------
# The same analysis as coil_2D_avolt (read that macro first), solved with the formulation
# AV(dim=2, axisymmetric=True, time_integrated=True): in it the scalar unknown of the circuit-coupled
# conductor is the TIME INTEGRAL of the terminal voltage, v(t) = int_0^t V dt [V s], so that the electric terms
# move from the stiffness K to the damping C and the coupled A-v system is symmetric. The script is the same; what
# changes is the meaning of the values:
#   * AMPS is still the total current through the conductor cross-section [A];
#   * V now fixes the time-integrated voltage v [V s], not the voltage: step 2 imposes v(t = 2e-5 s) = 10000 V s.
# The time-integrated unknowns have no row in K: on a static step (transient_effects = False) they are fixed to zero,
# so a time-integrated conductor carries no conduction current on a static step. The theta method with theta = 0.5
# (Crank-Nicolson).
#
# Geometry, mesh and materials: as coil_2D_avolt (axisymmetric about y; lower ring 23 at z = -0.5 m, upper ring 24 at
# z = +0.5 m, r = 0.5 m, 0.2 m x 0.2 m cross-sections; air 21; boundary attribute 1 the external boundary).
# Formulation: AV(dim=2, axisymmetric=True, time_integrated=True) (with the time-integrated V), order 2.
# Boundary conditions: A_z = 0 on the external boundary. Steps (theta = 0.5, dt = 1e-5 s): step 1 AMPS = 100 A;
# step 2 v = 10000 V s.
# Results: output/coil_2D_avolt_timint (ParaView); the currents and v are printed.
#
# How to run:  cd examples/coil_2D_avolt_timint && python macro.py        (in parallel: mpiexec -n 2 python macro.py)
# =====================================================================================================================


import os

import numpy as np

from pytec3d import AV, Domain, Field, LinearSystem, Material, Model

HERE = os.path.dirname(os.path.abspath(__file__))
AIR = 21
ACTIVE = 23
PASSIVE = 24

# 1. The model and its materials (air: NON_CONDUCTING, mur 1)
model = Model.read(os.path.join(HERE, "coil_2D_avolt_timint.mesh"))
active_material = Material(Domain.CIRCUIT_COUPLED_CONDUCTOR)
active_material.properties = {"mur": np.eye(3), "rho": 1e-7 * np.eye(3)}   # (tensors)
passive_material = Material(Domain.SOLID_CONDUCTOR)
passive_material.properties = {"mur": np.eye(3), "rho": 1e-8 * np.eye(3)}
air = Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)})
model.materials = {AIR: air, ACTIVE: active_material, PASSIVE: passive_material}

# 2. The system: the time-integrated terminal voltage (the unknown v = int V dt of the conductor 23)
system = LinearSystem(model, AV(dim=2, axisymmetric=True, time_integrated=True, order=2))
active = model.select(attribute=ACTIVE)
model.add_set("active", [ACTIVE])
passive = model.select(attribute=PASSIVE)
model.add_set("outer", [1], boundary=True)
system.boundary_condition(Field.A, "outer", 0.0)

# 3. Crank-Nicolson (theta = 1/2), dt = 1e-5 s: step 1 current driven (AMPS), step 2 v = 10000 V s fixed (AMPS removed)
amps = system.vertex_load(Field.AMPS, active, 100.0)
# (the net hoop currents: pyTEC3D's z is -phi, a current along +phi is negative; the conductor's unknown)
system.step(1e-05, theta=0.5)
system.write("coil_2D_avolt_timint")
active_current = system.integrate(Field.JT, active, dl=False)[2]
passive_current = system.integrate(Field.JT, passive, dl=False)[2]
voltage = system.solution[Field.V][0]
if model.comm.rank == 0:
    print(f"step 1, t = 1e-05 s: active ring {active_current:.6g} A, v = {voltage:.6g} V s; "
          f"passive ring {passive_current:.6g} A")

system.vertex_loads.remove(amps)
system.boundary_condition(Field.V, "active", 1e4)
system.step(2e-05, theta=0.5)
system.write("coil_2D_avolt_timint")
active_current = system.integrate(Field.JT, active, dl=False)[2]
passive_current = system.integrate(Field.JT, passive, dl=False)[2]
voltage = system.solution[Field.V][0]
if model.comm.rank == 0:
    print(f"step 2, t = 2e-05 s: active ring {active_current:.6g} A, v = {voltage:.6g} V s; "
          f"passive ring {passive_current:.6g} A")
