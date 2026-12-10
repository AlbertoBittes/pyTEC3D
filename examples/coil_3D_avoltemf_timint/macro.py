# =====================================================================================================================
# coil_3D_avoltemf_timint - coil_3D_avoltemf with time-integrated electric unknowns
# =====================================================================================================================
#
# What this example shows
# -----------------------
# The analysis of coil_3D_avoltemf (read that macro first: the script is the same) with the formulation
# AV(dim=3, time_integrated=True). In it every electric unknown is a time integral, so that all the electric terms are
# in the damping matrix C and the coupled system is symmetric:
#   * the coil: its unknown ICOIL is the time integral of its current [A s] (the charge through it), its voltage
#     equation written for the current's rate;
#   * passive ring: V is the time-integrated scalar potential.
# The input is unchanged: the circuit's supply drives the current [A] or the terminal voltage [V] - the results are
# those of coil_3D_avoltemf. On a static step the time-integrated unknowns, which have no stiffness row, are fixed to
# zero.
#
# Geometry, mesh, materials, boundary conditions: as coil_3D_avoltemf (30 degree sector about y; coil 23, passive ring
# 24, air 21). Formulation: AV(dim=3, time_integrated=True) (edge A, with the time-integrated V and ICOIL), order 1.
# Loads and time history (theta = 1, dt = 1e-3 s): step 1 the coil current 100 A; step 2 the terminal voltage 10 kV.
# Results: output/coil_3D_avoltemf_timint (ParaView).
#
# How to run:  cd examples/coil_3D_avoltemf_timint && python macro.py        (in parallel: mpiexec -n 4 python macro.py)
# =====================================================================================================================


import os

import numpy as np

from pytec3d import AV, Domain, Field, LinearSystem, Material, Model, PeriodicBoundary, StrandedCoil
from pytec3d.circuit import Circuit

HERE = os.path.dirname(os.path.abspath(__file__))
AIR = 21
COIL = 23
PASSIVE = 24
FAR = 10          # the far faces
CUT = 40          # the coil's cut
SECTOR = np.deg2rad(30.0)
CUT_ANGLE = np.deg2rad(12.0)
TOL = 1e-5

# 1. The model (serial: the mesh changes before the system). In the predicates: the radius about the y axis
#    np.hypot(x, z), the angle about it np.arctan2(-z, x) (from +x towards -z)
model = Model.read(os.path.join(HERE, "coil_3D_avoltemf_timint.mesh"))

# cyclic symmetry: the vertices of the face theta = 0 identified with their images rotated by 30 degrees about y
cut_face = model.select(where=lambda p: np.abs(np.arctan2(-p[:, 2], p[:, 0])) < TOL, kind="vertices")
model.make_periodic(PeriodicBoundary("rotation", (0.0, 1.0, 0.0), SECTOR), cut_face, TOL)

# the far faces r = 1, y = +-1: the boundary elements whose vertices all lie there, boundary attribute FAR
far = model.select(where=lambda p: (np.abs(np.hypot(p[:, 0], p[:, 2]) - 1.0) < TOL)
                      | (np.abs(np.abs(p[:, 1]) - 1.0) < TOL), kind="vertices")
model.set_attribute(far.boundary(), FAR)

# the cut of the closed coil (its current direction is solved from its shape): the faces at theta = 12 degrees inside
# it, oriented outward from its elements below them, named "cut"
below = model.select(attribute=COIL) & model.select(where=lambda p: np.arctan2(-p[:, 2], p[:, 0]) < CUT_ANGLE)
across = model.select(where=lambda p: (np.abs(np.arctan2(-p[:, 2], p[:, 0]) - CUT_ANGLE) < TOL)
                     & (np.abs(np.hypot(p[:, 0], p[:, 2]) - 0.5) < 0.1 + TOL) & (np.abs(p[:, 1] + 0.5) < 0.1 + TOL),
                     kind="vertices")
model.generate_boundary(CUT, across, outward_from=below)
model.add_set("cut", [CUT], boundary=True)

# the materials
coil = StrandedCoil(cut="cut")
coil.properties = {"mur": np.eye(3), "turns": 2000, "cross_section": 0.04, "resistance": 20.0,
                   "volume": 2.0 * np.pi * 0.5 * 0.04, "symmetry": 12}
passive = Material(Domain.SOLID_CONDUCTOR)
passive.properties = {"mur": np.eye(3), "rho": 2e-8 * np.eye(3)}
air = Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)})
model.materials = {AIR: air, COIL: coil, PASSIVE: passive}

# 2. The coil in a circuit: a supply on its terminals, current or voltage driven (its mode switches between the steps)
circuit = Circuit()
circuit.source((1, 0), current=0.0, name="supply")
circuit.coil(COIL, (1, 0), name="coil")

# 3. The system: edge A (the circulations along the edges, continuous through the cyclic cut)
system = LinearSystem(model, AV(dim=3, time_integrated=True), circuit=circuit)
system.rel_tol = 1e-10   # (1e-12, the default, is below the rounding floor here)

# 4. The conditions: the tangential A = 0 on the far faces (no gauge: the system handles the gradients of the edge
#    space); V = 0 at one vertex of the passive ring (its floating potential grounded)
model.add_set("far", [FAR], boundary=True)
system.boundary_condition(Field.A, "far", [0.0, 0.0, 0.0])
system.vertex_constraint(Field.V, model.select(nearest=(0.4, 0.4, 0.0)), 0.0)

# 5. Backward Euler, dt = 1e-3 s: current driven, then voltage driven. The coil's current (its branch in the circuit),
#    EMF (the integral of the EMF density over the sector, times its symmetry) and terminal voltage U = R I + EMF (the
#    potential of its node 1, the other grounded)
circuit.set_current("supply", 100.0)
system.step(1e-3)
system.write("coil_3D_avoltemf_timint")
values = circuit.values(system)
emf = system.integrate(Field.EMF_DENSITY, model.select(attribute=COIL))
if model.comm.rank == 0:
    print(f"step 1, t = 0.001 s: coil I = {values['currents']['coil']:.6g} A, U = {values['potentials'][1]:.6g} V, "
          f"EMF = {emf:.6g} V")

circuit.set_voltage("supply", 1e4)
system.step(2e-3)
system.write("coil_3D_avoltemf_timint")
values = circuit.values(system)
emf = system.integrate(Field.EMF_DENSITY, model.select(attribute=COIL))
if model.comm.rank == 0:
    print(f"step 2, t = 0.002 s: coil I = {values['currents']['coil']:.6g} A, U = {values['potentials'][1]:.6g} V, "
          f"EMF = {emf:.6g} V")
