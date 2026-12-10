# =====================================================================================================================
# coil_3D_avoltemf_ferr - coil_3D_avoltemf with a toroidal iron frame (B-H curve, Newton's method)
# =====================================================================================================================
#
# What this example shows
# -----------------------
# The edge-element model of coil_3D_avoltemf (read that macro first) with a toroidal iron frame: edge elements with
# a nonlinear B-H law, solved with Newton's method at every step. The iron's elements get their attribute from a
# selection (a difference of two, by the radius about the y axis), before the system is made.
#
# Geometry and mesh: as coil_3D_avoltemf (30 degree sector about y; coil 23 at r = 0.5 m, y = -0.5 m; passive ring
#   24 at y = +0.5 m; air 21); the iron frame 26, set by this macro: 0.25 < r < 0.75, -0.75 < y < 0.75 minus
#   0.4 < r < 0.6, -0.6 < y < 0.6.
# Model data: as coil_3D_avoltemf, the passive ring rho = 1.09e-7 Ohm m, and 26: SOFT_MAGNETIC with the B-H curve
#   of coil_2D_avoltemf_ferr.
# Formulation: AV(dim=3), order 1, nonlinear (Newton, to 1e-8 of the largest residual).
# Loads and time history (theta = 1, dt = 1e-3 s): step 1 the coil current 15 A; step 2 the terminal
# voltage 10 kV (the supply of the circuit).
# Results: output/coil_3D_avoltemf_ferr (ParaView).
#
# How to run:  cd examples/coil_3D_avoltemf_ferr && python macro.py   (in parallel: mpiexec -n 4 python macro.py)
# =====================================================================================================================


import os

import numpy as np

from pytec3d import (
    AV,
    Curve,
    Domain,
    Field,
    Material,
    Model,
    NonlinearLaw,
    NonlinearSystem,
    PeriodicBoundary,
    StrandedCoil,
)
from pytec3d.circuit import Circuit

HERE = os.path.dirname(os.path.abspath(__file__))
AIR = 21
COIL = 23
PASSIVE = 24
IRON = 26
FAR = 10          # the far faces
CUT = 40          # the coil's cut
SECTOR = np.deg2rad(30.0)
CUT_ANGLE = np.deg2rad(12.0)
TOL = 1e-5

# The B-H curve of the iron: H [A/m], B [T]
H = np.array([0.0, 100.0, 200.0, 255.0, 299.086072, 373.2104478, 447.5127567, 521.2510599, 595.2477801, 743.2890135,
              1113.801547, 1484.740333, 1855.209656, 2226.874464, 3661.029294, 4396.08343, 5135.739786, 5870.655683,
              7345.089878, 8819.744418, 10289.25037, 11749.12601, 13201.51859, 14644.04232, 16091.24444, 17528.87526,
              18959.20013, 20396.79471])
B = np.array([0.0, 0.371974867, 0.743949735, 0.935935912, 1.102225479, 1.286546042, 1.415107144, 1.487784841,
              1.552655102, 1.640740625, 1.762982443, 1.837739212, 1.878623862, 1.921533805, 1.998438582, 2.034920312,
              2.06316393, 2.091731846, 2.14026725, 2.18452467, 2.21995201, 2.260008846, 2.297295089, 2.326161358,
              2.357816875, 2.386338652, 2.408834349, 2.434974089])

# 1. The model (serial: the mesh changes before the system). In the predicates: the radius about the y axis
#    np.hypot(x, z), the angle about it np.arctan2(-z, x) (from +x towards -z)
model = Model.read(os.path.join(HERE, "coil_3D_avoltemf_ferr.mesh"))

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

# the iron frame: the elements in 0.25 < r < 0.75, |y| < 0.75 but not in 0.4 < r < 0.6, |y| < 0.6
outer = model.select(where=lambda p: (np.abs(np.hypot(p[:, 0], p[:, 2]) - 0.5) <= 0.25) & (np.abs(p[:, 1]) <= 0.75))
window = model.select(where=lambda p: (np.abs(np.hypot(p[:, 0], p[:, 2]) - 0.5) <= 0.1) & (np.abs(p[:, 1]) <= 0.6))
model.set_attribute(outer - window, IRON)

# the materials
coil = StrandedCoil(cut="cut")
coil.properties = {"mur": np.eye(3), "turns": 2000, "cross_section": 0.04, "resistance": 20.0,
                   "volume": 2.0 * np.pi * 0.5 * 0.04, "symmetry": 12}
passive = Material(Domain.SOLID_CONDUCTOR)
passive.properties = {"mur": np.eye(3), "rho": 1.09e-7 * np.eye(3)}
iron = Material(Domain.SOFT_MAGNETIC)
iron.properties = {"mur": np.eye(3)}
iron.laws = [NonlinearLaw("nu", [Field.B], Curve(axes=(B,), values=H))]
air = Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)})
model.materials = {AIR: air, COIL: coil, PASSIVE: passive, IRON: iron}

# 2. The coil in a circuit: a supply on its terminals, current or voltage driven (its mode switches between the steps)
circuit = Circuit()
circuit.source((1, 0), current=0.0, name="supply")
circuit.coil(COIL, (1, 0), name="coil")

# 3. The system: edge A (the circulations along the edges, continuous through the cyclic cut)
system = NonlinearSystem(model, AV(dim=3), circuit=circuit)
system.newton_rel_tol = 1e-8
system.rel_tol = 1e-6   # (inexact Newton steps)

# 4. The conditions: the tangential A = 0 on the far faces (no gauge: the system handles the gradients of the edge
#    space); V = 0 at one vertex of the passive ring (its floating potential grounded)
model.add_set("far", [FAR], boundary=True)
system.boundary_condition(Field.A, "far", [0.0, 0.0, 0.0])
system.vertex_constraint(Field.V, model.select(nearest=(0.4, 0.4, 0.0)), 0.0)

# 5. Backward Euler, dt = 1e-3 s: current driven, then voltage driven. The coil's current (its branch in the circuit),
#    EMF (the integral of the EMF density over the sector, times its symmetry) and terminal voltage U = R I + EMF (the
#    potential of its node 1, the other grounded)
circuit.set_current("supply", 15.0)
system.step(1e-3)
system.write("coil_3D_avoltemf_ferr")
values = circuit.values(system)
emf = system.integrate(Field.EMF_DENSITY, model.select(attribute=COIL))
if model.comm.rank == 0:
    print(f"step 1, t = 0.001 s: coil I = {values['currents']['coil']:.6g} A, U = {values['potentials'][1]:.6g} V, "
          f"EMF = {emf:.6g} V")

circuit.set_voltage("supply", 1e4)
system.step(2e-3)
system.write("coil_3D_avoltemf_ferr")
values = circuit.values(system)
emf = system.integrate(Field.EMF_DENSITY, model.select(attribute=COIL))
if model.comm.rank == 0:
    print(f"step 2, t = 0.002 s: coil I = {values['currents']['coil']:.6g} A, U = {values['potentials'][1]:.6g} V, "
          f"EMF = {emf:.6g} V")
