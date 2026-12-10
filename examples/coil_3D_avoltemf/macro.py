# =====================================================================================================================
# coil_3D_avoltemf - 3D stranded coil and passive ring on a 30 degree cyclic sector (edge A)
# =====================================================================================================================
#
# What this example shows
# -----------------------
# The 3D counterpart of coil_2D_avoltemf: the same two rings, revolved about the y axis, modelled on a 30 degree sector
# with cyclic symmetry. The lower ring is a multi-turn stranded coil fed through its terminals by a supply in a circuit
# (its unknown: its current ICOIL); the upper ring is a passive massive conductor whose eddy currents are computed with
# the electric scalar potential V. The vector potential is discretized with first-order Nedelec (edge) elements, whose
# DOFs are the circulations of A along the mesh edges; V is nodal (Lagrange), ICOIL a scalar. It shows:
#   * selections by position (model.select(where=...) with a predicate of the points: here the radius and the angle
#     about the y axis), combined with |, &, -; each command takes its selection;
#   * cyclic symmetry: the face theta = 0 identified with theta = 30 degrees (Model.make_periodic with a rotation,
#     before the system); the circulations are scalars, continuous through the cut, nothing fixed on the axis;
#   * boundary attributes given to the faces whose vertices all lie on the far surface (.boundary() of a vertex
#     selection); a condition on an edge field fixes its tangential component (A x n = 0 on the far faces);
#   * the coil's current direction solved from its shape: the sector is a closed ring by its periodicity, so the current
#     circulates through a cut - interior faces across the coil at theta = 12 degrees (boundary attribute 40), oriented
#     towards +theta by generate_boundary(outward_from=...) from the coil's elements below the cut, named "cut"
#     (StrandedCoil(cut="cut"));
#   * no gauge: the edge space contains the gradients, whose part of A is undetermined - the system's preconditioner
#     (AMS) handles them, and the outputs (B, E, J) do not depend on them;
#   * the grounding of the floating potential V of the passive ring (V = 0 at one vertex);
#   * the drive of a coil: a circuit (pytec3d.circuit) with a supply whose mode switches between the steps (current,
#     then voltage); the coil's current and terminal voltage from the circuit, its EMF the integral of its EMF density;
#   * the symmetry of a coil: the sector is 1/12 of the coil (symmetry = 12), the supply's current and voltage refer to
#     the whole coil.
#
# Geometry and mesh
# -----------------
#   y is the axis of revolution: r = sqrt(x^2 + z^2), theta from +x towards -z, the axial coordinate y. Sector
#   0 <= r <= 1 m, -1 <= y <= 1 m, 0 <= theta <= 30 degrees: 3800 hexahedra and 200 wedges (on the axis).
#   * 23 - the coil: 0.2 m x 0.2 m cross-section at r = 0.5 m, y = -0.5 m;
#   * 24 - the passive ring: the same cross-section at r = 0.5 m, y = +0.5 m;
#   * 21 - air.
#
# Materials
#   * 23: StrandedCoil; cross_section S = 0.04 m^2, turns N = 2000, resistance R = 20 Ohm, volume = 0.12566 m^3 (of
#     the WHOLE coil, 2 pi 0.5 S), symmetry = 12 (the whole coil / the modelled part), cut "cut"
#   * 24: SOLID_CONDUCTOR, rho = 2e-8 Ohm m
# Formulation: AV(dim=3) (3D A-V, edge A, V in the solid conductors, the current ICOIL of the stranded coils),
# order 1.
#
# Boundary conditions
#   * Far field: tangential A = 0 on the faces y = +-1 m and r = 1 m (boundary attribute 10, given by this macro).
#   * Cyclic symmetry: theta = 0 identified with theta = 30 degrees (A, V).
#   * V = 0 at one vertex of the passive ring (its potential is otherwise defined up to a constant).
# Loads and time history (theta = 1, dt = 1e-3 s): step 1 the supply drives the coil current 100 A; step 2 the
# terminal voltage 10 kV.
# Results: output/coil_3D_avoltemf (ParaView: B, H, E, Jt, ...); the coil current, terminal voltage and EMF are
# printed.
#
# How to run:  cd examples/coil_3D_avoltemf && python macro.py        (in parallel: mpiexec -n 4 python macro.py)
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
model = Model.read(os.path.join(HERE, "coil_3D_avoltemf.mesh"))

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
system = LinearSystem(model, AV(dim=3), circuit=circuit)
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
system.write("coil_3D_avoltemf")
values = circuit.values(system)
emf = system.integrate(Field.EMF_DENSITY, model.select(attribute=COIL))
if model.comm.rank == 0:
    print(f"step 1, t = 0.001 s: coil I = {values['currents']['coil']:.6g} A, U = {values['potentials'][1]:.6g} V, "
          f"EMF = {emf:.6g} V")

circuit.set_voltage("supply", 1e4)
system.step(2e-3)
system.write("coil_3D_avoltemf")
values = circuit.values(system)
emf = system.integrate(Field.EMF_DENSITY, model.select(attribute=COIL))
if model.comm.rank == 0:
    print(f"step 2, t = 0.002 s: coil I = {values['currents']['coil']:.6g} A, U = {values['potentials'][1]:.6g} V, "
          f"EMF = {emf:.6g} V")
