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
#   * sets of entities as values (model.vertices.where(...), model.elements.attribute(...), combined with |, &, ~) and
#     the geometry helpers (radius, angle about the y axis) in their predicates; every command takes its target (on=);
#   * the frame of the coil's elements (set_coordinate_system, cylindrical about y, before loading): its winding
#     direction T = (0, 1, 0) is the toroidal direction everywhere in the coil;
#   * cyclic symmetry: the face theta = 0 identified with theta = 30 degrees (make_periodic with Periodic.rotation,
#     before loading); the circulations are scalars, continuous through the cut with no frame, and nothing is fixed on
#     the axis;
#   * boundary attributes given to the faces whose vertices all lie on the far surface (.boundary() of a vertex set),
#     the conditions on them: a condition on an edge field fixes its tangential component (A x n = 0 on the far
#     faces);
#   * no gauge: the edge space contains the gradients, whose part of A is undetermined - the system's preconditioner
#     (AMS) handles them, and the outputs (B, E, J) do not depend on them;
#   * the grounding of the floating potential V of the passive ring (V = 0 at one vertex);
#   * the drive of a coil: a circuit (pytec3d.circuit) with a supply whose mode switches between the steps (current,
#     then voltage); System.coil gives the coil's current, EMF and terminal voltage U = R I + EMF;
#   * the symmetry of a coil: the sector is 1/12 of the coil (symmetry = 12), the supply's current and voltage refer to
#     the whole coil.
#
# Geometry and mesh
# -----------------
#   y is the axis of revolution: r = sqrt(x^2 + z^2) (geometry.radius about Y), theta from +x towards -z
#   (geometry.angle about Y, radians), the axial coordinate y. Sector 0 <= r <= 1 m, -1 <= y <= 1 m, 0 <= theta <= 30
#   degrees: 3800 hexahedra and 200 wedges (on the axis).
#   * 23 - the coil: 0.2 m x 0.2 m cross-section at r = 0.5 m, y = -0.5 m;
#   * 24 - the passive ring: the same cross-section at r = 0.5 m, y = +0.5 m;
#   * 21 - air.
#
# Model data
#   * 21: NON_CONDUCTING, mur = 1
#   * 23: STRANDED_COIL, mur = 1; cross_section S = 0.04 m^2, turns N = 2000, resistance R = 20 Ohm, volume =
#     0.12566 m^3 (of the WHOLE coil, 2 pi 0.5 S), symmetry = 12 (the whole coil / the modelled part), T = (0, 1, 0) in
#     the element frame (cylindrical: the toroidal direction)
#   * 24: SOLID_CONDUCTOR, mur = 1, rho = 2e-8 Ohm m
# Formulation: Elem8 (3D A-V, edge A, V in the solid conductors, the current ICOIL of the stranded coils), order 1.
#
# Boundary conditions
#   * Far field: tangential A = 0 on the faces y = +-1 m and r = 1 m (boundary attribute 10, given by this macro).
#   * Cyclic symmetry: theta = 0 identified with theta = 30 degrees (A, V).
#   * V = 0 at one vertex of the passive ring (its potential is otherwise defined up to a constant).
# Loads and time history (theta = 1, dt = 1e-3 s): step 1 the supply drives the coil current 100 A; step 2 the
# terminal voltage 10 kV.
# Results: output/coil_3D_avoltemf (ParaView: A, V, ICOIL, B, H, Jt), coil_3D_avoltemf.log; the coil current, terminal
# voltage and EMF are printed.
#
# How to run:  cd examples/coil_3D_avoltemf && python macro.py        (in parallel: mpiexec -n 4 python macro.py)
# =====================================================================================================================

import os

import numpy as np

from pytec3d.circuit import Circuit
from pytec3d.coordinate_system import YAxisCylindricalCoordinateSystem
from pytec3d.geometry import Y, angle, radius
from pytec3d.model import Model
from pytec3d.periodic import Periodic
from pytec3d.system import LinearSystem

HERE = os.path.dirname(os.path.abspath(__file__))
COIL, PASSIVE, AIR = 23, 24, 21
SIZE, SECTOR, TOL = 1.0, np.deg2rad(30.0), 1e-5
FAR = 10                                   # the boundary attribute of the far faces

# ---------------------------------------------------------------------------------------------------------------------
# 1. The model, its materials, and the frame of the coil's elements (before loading: analysis data)
# ---------------------------------------------------------------------------------------------------------------------
model = Model.read(os.path.join(HERE, "coil_3D_avoltemf_000000.mfem_root"))
model.data = Model.check_data({"materials": {
    str(AIR): {"domain": "NON_CONDUCTING", "mur": 1.0},
    str(COIL): {"domain": "STRANDED_COIL", "mur": 1.0, "cross_section": 0.04, "turns": 2000.0, "resistance": 20.0,
                "volume": 2.0 * np.pi * 0.5 * 0.04, "symmetry": 12.0, "T": [0.0, 1.0, 0.0]},
    str(PASSIVE): {"domain": "SOLID_CONDUCTOR", "mur": 1.0, "rho": 2e-8},
}})
model.set_coordinate_system(YAxisCylindricalCoordinateSystem(), on=model.elements.attribute(COIL))

# ---------------------------------------------------------------------------------------------------------------------
# 2. Cyclic symmetry: the vertices of the face theta = 0 identified with their images, rotated by 30 degrees about y
# ---------------------------------------------------------------------------------------------------------------------
cut = model.vertices.where(lambda p: np.isclose(angle(p, axis=Y), 0.0, atol=TOL))
model.make_periodic(Periodic.rotation(SECTOR, axis=Y), on=cut, tolerance=TOL)

# ---------------------------------------------------------------------------------------------------------------------
# 3. The far faces r = 1, y = +-1: the boundary elements whose vertices all lie there get the boundary attribute 10
# ---------------------------------------------------------------------------------------------------------------------
far = model.vertices.where(lambda p: np.isclose(radius(p, axis=Y), SIZE, atol=TOL) |
                           np.isclose(np.abs(p[:, 1]), SIZE, atol=TOL))
model.set_attribute(FAR, on=far.boundary())

# ---------------------------------------------------------------------------------------------------------------------
# The coil in a circuit: a supply on its terminals, driving its current or its voltage (the mode switches between the
# steps); the coil's unknown is its current ICOIL, the circuit's branch current
# ---------------------------------------------------------------------------------------------------------------------
circuit = Circuit().source((1, 0), current=0.0, name="supply").coil(COIL, (1, 0))
circuit.attach(model)

# ---------------------------------------------------------------------------------------------------------------------
# 4. The system: Elem8, edge A (its DOFs: the circulations along the edges, continuous through the cyclic cut)
# ---------------------------------------------------------------------------------------------------------------------
system = LinearSystem("Elem8", order=1, rel_tol=1e-10)   # (1e-12, the default, is below the rounding floor here)
system.load_model(model)

# ---------------------------------------------------------------------------------------------------------------------
# 5. The conditions: the tangential A = 0 on the far faces (no gauge: the system handles the gradients of the edge
#    space); V = 0 at the lowest vertex of the passive ring (the same vertex on any number of ranks)
# ---------------------------------------------------------------------------------------------------------------------
system.fix("A", 0.0, on=FAR)
system.fix("V", 0.0, on=system.elements.attribute(PASSIVE).vertices().lowest())

# ---------------------------------------------------------------------------------------------------------------------
# 6. The time history (backward Euler, dt = 1e-3 s): current driven, then voltage driven
# ---------------------------------------------------------------------------------------------------------------------
system.time_step.update(theta=1.0, transient_effects=True)
for n, (time, mode, value) in enumerate([(1e-3, "current", 100.0), (2e-3, "voltage", 1e4)], start=1):
    system.time_step["time"] = time
    if mode == "current":
        circuit.set_current("supply", value)
    else:
        circuit.set_voltage("supply", value)
    system.solve()
    system.write_output(os.path.join("output", "coil_3D_avoltemf"))
    coil = system.coil(COIL)   # its current, terminal voltage U = R I + EMF, EMF (collective: on every rank)
    if system.model.comm.rank == 0:
        print(f"step {n}, t = {time:g} s: coil I = {coil.current:.6g} A, U = {coil.voltage:.6g} V, "
              f"EMF = {coil.emf:.6g} V")
system.close()
