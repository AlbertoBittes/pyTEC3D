# =====================================================================================================================
# coil_3D_avoltemf - 3D stranded coil and passive ring on a 30 degree cyclic sector (edge A)
# =====================================================================================================================
#
# What this example shows
# -----------------------
# The 3D counterpart of coil_2D_avoltemf: the same two rings, revolved about the y axis, modelled on a 30 degree sector
# with cyclic symmetry. The lower ring is a multi-turn stranded coil fed through its terminals (its scalar unknowns
# VOLT and EMF); the upper ring is a passive massive conductor whose eddy currents are computed with the electric
# scalar potential V. The vector potential is discretized with first-order Nedelec (edge) elements, whose DOFs are the
# circulations of A along the mesh edges; V, VOLT and EMF are nodal (Lagrange) or scalar. It shows:
#   * selections in a cylindrical coordinate system (select_position with coordinate_system=...);
#   * the frame of the coil's elements (set_coordinate_system, cylindrical about y, before loading): its winding
#     direction T = (0, 1, 0) is the toroidal direction everywhere in the coil;
#   * cyclic symmetry: the face theta = 0 identified with theta = 30 degrees (PeriodicBoundary, before loading); the
#     circulations are scalars, continuous through the cut with no frame, and nothing is fixed on the axis;
#   * boundary attributes given to faces from a vertex selection (bsln + set_attribute), the conditions on them: a
#     condition on an edge field fixes its tangential component (A x n = 0 on the far faces);
#   * no gauge: the edge space contains the gradients, whose part of A is undetermined - the system's preconditioner
#     (AMS) handles them, and the outputs (B, E, J) do not depend on them;
#   * the grounding of the floating potential V of the passive ring (V = 0 at one vertex);
#   * the symmetry of a coil: the sector is 1/12 of the coil (symmetry = 12), the loads (CURR, VOLT) refer to the whole
#     coil.
#
# Geometry and mesh
# -----------------
#   y is the axis of revolution; in the Y-axis cylindrical system r = sqrt(x^2 + z^2), theta from +x towards -z (in
#   degrees), the axial coordinate y. Sector 0 <= r <= 1 m, -1 <= y <= 1 m, 0 <= theta <= 30 degrees: 3800 hexahedra
#   and 200 wedges (on the axis).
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
# Formulation: Elem8 (3D A-V, edge A, V in the solid conductors, VOLT and EMF of the stranded coils), order 1.
#
# Boundary conditions
#   * Far field: tangential A = 0 on the faces y = +-1 m and r = 1 m (boundary attribute 10, given by this macro).
#   * Cyclic symmetry: theta = 0 identified with theta = 30 degrees (A, V).
#   * V = 0 at one vertex of the passive ring (its potential is otherwise defined up to a constant).
# Loads and time history (theta = 1, dt = 1e-3 s): step 1 CURR = 100 A (the whole coil); step 2 VOLT = 10 kV.
# Results: output/coil_3D_avoltemf (ParaView: A, V, VOLT, EMF, B, H, Jt), coil_3D_avoltemf.log; the coil current
# (from Jt), VOLT and EMF are printed.
#
# How to run:  cd examples/coil_3D_avoltemf && python macro.py        (in parallel: mpiexec -n 4 python macro.py)
# =====================================================================================================================

import os

import numpy as np

from pytec3d import selection as sel
from pytec3d.coordinate_system import YAxisCylindricalCoordinateSystem
from pytec3d.model import Model
from pytec3d.periodic import PeriodicBoundary
from pytec3d.system import LinearSystem

HERE = os.path.dirname(os.path.abspath(__file__))
COIL, PASSIVE, AIR = 23, 24, 21
CYL = YAxisCylindricalCoordinateSystem()   # r, theta [deg], y
SIZE, SECTOR, TOL = 1.0, 30.0, 1e-5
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
sel.select_attribute(model, COIL)
sel.set_coordinate_system(model, CYL)

# ---------------------------------------------------------------------------------------------------------------------
# 2. Cyclic symmetry: the vertices of the face theta = 0 identified with their images on theta = 30 degrees
# ---------------------------------------------------------------------------------------------------------------------
sel.select_position(model, 1, (-TOL, TOL), coordinate_system=CYL, location="vertex")
PeriodicBoundary(model, dy=SECTOR, coordinate_system=CYL, tolerance=TOL)

# ---------------------------------------------------------------------------------------------------------------------
# 3. The far faces r = 1, y = +-1: the boundary elements whose vertices all lie there get the boundary attribute 10
# ---------------------------------------------------------------------------------------------------------------------
sel.select_position(model, 0, (SIZE - TOL, SIZE + TOL), coordinate_system=CYL, location="vertex")
sel.select_position(model, 2, (SIZE - TOL, SIZE + TOL), mode="a", coordinate_system=CYL, location="vertex")
sel.select_position(model, 2, (-SIZE - TOL, -SIZE + TOL), mode="a", coordinate_system=CYL, location="vertex")
sel.bsln(model, all_vertices=True)
sel.set_attribute(model, FAR, location="boundary")

# the vertex that grounds the passive ring: its lowest vertex (chosen on the serial model, the same on every rank)
sel.select_attribute(model, PASSIVE)
sel.nsle(model)
ground = min(map(tuple, sel.positions(model, "vertex")[sel.selected(model, "vertex")]))

# ---------------------------------------------------------------------------------------------------------------------
# 4. The system: Elem8, edge A (its DOFs: the circulations along the edges, continuous through the cyclic cut)
# ---------------------------------------------------------------------------------------------------------------------
system = LinearSystem("Elem8", order=1, rel_tol=1e-10)   # (1e-12, the default, is below the rounding floor here)
system.load_model(model)

# ---------------------------------------------------------------------------------------------------------------------
# 5. The conditions: the tangential A = 0 on the far faces (no gauge: the system handles the gradients of the edge
#    space); V = 0 at the grounding vertex
# ---------------------------------------------------------------------------------------------------------------------
sel.set_boundary_condition(system, "A", 0.0, boundary=FAR)
sel.select_where(system, lambda p: np.linalg.norm(p - np.array(ground), axis=1) < TOL, location="vertex")
sel.set_dof_value(system, "V", 0.0, location="vertex")

# ---------------------------------------------------------------------------------------------------------------------
# 6. The time history (backward Euler, dt = 1e-3 s): current driven, then voltage driven
# ---------------------------------------------------------------------------------------------------------------------
system.time_step.update(theta=1.0, transient_effects=True)
comm = system.model.comm


def mean(name: str, material: int, component=None) -> float:
    """The mean over the elements of a material of an output field (summed over the ranks)."""
    sel.select_attribute(system, material)
    values = sel.get_selection_values(system, name, component=component)
    return comm.allreduce(values.sum()) / comm.allreduce(values.size)


for n, (time, drive) in enumerate([(1e-3, {"CURR": 100.0}), (2e-3, {"VOLT": 1e4})], start=1):
    system.time_step["time"] = time
    if "CURR" in drive:
        sel.set_point_load(system, "CURR", drive["CURR"], material=COIL)
        sel.set_dof_value(system, "VOLT", None, material=COIL)
    else:
        sel.set_point_load(system, "CURR", None, material=COIL)
        sel.set_dof_value(system, "VOLT", drive["VOLT"], material=COIL)
    system.solve()
    system.write_output(os.path.join("output", "coil_3D_avoltemf"))
    # |J| = N I / S in the coil (its element means: a little off 100 A on the faceted elements of the ring)
    coil_current = mean("Jt", COIL, "magnitude") * 0.04 / 2000.0
    volt, emf = mean("VOLT", COIL), mean("EMF", COIL)   # (collective: on every rank)
    if comm.rank == 0:
        print(f"step {n}, t = {time:g} s: coil I = {coil_current:.6g} A, VOLT = {volt:.6g} V, "
              f"EMF = {emf:.6g} V")
system.close()
