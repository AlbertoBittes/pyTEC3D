# =====================================================================================================================
# coil_3D_avoltemf_edge_ferr - coil_3D_avoltemf_edge with a toroidal iron frame (B-H curve, Newton's method)
# =====================================================================================================================
#
# What this example shows
# -----------------------
# The edge-element model of coil_3D_avoltemf_edge (read that macro first) with a toroidal iron frame: edge elements with
# a nonlinear B-H law, solved with Newton's method at every step. The iron's elements get their material by a
# selection in the cylindrical coordinate system, before the model is loaded.
#
# Geometry and mesh: as coil_3D_avoltemf_edge (30 degree sector about y; coil 23 at r = 0.5 m, y = -0.5 m; passive ring
#   24 at y = +0.5 m; air 21); the iron frame 26, set by this macro: 0.25 < r < 0.75, -0.75 < y < 0.75 minus
#   0.4 < r < 0.6, -0.6 < y < 0.6.
# Model data: as coil_3D_avoltemf_edge, the passive ring rho = 1.09e-7 Ohm m, and 26: SOFT_MAGNETIC with the B-H curve
#   of coil_2D_avoltemf_ferr.
# Formulation: Elem8, order 1, nonlinear (Newton, to 1e-8 of the largest residual).
# Loads and time history (theta = 1, dt = 1e-3 s: with the 1e-5 s of the nodal macro the conduction term
#   sigma / dt of the edge formulation dominates the magnetic one by 7 orders, beyond the iterative system):
#   step 1 CURR = 15 A; step 2 VOLT = 10 kV.
# Results: output/coil_3D_avoltemf_edge_ferr (ParaView), coil_3D_avoltemf_edge_ferr.log.
#
# How to run:  cd examples/coil_3D_avoltemf_edge_ferr && python macro.py   (in parallel: mpiexec -n 4 python macro.py)
# =====================================================================================================================

import os

import numpy as np

from pytec3d import selection as sel
from pytec3d.coordinate_system import YAxisCylindricalCoordinateSystem
from pytec3d.model import Model
from pytec3d.periodic import PeriodicBoundary
from pytec3d.system import NonlinearSystem

HERE = os.path.dirname(os.path.abspath(__file__))
COIL, PASSIVE, AIR, IRON = 23, 24, 21, 26
CYL = YAxisCylindricalCoordinateSystem()   # r, theta [deg], y
SIZE, SECTOR, TOL = 1.0, 30.0, 1e-5
FAR = 10                                   # the boundary attribute of the far faces

#: The B-H curve of the iron: H [A/m], B [T]
BH = [
    (0.0, 0.0), (100.0, 0.371974867), (200.0, 0.743949735), (255.0, 0.935935912), (299.086072, 1.102225479),
    (373.2104478, 1.286546042), (447.5127567, 1.415107144), (521.2510599, 1.487784841), (595.2477801, 1.552655102),
    (743.2890135, 1.640740625), (1113.801547, 1.762982443), (1484.740333, 1.837739212), (1855.209656, 1.878623862),
    (2226.874464, 1.921533805), (3661.029294, 1.998438582), (4396.08343, 2.034920312), (5135.739786, 2.06316393),
    (5870.655683, 2.091731846), (7345.089878, 2.14026725), (8819.744418, 2.18452467), (10289.25037, 2.21995201),
    (11749.12601, 2.260008846), (13201.51859, 2.297295089), (14644.04232, 2.326161358), (16091.24444, 2.357816875),
    (17528.87526, 2.386338652), (18959.20013, 2.408834349), (20396.79471, 2.434974089)]

# ---------------------------------------------------------------------------------------------------------------------
# 1. The model, its materials, and the frame of the coil's elements (before loading: analysis data)
# ---------------------------------------------------------------------------------------------------------------------
model = Model.read(os.path.join(HERE, "coil_3D_avoltemf_edge_ferr_000000.mfem_root"))
# the iron frame: the elements in 0.25 < r < 0.75, -0.75 < y < 0.75 but not in 0.4 < r < 0.6, -0.6 < y < 0.6
sel.select_position(model, 0, (0.4, 0.6), coordinate_system=CYL)
sel.select_position(model, 2, (-0.6, 0.6), mode="r", coordinate_system=CYL)
sel.invert(model)
sel.select_position(model, 0, (0.25, 0.75), mode="r", coordinate_system=CYL)
sel.select_position(model, 2, (-0.75, 0.75), mode="r", coordinate_system=CYL)
sel.set_attribute(model, IRON)
model.data = Model.check_data({"materials": {
    str(AIR): {"domain": "NON_CONDUCTING", "mur": 1.0},
    str(COIL): {"domain": "STRANDED_COIL", "mur": 1.0, "cross_section": 0.04, "turns": 2000.0, "resistance": 20.0,
                "volume": 2.0 * np.pi * 0.5 * 0.04, "symmetry": 12.0, "T": [0.0, 1.0, 0.0]},
    str(PASSIVE): {"domain": "SOLID_CONDUCTOR", "mur": 1.0, "rho": 1.09e-7},
    str(IRON): {"domain": "SOFT_MAGNETIC", "mur": 1.0},
}, "nonlinear_laws": {str(IRON): {"type": "bh_curve", "H": [h for h, _ in BH], "B": [b for _, b in BH]}}})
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
system = NonlinearSystem("Elem8", order=1, newton_rel_tol=1e-8, rel_tol=1e-6)   # (inexact Newton steps)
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


for n, (time, drive) in enumerate([(1e-3, {"CURR": 15.0}), (2e-3, {"VOLT": 1e4})], start=1):
    system.time_step["time"] = time
    if "CURR" in drive:
        sel.set_point_load(system, "CURR", drive["CURR"], material=COIL)
        sel.set_dof_value(system, "VOLT", None, material=COIL)
    else:
        sel.set_point_load(system, "CURR", None, material=COIL)
        sel.set_dof_value(system, "VOLT", drive["VOLT"], material=COIL)
    system.solve()
    system.write_output(os.path.join("output", "coil_3D_avoltemf_edge_ferr"))
    # |J| = N I / S in the coil (its element means: a little off the coil current on the faceted elements)
    coil_current = mean("Jt", COIL, "magnitude") * 0.04 / 2000.0
    volt, emf = mean("VOLT", COIL), mean("EMF", COIL)   # (collective: on every rank)
    if comm.rank == 0:
        print(f"step {n}, t = {time:g} s: coil I = {coil_current:.6g} A, VOLT = {volt:.6g} V, "
              f"EMF = {emf:.6g} V")
system.close()
