# =====================================================================================================================
# coil_3D_avoltemf_ferr - coil_3D_avoltemf with a toroidal iron frame (B-H curve, Newton's method)
# =====================================================================================================================
#
# What this example shows
# -----------------------
# The edge-element model of coil_3D_avoltemf (read that macro first) with a toroidal iron frame: edge elements with
# a nonlinear B-H law, solved with Newton's method at every step. The iron's elements get their material from a set
# of elements (a difference of two sets, by the radius about the y axis), before the model is loaded.
#
# Geometry and mesh: as coil_3D_avoltemf (30 degree sector about y; coil 23 at r = 0.5 m, y = -0.5 m; passive ring
#   24 at y = +0.5 m; air 21); the iron frame 26, set by this macro: 0.25 < r < 0.75, -0.75 < y < 0.75 minus
#   0.4 < r < 0.6, -0.6 < y < 0.6.
# Model data: as coil_3D_avoltemf, the passive ring rho = 1.09e-7 Ohm m, and 26: SOFT_MAGNETIC with the B-H curve
#   of coil_2D_avoltemf_ferr.
# Formulation: Elem8, order 1, nonlinear (Newton, to 1e-8 of the largest residual).
# Loads and time history (theta = 1, dt = 1e-3 s): step 1 the coil current 15 A; step 2 the terminal
# voltage 10 kV (the supply of the circuit).
# Results: output/coil_3D_avoltemf_ferr (ParaView), coil_3D_avoltemf_ferr.log.
#
# How to run:  cd examples/coil_3D_avoltemf_ferr && python macro.py   (in parallel: mpiexec -n 4 python macro.py)
# =====================================================================================================================

import os

import numpy as np

from pytec3d.circuit import Circuit
from pytec3d.coordinate_system import YAxisCylindricalCoordinateSystem
from pytec3d.geometry import Y, angle, radius
from pytec3d.model import Model
from pytec3d.periodic import Periodic
from pytec3d.system import NonlinearSystem

HERE = os.path.dirname(os.path.abspath(__file__))
COIL, PASSIVE, AIR, IRON = 23, 24, 21, 26
SIZE, SECTOR, TOL = 1.0, np.deg2rad(30.0), 1e-5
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
model = Model.read(os.path.join(HERE, "coil_3D_avoltemf_ferr_000000.mfem_root"))
# the iron frame: the elements in 0.25 < r < 0.75, -0.75 < y < 0.75 but not in 0.4 < r < 0.6, -0.6 < y < 0.6
def inside(r_max: float, y_max: float, r_min: float):
    """The elements whose centroid is in r_min <= r <= r_max, |y| <= y_max (r about the y axis)."""
    return model.elements.where(lambda p: (np.abs(radius(p, axis=Y) - (r_min + r_max) / 2) <= (r_max - r_min) / 2)
                                & (np.abs(p[:, 1]) <= y_max))


model.set_attribute(IRON, on=inside(0.75, 0.75, 0.25) - inside(0.6, 0.6, 0.4))
model.data = Model.check_data({"materials": {
    str(AIR): {"domain": "NON_CONDUCTING", "mur": 1.0},
    str(COIL): {"domain": "STRANDED_COIL", "mur": 1.0, "cross_section": 0.04, "turns": 2000.0, "resistance": 20.0,
                "volume": 2.0 * np.pi * 0.5 * 0.04, "symmetry": 12.0, "T": [0.0, 1.0, 0.0]},
    str(PASSIVE): {"domain": "SOLID_CONDUCTOR", "mur": 1.0, "rho": 1.09e-7},
    str(IRON): {"domain": "SOFT_MAGNETIC", "mur": 1.0},
}, "nonlinear_laws": {str(IRON): {"type": "bh_curve", "H": [h for h, _ in BH], "B": [b for _, b in BH]}}})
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
system = NonlinearSystem("Elem8", order=1, newton_rel_tol=1e-8, rel_tol=1e-6)   # (inexact Newton steps)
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
for n, (time, mode, value) in enumerate([(1e-3, "current", 15.0), (2e-3, "voltage", 1e4)], start=1):
    system.time_step["time"] = time
    if mode == "current":
        circuit.set_current("supply", value)
    else:
        circuit.set_voltage("supply", value)
    system.solve()
    system.write_output(os.path.join("output", "coil_3D_avoltemf_ferr"))
    coil = system.coil(COIL)   # its current, terminal voltage U = R I + EMF, EMF (collective: on every rank)
    if system.model.comm.rank == 0:
        print(f"step {n}, t = {time:g} s: coil I = {coil.current:.6g} A, U = {coil.voltage:.6g} V, "
              f"EMF = {coil.emf:.6g} V")
system.close()
