# =====================================================================================================================
# ring_3D_tphi - T-phi: a conducting ring with a cut, in a uniform axial field switched on at t = 0
# =====================================================================================================================
#
# What this example shows
# -----------------------
# The T-phi formulation, H = T - grad(PHI): T (edge elements) only in the conductors and the cut layers, PHI (nodal)
# everywhere. A uniform axial field is switched on at t = 0 around a square conducting ring: the induced ring current
# then decays with the L / R time of the ring. It shows:
#   * the gauges of T-phi: n x T = 0 on the conductor surface (a boundary condition on boundary elements generated
#     around the ring), PHI = 0 at the vertices inside the conductor (first-order PHI: its gradients are in the edge
#     space of T);
#   * the applied field: the total potential on the box, PHI = -H0 z (a boundary condition given by a function);
#   * the CUT: outside the conductors H = -grad(PHI) has no circulation, so a loop around the ring could not see its
#     current. A one-cell layer of CUT_LAYER elements spanning the hole (0 < z < 0.25 inside the ring) carries the
#     jump: T = ICUT grad(zeta) in the layer, zeta from 0 to 1 across it, ICUT the ring current - one scalar unknown of
#     the layer's material, induced here. set_cut names the layer's side where zeta = 1: the current is positive
#     across the layer towards it;
#   * the ring current read as an output field (ICUT: one value per element of the layer).
#
# Geometry and mesh: the box |x|, |y| < 2 m, |z| < 1.5 m, 3072 hexahedra of 0.25 m.
#   * 2 - the ring: 0.5 < max(|x|, |y|) < 1, |z| < 0.25;
#   * 3 - the cut layer: max(|x|, |y|) < 0.5, 0 < z < 0.25;
#   * 1 - air. Boundary attribute 1: the box.
# Model data: 1 NON_CONDUCTING; 2 SOLID_CONDUCTOR, rho = 1e-6 Ohm m; 3 CUT_LAYER (all mur = 1).
# Formulation: Elem12 (3D T-PHI: edge T in the conductors and cut layers, nodal PHI), order 1.
#
# Boundary conditions: PHI = -H0 z on the box (B0 = mu0 H0 = 1 T along z from t = 0); the gauges above.
# Time history: backward Euler, dt = 0.01 s, 30 steps (the L / R time of the ring is about 0.07 s).
# Results: output/ring_3D_tphi (ParaView: T, PHI, ICUT, H, B, Jt, E), ring_3D_tphi.log; the ring current of each step
# is printed.
#
# How to run:  cd examples/ring_3D_tphi && python macro.py        (in parallel: mpiexec -n 4 python macro.py)
# =====================================================================================================================

import os

import numpy as np

from pytec3d import selection as sel
from pytec3d.model import Model
from pytec3d.system import LinearSystem

HERE = os.path.dirname(os.path.abspath(__file__))
AIR, RING, LAYER = 1, 2, 3
BOX, LAYER_FACES, SIDE, RING_SURFACE = 1, 30, 31, 40   # boundary attributes
MU0 = 4e-7 * np.pi
H0 = 1.0 / MU0                                         # B0 = 1 T

# ---------------------------------------------------------------------------------------------------------------------
# 1. The model and its materials
# ---------------------------------------------------------------------------------------------------------------------
model = Model.read(os.path.join(HERE, "ring_3D_tphi_000000.mfem_root"))
model.data = Model.check_data({"materials": {
    str(AIR): {"domain": "NON_CONDUCTING", "mur": 1.0},
    str(RING): {"domain": "SOLID_CONDUCTOR", "mur": 1.0, "rho": 1e-6},
    str(LAYER): {"domain": "CUT_LAYER", "mur": 1.0},
}})

# ---------------------------------------------------------------------------------------------------------------------
# 2. The cut: the faces of the layer on the air get boundary elements (attribute 30); those of its top face z = 0.25
#    get the attribute 31 and the name "cut side" (zeta = 1 there). set_cut gives the layer its side.
# ---------------------------------------------------------------------------------------------------------------------
sel.select_attribute(model, LAYER)
sel.generate_boundary(model, LAYER_FACES, other=AIR)
sel.select_position(model, 2, (0.25 - 1e-6, 0.25 + 1e-6), mode="r", location="boundary")
sel.set_attribute(model, SIDE, location="boundary")
sel.set_attribute_set(model, "cut side", location="boundary")
sel.set_cut(model, LAYER, "cut side")

# the surface of the ring: boundary elements on all its faces (attribute 40), for n x T = 0
sel.select_attribute(model, RING)
sel.generate_boundary(model, RING_SURFACE)

# ---------------------------------------------------------------------------------------------------------------------
# 3. The system: Elem12; the layer's ICUT is created when the model is loaded
# ---------------------------------------------------------------------------------------------------------------------
system = LinearSystem("Elem12", order=1)
system.load_model(model)

# ---------------------------------------------------------------------------------------------------------------------
# 4. The gauges: n x T = 0 on the ring's surface; PHI = 0 at the vertices of the ring not on its surface
# ---------------------------------------------------------------------------------------------------------------------
sel.set_boundary_condition(system, "T", 0.0, boundary=RING_SURFACE)
sel.select_attribute(system, RING_SURFACE, location="boundary")
sel.select_attribute(system, RING)
sel.nsle(system)                      # the vertices of the ring ...
sel.nslb(system, mode="u")            # ... but those of its surface
sel.set_dof_value(system, "PHI", 0.0, location="vertex")

# ---------------------------------------------------------------------------------------------------------------------
# 5. The applied field: PHI = -H0 z on the box (a function of the positions, evaluated once for all its DOFs)
# ---------------------------------------------------------------------------------------------------------------------
sel.set_boundary_condition(system, "PHI", lambda p: -H0 * p[:, 2], boundary=BOX)

# ---------------------------------------------------------------------------------------------------------------------
# 6. The time history: backward Euler, 30 steps of 0.01 s; the ring current: ICUT, an output field on the layer
# ---------------------------------------------------------------------------------------------------------------------
system.time_step.update(theta=1.0, transient_effects=True)
comm = system.model.comm
for n in range(1, 31):
    system.time_step["time"] = 0.01 * n
    system.solve()
    system.write_output(os.path.join("output", "ring_3D_tphi"))
    sel.select_attribute(system, LAYER)
    icut = sel.get_selection_values(system, "ICUT")
    current = comm.allreduce(icut.sum()) / comm.allreduce(icut.size)
    if comm.rank == 0:
        print(f"step {n:2d}, t = {0.01 * n:.2f} s: ring current {current:.6g} A")
system.close()
