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
#     the layer's material, induced here. The CutLayer material names the layer's side (a boundary attribute set)
#     where zeta = 1: the current is positive across the layer towards it;
#   * the ring current: the layer's ICUT in system.solution.
#
# Geometry and mesh: the box |x|, |y| < 2 m, |z| < 1.5 m, 3072 hexahedra of 0.25 m.
#   * 2 - the ring: 0.5 < max(|x|, |y|) < 1, |z| < 0.25;
#   * 3 - the cut layer: max(|x|, |y|) < 0.5, 0 < z < 0.25;
#   * 1 - air. Boundary attribute 1: the box.
# Model data: 1 NON_CONDUCTING; 2 SOLID_CONDUCTOR, rho = 1e-6 Ohm m; 3 CUT_LAYER (all mur = 1).
# Formulation: TPhi(dim=3) (3D T-PHI: edge T in the conductors, carried by ICUT in the cut layers, nodal PHI), order 1.
#
# Boundary conditions: PHI = -H0 z on the box (B0 = mu0 H0 = 1 T along z from t = 0); the gauges above.
# Time history: backward Euler, dt = 0.01 s, 30 steps (the L / R time of the ring is about 0.07 s).
# Results: output/ring_3D_tphi (ParaView: H, B, Jt, E), the ring current of each step
# is printed.
#
# How to run:  cd examples/ring_3D_tphi && python macro.py        (in parallel: mpiexec -n 4 python macro.py)
# =====================================================================================================================


import os

import numpy as np

from pytec3d import CutLayer, Domain, Field, LinearSystem, Material, Model, TPhi

HERE = os.path.dirname(os.path.abspath(__file__))
AIR = 1
RING = 2
LAYER = 3
BOX = 1             # boundary attributes
LAYER_FACES = 30
SIDE = 31
RING_SURFACE = 40
MU0 = 4e-7 * np.pi
H0 = 1.0 / MU0                                         # B0 = 1 T

# 1. The model and its materials; the cut: the faces of the layer on the air get boundary elements (30), those of its
#    top face z = 0.25 the attribute 31 and the name "cut side" (zeta = 1 there); the surface of the ring (40)
model = Model.read(os.path.join(HERE, "ring_3D_tphi.mesh"))
ring = Material(Domain.SOLID_CONDUCTOR)
ring.properties = {"mur": np.eye(3), "rho": 1e-6 * np.eye(3)}
air = Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)})
model.materials = {AIR: air, RING: ring, LAYER: CutLayer(properties={"mur": np.eye(3)}, side="cut side")}
faces = model.generate_boundary(LAYER_FACES, model.select(attribute=LAYER), other=AIR)
side = faces & model.select(where=lambda p: np.isclose(p[:, 2], 0.25, atol=1e-6), kind="boundary")
model.set_attribute(side, SIDE)
model.add_set("cut side", [SIDE], boundary=True)
model.generate_boundary(RING_SURFACE, model.select(attribute=RING))

# 2. The system; the gauges: n x T = 0 on the ring's surface, PHI = 0 at its interior vertices
system = LinearSystem(model, TPhi(dim=3))
surface = model.select(attribute=RING_SURFACE, kind="boundary")
model.add_set("surface", [RING_SURFACE], boundary=True)
system.boundary_condition(Field.T, "surface", [0.0, 0.0, 0.0])
system.vertex_constraint(Field.PHI, model.select(attribute=RING).vertices() - surface.vertices(), 0.0)

# 3. The applied field: PHI = -H0 z on the box
model.add_set("box", [BOX], boundary=True)
system.boundary_condition(Field.PHI, "box", lambda x: -H0 * x[2])

# 4. The time history: backward Euler, 30 steps of 0.01 s; the ring current: the layer's ICUT
for n in range(1, 31):
    system.step(0.01 * n)
    system.write("ring_3D_tphi")
    if model.comm.rank == 0:
        print(f"step {n:2d}, t = {0.01 * n:.2f} s: ring current {system.solution[Field.ICUT][0]:.6g} A")
