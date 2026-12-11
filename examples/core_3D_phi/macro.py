# =====================================================================================================================
# core_3D_phi - magnetostatics with a scalar potential: a coil on a closed, saturating iron frame
# =====================================================================================================================
#
# What this example shows
# -----------------------
# A coil wound on one leg of a closed square iron frame, solved with the scalar-potential formulation: H = Hs -
# grad(PHI), the scalar potential PHI (nodal) and the source field Hs (edge elements) both unknowns of ONE static
# system. It shows:
#   * the source current: the body load Js of the STRANDED_CONDUCTOR elements, one vector per element (system.body_load
#     on the attribute set "coil" with an MFEM coefficient; any Js will do: curl Hs is its solenoidal part);
#   * the conditions of Hs: n x Hs = 0 on the box; no tree: the gradients in the edge space of Hs are handled by the
#     system;
#   * the iron is a closed loop around the current, the case where a reduced potential with a Biot-Savart source loses
#     its accuracy (cancellation) and MAPDL needs its generalized scalar potential: here Hs and grad(PHI) are in the
#     same edge space, they cancel exactly in the iron, and no cut is needed (PHI stays single valued: Hs carries the
#     current);
#   * a B-H curve on the iron (a NonlinearLaw replacing mu, input H), static load steps solved by Newton.
#
# Geometry and mesh: the box |x|, |y| < 2 m, |z| < 1.5 m, 3072 hexahedra of 0.25 m.
#   * 2 - the iron frame: 0.5 < max(|x|, |y|) < 1, |z| < 0.5 (legs 0.5 x 1 m);
#   * 3 - the coil: a 0.25 m thick winding around the leg 0.5 < x < 1, over |y| < 0.5;
#   * 1 - air. Boundary attribute 1: the box.
# Materials: 1 NON_CONDUCTING; 2 SOFT_MAGNETIC, mur = 1000 (replaced by the curve); 3 STRANDED_CONDUCTOR (mur = 1).
#   Nonlinear law of 2: mu of |H|, B = mu0 H + Bs H / (H + Hk), Bs = 1.8 T, Hk = 300 A/m (as a table).
# Formulation: ReducedPhi() (3D magnetostatics: nodal PHI, edge Hs of the stranded conductors), order 1,
# nonlinear.
#
# Boundary conditions: the box is a flux wall (natural condition of PHI, n . B = 0), PHI = 0 at one vertex; n x Hs = 0
# on the box.
# Loads: four static steps, NI = 0.5, 2, 10 and 50 kA-turns (J0 = NI / (0.25 m x 1 m) in the winding).
# Results: output/core_3D_phi (ParaView: PHI, Hs, H, B, Jt); printed: the mean B_y of the opposite leg
# (the flux of the frame) and the Newton iterations of each step.
#
# How to run:  cd examples/core_3D_phi && python macro.py        (in parallel: mpiexec -n 4 python macro.py)
# =====================================================================================================================


import os

import numpy as np

from pytec3d import Curve, Domain, Field, Material, Model, NonlinearLaw, NonlinearSystem, ReducedPhi
from pytec3d._mfem import mfem

HERE = os.path.dirname(os.path.abspath(__file__))
AIR = 1
IRON = 2
COIL = 3
BOX = 1
MU0 = 4e-7 * np.pi

# 1. The model, its materials and the B-H curve of the iron (a law |B|(|H|): it replaces the permeability; H, B
#    increasing from 0, the curve goes on along its last segment, of slope about mu0: fully saturated)
H = np.concatenate(([0.0], np.geomspace(1.0, 1e8, 400)))
model = Model.read(os.path.join(HERE, "core_3D_phi.mesh"))
iron = Material(Domain.SOFT_MAGNETIC)
iron.properties = {"mur": 1000.0 * np.eye(3)}
iron.laws = [NonlinearLaw("mu", [Field.H], Curve(axes=(H,), values=MU0 * H + 1.8 * H / (H + 300.0)))]
air = Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)})
model.materials = {AIR: air, IRON: iron, COIL: Material(Domain.STRANDED_CONDUCTOR, {"mur": np.eye(3)})}

# 2. The system (static steps, Newton) and the conditions: n x Hs = 0 on the box, PHI = 0 at its lowest corner
system = NonlinearSystem(model, ReducedPhi())
system.newton_rel_tol = 1e-8
model.add_set("box", [BOX], boundary=True)
system.boundary_condition(Field.HS, "box", [0.0, 0.0, 0.0])
system.vertex_constraint(Field.PHI, model.select(nearest=(-2.0, -2.0, -1.5)), 0.0)

# 3. The source current density of the winding at 1 ampere-turn, one vector per coil element (an MFEM grid function of
#    order 0, its coefficient the body load). The current circulates about +y around the leg (centre x = 0.75, half
#    width 0.25; half height 0.5): along -z on the side x > 1, +z on the side x < 0.5, +x above the leg, -x below,
#    J0 = 1 / (0.25 x 1.0) A/m^2. The corner elements take half of each direction: that Js is not exactly
#    divergence-free, and need not be (Hs only takes its solenoidal part).
coil = model.select(attribute=COIL)
model.add_set("coil", [COIL])
c = coil.positions
u = c[:, 0] - 0.75
w = c[:, 2]
du = np.abs(u) - 0.25   # how far a coil element is beyond the leg in x and in z
dw = np.abs(w) - 0.5
along_z = np.where(np.isclose(du, dw), 0.5, (du > dw).astype(float))
j_unit = np.column_stack((np.sign(w) * (1.0 - along_z), np.zeros(len(c)), -np.sign(u) * along_z)) / (0.25 * 1.0)
l2 = mfem.L2_FECollection(0, 3)
space = mfem.ParFiniteElementSpace(model.mesh, l2, 3, mfem.Ordering.byVDIM)
js = mfem.ParGridFunction(space)
values = np.zeros((model.mesh.GetNE(), 3))
system.body_load(Field.JS, "coil", mfem.VectorGridFunctionCoefficient(js))   # (an MFEM coefficient: F assembled again
                                                                            # at every step)
# the opposite leg: its elements (-1 < x < -0.5, |y| < 0.5) - for the flux of the frame
opposite = model.select(attribute=IRON) & model.select(where=lambda p: (p[:, 0] < -0.5) & (np.abs(p[:, 1]) < 0.5))
volume = 0.0
for e in opposite.indices:
    volume = volume + model.mesh.GetElementVolume(int(e))
volume = model.comm.allreduce(volume)

# 4. Static steps: Js = NI j_unit on the coil, solve, the mean B_y of the opposite leg
step = 0
for ni in [500.0, 2e3, 1e4, 5e4]:
    step = step + 1
    values[coil.indices] = ni * j_unit
    js.Assign(values.ravel())
    system.step(step, static=True)
    system.write("core_3D_phi")
    flux_density = abs(system.integrate(Field.B, opposite)[1]) / volume
    if model.comm.rank == 0:
        print(f"step {step}: NI = {ni:8.0f} A-turns, mean |B_y| in the opposite leg = {flux_density:.3f} T")
