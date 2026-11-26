# =====================================================================================================================
# core_3D_phi - magnetostatics with a scalar potential: a coil on a closed, saturating iron frame
# =====================================================================================================================
#
# What this example shows
# -----------------------
# A coil wound on one leg of a closed square iron frame, solved with the scalar-potential formulation: H = Hs -
# grad(PHI), the scalar potential PHI (nodal) and the source field Hs (edge elements) both unknowns of ONE static
# system. It shows:
#   * the source current: the element load Js of the STRANDED_CONDUCTOR elements, one vector per element (set_load on
#     a selection; any Js will do: curl Hs is its solenoidal part);
#   * the conditions of Hs: n x Hs = 0 on the box; no tree: the gradients in the edge space of Hs are handled by the
#     solver;
#   * the iron is a closed loop around the current, the case where a reduced potential with a Biot-Savart source loses
#     its accuracy (cancellation) and MAPDL needs its generalized scalar potential: here Hs and grad(PHI) are in the
#     same edge space, they cancel exactly in the iron, and no cut is needed (PHI stays single valued: Hs carries the
#     current);
#   * a B-H curve on the iron (law bh_curve_h: input H, output mu), static load steps solved by Newton.
#
# Geometry and mesh: the box |x|, |y| < 2 m, |z| < 1.5 m, 3072 hexahedra of 0.25 m.
#   * 2 - the iron frame: 0.5 < max(|x|, |y|) < 1, |z| < 0.5 (legs 0.5 x 1 m);
#   * 3 - the coil: a 0.25 m thick winding around the leg 0.5 < x < 1, over |y| < 0.5;
#   * 1 - air. Boundary attribute 1: the box.
# Model data: 1 NON_CONDUCTING; 2 SOFT_MAGNETIC, mur = 1000 (replaced by the curve); 3 STRANDED_CONDUCTOR (mur = 1).
#   Nonlinear law of 2: bh_curve_h, B = mu0 H + Bs H / (H + Hk), Bs = 1.8 T, Hk = 300 A/m (as a table).
# Formulation: Elem13 (3D magnetostatics: nodal PHI, edge Hs of the stranded conductors), order 1, nonlinear.
#
# Boundary conditions: the box is a flux wall (natural condition of PHI, n . B = 0), PHI = 0 at one vertex; n x Hs = 0
# on the box.
# Loads: four static steps, NI = 0.5, 2, 10 and 50 kA-turns (J0 = NI / (0.25 m x 1 m) in the winding).
# Results: output/core_3D_phi (ParaView: PHI, Hs, H, B, Jt), core_3D_phi.log; printed: the mean B_y of the opposite leg
# (the flux of the frame) and the Newton iterations of each step.
#
# How to run:  cd examples/core_3D_phi && python macro.py        (in parallel: mpiexec -n 4 python macro.py)
# =====================================================================================================================

import os

import numpy as np

from pytec3d import selection as sel
from pytec3d.model import Model
from pytec3d.solver import Solver

HERE = os.path.dirname(os.path.abspath(__file__))
AIR, IRON, COIL = 1, 2, 3
BOX = 1
MU0 = 4e-7 * np.pi

# ---------------------------------------------------------------------------------------------------------------------
# 1. The model, its materials and the B-H curve of the iron (H, B increasing from 0; the curve goes on along its last
#    segment, of slope about mu0: fully saturated)
# ---------------------------------------------------------------------------------------------------------------------
H = np.concatenate(([0.0], np.geomspace(1.0, 1e8, 400)))
model = Model.read(os.path.join(HERE, "core_3D_phi_000000.mfem_root"))
model.data = Model.check_data({
    "materials": {str(AIR): {"domain": "NON_CONDUCTING", "mur": 1.0},
                  str(IRON): {"domain": "SOFT_MAGNETIC", "mur": 1000.0},
                  str(COIL): {"domain": "STRANDED_CONDUCTOR", "mur": 1.0}},
    "nonlinear_laws": {str(IRON): {"type": "bh_curve_h", "H": H.tolist(),
                                   "B": (MU0 * H + 1.8 * H / (H + 300.0)).tolist()}}})

# ---------------------------------------------------------------------------------------------------------------------
# 2. The solver (static steps, Newton) and the conditions: n x Hs = 0 on the box, PHI = 0 at its lowest corner
# ---------------------------------------------------------------------------------------------------------------------
solver = Solver("Elem13", order=1, nonlinear=True, newton_rel_tol=1e-8)
solver.load_model(model)
comm = solver.model.comm
sel.set_boundary_condition(solver, "Hs", 0.0, boundary=BOX)
corner = np.array([-2.0, -2.0, -1.5])
sel.select_where(solver, lambda p: np.linalg.norm(p - corner, axis=1) < 1e-6, location="vertex")
sel.set_dof_value(solver, "PHI", 0.0, location="vertex")

# ---------------------------------------------------------------------------------------------------------------------
# 3. The source current density of the winding at 1 ampere-turn, one vector per coil element. The current circulates
#    about +y around the leg (centre x = 0.75, half width 0.25; half height 0.5): along -z on the side x > 1, +z on the
#    side x < 0.5, +x above the leg, -x below, J0 = 1 / (0.25 x 1.0) A/m^2. The corner elements take half of each
#    direction: that Js is not exactly divergence-free, and need not be (Hs only takes its solenoidal part).
# ---------------------------------------------------------------------------------------------------------------------
sel.select_attribute(solver, COIL)
c = sel.positions(solver, "elem")[sel.selected(solver)]
u, w = c[:, 0] - 0.75, c[:, 2]
du, dw = np.abs(u) - 0.25, np.abs(w) - 0.5                  # how far a coil element is beyond the leg in x and in z
along_z = np.where(np.isclose(du, dw), 0.5, (du > dw).astype(float))
j_unit = np.column_stack((np.sign(w) * (1.0 - along_z), np.zeros(len(c)), -np.sign(u) * along_z)) / (0.25 * 1.0)

# the opposite leg: its elements (-1 < x < -0.5, |y| < 0.5) - for the flux of the frame
centres = sel.positions(solver, "elem")
opposite = ((solver.model.materials == IRON) & (centres[:, 0] < -0.5) & (np.abs(centres[:, 1]) < 0.5))

# ---------------------------------------------------------------------------------------------------------------------
# 4. Static steps: Js = NI j_unit on the coil, solve, the mean B_y of the opposite leg (its elements are equal)
# ---------------------------------------------------------------------------------------------------------------------
solver.time_step["transient_effects"] = False
for step, ni in enumerate((500.0, 2e3, 1e4, 5e4), start=1):
    solver.time_step["time"] = float(step)
    sel.select_attribute(solver, COIL)
    sel.set_load(solver, "Js", ni * j_unit)
    solver.solve()
    solver.write_output(os.path.join("output", "core_3D_phi"))
    sel.select_mask(solver, opposite)
    by = sel.get_selection_values(solver, "B", component=1)
    flux_density = abs(comm.allreduce(by.sum()) / comm.allreduce(by.size))
    iterations = solver.system.newton_info.iterations
    if comm.rank == 0:
        print(f"step {step}: NI = {ni:8.0f} A-turns, mean |B_y| in the opposite leg = {flux_density:.3f} T, "
              f"Newton iterations {iterations}")
solver.close()
