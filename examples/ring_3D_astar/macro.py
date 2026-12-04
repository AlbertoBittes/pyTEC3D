# =====================================================================================================================
# ring_3D_astar - A*-A (AA3D_edge): a conducting ring in a field switched on, no electric potential, a limited gauge
# =====================================================================================================================
#
# What this example shows
# -----------------------
# The A*-A formulation: in the conductor E = -dA/dt, J = -sigma dA/dt, with no V (edge elements). The ring, the field and
# the time steps are those of ring_3D_tphi; here the ring current needs no cut and no coupling.
#   * the LIMITED GAUGE: the tree covers the air only. In A, V-A the tree may cross the conductor, because V makes up for
#     the edges fixed to zero. Here there is no V: A = 0 on a conductor edge would set the voltage along it to zero and
#     change the current. excluded_cell_ids = the conductor cells leaves all their edges free, surface included.
#     The corners of the ring matter: in a round ring V = 0 and the wrong gauge would not show.
#   * a non-zero boundary value of an edge field: the circulations of A = B x r / 2 along the box edges.
#   * the ring current from the cell values of Jt over a section.
#
# Geometry and mesh (ring_3D_astar.vtu, built by ../files/formulation_meshes.py): the box |x|, |y| < 2 m, |z| < 1.5 m,
#   3072 HEX20 cells of 0.25 m. Ring TYPE / MATERIAL 2: 0.5 < max(|x|, |y|) < 1, |z| < 0.25; air TYPE / MATERIAL 1.
#
# Model data (model_data.json)
#   Element types: TYPE id -> element_type / option1 (domain) / option2 (FE order)
#   * 1: AA3D_edge / NON_CONDUCTING  / 1   air
#   * 2: AA3D_edge / SOLID_CONDUCTOR / 1   ring
#   Materials: 1 air; 2 rho = 1e-6 Ohm m.
#
# Boundary conditions: tangential A of a uniform field B0 = 1 T along z on the box, from t = 0; no _V.
# Time history: backward Euler, dt = 0.01 s, 30 steps (the L / R time of the ring is about 0.07 s).
# Results: output/ring_3D_astar_out_<n>.vtu (A, B, H, E, Jt), ring_3D_astar_steps.csv, ring_3D_astar.log;
#   printed: the ring current of each step.
#
# How to run:  cd examples/ring_3D_astar && python macro.py
# Documentation: "Element library - AA3D_edge", "Theory - Gauge", "Theory - A*-A".
# =====================================================================================================================

import os

import numpy as np

from pytec3d import Solver, selection, tree_gauge

B0, DT, STEPS = 1.0, 0.01, 30

# 1. Solver, mesh and model data.
pytec3d = Solver()
filename = "ring_3D_astar"
pytec3d.read_model(os.path.join(os.getcwd(), filename + ".vtu"))
pytec3d.model.read_json("model_data.json")
grid = pytec3d.model.mesh

# 2. The limited gauge: a tree of the air edges, grown from the selected points (the box), the ring excluded. The ring
#    counts as one point of the tree: exactly one path of fixed edges reaches it.
selection.select(grid, "TYPE", 2, location="elem")
ring = selection.selected_ids(grid, "elem")
selection.select_all(grid)
selection.nsel_ext(grid)
tree_gauge.tree_gauge(grid, excluded_cell_ids=ring)

# 3. The applied field: the circulations of A = B0 (-y, x, 0) / 2 along the edges of the box, one value per selected
#    midside point (in increasing id order, as tree_gauge.edges).
selection.select(grid, "MidsideNodes", 1, mode="r")
midside, start, end = tree_gauge.edges(grid)
on_box = np.isin(midside, selection.selected_ids(grid))
circulations = tree_gauge.edge_circulations(
    grid, start[on_box], end[on_box], lambda p: 0.5 * B0 * np.column_stack((-p[:, 1], p[:, 0], np.zeros(len(p)))))
selection.set_value_on_selection(grid, "_A", circulations, 2)

# 4. Load the model; backward Euler.
pytec3d.load_model_into_solver()
pytec3d.time_step["theta"] = 1.0

# 5. The ring current: the flux of Jt_y through the section x > 0.5, 0 < y < 0.25 of the ring (cell values x 0.25 x 0.25).
selection.select(grid, "TYPE", 2, location="elem")
selection.select_pos(grid, 0, (0.0, 2.0), mode="r", location="elem")
selection.select_pos(grid, 1, (0.0, 0.25), mode="r", location="elem")
for step in range(1, STEPS + 1):
    pytec3d.time_step["time"] = step * DT
    pytec3d.solve()
    pytec3d.write_output()
    current = selection.get_selection_values(grid, "Jt", 1, location="elem").sum() * 0.25 * 0.25
    print(f"t = {step * DT:.2f} s: ring current {current / 1e3:8.2f} kA")

pytec3d.save_model()
