# =====================================================================================================================
# coil_2D_avolt - 2D axisymmetric massive coil with a terminal, driven first by its current then by its voltage, with a
# passive ring
# =====================================================================================================================
#
# What this example shows
# -----------------------
# A 2D axisymmetric transient eddy-current analysis of two identical rings of square cross-section. The lower ring is
# an active CIRCUIT_COUPLED_CONDUCTOR: a massive conductor with a terminal - its current follows from the electric
# field, and it is driven through one electric unknown shared by the whole cross-section (V, the voltage across its
# out-of-plane length). The upper ring is a passive SOLID_CONDUCTOR (massive, no terminal): only eddy currents flow in
# it. It shows:
#   * how to read the model files and give the materials their properties (the model data);
#   * the formulation, the order and the axisymmetry of the system;
#   * a boundary condition on a boundary attribute (A_z = 0 on the external boundary);
#   * the terminal of a conductor: one scalar unknown per material (V of material 23) - driven by its total current
#     (the point load AMPS) in one step and by its voltage (V fixed) in the next;
#   * the transient solution with the theta method (backward Euler) and the output files.
#
# Geometry and mesh (coil_2D_avolt_000000.mfem_root: the model files, an MFEM data collection)
# -----------------------------------------------------------------------------------------------
#   2D axisymmetric about the y axis: x is the radius r, y the axial coordinate z. Domain 0 <= r <= 1 m,
#   -1 <= z <= 1 m, 800 quadrilaterals of 0.05 m. The material of each element is its attribute:
#   * 23 - lower ring: 0.2 m x 0.2 m cross-section centred at r = 0.5 m, z = -0.5 m (16 elements);
#   * 24 - upper ring: the same cross-section centred at r = 0.5 m, z = +0.5 m;
#   * 21 - air: the rest of the domain.
#   Boundary attribute 1: the external boundary (the axis r = 0 and the outer edges).
#
# Model data (the materials: their domain and properties)
# --------------------------------------------------------
#   * 21: NON_CONDUCTING, mur = 1                       air: only A_z, no current
#   * 23: CIRCUIT_COUPLED_CONDUCTOR, mur = 1, rho = 1e-7 active ring: A_z + its terminal voltage V
#   * 24: SOLID_CONDUCTOR, mur = 1, rho = 1e-8          passive ring: in 2D a closed, shorted massive conductor
#
# Formulation: Elem1 (2D axisymmetric A-V: A_z the hoop component of the vector potential - pyTEC3D's z is -phi -,
# the voltage V of the circuit-coupled conductors), order 2, the full revolution (out_of_plane_length = 1: the
# fraction of the 2 pi r of each point).
#
# Boundary conditions
# -------------------
#   * A_z = 0 on the external boundary: on the axis (A_phi vanishes there by symmetry) and on the outer boundary (the
#     truncation of the open domain: the flux parallel to it).
#
# Loads and time history (theta = 1, dt = 1e-5 s, starting from zero fields)
# ----------------------------------------------------------------------------
#   * Step 1, t = 1e-5 s: total current AMPS = 100 A in the lower ring (current driven). The passive upper ring reacts
#     with eddy currents opposing the change of flux.
#   * Step 2, t = 2e-5 s: V = 10 kV (voltage driven): the current of the lower ring now follows from its resistance
#     and from the induced voltage.
#
# Results (written in ./output)
# -----------------------------
#   coil_2D_avolt: the ParaView collection of the steps (A, V, B, H, Jt), and the run log coil_2D_avolt.log (model,
#   formulation, system statistics, timings). The currents of the two rings and the terminal voltage are printed.
#
# How to run:  cd examples/coil_2D_avolt && python macro.py        (in parallel: mpiexec -n 2 python macro.py)
# Documentation: docs, "User manual" (model, boundary conditions, loads and DOF values, system) and "Examples".
# =====================================================================================================================

import os

from pytec3d import selection as sel
from pytec3d.model import Model
from pytec3d.system import LinearSystem

HERE = os.path.dirname(os.path.abspath(__file__))
ACTIVE, PASSIVE, AIR = 23, 24, 21

# ---------------------------------------------------------------------------------------------------------------------
# 1. The model: the mesh (the material of each element is its attribute) and the model data
#    The model is serial until it is loaded into a system; its materials are fixed from then on.
# ---------------------------------------------------------------------------------------------------------------------
model = Model.read(os.path.join(HERE, "coil_2D_avolt_000000.mfem_root"))
model.data = Model.check_data({"materials": {
    str(AIR): {"domain": "NON_CONDUCTING", "mur": 1.0},
    str(ACTIVE): {"domain": "CIRCUIT_COUPLED_CONDUCTOR", "mur": 1.0, "rho": 1e-7},
    str(PASSIVE): {"domain": "SOLID_CONDUCTOR", "mur": 1.0, "rho": 1e-8},
}})

# ---------------------------------------------------------------------------------------------------------------------
# 2. The system: the formulation (the element type), the order, the out-of-plane length; loading distributes the
#    model over the MPI ranks and creates the unknowns (A_z, and one V for the conductor 23).
# ---------------------------------------------------------------------------------------------------------------------
system = LinearSystem("Elem1", order=2, out_of_plane_length=1.0)
system.load_model(model)

# ---------------------------------------------------------------------------------------------------------------------
# 3. Boundary condition: A_z = 0 on the external boundary (boundary attribute 1)
# ---------------------------------------------------------------------------------------------------------------------
sel.set_boundary_condition(system, "A", 0.0, boundary=1)

# ---------------------------------------------------------------------------------------------------------------------
# 4. The time history: theta method (theta = 1: backward Euler), dt = 1e-5 s
#    Step 1: the terminal driven by its current (the point load AMPS of the conductor's instance, V free);
#    step 2: by its voltage (V fixed, AMPS removed: the current is then an unknown).
# ---------------------------------------------------------------------------------------------------------------------
system.time_step.update(theta=1.0, transient_effects=True)
steps = [(1e-5, {"AMPS": 100.0}), (2e-5, {"V": 1e4})]
for n, (time, drive) in enumerate(steps, start=1):
    system.time_step["time"] = time
    if "AMPS" in drive:
        sel.set_point_load(system, "AMPS", drive["AMPS"], material=ACTIVE)
        sel.set_dof_value(system, "V", None, material=ACTIVE)            # (free)
    else:
        sel.set_point_load(system, "AMPS", None, material=ACTIVE)        # (removed)
        sel.set_dof_value(system, "V", drive["V"], material=ACTIVE)
    system.solve()
    system.write_output(os.path.join("output", "coil_2D_avolt"))

    # the currents of the two rings: the mean of the hoop current density Jt_z over the cross-section (its elements
    # are equal) times its area, 0.2 m x 0.2 m. (sel.integrate integrates over the volume: in axisymmetry it includes
    # the 2 pi r of each point.) pyTEC3D's z is -phi: a current along +phi is negative.
    # (get_selection_values gives the elements of this rank: the sums are taken over the ranks)
    comm = system.model.comm
    currents = {}
    for material in (ACTIVE, PASSIVE):
        sel.select_attribute(system, material)
        jt = sel.get_selection_values(system, "Jt", component=2)
        currents[material] = comm.allreduce(jt.sum()) / comm.allreduce(jt.size) * 0.2 * 0.2
    # the terminal voltage: the scalar unknown V of the conductor, an output field like the others (one value per
    # element: the conductor's value on its elements - also in the output files)
    sel.select_attribute(system, ACTIVE)
    v = sel.get_selection_values(system, "V")
    voltage = comm.allreduce(v.sum()) / comm.allreduce(v.size)
    if comm.rank == 0:
        print(f"step {n}, t = {time:g} s: active ring {currents[ACTIVE]:.6g} A, V = {voltage:.6g} V; "
              f"passive ring {currents[PASSIVE]:.6g} A")
system.close()
