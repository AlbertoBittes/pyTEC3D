# =====================================================================================================================
# coil_2D_avolt_timint - coil_2D_avolt with the time-integrated terminal voltage
# =====================================================================================================================
#
# What this example shows
# -----------------------
# The same analysis as coil_2D_avolt (read that macro first), solved with the formulation
# AV(dim=2, axisymmetric=True, time_integrated=True) = Elem3: in it the scalar unknown of the circuit-coupled
# conductor is the TIME INTEGRAL of the terminal voltage, v(t) = int_0^t V dt [V s], so that the electric terms
# move from the stiffness K to the damping C and the coupled A-v system is symmetric. The script is the same; what
# changes is the meaning of the values:
#   * AMPS is still the total current through the conductor cross-section [A];
#   * V now fixes the time-integrated voltage v [V s], not the voltage: step 2 imposes v(t = 2e-5 s) = 10000 V s.
# The time-integrated unknowns have no row in K: on a static step (transient_effects = False) they are fixed to zero,
# so a time-integrated conductor carries no conduction current on a static step. The theta method with theta = 0.5
# (Crank-Nicolson).
#
# Geometry, mesh and materials: as coil_2D_avolt (axisymmetric about y; lower ring 23 at z = -0.5 m, upper ring 24 at
# z = +0.5 m, r = 0.5 m, 0.2 m x 0.2 m cross-sections; air 21; boundary attribute 1 the external boundary).
# Formulation: AV(dim=2, axisymmetric=True, time_integrated=True) = Elem3 (Elem1 with the time-integrated V), order 2.
# Boundary conditions: A_z = 0 on the external boundary. Steps (theta = 0.5, dt = 1e-5 s): step 1 AMPS = 100 A;
# step 2 v = 10000 V s.
# Results: output/coil_2D_avolt_timint (ParaView), coil_2D_avolt_timint.log; the currents and v are printed.
#
# How to run:  cd examples/coil_2D_avolt_timint && python macro.py        (in parallel: mpiexec -n 2 python macro.py)
# =====================================================================================================================

import os

from pytec3d.formulations import AV
from pytec3d.materials import Conductor, Material, TerminalConductor
from pytec3d.model import Model
from pytec3d.system import LinearSystem
from pytec3d.transient import CrankNicolson

HERE = os.path.dirname(os.path.abspath(__file__))
ACTIVE, PASSIVE, AIR = 23, 24, 21

# ---------------------------------------------------------------------------------------------------------------------
# 1. The model: the mesh (the material of each element is its attribute) and its materials
#    The model is serial until it is loaded into a system; its materials are fixed from then on.
# ---------------------------------------------------------------------------------------------------------------------
model = Model.read(os.path.join(HERE, "coil_2D_avolt_timint_000000.mfem_root"))
model.assign({AIR: Material(), ACTIVE: TerminalConductor(rho=1e-7), PASSIVE: Conductor(rho=1e-8)})

# ---------------------------------------------------------------------------------------------------------------------
# 2. The system: AV(dim=2, axisymmetric=True, time_integrated=True), the time-integrated terminal voltage (the unknown
#    v = int V dt of the conductor 23).
# ---------------------------------------------------------------------------------------------------------------------
system = LinearSystem(AV(dim=2, axisymmetric=True, time_integrated=True), order=2, out_of_plane_length=1.0)
system.load_model(model)

# ---------------------------------------------------------------------------------------------------------------------
# 3. Boundary condition: A_z = 0 on the external boundary (boundary attribute 1)
# ---------------------------------------------------------------------------------------------------------------------
system.fix("A", 0.0, on=1)

# ---------------------------------------------------------------------------------------------------------------------
# 4. The time history: theta method (theta = 0.5: Crank-Nicolson), dt = 1e-5 s
#    Step 1: the terminal driven by its current (the point load AMPS of the conductor's instance, V free);
#    step 2: by its time-integrated voltage (v = 10000 V s fixed, AMPS removed).
# ---------------------------------------------------------------------------------------------------------------------
scheme = CrankNicolson()   # (the theta method, theta = 1/2)
steps = [(1e-5, {"AMPS": 100.0}), (2e-5, {"V": 1e4})]
comm = system.model.comm


def mean(name: str, material: int, component: int | None = None) -> float:
    """The mean of the element means of a material (system.values: those of this rank; summed over the ranks)."""
    values = system.values(name, on=material, component=component)
    return comm.allreduce(values.sum()) / comm.allreduce(values.size)


for n, (time, drive) in enumerate(steps, start=1):
    system.point_load("AMPS", drive.get("AMPS"), instance=ACTIVE)   # (None: removed)
    system.fix("V", drive.get("V"), instance=ACTIVE)                # (None: free)
    system.step(time, scheme)
    system.write_output(os.path.join("output", "coil_2D_avolt_timint"))

    # the currents of the two rings: the mean of the hoop current density Jt_z over the cross-section (its elements
    # are equal) times its area, 0.2 m x 0.2 m. (system.integrate integrates over the volume: in axisymmetry it includes
    # the 2 pi r of each point.) pyTEC3D's z is -phi: a current along +phi is negative.
    currents = {material: mean("Jt", material, component=2) * 0.2 * 0.2 for material in (ACTIVE, PASSIVE)}
    # the time-integrated terminal voltage v [V s]: the scalar unknown V of the conductor, an output field like the
    # others (one value per element: the conductor's value on its elements - also in the output files)
    voltage = mean("V", ACTIVE)
    if comm.rank == 0:
        print(f"step {n}, t = {time:g} s: active ring {currents[ACTIVE]:.6g} A, v = {voltage:.6g} V s; "
              f"passive ring {currents[PASSIVE]:.6g} A")
system.close()
