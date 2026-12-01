# =====================================================================================================================
# coil_2D_avoltemf - 2D axisymmetric stranded coil fed through its terminals, facing a passive ring
# =====================================================================================================================
#
# What this example shows
# -----------------------
# A 2D axisymmetric transient analysis of a multi-turn STRANDED COIL fed through its terminals, facing a passive
# massive ring. A stranded coil is a winding of many thin turns: no eddy currents flow inside it, and its current
# density is uniform, J = (N / S) I T, with N turns, S the winding cross-section, T the winding direction and I the coil
# current. I is not imposed point by point: it follows from the circuit equation of the coil,
#       VOLT = R I + EMF,      EMF = d(Psi)/dt (the voltage induced by the flux linked with the winding),
# solved with the field. VOLT and EMF are the scalar unknowns of the coil's material (one value each). It shows:
#   * the properties of a stranded coil (cross_section, turns, radius, resistance, symmetry, T);
#   * a current-driven step (the point load CURR: the coil current) followed by a voltage-driven step (VOLT fixed);
#   * a passive SOLID_CONDUCTOR: a massive ring without terminal (no scalar unknown in 2D), shorted by construction.
# Read coil_2D_avolt first: the model, the system and the boundary condition are set the same way.
#
# Geometry and mesh: axisymmetric about the y axis (x = r, y = z), 0 <= r <= 1 m, -1 <= z <= 1 m, 800 quadrilaterals.
#   * 23 - the coil at r = 0.5 m, z = -0.5 m; 24 - the passive ring at r = 0.5 m, z = +0.5 m; both 0.2 m x 0.2 m;
#   * 21 - air. Boundary attribute 1: the external boundary.
#
# Model data
#   * 21: NON_CONDUCTING, mur = 1
#   * 23: STRANDED_COIL, mur = 1; cross_section S = 0.04 m^2, turns N = 1000, radius = 0.5 m (the mean radius: the
#     coil volume is 2 pi radius S), resistance R = 50 Ohm, symmetry = 1 (the whole coil is modelled), T = (0, 0, 1)
#     the winding direction (z: out of plane, the hoop direction - pyTEC3D's z is -phi)
#   * 24: SOLID_CONDUCTOR, mur = 1, rho = 1e-8 Ohm m
# Formulation: Elem1 (2D axisymmetric A-V, VOLT and EMF of the stranded coils), order 2.
#
# Boundary conditions: A_z = 0 on the external boundary.
# Loads and time history (theta = 0.5, dt = 1e-5 s):
#   * step 1: coil current CURR = 100 A (the voltage needed to drive it is computed);
#   * step 2: VOLT = 10 kV (the current follows from VOLT = R I + EMF).
# Results: output/coil_2D_avoltemf (ParaView: A_z, VOLT, EMF, B, H, Jt), coil_2D_avoltemf.log; the coil current
# (from Jt), VOLT, EMF and the current of the passive ring are printed.
#
# How to run:  cd examples/coil_2D_avoltemf && python macro.py        (in parallel: mpiexec -n 2 python macro.py)
# =====================================================================================================================

import os

from pytec3d import selection as sel
from pytec3d.model import Model
from pytec3d.system import LinearSystem

HERE = os.path.dirname(os.path.abspath(__file__))
COIL, PASSIVE, AIR = 23, 24, 21

# ---------------------------------------------------------------------------------------------------------------------
# 1. The model and its materials
# ---------------------------------------------------------------------------------------------------------------------
model = Model.read(os.path.join(HERE, "coil_2D_avoltemf_000000.mfem_root"))
model.data = Model.check_data({"materials": {
    str(AIR): {"domain": "NON_CONDUCTING", "mur": 1.0},
    str(COIL): {"domain": "STRANDED_COIL", "mur": 1.0, "cross_section": 0.04, "turns": 1000.0, "radius": 0.5,
                "resistance": 50.0, "symmetry": 1.0, "T": [0.0, 0.0, 1.0]},
    str(PASSIVE): {"domain": "SOLID_CONDUCTOR", "mur": 1.0, "rho": 1e-8},
}})

# ---------------------------------------------------------------------------------------------------------------------
# 2. The system (Elem1: VOLT and EMF of the coil are created when the model is loaded) and the boundary condition
# ---------------------------------------------------------------------------------------------------------------------
system = LinearSystem("Elem1", order=2, out_of_plane_length=1.0)
system.load_model(model)
sel.set_boundary_condition(system, "A", 0.0, boundary=1)

# ---------------------------------------------------------------------------------------------------------------------
# 3. The time history: current driven (CURR, VOLT free), then voltage driven (VOLT fixed, CURR removed)
# ---------------------------------------------------------------------------------------------------------------------
system.time_step.update(theta=0.5, transient_effects=True)
comm = system.model.comm


def mean(name: str, material: int) -> float:
    """The mean over the elements of a material of an output field (one value per element; summed over the ranks)."""
    sel.select_attribute(system, material)
    values = sel.get_selection_values(system, name, component=2 if name == "Jt" else None)
    return comm.allreduce(values.sum()) / comm.allreduce(values.size)


for n, (time, drive) in enumerate([(1e-5, {"CURR": 100.0}), (2e-5, {"VOLT": 1e4})], start=1):
    system.time_step["time"] = time
    if "CURR" in drive:
        sel.set_point_load(system, "CURR", drive["CURR"], material=COIL)
        sel.set_dof_value(system, "VOLT", None, material=COIL)
    else:
        sel.set_point_load(system, "CURR", None, material=COIL)
        sel.set_dof_value(system, "VOLT", drive["VOLT"], material=COIL)
    system.solve()
    system.write_output(os.path.join("output", "coil_2D_avoltemf"))
    # the coil current from its current density, J = N I / S (uniform: its mean), and the passive ring's current
    # (the mean of Jt times the area; z = -phi: a current along +phi is negative)
    coil_current = mean("Jt", COIL) * 0.04 / 1000.0
    passive_current = mean("Jt", PASSIVE) * 0.04
    volt, emf = mean("VOLT", COIL), mean("EMF", COIL)   # (collective: on every rank)
    if comm.rank == 0:
        print(f"step {n}, t = {time:g} s: coil I = {coil_current:.6g} A, VOLT = {volt:.6g} V, "
              f"EMF = {emf:.6g} V; passive ring {passive_current:.6g} A")
system.close()
