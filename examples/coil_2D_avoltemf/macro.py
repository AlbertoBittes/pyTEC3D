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
#       U = R I + EMF,      EMF = d(Psi)/dt (the voltage induced by the flux linked with the winding),
# solved with the field, with U the voltage on its terminals. I is the scalar unknown ICOIL of the coil's material,
# the current of its branch in a circuit (pytec3d.circuit). It shows:
#   * the properties of a stranded coil (cross_section, turns, radius, resistance, symmetry, T);
#   * a supply in a circuit, current driven in step 1 and voltage driven in step 2 (its mode switches between steps);
#   * System.coil: the coil's current, EMF and terminal voltage;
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
# Formulation: AV(dim=2, axisymmetric=True) = Elem1 (2D axisymmetric A-V, the current ICOIL of the stranded coils),
# order 2.
#
# Boundary conditions: A_z = 0 on the external boundary.
# Loads and time history (theta = 0.5, dt = 1e-5 s):
#   * step 1: the supply drives the coil current 100 A (the voltage needed to drive it is computed);
#   * step 2: the supply drives 10 kV (the current follows from U = R I + EMF).
# Results: output/coil_2D_avoltemf (ParaView: A_z, ICOIL, B, H, Jt), coil_2D_avoltemf.log; the coil current, terminal
# voltage, EMF and the current of the passive ring are printed.
#
# How to run:  cd examples/coil_2D_avoltemf && python macro.py        (in parallel: mpiexec -n 2 python macro.py)
# =====================================================================================================================

import os

from pytec3d.circuit import Circuit
from pytec3d.formulations import AV
from pytec3d.materials import Coil, Conductor, Material
from pytec3d.model import Model
from pytec3d.system import LinearSystem
from pytec3d.transient import CrankNicolson

HERE = os.path.dirname(os.path.abspath(__file__))
COIL, PASSIVE, AIR = 23, 24, 21

# ---------------------------------------------------------------------------------------------------------------------
# 1. The model and its materials
# ---------------------------------------------------------------------------------------------------------------------
model = Model.read(os.path.join(HERE, "coil_2D_avoltemf_000000.mfem_root"))
model.assign({
    AIR: Material(),
    COIL: Coil(turns=1000, cross_section=0.04, resistance=50.0, radius=0.5, direction=(0.0, 0.0, 1.0)),
    PASSIVE: Conductor(rho=1e-8),
})

# ---------------------------------------------------------------------------------------------------------------------
# The coil in a circuit: a supply on its terminals, driving its current or its voltage (the mode switches between the
# steps); the coil's unknown is its current ICOIL, the circuit's branch current
# ---------------------------------------------------------------------------------------------------------------------
circuit = Circuit().source((1, 0), current=0.0, name="supply").coil(COIL, (1, 0))
circuit.attach(model)

# ---------------------------------------------------------------------------------------------------------------------
# 2. The system (AV(dim=2, axisymmetric=True): the coil's ICOIL is created when the model is loaded) and the boundary
#    condition
# ---------------------------------------------------------------------------------------------------------------------
system = LinearSystem(AV(dim=2, axisymmetric=True), order=2, out_of_plane_length=1.0)
system.load_model(model)
system.fix("A", 0.0, on=1)

# ---------------------------------------------------------------------------------------------------------------------
# 3. The time history: current driven, then voltage driven (the supply's mode)
# ---------------------------------------------------------------------------------------------------------------------
scheme = CrankNicolson()   # (the theta method, theta = 1/2)
comm = system.model.comm


def mean(name: str, material: int) -> float:
    """The mean over the elements of a material of an output field (one value per element; summed over the ranks)."""
    values = system.values(name, on=material, component=2 if name == "Jt" else None)
    return comm.allreduce(values.sum()) / comm.allreduce(values.size)


for n, (time, mode, value) in enumerate([(1e-5, "current", 100.0), (2e-5, "voltage", 1e4)], start=1):
    if mode == "current":
        circuit.set_current("supply", value)
    else:
        circuit.set_voltage("supply", value)
    system.step(time, scheme)
    system.write_output(os.path.join("output", "coil_2D_avoltemf"))
    # the coil's current, terminal voltage U = R I + EMF and EMF (System.coil); the passive ring's current (the mean of
    # Jt times the area; z = -phi: a current along +phi is negative)
    coil = system.coil(COIL)   # (collective: on every rank)
    passive_current = mean("Jt", PASSIVE) * 0.04
    if comm.rank == 0:
        print(f"step {n}, t = {time:g} s: coil I = {coil.current:.6g} A, U = {coil.voltage:.6g} V, "
              f"EMF = {coil.emf:.6g} V; passive ring {passive_current:.6g} A")
system.close()
