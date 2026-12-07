# =====================================================================================================================
# coil_2D_avoltemf_ferr - coil_2D_avoltemf with a saturating iron frame (B-H curve, Newton's method)
# =====================================================================================================================
#
# What this example shows
# -----------------------
# The stranded-coil analysis of coil_2D_avoltemf (read that macro first) with an iron frame around the two rings. The
# coil inductance now depends on the saturation of the iron, and every step is solved with Newton's method. It shows:
#   * a new material given to a set of elements (set_attribute: the elements' attribute is their material);
#   * a nonlinear law of the model data (nonlinear_laws: a B-H curve on the iron's material) and a nonlinear system;
#   * backward Euler (theta = 1), the most damped choice of the theta method.
#
# Geometry and mesh: as coil_2D_avoltemf (axisymmetric about y, 800 quadrilaterals; coil 23 at r = 0.5 m, z = -0.5 m;
#   passive ring 24 at z = +0.5 m; air 21). The iron frame, material 26, is set by this macro: the elements whose
#   centroid is inside 0.25 < r < 0.75, -0.75 < z < 0.75 and outside 0.4 < r < 0.6, -0.6 < z < 0.6.
# Model data: as coil_2D_avoltemf, and 26: SOFT_MAGNETIC, mur = 1 (replaced by the curve), with the bh_curve law below.
# Formulation: Elem1, order 2, nonlinear (Newton).
# Boundary conditions: A_z = 0 on the external boundary. Steps (theta = 1, dt = 1e-5 s): step 1 the coil
# current 100 A; step 2 the terminal voltage 10 kV (the supply of the circuit).
# Results: output/coil_2D_avoltemf_ferr (ParaView), coil_2D_avoltemf_ferr.log (with the Newton iterations).
#
# How to run:  cd examples/coil_2D_avoltemf_ferr && python macro.py        (in parallel: mpiexec -n 2 python macro.py)
# =====================================================================================================================

import os

from pytec3d.circuit import Circuit
from pytec3d.model import Model
from pytec3d.system import NonlinearSystem

HERE = os.path.dirname(os.path.abspath(__file__))
COIL, PASSIVE, AIR, IRON = 23, 24, 21, 26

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
# 1. The model; the iron frame: the elements of the outer rectangle but not of the window get the material 26
#    (sets by the position of the element centroids: x is r, y is z)
# ---------------------------------------------------------------------------------------------------------------------
model = Model.read(os.path.join(HERE, "coil_2D_avoltemf_ferr_000000.mfem_root"))
def rectangle(r: tuple[float, float], z: tuple[float, float]):
    """The elements whose centroid is in the rectangle r[0] <= r <= r[1], z[0] <= z <= z[1]."""
    return model.elements.where(lambda p: (p[:, 0] >= r[0]) & (p[:, 0] <= r[1]) & (p[:, 1] >= z[0]) & (p[:, 1] <= z[1]))


model.set_attribute(IRON, on=rectangle((0.25, 0.75), (-0.75, 0.75)) - rectangle((0.4, 0.6), (-0.6, 0.6)))

# the materials, and the B-H curve of the iron (the law replaces its mur; Newton's method on it)
model.data = Model.check_data({"nonlinear_laws": {str(IRON): {"type": "bh_curve", "H": [h for h, _ in BH],
                                                              "B": [b for _, b in BH]}},
                               "materials": {
    str(IRON): {"domain": "SOFT_MAGNETIC", "mur": 1.0},
    str(AIR): {"domain": "NON_CONDUCTING", "mur": 1.0},
    str(COIL): {"domain": "STRANDED_COIL", "mur": 1.0, "cross_section": 0.04, "turns": 1000.0, "radius": 0.5,
                "resistance": 50.0, "symmetry": 1.0, "T": [0.0, 0.0, 1.0]},
    str(PASSIVE): {"domain": "SOLID_CONDUCTOR", "mur": 1.0, "rho": 1e-8},
}})

# ---------------------------------------------------------------------------------------------------------------------
# The coil in a circuit: a supply on its terminals, driving its current or its voltage (the mode switches between the
# steps); the coil's unknown is its current ICOIL, the circuit's branch current
# ---------------------------------------------------------------------------------------------------------------------
circuit = Circuit().source((1, 0), current=0.0, name="supply").coil(COIL, (1, 0))
circuit.attach(model)

# ---------------------------------------------------------------------------------------------------------------------
# 2. The system (nonlinear: Newton's method at each step, to 1e-8 of the largest residual) and the boundary condition
# ---------------------------------------------------------------------------------------------------------------------
system = NonlinearSystem("Elem1", order=2, out_of_plane_length=1.0, newton_rel_tol=1e-8)
system.load_model(model)
system.fix("A", 0.0, on=1)

# ---------------------------------------------------------------------------------------------------------------------
# 3. The time history: current driven, then voltage driven (the supply's mode)
# ---------------------------------------------------------------------------------------------------------------------
system.time_step.update(theta=1.0, transient_effects=True)
comm = system.model.comm


def mean(name: str, material: int) -> float:
    """The mean over the elements of a material of an output field (one value per element; summed over the ranks)."""
    values = system.values(name, on=material, component=2 if name == "Jt" else None)
    return comm.allreduce(values.sum()) / comm.allreduce(values.size)


for n, (time, mode, value) in enumerate([(1e-5, "current", 100.0), (2e-5, "voltage", 1e4)], start=1):
    system.time_step["time"] = time
    if mode == "current":
        circuit.set_current("supply", value)
    else:
        circuit.set_voltage("supply", value)
    system.solve()
    system.write_output(os.path.join("output", "coil_2D_avoltemf_ferr"))
    # the coil's current, terminal voltage U = R I + EMF and EMF (System.coil); the passive ring's current (the mean of
    # Jt times the area; z = -phi: a current along +phi is negative)
    coil = system.coil(COIL)   # (collective: on every rank)
    passive_current = mean("Jt", PASSIVE) * 0.04
    if comm.rank == 0:
        print(f"step {n}, t = {time:g} s: coil I = {coil.current:.6g} A, U = {coil.voltage:.6g} V, "
              f"EMF = {coil.emf:.6g} V; passive ring {passive_current:.6g} A")
system.close()
