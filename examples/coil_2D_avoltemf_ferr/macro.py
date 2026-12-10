# =====================================================================================================================
# coil_2D_avoltemf_ferr - coil_2D_avoltemf with a saturating iron frame (B-H curve, Newton's method)
# =====================================================================================================================
#
# What this example shows
# -----------------------
# The stranded-coil analysis of coil_2D_avoltemf (read that macro first) with an iron frame around the two rings. The
# coil inductance now depends on the saturation of the iron, and every step is solved with Newton's method. It shows:
#   * a new material given to a set of elements (set_attribute: the elements' attribute is their material);
#   * a nonlinear material (MagneticMaterial with a BHCurve: the formulation picks its B-H law) and a nonlinear system;
#   * backward Euler (theta = 1), the most damped choice of the theta method.
#
# Geometry and mesh: as coil_2D_avoltemf (axisymmetric about y, 800 quadrilaterals; coil 23 at r = 0.5 m, z = -0.5 m;
#   passive ring 24 at z = +0.5 m; air 21). The iron frame, material 26, is set by this macro: the elements whose
#   centroid is inside 0.25 < r < 0.75, -0.75 < z < 0.75 and outside 0.4 < r < 0.6, -0.6 < z < 0.6.
# Model data: as coil_2D_avoltemf, and 26: SOFT_MAGNETIC, mur = 1 (replaced by the curve), with the bh_curve law below.
# Formulation: AV(dim=2, axisymmetric=True), order 2, nonlinear (Newton).
# Boundary conditions: A_z = 0 on the external boundary. Steps (theta = 1, dt = 1e-5 s): step 1 the coil
# current 100 A; step 2 the terminal voltage 10 kV (the supply of the circuit).
# Results: output/coil_2D_avoltemf_ferr (ParaView).
#
# How to run:  cd examples/coil_2D_avoltemf_ferr && python macro.py        (in parallel: mpiexec -n 2 python macro.py)
# =====================================================================================================================


import os

import numpy as np

from pytec3d import (
    AV,
    Curve,
    Domain,
    Field,
    Material,
    Model,
    NonlinearLaw,
    NonlinearSystem,
    StrandedCoil,
)
from pytec3d.circuit import Circuit

HERE = os.path.dirname(os.path.abspath(__file__))
AIR = 21
COIL = 23
PASSIVE = 24
IRON = 26

# The B-H curve of the iron: H [A/m], B [T]
H = np.array([0.0, 100.0, 200.0, 255.0, 299.086072, 373.2104478, 447.5127567, 521.2510599, 595.2477801, 743.2890135,
              1113.801547, 1484.740333, 1855.209656, 2226.874464, 3661.029294, 4396.08343, 5135.739786, 5870.655683,
              7345.089878, 8819.744418, 10289.25037, 11749.12601, 13201.51859, 14644.04232, 16091.24444, 17528.87526,
              18959.20013, 20396.79471])
B = np.array([0.0, 0.371974867, 0.743949735, 0.935935912, 1.102225479, 1.286546042, 1.415107144, 1.487784841,
              1.552655102, 1.640740625, 1.762982443, 1.837739212, 1.878623862, 1.921533805, 1.998438582, 2.034920312,
              2.06316393, 2.091731846, 2.14026725, 2.18452467, 2.21995201, 2.260008846, 2.297295089, 2.326161358,
              2.357816875, 2.386338652, 2.408834349, 2.434974089])

# 1. The model; the iron frame: the elements of the outer rectangle 0.25 < r < 0.75, |z| < 0.75 but not of the window
#    0.4 < r < 0.6, |z| < 0.6 get the material 26 (by the position of the element centres: x is r, y is z)
model = Model.read(os.path.join(HERE, "coil_2D_avoltemf_ferr.mesh"))
outer = model.select(where=lambda p: (p[:, 0] >= 0.25) & (p[:, 0] <= 0.75) & (np.abs(p[:, 1]) <= 0.75))
window = model.select(where=lambda p: (p[:, 0] >= 0.4) & (p[:, 0] <= 0.6) & (np.abs(p[:, 1]) <= 0.6))
model.set_attribute(outer - window, IRON)

# the materials; the iron's B-H curve (a law: |H|(|B|), it replaces the reluctivity; Newton's method on it)
iron = Material(Domain.SOFT_MAGNETIC)
iron.properties = {"mur": np.eye(3)}
iron.laws = [NonlinearLaw("nu", [Field.B], Curve(axes=(B,), values=H))]
coil = StrandedCoil()
coil.properties = {"mur": np.eye(3), "turns": 1000, "cross_section": 0.04, "resistance": 50.0, "radius": 0.5,
                   "symmetry": 1.0, "T": [0.0, 0.0, 1.0]}
passive = Material(Domain.SOLID_CONDUCTOR)
passive.properties = {"mur": np.eye(3), "rho": 1e-8 * np.eye(3)}
air = Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)})
model.materials = {AIR: air, IRON: iron, COIL: coil, PASSIVE: passive}

# 2. The coil in a circuit: a supply on its terminals, current or voltage driven
circuit = Circuit()
circuit.source((1, 0), current=0.0, name="supply")
circuit.coil(COIL, (1, 0), name="coil")

# 3. The system (nonlinear: Newton's method at each step, to 1e-8 of the largest residual) and the boundary condition
system = NonlinearSystem(model, AV(dim=2, axisymmetric=True, order=2), circuit=circuit)
system.newton_rel_tol = 1e-8
model.add_set("outer", [1], boundary=True)
system.boundary_condition(Field.A, "outer", 0.0)

# 4. Backward Euler, dt = 1e-5 s: current driven (100 A), then voltage driven (10 kV). The coil's current (its branch
#    in the circuit), EMF (the integral of its EMF density: N / S dA/dt . T over its volume) and terminal voltage
#    U = R I + EMF (the potential of its node 1, the other grounded); the current of the passive ring (z = -phi)
circuit.set_current("supply", 100.0)
system.step(1e-5)
system.write("coil_2D_avoltemf_ferr")
values = circuit.values(system)
emf = system.integrate(Field.EMF_DENSITY, model.select(attribute=COIL))
ring = system.integrate(Field.JT, model.select(attribute=PASSIVE), dl=False)[2]
if model.comm.rank == 0:
    print(f"step 1, t = 1e-05 s: coil I = {values['currents']['coil']:.6g} A, U = {values['potentials'][1]:.6g} V, "
          f"EMF = {emf:.6g} V; passive ring {ring:.6g} A")

circuit.set_voltage("supply", 1e4)
system.step(2e-5)
system.write("coil_2D_avoltemf_ferr")
values = circuit.values(system)
emf = system.integrate(Field.EMF_DENSITY, model.select(attribute=COIL))
ring = system.integrate(Field.JT, model.select(attribute=PASSIVE), dl=False)[2]
if model.comm.rank == 0:
    print(f"step 2, t = 2e-05 s: coil I = {values['currents']['coil']:.6g} A, U = {values['potentials'][1]:.6g} V, "
          f"EMF = {emf:.6g} V; passive ring {ring:.6g} A")
