# =====================================================================================================================
# rings_3D_tphi - T-phi: two rings with cuts, connected in series and in parallel, driven by a voltage
# =====================================================================================================================
#
# What this example shows
# -----------------------
# Two square conducting rings stacked along z, each with its own cut (a one-cell CUT_LAYER layer spanning its hole),
# driven by a voltage around the loop (the point load VLTG of a cut), no applied field. Two analyses:
#   * SERIES: both cut layers are ONE material, so one cut current ICUT: one current through both rings, as two turns of
#     a winding in series; VLTG is the voltage of the whole series loop;
#   * PARALLEL: each cut layer its own material, its own ICUT, both loaded with the same VLTG: the rings share the
#     voltage, each carries its own current.
# During the transient the rings are coupled by their mutual inductance; a last, very long step gives the DC state:
# the Joule power equals V I (the energy balance), and the identical rings carry in parallel twice the series current.
# Read ring_3D_tphi first: the cut and the gauges of each ring are set the same way.
#
# Geometry and mesh: the box |x|, |y| < 2 m, |z| < 1.5 m, 3072 hexahedra of 0.25 m.
#   * 2 - the lower ring, 3 - the upper ring: 0.5 < max(|x|, |y|) < 1, |z -+ 0.5| < 0.25;
#   * 4, 5 - their cut layers: max(|x|, |y|) < 0.5, zc < z < zc + 0.25 (zc = -0.5, +0.5);
#   * 1 - air. Boundary attribute 1: the box.
# Model data: 1 NON_CONDUCTING; 2, 3 SOLID_CONDUCTOR, rho = 1e-6 Ohm m; the cut layers CUT_LAYER (all mur = 1).
# Formulation: TPhi(dim=3) (3D T-PHI), order 1.
#
# Boundary conditions: PHI = 0 on the box; the gauges and cuts of each ring.
# Loads and time history: VLTG = 0.1 V from t = 0; backward Euler, 10 steps of 0.02 s, then one step of 1000 s (DC).
# Results: output/rings_3D_tphi_series, output/rings_3D_tphi_parallel (ParaView); the current of each ring
# at each step and the DC checks are printed.
#
# How to run:  cd examples/rings_3D_tphi && python macro.py        (in parallel: mpiexec -n 4 python macro.py)
# =====================================================================================================================


import os

import numpy as np

from pytec3d import CutLayer, Domain, Field, LinearSystem, Material, Model, TPhi
from pytec3d._mfem import mfem

HERE = os.path.dirname(os.path.abspath(__file__))
AIR = 1
LOWER = 2
UPPER = 3
LOWER_CUT = 4
UPPER_CUT = 5
BOX = 1
RHO = 1e-6
VOLTAGE = 0.1

# ---- SERIES: both cut layers one material (one cut current), its side both top faces
# 1. The model: the cut of each ring - its layer's faces on the air (30, 32), its side (the top face of the layer,
#    z = -0.25 and z = 0.75: 31, 33) named; the rings' surfaces (40, 41); the materials
model = Model.read(os.path.join(HERE, "rings_3D_tphi.mesh"))
faces = model.generate_boundary(30, model.select(attribute=LOWER_CUT), other=AIR)
model.set_attribute(faces & model.select(where=lambda p: np.isclose(p[:, 2], -0.25), kind="boundary"), 31)
model.add_set("side 4", [31], boundary=True)
model.generate_boundary(40, model.select(attribute=LOWER))
faces = model.generate_boundary(32, model.select(attribute=UPPER_CUT), other=AIR)
model.set_attribute(faces & model.select(where=lambda p: np.isclose(p[:, 2], 0.75), kind="boundary"), 33)
model.add_set("side 5", [33], boundary=True)
model.generate_boundary(41, model.select(attribute=UPPER))
conductor = Material(Domain.SOLID_CONDUCTOR)
conductor.properties = {"mur": np.eye(3), "rho": RHO * np.eye(3)}
model.set_attribute(model.select(attribute=UPPER_CUT), LOWER_CUT)
model.add_set("sides", [31, 33], boundary=True)
air = Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)})
model.materials = {AIR: air, LOWER: conductor, UPPER: conductor,
                   LOWER_CUT: CutLayer(properties={"mur": np.eye(3)}, side="sides")}

# 2. The system; the gauges of each ring (n x T = 0 on its surface, PHI = 0 at its interior vertices), PHI = 0 on the
#    box; the drive: the voltage VLTG around the loop of the cut
system = LinearSystem(model, TPhi(dim=3))
lower_surface = model.select(attribute=40, kind="boundary")
model.add_set("lower_surface", [40], boundary=True)
upper_surface = model.select(attribute=41, kind="boundary")
model.add_set("upper_surface", [41], boundary=True)
system.boundary_condition(Field.T, "lower_surface", [0.0, 0.0, 0.0])
system.boundary_condition(Field.T, "upper_surface", [0.0, 0.0, 0.0])
system.vertex_constraint(Field.PHI, model.select(attribute=LOWER).vertices() - lower_surface.vertices(), 0.0)
system.vertex_constraint(Field.PHI, model.select(attribute=UPPER).vertices() - upper_surface.vertices(), 0.0)
model.add_set("box", [BOX], boundary=True)
system.boundary_condition(Field.PHI, "box", 0.0)
system.vertex_load(Field.VLTG, model.select(attribute=LOWER_CUT), VOLTAGE)

# 3. Backward Euler, 10 steps of 0.02 s, then a step to the DC state (t = 1000 s)
for n in range(1, 12):
    time = 0.02 * n if n <= 10 else 1000.0
    system.step(time)
    system.write("rings_3D_tphi_series")
    if model.comm.rank == 0:
        print(f"series step {n:2d}, t = {time:g} s: cut current(s) {system.solution[Field.ICUT][0]:.6g} A")
series = system.solution[Field.ICUT][0]

# 4. DC: the Joule power of both rings (the integral of E . Jt) and V I
e = mfem.VectorGridFunctionCoefficient(system.outputs[Field.E])
j = mfem.VectorGridFunctionCoefficient(system.outputs[Field.JT])
density = mfem.InnerProductCoefficient(e, j)
order0 = mfem.L2_FECollection(0, 3)
space = mfem.ParFiniteElementSpace(model.mesh, order0)
form = mfem.ParLinearForm(space)
form.AddDomainIntegrator(mfem.DomainLFIntegrator(density, 0, 4))   # (exact for the product of two Q1 fields)
form.Assemble()
power = model.comm.allreduce(float(np.sum(form.GetDataArray())))
if model.comm.rank == 0:
    print(f"series DC: Joule power {power:.6g} W, V I = {VOLTAGE * series:.6g} W "
          f"(ratio {power / (VOLTAGE * series):.6f})")

# ---- PARALLEL: each cut layer its own material (its own cut current), both driven by the same voltage
model = Model.read(os.path.join(HERE, "rings_3D_tphi.mesh"))
faces = model.generate_boundary(30, model.select(attribute=LOWER_CUT), other=AIR)
model.set_attribute(faces & model.select(where=lambda p: np.isclose(p[:, 2], -0.25), kind="boundary"), 31)
model.add_set("side 4", [31], boundary=True)
model.generate_boundary(40, model.select(attribute=LOWER))
faces = model.generate_boundary(32, model.select(attribute=UPPER_CUT), other=AIR)
model.set_attribute(faces & model.select(where=lambda p: np.isclose(p[:, 2], 0.75), kind="boundary"), 33)
model.add_set("side 5", [33], boundary=True)
model.generate_boundary(41, model.select(attribute=UPPER))
conductor = Material(Domain.SOLID_CONDUCTOR)
conductor.properties = {"mur": np.eye(3), "rho": RHO * np.eye(3)}
air = Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)})
model.materials = {AIR: air, LOWER: conductor, UPPER: conductor,
                   LOWER_CUT: CutLayer(properties={"mur": np.eye(3)}, side="side 4"),
                   UPPER_CUT: CutLayer(properties={"mur": np.eye(3)}, side="side 5")}
system = LinearSystem(model, TPhi(dim=3))
lower_surface = model.select(attribute=40, kind="boundary")
model.add_set("lower_surface", [40], boundary=True)
upper_surface = model.select(attribute=41, kind="boundary")
model.add_set("upper_surface", [41], boundary=True)
system.boundary_condition(Field.T, "lower_surface", [0.0, 0.0, 0.0])
system.boundary_condition(Field.T, "upper_surface", [0.0, 0.0, 0.0])
system.vertex_constraint(Field.PHI, model.select(attribute=LOWER).vertices() - lower_surface.vertices(), 0.0)
system.vertex_constraint(Field.PHI, model.select(attribute=UPPER).vertices() - upper_surface.vertices(), 0.0)
model.add_set("box", [BOX], boundary=True)
system.boundary_condition(Field.PHI, "box", 0.0)
system.vertex_load(Field.VLTG, model.select(attribute=[LOWER_CUT, UPPER_CUT]), VOLTAGE)
for n in range(1, 12):
    time = 0.02 * n if n <= 10 else 1000.0
    system.step(time)
    system.write("rings_3D_tphi_parallel")
    if model.comm.rank == 0:
        print(f"parallel step {n:2d}, t = {time:g} s: cut current(s) {system.solution[Field.ICUT][0]:.6g} A, "
              f"{system.solution[Field.ICUT][1]:.6g} A")
lower = system.solution[Field.ICUT][0]
upper = system.solution[Field.ICUT][1]
e = mfem.VectorGridFunctionCoefficient(system.outputs[Field.E])
j = mfem.VectorGridFunctionCoefficient(system.outputs[Field.JT])
density = mfem.InnerProductCoefficient(e, j)
order0 = mfem.L2_FECollection(0, 3)
space = mfem.ParFiniteElementSpace(model.mesh, order0)
form = mfem.ParLinearForm(space)
form.AddDomainIntegrator(mfem.DomainLFIntegrator(density, 0, 4))   # (exact for the product of two Q1 fields)
form.Assemble()
power = model.comm.allreduce(float(np.sum(form.GetDataArray())))
if model.comm.rank == 0:
    print(f"parallel DC: Joule power {power:.6g} W, V I = {VOLTAGE * (lower + upper):.6g} W "
          f"(ratio {power / (VOLTAGE * (lower + upper)):.6f})")
    print(f"DC: parallel current of each ring / series current = {lower / series:.4f}, {upper / series:.4f} "
          "(2 for identical rings)")
