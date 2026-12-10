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
#   * reading the model (an MFEM mesh: the attribute of each element is its material) and its materials;
#   * the formulation (its order, the axisymmetry) and the system built on the model;
#   * a boundary condition on a boundary attribute (A_z = 0 on the external boundary);
#   * the terminal of a conductor: one scalar unknown per material (V of material 23) - driven by its total current
#     (the vertex load AMPS on the material) in one step, by its voltage (V fixed) in the next: the records of what was
#     applied are plain lists of the system, a load removed from its list is no longer applied;
#   * the transient solution (theta method, backward Euler), the output fields, the integrals over a selection.
#
# Geometry and mesh (coil_2D_avolt.mesh)
# --------------------------------------
#   2D axisymmetric about the y axis: x is the radius r, y the axial coordinate z. Domain 0 <= r <= 1 m,
#   -1 <= z <= 1 m, 800 quadrilaterals of 0.05 m:
#   * 23 - lower ring: 0.2 m x 0.2 m cross-section centred at r = 0.5 m, z = -0.5 m (16 elements);
#   * 24 - upper ring: the same cross-section centred at r = 0.5 m, z = +0.5 m;
#   * 21 - air: the rest of the domain.
#   Boundary attribute 1: the external boundary (the axis r = 0 and the outer edges).
#
# Materials
#   * 21: NON_CONDUCTING, mur = 1
#   * 23: CIRCUIT_COUPLED_CONDUCTOR, rho = 1e-7       active ring: A_z + its terminal voltage V
#   * 24: SOLID_CONDUCTOR, rho = 1e-8                 passive ring: in 2D a closed, shorted massive conductor
# Formulation: AV(dim=2, axisymmetric=True, order=2) (A_z the hoop component of the vector potential - pyTEC3D's z is
# -phi -, the voltage V of the circuit-coupled conductors), the full revolution (lz = 1).
#
# Boundary condition: A_z = 0 on the external boundary (on the axis by symmetry, outside: the truncation).
# Loads and time history (theta = 1, dt = 1e-5 s, starting from zero fields)
#   * Step 1, t = 1e-5 s: total current AMPS = 100 A in the lower ring (current driven);
#   * Step 2, t = 2e-5 s: V = 10 kV (voltage driven): the current follows from the resistance and the induced voltage.
# Results: output/coil_2D_avolt.pvd (ParaView: B, H, E, Jt); the currents of the two rings (the integral of Jt_z over
# the cross-section) and the terminal voltage are printed.
#
# How to run:  cd examples/coil_2D_avolt && python macro.py        (in parallel: mpiexec -n 2 python macro.py)
# =====================================================================================================================

import os

import numpy as np

from pytec3d import AV, Domain, Field, LinearSystem, Material, Model

HERE = os.path.dirname(os.path.abspath(__file__))
AIR = 21
ACTIVE = 23
PASSIVE = 24

# 1. The model: the mesh and the materials by attribute (air: NON_CONDUCTING, mur 1)
model = Model.read(os.path.join(HERE, "coil_2D_avolt.mesh"))
active_material = Material(Domain.CIRCUIT_COUPLED_CONDUCTOR)
active_material.properties = {"mur": np.eye(3), "rho": 1e-7 * np.eye(3)}   # (tensors)
passive_material = Material(Domain.SOLID_CONDUCTOR)
passive_material.properties = {"mur": np.eye(3), "rho": 1e-8 * np.eye(3)}
air = Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)})
model.materials = {AIR: air, ACTIVE: active_material, PASSIVE: passive_material}

# 2. The system: it distributes the model over the MPI ranks (selections are made on its model, after it)
system = LinearSystem(model, AV(dim=2, axisymmetric=True, order=2), lz=1.0)
active = model.select(attribute=ACTIVE)
model.add_set("active", [ACTIVE])
passive = model.select(attribute=PASSIVE)

# 3. A_z = 0 on the external boundary
model.add_set("outer", [1], boundary=True)
system.boundary_condition(Field.A, "outer", 0.0)

# 4. Step 1 current driven (AMPS on the conductor's unknown), step 2 voltage driven (V fixed, AMPS removed)
amps = system.vertex_load(Field.AMPS, active, 100.0)
# (the net hoop currents: pyTEC3D's z is -phi, a current along +phi is negative; the conductor's unknown)
system.step(1e-05)
system.write("coil_2D_avolt")
active_current = system.integrate(Field.JT, active, dl=False)[2]
passive_current = system.integrate(Field.JT, passive, dl=False)[2]
voltage = system.solution[Field.V][0]
if model.comm.rank == 0:
    print(f"step 1, t = 1e-05 s: active ring {active_current:.6g} A, V = {voltage:.6g} V; "
          f"passive ring {passive_current:.6g} A")

system.vertex_loads.remove(amps)
system.boundary_condition(Field.V, "active", 1e4)
system.step(2e-05)
system.write("coil_2D_avolt")
active_current = system.integrate(Field.JT, active, dl=False)[2]
passive_current = system.integrate(Field.JT, passive, dl=False)[2]
voltage = system.solution[Field.V][0]
if model.comm.rank == 0:
    print(f"step 2, t = 2e-05 s: active ring {active_current:.6g} A, V = {voltage:.6g} V; "
          f"passive ring {passive_current:.6g} A")
