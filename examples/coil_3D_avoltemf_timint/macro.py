# =====================================================================================================================
# coil_3D_avoltemf_timint - coil_3D_avoltemf with time-integrated electric unknowns
# =====================================================================================================================
#
# What this example shows
# -----------------------
# The analysis of coil_3D_avoltemf (read that macro first: the script is the same) with the formulation
# AV(dim=3, time_integrated=True) = Elem11. In it
# every electric unknown is a time integral, so that all the electric terms are in the damping matrix C and the coupled
# system is symmetric:
#   * the coil: its unknown ICOIL is the time integral of its current [A s] (the charge through it), its voltage
#     equation written for the current's rate;
#   * passive ring: V is the time-integrated scalar potential.
# The input is unchanged: the circuit's supply drives the current [A] or the terminal voltage [V], and System.coil gives
# the current, the EMF and the terminal voltage - the results are those of coil_3D_avoltemf. On a static step the
# time-integrated unknowns, which have no stiffness row, are fixed to zero.
# The coil's current direction is not given here: it is computed from the coil's shape (ComputedDirection, an
# electrokinetic solve on the coil when the model is loaded). The sector is a closed ring by its periodicity, so the
# current circulates around a cut: interior faces across the coil at theta = 12 degrees (boundary attribute 40), the
# current crossing them along their normals - oriented towards +theta by generate_boundary(outward_from=...), from the
# coil's elements below the cut (given a temporary material for that). The direction is the toroidal one, as
# Azimuthal(axis=Y) of coil_3D_avoltemf; it works for a coil of any shape.
#
# Geometry, mesh, materials, boundary conditions: as coil_3D_avoltemf (30 degree sector about y; coil 23, passive ring
# 24, air 21). Formulation: AV(dim=3, time_integrated=True) = Elem11 (edge A, with the time-integrated V and ICOIL),
# order 1.
# Loads and time history (theta = 1, dt = 1e-3 s): step 1 the coil current 100 A; step 2 the terminal voltage 10 kV.
# Results: output/coil_3D_avoltemf_timint (ParaView), coil_3D_avoltemf_timint.log.
#
# How to run:  cd examples/coil_3D_avoltemf_timint && python macro.py        (in parallel: mpiexec -n 4 python macro.py)
# =====================================================================================================================

import os

import numpy as np

from pytec3d.circuit import Circuit
from pytec3d.formulations import AV
from pytec3d.geometry import Y, angle, radius
from pytec3d.materials import Coil, ComputedDirection, Conductor, Material
from pytec3d.model import Model
from pytec3d.periodic import Periodic
from pytec3d.system import LinearSystem
from pytec3d.transient import BackwardEuler

HERE = os.path.dirname(os.path.abspath(__file__))
COIL, PASSIVE, AIR = 23, 24, 21
SIZE, SECTOR, TOL = 1.0, np.deg2rad(30.0), 1e-5
FAR = 10                                   # the boundary attribute of the far faces
CUT, CUT_ANGLE, BELOW = 40, np.deg2rad(12.0), 99   # the coil's cut: its faces, its angle; a temporary material

# ---------------------------------------------------------------------------------------------------------------------
# 1. The model and its materials (the coil's current direction computed: its cut, step 4)
# ---------------------------------------------------------------------------------------------------------------------
model = Model.read(os.path.join(HERE, "coil_3D_avoltemf_timint_000000.mfem_root"))
model.assign({
    AIR: Material(),
    COIL: Coil(turns=2000, cross_section=0.04, resistance=20.0, volume=2.0 * np.pi * 0.5 * 0.04, symmetry=12,
               direction=ComputedDirection(cut=CUT)),
    PASSIVE: Conductor(rho=2e-8),
})

# ---------------------------------------------------------------------------------------------------------------------
# 2. Cyclic symmetry: the vertices of the face theta = 0 identified with their images, rotated by 30 degrees about y
# ---------------------------------------------------------------------------------------------------------------------
cut = model.vertices.where(lambda p: np.isclose(angle(p, axis=Y), 0.0, atol=TOL))
model.make_periodic(Periodic.rotation(SECTOR, axis=Y), on=cut, tolerance=TOL)

# ---------------------------------------------------------------------------------------------------------------------
# 3. The far faces r = 1, y = +-1: the boundary elements whose vertices all lie there get the boundary attribute 10
# ---------------------------------------------------------------------------------------------------------------------
far = model.vertices.where(lambda p: np.isclose(radius(p, axis=Y), SIZE, atol=TOL) |
                           np.isclose(np.abs(p[:, 1]), SIZE, atol=TOL))
model.set_attribute(FAR, on=far.boundary())

# ---------------------------------------------------------------------------------------------------------------------
# 4. The cut of the coil's computed direction: the faces at theta = 12 degrees inside the coil (0.4 < r < 0.6,
#    -0.6 < y < -0.4), oriented outward from the coil's elements below them (a temporary material, BELOW)
# ---------------------------------------------------------------------------------------------------------------------
materials = model.materials
below = (materials == COIL) & (angle(model.elements.positions, axis=Y) < CUT_ANGLE)
model.set_materials(np.where(below, BELOW, materials))
across = model.vertices.where(lambda p: np.isclose(angle(p, axis=Y), CUT_ANGLE, atol=TOL)
                              & (np.abs(radius(p, axis=Y) - 0.5) < 0.1 + TOL) & (np.abs(p[:, 1] + 0.5) < 0.1 + TOL))
model.generate_boundary(CUT, on=across, outward_from=[BELOW])
model.set_materials(materials)

# ---------------------------------------------------------------------------------------------------------------------
# The coil in a circuit: a supply on its terminals, driving its current or its voltage (the mode switches between the
# steps); the coil's unknown is its current ICOIL, the circuit's branch current
# ---------------------------------------------------------------------------------------------------------------------
circuit = Circuit().source((1, 0), current=0.0, name="supply").coil(COIL, (1, 0))
circuit.attach(model)

# ---------------------------------------------------------------------------------------------------------------------
# 5. The system: AV(dim=3, time_integrated=True), edge A, the electric unknowns time-integrated
# ---------------------------------------------------------------------------------------------------------------------
# (rel_tol: 1e-12, the default, is below the rounding floor here)
system = LinearSystem(AV(dim=3, time_integrated=True), order=1, rel_tol=1e-10)
system.load_model(model)

# ---------------------------------------------------------------------------------------------------------------------
# 6. The conditions: the tangential A = 0 on the far faces; V = 0 at the lowest vertex of the passive ring
# ---------------------------------------------------------------------------------------------------------------------
system.fix("A", 0.0, on=FAR)
system.fix("V", 0.0, on=system.elements.attribute(PASSIVE).vertices().lowest())

# ---------------------------------------------------------------------------------------------------------------------
# 7. The time history (backward Euler, dt = 1e-3 s): current driven, then voltage driven
# ---------------------------------------------------------------------------------------------------------------------
scheme = BackwardEuler()   # (the theta method, theta = 1)
for n, (time, mode, value) in enumerate([(1e-3, "current", 100.0), (2e-3, "voltage", 1e4)], start=1):
    if mode == "current":
        circuit.set_current("supply", value)
    else:
        circuit.set_voltage("supply", value)
    system.step(time, scheme)
    system.write_output(os.path.join("output", "coil_3D_avoltemf_timint"))
    coil = system.coil(COIL)   # its current, terminal voltage U = R I + EMF, EMF (collective: on every rank)
    if system.model.comm.rank == 0:
        print(f"step {n}, t = {time:g} s: coil I = {coil.current:.6g} A, U = {coil.voltage:.6g} V, "
              f"EMF = {coil.emf:.6g} V")
system.close()
