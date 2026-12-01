# =====================================================================================================================
# coil_3D_avoltemf_timint - coil_3D_avoltemf with time-integrated electric unknowns
# =====================================================================================================================
#
# What this example shows
# -----------------------
# The analysis of coil_3D_avoltemf (read that macro first: the script is the same) with the formulation Elem10. In it
# every electric unknown is a time integral, so that all the electric terms are in the damping matrix C and the coupled
# system is symmetric:
#   * coil terminals: VOLT -> int_0^t VOLT dt [V s] and EMF -> int_0^t EMF dt = Psi, the linked flux [Wb];
#   * passive ring: V is the time-integrated scalar potential.
# Consequences for the input: CURR is still the coil current [A]; VOLT = 10000 in step 2 fixes the time integral of the
# terminal voltage (10000 V s at t = 2e-5 s), not the voltage. On a static step the time-integrated unknowns, which
# have no stiffness row, are fixed to zero.
#
# Geometry, mesh, materials, boundary conditions: as coil_3D_avoltemf (30 degree sector about y; coil 23, passive ring
# 24, air 21). Formulation: Elem10 (Elem7 with the time-integrated V, VOLT, EMF), order 1.
# Loads and time history (theta = 1, dt = 1e-5 s): step 1 CURR = 100 A; step 2 VOLT = 10000 (V s).
# Results: output/coil_3D_avoltemf_timint (ParaView), coil_3D_avoltemf_timint.log.
#
# How to run:  cd examples/coil_3D_avoltemf_timint && python macro.py        (in parallel: mpiexec -n 4 python macro.py)
# =====================================================================================================================

import os

import numpy as np

from pytec3d import selection as sel
from pytec3d.coordinate_system import YAxisCylindricalCoordinateSystem
from pytec3d.model import Model
from pytec3d.periodic import PeriodicBoundary
from pytec3d.system import LinearSystem

HERE = os.path.dirname(os.path.abspath(__file__))
COIL, PASSIVE, AIR = 23, 24, 21
CYL = YAxisCylindricalCoordinateSystem()   # r, theta [deg], y
SIZE, SECTOR, TOL = 1.0, 30.0, 1e-5
FAR = 10                                   # the boundary attribute of the far faces

# ---------------------------------------------------------------------------------------------------------------------
# 1. The model, its materials, and the frame of the coil's elements (before loading: analysis data)
# ---------------------------------------------------------------------------------------------------------------------
model = Model.read(os.path.join(HERE, "coil_3D_avoltemf_timint_000000.mfem_root"))
model.data = Model.check_data({"materials": {
    str(AIR): {"domain": "NON_CONDUCTING", "mur": 1.0},
    str(COIL): {"domain": "STRANDED_COIL", "mur": 1.0, "cross_section": 0.04, "turns": 2000.0, "resistance": 20.0,
                "volume": 2.0 * np.pi * 0.5 * 0.04, "symmetry": 12.0, "T": [0.0, 1.0, 0.0]},
    str(PASSIVE): {"domain": "SOLID_CONDUCTOR", "mur": 1.0, "rho": 2e-8},
}})
sel.select_attribute(model, COIL)
sel.set_coordinate_system(model, CYL)

# ---------------------------------------------------------------------------------------------------------------------
# 2. Cyclic symmetry: the vertices of the face theta = 0 identified with their images on theta = 30 degrees
# ---------------------------------------------------------------------------------------------------------------------
sel.select_position(model, 1, (-TOL, TOL), coordinate_system=CYL, location="vertex")
PeriodicBoundary(model, dy=SECTOR, coordinate_system=CYL, tolerance=TOL)

# ---------------------------------------------------------------------------------------------------------------------
# 3. The far faces r = 1, y = +-1: the boundary elements whose vertices all lie there get the boundary attribute 10
# ---------------------------------------------------------------------------------------------------------------------
sel.select_position(model, 0, (SIZE - TOL, SIZE + TOL), coordinate_system=CYL, location="vertex")
sel.select_position(model, 2, (SIZE - TOL, SIZE + TOL), mode="a", coordinate_system=CYL, location="vertex")
sel.select_position(model, 2, (-SIZE - TOL, -SIZE + TOL), mode="a", coordinate_system=CYL, location="vertex")
sel.bsln(model, all_vertices=True)
sel.set_attribute(model, FAR, location="boundary")

# the vertex that grounds the passive ring: its lowest vertex (chosen on the serial model, the same on every rank)
sel.select_attribute(model, PASSIVE)
sel.nsle(model)
ground = min(map(tuple, sel.positions(model, "vertex")[sel.selected(model, "vertex")]))

# ---------------------------------------------------------------------------------------------------------------------
# 4. The system: Elem10, A in cylindrical components about the y axis, the electric unknowns time-integrated
# ---------------------------------------------------------------------------------------------------------------------
system = LinearSystem("Elem10", order=1, axis=CYL)
system.load_model(model)

# ---------------------------------------------------------------------------------------------------------------------
# 5. The conditions: A = 0 on the far faces; on the axis A_r = A_phi = 0 (DOF values at its vertices); V = 0 at the
#    grounding vertex
# ---------------------------------------------------------------------------------------------------------------------
sel.set_boundary_condition(system, "A", 0.0, boundary=FAR)
sel.select_position(system, 0, (-TOL, TOL), coordinate_system=CYL, location="vertex")
for component in ("r", "phi"):
    sel.set_dof_value(system, "A", 0.0, location="vertex", component=component)
sel.select_where(system, lambda p: np.linalg.norm(p - np.array(ground), axis=1) < TOL, location="vertex")
sel.set_dof_value(system, "V", 0.0, location="vertex")

# ---------------------------------------------------------------------------------------------------------------------
# 6. The time history (backward Euler): current driven, then voltage driven
# ---------------------------------------------------------------------------------------------------------------------
system.time_step.update(theta=1.0, transient_effects=True)
comm = system.model.comm


def mean(name: str, material: int, component=None) -> float:
    """The mean over the elements of a material of an output field (summed over the ranks)."""
    sel.select_attribute(system, material)
    values = sel.get_selection_values(system, name, component=component)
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
    system.write_output(os.path.join("output", "coil_3D_avoltemf_timint"))
    # |J| = N I / S in the coil (its element means: a little off 100 A on the faceted elements of the ring)
    coil_current = mean("Jt", COIL, "magnitude") * 0.04 / 2000.0
    volt, emf = mean("VOLT", COIL), mean("EMF", COIL)   # (collective: on every rank)
    if comm.rank == 0:
        print(f"step {n}, t = {time:g} s: coil I = {coil_current:.6g} A, int VOLT = {volt:.6g} V s, "
              f"Psi = {emf:.6g} Wb")
system.close()
