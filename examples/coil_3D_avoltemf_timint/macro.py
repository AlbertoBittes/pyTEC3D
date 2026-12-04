# =====================================================================================================================
# coil_3D_avoltemf_timint - coil_3D_avoltemf with time-integrated electric unknowns
# =====================================================================================================================
#
# What this example shows
# -----------------------
# The analysis of coil_3D_avoltemf (read that macro first: the script is the same) with the formulation Elem11. In it
# every electric unknown is a time integral, so that all the electric terms are in the damping matrix C and the coupled
# system is symmetric:
#   * coil terminals: VOLT -> int_0^t VOLT dt [V s] and EMF -> int_0^t EMF dt = Psi, the linked flux [Wb];
#   * passive ring: V is the time-integrated scalar potential.
# Consequences for the input: CURR is still the coil current [A]; VOLT = 10000 in step 2 fixes the time integral of the
# terminal voltage (10000 V s at t = 2e-3 s), not the voltage. On a static step the time-integrated unknowns, which
# have no stiffness row, are fixed to zero.
#
# Geometry, mesh, materials, boundary conditions: as coil_3D_avoltemf (30 degree sector about y; coil 23, passive ring
# 24, air 21). Formulation: Elem11 (Elem8, edge A, with the time-integrated V, VOLT, EMF), order 1.
# Loads and time history (theta = 1, dt = 1e-3 s): step 1 CURR = 100 A; step 2 VOLT = 10000 (V s).
# Results: output/coil_3D_avoltemf_timint (ParaView), coil_3D_avoltemf_timint.log.
#
# How to run:  cd examples/coil_3D_avoltemf_timint && python macro.py        (in parallel: mpiexec -n 4 python macro.py)
# =====================================================================================================================

import os

import numpy as np

from pytec3d.coordinate_system import YAxisCylindricalCoordinateSystem
from pytec3d.geometry import Y, angle, radius
from pytec3d.model import Model
from pytec3d.periodic import Periodic
from pytec3d.system import LinearSystem

HERE = os.path.dirname(os.path.abspath(__file__))
COIL, PASSIVE, AIR = 23, 24, 21
SIZE, SECTOR, TOL = 1.0, np.deg2rad(30.0), 1e-5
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
model.set_coordinate_system(YAxisCylindricalCoordinateSystem(), on=model.elements.attribute(COIL))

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
# 4. The system: Elem11, edge A, the electric unknowns time-integrated
# ---------------------------------------------------------------------------------------------------------------------
system = LinearSystem("Elem11", order=1, rel_tol=1e-10)   # (1e-12, the default, is below the rounding floor here)
system.load_model(model)

# ---------------------------------------------------------------------------------------------------------------------
# 5. The conditions: the tangential A = 0 on the far faces; V = 0 at the lowest vertex of the passive ring
# ---------------------------------------------------------------------------------------------------------------------
system.fix("A", 0.0, on=FAR)
system.fix("V", 0.0, on=system.elements.attribute(PASSIVE).vertices().lowest())

# ---------------------------------------------------------------------------------------------------------------------
# 6. The time history (backward Euler, dt = 1e-3 s): current driven, then voltage driven
# ---------------------------------------------------------------------------------------------------------------------
system.time_step.update(theta=1.0, transient_effects=True)
for n, (time, drive) in enumerate([(1e-3, {"CURR": 100.0}), (2e-3, {"VOLT": 1e4})], start=1):
    system.time_step["time"] = time
    system.point_load("CURR", drive.get("CURR"), instance=COIL)   # (None: removed)
    system.fix("VOLT", drive.get("VOLT"), instance=COIL)          # (None: free)
    system.solve()
    system.write_output(os.path.join("output", "coil_3D_avoltemf_timint"))
    # |J| = N I / S in the coil (its volume average: a little off 100 A on the faceted elements of the ring)
    coil_current = system.average("Jt", on=COIL, component="magnitude") * 0.04 / 2000.0
    volt, emf = system.average("VOLT", on=COIL), system.average("EMF", on=COIL)   # (collective: on every rank)
    if system.model.comm.rank == 0:
        print(f"step {n}, t = {time:g} s: coil I = {coil_current:.6g} A, int VOLT = {volt:.6g} V s, "
              f"Psi = {emf:.6g} Wb")
system.close()
