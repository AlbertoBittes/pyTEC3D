"""coil_3D_avoltemf on the MFEM solver: the nodal-A benchmark (AVA3D_nodal, 30 degree sector, stranded coil with VOLT /
EMF circuit scalars, passive ring, cyclic symmetry), compared with the MAPDL SOLID97 references by field matching.

The model is set up with the selection commands, as the pyTEC3D macro of the case (macros/pytec3d/<case>.py):

  1. the case's VTU converted to the model files with the cyclic symmetry as a periodic mesh, then read;
  2. the coil elements in the cylindrical coordinate system 1 (set_attribute);
  3. A = 0 (all its components) on the nodes of the far surfaces r = 1, y = +-1; the vector H1 A in cylindrical
     components on the periodic mesh (set_rotation_axis: also A_r = A_theta = 0 on the axis); V = 0 at one node of
     the floating ring;
  4. per step the CURR / VOLT drive of the coil; A at the MAPDL nodes, B and Jt element means vs MAPDL (the nodal
     MAPDL results have no terminal VOLT / EMF).

Run (from the repository): mpiexec -n 4 python examples_mfem/coil_3D_avoltemf.py [order]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bench as bench                                                      # noqa: E402
from pytec3d.coordinate_system import YAxisCylindricalCoordinateSystem      # noqa: E402
from pytec3d.fem import periodic                                            # noqa: E402
from pytec3d.fem import selection as sel                                    # noqa: E402
from pytec3d.fem.system import DofSystem                                    # noqa: E402

comm = bench.comm
ORDER = int(sys.argv[1]) if len(sys.argv) > 1 else None
CASE = "coil_3D_avoltemf"
CYL = YAxisCylindricalCoordinateSystem()
SIZE, TOL, SECTOR = 1.0, 1e-5, np.radians(30.0)
ACTIVE, PASSIVE = 2, 3
ROTATE = periodic.rotation([0, 1, 0], SECTOR)(np.eye(3)).T   # x_slave = ROTATE @ x_master
case = bench.Case(CASE, order=ORDER)


def cyclic(mesh):
    angle = lambda p: np.arctan2(p[:, 2], p[:, 0])
    cut0 = lambda p: np.abs(angle(p)) < 1e-9
    cut1 = lambda p: (np.abs(angle(p) + SECTOR) < 1e-9) | (np.hypot(p[:, 0], p[:, 2]) < 1e-9)
    return periodic.make_periodic(mesh, periodic.vertex_map(mesh, cut0, cut1, periodic.rotation([0, 1, 0], SECTOR)))


# ---- 1. the model ------------------------------------------------------------------------------------------------------
model = case.model(periodic=cyclic)

# ---- 2. the coil in the cylindrical coordinate system 1 ---------------------------------------------------------------
sel.select(model, "MATERIAL", ACTIVE, location="elem")
sel.set_attribute(model, "COORDINATE_SYSTEM", 1)

# ---- 3. A = 0 on the far surfaces; V = 0 at one node of the floating ring ---------------------------------------------
sel.select_pos(model, 0, (SIZE - TOL, SIZE + TOL), coordinate_system=CYL)
sel.select_pos(model, 2, (SIZE - TOL, SIZE + TOL), mode="a", coordinate_system=CYL)
sel.select_pos(model, 2, (-SIZE - TOL, -SIZE + TOL), mode="a", coordinate_system=CYL)
sel.set_boundary_condition(model, "A", 0.0)          # all the components
sel.select(model, "MATERIAL", PASSIVE, location="elem")
sel.nsle(model)
sel.select_one(model)
sel.set_boundary_condition(model, "V", 0.0)

# ---- 4. the solver and the time history -------------------------------------------------------------------------------
system = DofSystem(model)
system.set_rotation_axis([0, 1, 0])
# the nodes of the cuts have the coordinates of one copy: their images by the rotation, both ways
images = lambda X, V: [(X @ ROTATE.T, V @ ROTATE.T), (X @ ROTATE, V @ ROTATE)]
for k, step in enumerate(case.history, start=1):
    sel.select(model, "MATERIAL", ACTIVE, location="elem")
    sel.nsle(model)
    if step["CURR"] is not None:
        sel.set_load(model, "CURR", step["CURR"])
        sel.set_boundary_condition(model, "VOLT", None)
    else:
        sel.set_load(model, "CURR", 0.0)
        sel.set_boundary_condition(model, "VOLT", step["VOLT"])
    rep = system.step(step["time"], transient_effects=step["transient_effects"], theta=step["theta"], tolerance=1e-10)
    ref = case.reference(k) if comm.rank == 0 else None
    pts = comm.bcast(ref.points if comm.rank == 0 else None, root=0)
    A = case.node_field(system, "A", pts, transform=images)
    B, Jt = case.element_field(system, "B"), case.element_field(system, "Jt")
    volt, emf = case.terminal(system, "VOLT"), case.terminal(system, "EMF")
    if comm.rank:
        continue
    rows = case.ref_rows(ref)
    missing = int(np.isnan(A[:, 0]).sum())
    ok = ~np.isnan(A[:, 0])
    eA = bench.rel(A[ok], ref.point_data["A"][ok])
    eB, eJ = bench.rel(B[rows], ref.cell_data["B"]), bench.rel(Jt[rows], ref.cell_data["Jt"])
    case.compare(k, {"A": eA, "B": eB, "Jt": eJ})
    print(f"step {k} t={step['time']:.2f} {rep['solver'][:46]:46s} it={rep['iterations']} ref={rep.get('refinements')} "
          f"true={rep['true_residual']:.0e} | A err {eA:.2e} ({missing} nodes not matched)  B err {eB:.2e}  "
          f"Jt err {eJ:.2e} | VOLT {volt:.6e}  EMF {emf:.6e}", flush=True)
if comm.rank == 0:
    print(case.summary(f": {rep['dofs']} DOFs, {case.n_cells} elements, {comm.size} ranks"))
