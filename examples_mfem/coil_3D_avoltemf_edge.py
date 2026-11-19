"""coil_3D_avoltemf_edge on the MFEM solver: the benchmark case (30 degree sector, stranded coil with VOLT / EMF
circuit scalars, passive ring, cyclic symmetry), compared with the MAPDL references by field matching.

The model is set up with the selection commands, as the pyTEC3D macro of the case (macros/pytec3d/<case>.py):

  1. the case's VTU converted to the model files (an MFEM mesh + the model data JSON), with the cyclic symmetry as a
     periodic mesh (Mesh::MakePeriodic, the 30 degree rotation about y), then read;
  2. the coil elements in the cylindrical coordinate system 1 (set_attribute);
  3. A = 0 on the edges of the far surfaces r = 1, y = +-1 (no gauge: AMS + Krylov; no periodic couplings);
  4. per step the CURR / VOLT drive of the coil (any of its nodes selects its circuit scalars); B, Jt element means
     and the terminal VOLT / EMF vs the MAPDL result sets (relative L2 errors).

Run (from the repository): mpiexec -n 4 python examples_mfem/coil_3D_avoltemf_edge.py [order]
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
ORDER = int(sys.argv[1]) if len(sys.argv) > 1 else 1
CASE = "coil_3D_avoltemf_edge"
CYL = YAxisCylindricalCoordinateSystem()
SIZE, TOL, SECTOR = 1.0, 1e-5, np.radians(30.0)
ACTIVE = 2
case = bench.Case(CASE, order=ORDER)


def cyclic(mesh):
    """The sector spans atan2(z, x) in [-30, 0] deg: the cut at 0 (z = 0) is the master, the cut at -30 deg its image
    by the rotation of +30 deg about y (the axis belongs to the image cut)."""
    angle = lambda p: np.arctan2(p[:, 2], p[:, 0])
    cut0 = lambda p: np.abs(angle(p)) < 1e-9
    cut1 = lambda p: (np.abs(angle(p) + SECTOR) < 1e-9) | (np.hypot(p[:, 0], p[:, 2]) < 1e-9)
    return periodic.make_periodic(mesh, periodic.vertex_map(mesh, cut0, cut1, periodic.rotation([0, 1, 0], SECTOR)))


# ---- 1. the model ------------------------------------------------------------------------------------------------------
model = case.model(periodic=None if os.environ.get("NOPERIODIC") else cyclic)

# ---- 2. the coil in the cylindrical coordinate system 1 ---------------------------------------------------------------
sel.select(model, "MATERIAL", ACTIVE, location="elem")
sel.set_attribute(model, "COORDINATE_SYSTEM", 1)

# ---- 3. A = 0 on the far surfaces (the edges there) -------------------------------------------------------------------
sel.select_pos(model, 0, (SIZE - TOL, SIZE + TOL), coordinate_system=CYL, location="edge")
sel.select_pos(model, 2, (SIZE - TOL, SIZE + TOL), mode="a", coordinate_system=CYL, location="edge")
sel.select_pos(model, 2, (-SIZE - TOL, -SIZE + TOL), mode="a", coordinate_system=CYL, location="edge")
sel.set_boundary_condition(model, "A", 0.0, location="edge")

# ---- 4. the solver and the time history -------------------------------------------------------------------------------
system = DofSystem(model)
if not os.environ.get("NOPERIODIC"):
    system.set_rotation_axis([0, 1, 0])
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
    B, Jt = case.element_field(system, "B"), case.element_field(system, "Jt")
    volt, emf = case.terminal(system, "VOLT"), case.terminal(system, "EMF")
    if comm.rank:
        continue
    ref = case.reference(k)
    rows = case.ref_rows(ref)
    eB, eJ = bench.rel(B[rows], ref.cell_data["B"]), bench.rel(Jt[rows], ref.cell_data["Jt"])
    coil_pts = np.unique(np.concatenate([ref.cell(i) for i in np.nonzero(ref.cell_data["MATERIAL"] == ACTIVE)[0]]))
    rV, rE = float(np.mean(ref.point_data["VOLT"][coil_pts])), float(np.mean(ref.point_data["EMF"][coil_pts]))
    eV, eE = abs(volt - rV) / max(abs(rV), 1e-30), abs(emf - rE) / max(abs(rE), 1e-30)
    case.compare(k, {"B": eB, "Jt": eJ, "VOLT terminal": eV, "EMF terminal": eE})
    print(f"step {k} t={step['time']:.2f} {rep['solver'][:46]:46s} it={rep['iterations']} ref={rep.get('refinements')} "
          f"true={rep['true_residual']:.0e} | B err {eB:.2e}  Jt err {eJ:.2e} | VOLT {volt:.6e} (MAPDL {rV:.6e}, "
          f"{eV:.1e})  EMF {emf:.6e} (MAPDL {rE:.6e}, {eE:.1e})", flush=True)
if comm.rank == 0:
    print(case.summary(f" order {ORDER}: {rep['dofs']} DOFs, {case.n_cells} elements, {comm.size} ranks"))
