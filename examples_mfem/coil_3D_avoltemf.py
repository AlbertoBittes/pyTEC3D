"""coil_3D_avoltemf on the MFEM solver: the nodal (AVA3D_nodal) twin of coil_3D_avoltemf_edge - 30 degree sector,
stranded coil with VOLT / EMF circuit unknowns, passive ring, cyclic symmetry - compared with the MAPDL references by
field matching. A is a vector H1 field in cylindrical components (set_rotation_axis): the values tied across the
periodic cut are the same rotated vector (MAPDL: rotated nodal frames on the high face); A = 0 on the outer faces,
on the axis A along it (u~_r = u~_theta = 0, set by set_rotation_axis); V = 0 at one DOF of the ring.

The API in use, end to end:
  1. convert the pyTEC3D VTU (HEX20 / WEDGE15) to a curved MFEM mesh;
  2. cyclic symmetry: MakePeriodic with the 30 degree rotation about y (selections by coordinates);
  3. Model (ids, model data) + DofSystem; boundary conditions on selections; the coil circuit as scalar unknowns
     (CURR loads / VOLT fixed per step), no gauge, no CP arrays;
  4. per step: element means of B and Jt and the terminal VOLT / EMF vs the MAPDL result sets (relative L2 errors).

Run (from the repository): mpiexec -n 4 python examples_mfem/coil_3D_avoltemf.py [order]
"""
import faulthandler
import json
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if "pytec3d" not in sys.modules:   # the MFEM API without the VTK-based package __init__ (transition)
    pkg = types.ModuleType("pytec3d")
    pkg.__path__ = [os.path.join(ROOT, "python", "src", "pytec3d")]
    sys.modules["pytec3d"] = pkg
from pytec3d.fem._mfem import MPI, mfem                                     # noqa: E402
from pytec3d.fem import convert, periodic, select, vtu                      # noqa: E402
from pytec3d.fem.model import Model                                         # noqa: E402
from pytec3d.fem.system import DofSystem                                    # noqa: E402

comm = MPI.COMM_WORLD
if os.environ.get("PYTEC3D_DEBUG_HANG"):
    faulthandler.dump_traceback_later(float(os.environ["PYTEC3D_DEBUG_HANG"]), exit=True)
ORDER = int(sys.argv[1]) if len(sys.argv) > 1 else 1
BENCH = os.environ.get("PYTEC3D_BENCHMARKS", os.path.join(os.path.dirname(os.path.dirname(ROOT)), "pyTEC3D_APDL_benchmarks"))
CASE = "coil_3D_avoltemf"
CASE_DIR = os.path.join(BENCH, "suites", "simple", "cases", CASE)
REF_DIR = os.path.join(BENCH, "references", "simple", "standard", CASE, "mapdl")
SECTOR = np.radians(30.0)
data = json.load(open(os.path.join(BENCH, "suites", "simple", "inputs", "standard", "model_data.json")))
history = json.load(open(os.path.join(BENCH, "suites", "simple", "inputs", "standard", "time_history.json")))["steps"]
for row in data["element_types"].values():
    row["option2"] = ORDER                      # the order of the finite elements (all the fields)

# 1. mesh: VTU -> curved MFEM mesh (the coil cells in the cylindrical system 1)
grid = vtu.read(os.path.join(CASE_DIR, "models", "pytec3d", CASE + ".vtu"))
grid.cell_data["COORDINATE_SYSTEM"] = np.where(grid.cell_data["MATERIAL"] == 2, 1, 0).astype(np.int32)
parent = np.arange(len(grid.types))     # MFEM element -> cell of the grid (the same order)
conv = convert.from_grid(grid, data)
serial = conv.mesh

# 2. cyclic symmetry: the sector spans atan2(z, x) in [-30, 0] deg; the cut at 0 (z = 0) is the master, the cut at
#    -30 deg its image by the rotation of +30 deg about y; both cuts by coordinates
angle = lambda p: np.arctan2(p[:, 2], p[:, 0])
x = periodic.vertices(serial)
a = angle(x[np.hypot(x[:, 0], x[:, 2]) > 1e-9])
assert abs(a.max()) < 1e-9 and abs(a.min() + SECTOR) < 1e-9, (np.degrees(a.min()), np.degrees(a.max()))
cut0 = lambda p: np.abs(angle(p)) < 1e-9
cut1 = lambda p: (np.abs(angle(p) + SECTOR) < 1e-9) | (np.hypot(p[:, 0], p[:, 2]) < 1e-9)
v2v = periodic.vertex_map(serial, cut0, cut1, periodic.rotation([0, 1, 0], SECTOR))
mesh_p = periodic.make_periodic(serial, v2v) if not os.environ.get("NOPERIODIC") else serial
pmesh, glob = convert.distribute(mesh_p, comm)

# 3. model, system; boundary: tangential A = 0 on r = 1 and y = +-1
ne = pmesh.GetNE()
# the local elements of the ParMesh: their serial indices (distribute) give the ids and rotations
ids = {k: v[glob] for k, v in conv.ids.items()}
rot = conv.element_rotations[glob] if conv.element_rotations is not None else None
model = Model(pmesh, ids, data, element_rotations=rot)
system = DofSystem(model)
if not os.environ.get("NOPERIODIC") and not os.environ.get("NOROTAMS"):
    system.set_rotation_axis([0, 1, 0])
far = select.boundary(pmesh, lambda p: (np.hypot(p[:, 0], p[:, 2]) > 1 - 1e-6) | (np.abs(np.abs(p[:, 1]) - 1) < 1e-6))
system.add_essential_boundary("A", [far])   # all the components, as the MAPDL model (on the axis: set_rotation_axis)
# the floating ring: V = 0 at one DOF (MAPDL: its lowest node), the active V DOF of lowest global number
fv = system.fields["V"]
inactive = set(fv.inactive_tdofs.ToList())
local = [t for t in range(fv.fes.GetTrueVSize()) if t not in inactive]
mine = (local[0] + fv.fes.GetMyTDofOffset()) if local else np.iinfo(np.int64).max
first = comm.allreduce(mine, op=MPI.MIN)
system.essential_tdofs["V"] = np.array([first - fv.fes.GetMyTDofOffset()] if mine == first else [], dtype=np.int32)
coil_constant = int(np.unique(conv.ids["CONSTANT"][conv.ids["MATERIAL"] == 2])[0])
volt, emf = system.scalar("VOLT", coil_constant), system.scalar("EMF", coil_constant)

# element means of a derived field, and the reference cell matching
def element_means(name):
    c, _ = system.field_coefficients.coefficient(name)
    system.field_coefficients.refresh()
    out = np.zeros((ne, 3))
    vol = np.zeros(ne)
    v = mfem.Vector(3)
    for e in range(ne):
        T = pmesh.GetElementTransformation(e)
        ir = mfem.IntRules.Get(pmesh.GetElementGeometry(e), 2 * ORDER + 2)
        for q in range(ir.GetNPoints()):
            ip = ir.IntPoint(q)
            T.SetIntPoint(ip)
            c.Eval(v, T, ip)
            w = ip.weight * T.Weight()
            out[e] += w * v.GetDataArray()
            vol[e] += w
    # gather to rank 0 by global element number, then sum the children per parent cell
    allv = comm.gather((glob, out, vol), root=0)
    if comm.rank:
        return None
    G = np.concatenate([a[0] for a in allv]); O = np.concatenate([a[1] for a in allv]); V = np.concatenate([a[2] for a in allv])
    P = parent[G]
    s = np.zeros((len(grid.types), 3)); w = np.zeros(len(grid.types))
    np.add.at(s, P, O); np.add.at(w, P, V)
    return s / w[:, None]

def cell_keys(g):
    return np.round(np.array([g.points[g.cell(i)[:8 if g.types[i] == 25 else 6]].mean(axis=0) for i in range(len(g.types))]), 7)

# nodal A at the reference points (the nodes of the MAPDL model): A = Q u~ (cylindrical components back to
# Cartesian), each point evaluated on the rank that owns it (ParMesh::FindPoints, collective)
from pytec3d.fem.library import Operand                                   # noqa: E402
ref0 = vtu.read(os.path.join(REF_DIR, f"{CASE}_ref_1.vtu")) if comm.rank == 0 else None
ref_pts = comm.bcast(ref0.points if comm.rank == 0 else None, root=0)
count, a_elems, a_ips = pmesh.FindPoints(ref_pts, warn=False)
# the points of the slave cut (-30 deg) are not found on the periodic mesh (its search starts from vertices, whose
# coordinates there are those of the master copies): evaluated at their master image, A(R x) = R A(x)
R30 = periodic.rotation([0, 1, 0], SECTOR)(np.eye(3)).T    # x -> R x (the map master -> slave)
lost = np.array([e < 0 for e in a_elems], dtype=np.int32)
comm.Allreduce(MPI.IN_PLACE, lost, op=MPI.MIN)   # found by no rank
lost_idx = np.nonzero(lost)[0]
_, b_elems, b_ips = pmesh.FindPoints(ref_pts[lost_idx] @ R30, warn=False)   # R^T x_s (row vectors)
A_coeff, _ = system.field_coefficients.operand(Operand("A"))

def nodal_A():
    out = np.zeros((len(ref_pts), 3))
    found = np.zeros(len(ref_pts))
    v = mfem.Vector(3)
    for i, e in enumerate(a_elems):
        if e >= 0:
            T = pmesh.GetElementTransformation(e)
            ip = a_ips[i]
            T.SetIntPoint(ip)
            A_coeff.Eval(v, T, ip)
            out[i] = v.GetDataArray()
            found[i] = 1.0
    for j, e in enumerate(b_elems):
        if e >= 0:
            T = pmesh.GetElementTransformation(e)
            ip = b_ips[j]
            T.SetIntPoint(ip)
            A_coeff.Eval(v, T, ip)
            out[lost_idx[j]] = R30 @ v.GetDataArray()
            found[lost_idx[j]] = 1.0
    out = comm.reduce(out, op=MPI.SUM, root=0)
    found = comm.reduce(found, op=MPI.SUM, root=0)
    return None if comm.rank else (out, found)

ref_rows = None
rows = []
for k, step in enumerate(history, start=1):
    if step["CURR"] is not None:
        volt.fixed, volt.load = None, step["CURR"]
    else:
        volt.fixed, volt.load = step["VOLT"], 0.0
    rep = system.step(step["time"], transient_effects=step["transient_effects"], theta=step["theta"], tolerance=1e-10)
    B = element_means("B")
    Jt = element_means("Jt")
    An = nodal_A()
    if comm.rank == 0:
        ref = vtu.read(os.path.join(REF_DIR, f"{CASE}_ref_{k}.vtu"))
        if ref_rows is None:
            ours = {tuple(c): i for i, c in enumerate(cell_keys(grid))}
            ref_rows = np.array([ours[tuple(c)] for c in cell_keys(ref)])
        eB = np.linalg.norm(B[ref_rows] - ref.cell_data["B"]) / np.linalg.norm(ref.cell_data["B"])
        eJ = np.linalg.norm(Jt[ref_rows] - ref.cell_data["Jt"]) / np.linalg.norm(ref.cell_data["Jt"])
        A_ours, found = An
        if k == 1 and (found == 0).any():
            miss = ref_pts[found == 0]
            print(f"  {len(miss)} reference points found on no rank, e.g. {miss[:3]} r = {np.hypot(miss[:3, 0], miss[:3, 2])}")
        A_ours[found == 0] = ref.point_data["A"][found == 0] * np.nan
        ok = found > 0
        eA = np.linalg.norm(A_ours[ok] - ref.point_data["A"][ok]) / np.linalg.norm(ref.point_data["A"][ok])
        coil_pts = np.unique(np.concatenate([ref.cell(i) for i in np.nonzero(ref.cell_data["MATERIAL"] == 2)[0]]))
        rV = float(np.mean(ref.point_data["VOLT"][coil_pts])); rE = float(np.mean(ref.point_data["EMF"][coil_pts]))
        print(f"step {k} t={step['time']:.2f} {rep['solver'][:46]:46s} it={rep['iterations']} ref={rep.get('refinements')} true={rep['true_residual']:.0e} | "
              f"A err {eA:.2e} ({int(found.min())}-{int(found.max())} owners)  B err {eB:.2e}  Jt err {eJ:.2e} | "
              f"VOLT {volt.value:.6e}  EMF {emf.value:.6e} (no MAPDL terminal values for SOLID97)", flush=True)
if comm.rank == 0:
    print(f"order {ORDER}: {rep['dofs']} DOFs, {serial.GetNE()} elements, {comm.size} ranks")
