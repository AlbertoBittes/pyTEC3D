"""Rotational periodicity of a vector H1 field (AVA3D_nodal magnetostatics) on Mesh::MakePeriodic meshes vs the full
models:
(a) a 90 degree sector of the annulus 0.2 < r < 1, 0 < z < 2 (a polar grid; the full annulus is closed by MakePeriodic
    as well, theta = 0 tied to theta = 360);
(b) the half [-1,1] x [0,1] x [0,2] of a box, the cut y = 0 tied by 180 degrees about z, the axis inside (where
    u~_r = u~_theta = 0).
Sources: an azimuthal ring current (A mostly A_theta e_theta: in-plane, rotated by the periodicity) and 4 bars along z;
A = 0 on the outer faces. Cylindrical components (set_rotation_axis): ||B||^2 sector = ||B||^2 full / k; Cartesian
components on the same periodic mesh (no set_rotation_axis) are wrong: the values tied across the cut are not
rotated. AVA3D_edge (MakePeriodic alone is exact for edge fields) for reference."""
import sys, types
import numpy as np
W = "/home/bitteal/pyTEC3D/build/wt-pymfem/python/src"
pkg = types.ModuleType("pytec3d"); pkg.__path__ = [W + "/pytec3d"]; sys.modules["pytec3d"] = pkg
from pytec3d.fem._mfem import MPI, mfem
from pytec3d.fem.model import Model
from pytec3d.fem.system import DofSystem
from pytec3d.fem import periodic
comm = MPI.COMM_WORLD
n, order = int(sys.argv[1]), int(sys.argv[2])
J0 = 1e6
zero = mfem.VectorConstantCoefficient(mfem.Vector([0.0, 0.0, 0.0]))
say = (lambda *a: print(*a, flush=True)) if comm.rank == 0 else (lambda *a: None)


def solve(serial, bdr, etype, frame, label, bars_at):
    pmesh = mfem.ParMesh(comm, serial)
    ne = pmesh.GetNE(); c = mfem.Vector(); cen = np.zeros((ne, 3))
    for e in range(ne): pmesh.GetElementCenter(e, c); cen[e] = c.GetDataArray()
    r = np.hypot(cen[:, 0], cen[:, 1])
    ring = (r > 0.4) & (r < 0.7) & (abs(cen[:, 2] - 1) < 0.3)
    bars = np.zeros(ne, bool)
    for (cx, cy) in bars_at:
        bars |= (np.hypot(cen[:, 0] - cx, cen[:, 1] - cy) < 0.12)
    js = np.zeros((ne, 3))
    js[ring, 0] = -J0 * cen[ring, 1] / r[ring]; js[ring, 1] = J0 * cen[ring, 0] / r[ring]
    js[bars, 2] = J0
    coil = ring | bars
    ids = {"TYPE": np.where(coil, 2, 1), "MATERIAL": np.ones(ne), "CONSTANT": np.ones(ne), "COORDINATE_SYSTEM": np.zeros(ne)}
    data = {"element_types": {"1": {"element_type": etype, "option1": "NON_CONDUCTING", "option2": order},
                              "2": {"element_type": etype, "option1": "STRANDED_CONDUCTOR", "option2": order}},
            "materials": {"1": {"mur": 1.0}}, "constants": {"1": {}}}
    system = DofSystem(Model(pmesh, ids, data, element_loads={"Js": js}))
    if frame:
        system.set_rotation_axis([0, 0, 1])
    system.add_essential_boundary("A", bdr)
    rep = system.solve_static(tolerance=1e-12)
    nB = system.field_coefficients.project("B").ComputeL2Error(zero)
    say(f"  {label:36s} {rep['dofs']:7d} dofs {rep['solver']:10s} it={rep['iterations']} "
        f"true={rep['true_residual']:.1e} ||B||^2 = {nB**2:.10e}")
    return nB ** 2


def faces(mesh, pred):
    x = periodic.vertices(mesh); out = set()
    for b in range(mesh.GetNBE()):
        if pred(x[list(mesh.GetBdrElementVertices(b))].mean(0)): out.add(mesh.GetBdrAttribute(b))
    return sorted(out)


def annulus(quarters):
    """Polar grid of 0.2 < r < 1, 0 < theta < quarters * 90 degrees (n cells per quarter), closed if quarters == 4;
    returns (mesh, outer boundary attributes)."""
    m = mfem.Mesh.MakeCartesian3D(n, quarters * n, n, mfem.Element.HEXAHEDRON, 1.0, float(quarters), 2.0)
    outer = faces(m, lambda c: c[0] < 1e-9 or c[0] > 1 - 1e-9 or c[2] < 1e-9 or c[2] > 2 - 1e-9)
    v2v = None
    if quarters == 4:   # theta = 0 and 360: tied in the parameter space (a translation), before the polar map
        v2v = periodic.vertex_map(m, lambda x: np.abs(x[:, 1]) < 1e-9, lambda x: np.abs(x[:, 1] - 4) < 1e-9,
                                  periodic.translation([0.0, 4.0, 0.0]))
    for i in range(m.GetNV()):
        v = m.GetVertexArray(i)
        rr, th = 0.2 + 0.8 * v[0], v[1] * np.pi / 2
        v[0], v[1] = rr * np.cos(th), rr * np.sin(th)
    return (periodic.make_periodic(m, v2v) if v2v is not None else m), outer


def sector_check(label, full_mesh, full_bdr, make_sector, k, bars_full, bars_sector):
    say(label)
    for etype in ("AVA3D_edge", "AVA3D_nodal"):
        e_full = solve(full_mesh(), full_bdr, etype, False, f"{etype} full", bars_full)
        for name, frame in ([("cylindrical", True), ("cartesian", False)] if etype == "AVA3D_nodal" else [("", False)]):
            mesh, bdr = make_sector()
            e_s = solve(mesh, bdr, etype, frame, f"{etype} sector {name}", bars_sector)
            say(f"  {etype} {name}: ||B||^2 sector / (||B||^2 full / {k}) - 1 = {e_s / (e_full / k) - 1:.2e}")


# (a) the annulus: the quarter 0 < theta < 90, the cut theta = 0 (y = 0) the master of theta = 90 (x = 0)
def quarter():
    m, outer = annulus(1)
    v2v = periodic.vertex_map(m, lambda x: np.abs(x[:, 1]) < 1e-9, lambda x: np.abs(x[:, 0]) < 1e-9,
                              periodic.rotation([0, 0, 1], np.pi / 2))
    return periodic.make_periodic(m, v2v), outer
c45 = 0.85 / np.sqrt(2)
sector_check("(a) annulus, 90 degree sector", lambda: annulus(4)[0], annulus(4)[1], quarter, 4,
             [(c45, c45), (-c45, c45), (-c45, -c45), (c45, -c45)], [(c45, c45)])


# (b) the box with the axis: half x >= ... the cut y = 0, x >= 0 master of x <= 0, 180 degrees
def box_full():
    m = mfem.Mesh.MakeCartesian3D(2 * n, 2 * n, n, mfem.Element.HEXAHEDRON, 2.0, 2.0, 2.0)
    for i in range(m.GetNV()):
        v = m.GetVertexArray(i); v[0] -= 1.0; v[1] -= 1.0
    return m
def half():
    m = mfem.Mesh.MakeCartesian3D(2 * n, n, n, mfem.Element.HEXAHEDRON, 2.0, 1.0, 2.0)
    for i in range(m.GetNV()):
        m.GetVertexArray(i)[0] -= 1.0
    outer = faces(m, lambda c: abs(c[0]) > 1 - 1e-9 or c[1] > 1 - 1e-9 or c[2] < 1e-9 or c[2] > 2 - 1e-9)
    on_cut = lambda x: np.abs(x[:, 1]) < 1e-9
    v2v = periodic.vertex_map(m, lambda x: on_cut(x) & (x[:, 0] >= -1e-9), lambda x: on_cut(x) & (x[:, 0] <= 1e-9),
                              periodic.rotation([0, 0, 1], np.pi))
    return periodic.make_periodic(m, v2v), outer
bf = box_full()
full_outer = list(range(1, bf.bdr_attributes.Max() + 1))
sector_check("(b) box with the axis, 180 degree half", box_full, full_outer, half, 2,
             [(0.6, 0.6), (-0.6, 0.6), (-0.6, -0.6), (0.6, -0.6)], [(0.6, 0.6), (-0.6, 0.6)])
