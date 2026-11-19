"""The array layer of the selections (fem/entities.py) vs MFEM's per-entity calls: tables, DOF layouts (H1, Nedelec,
orders 1-3), closures, centres, local true DOFs, reductions; hexahedra (curved, periodic: the centres from each
element's own geometry), tetrahedra, wedges, 2D triangles / quadrilaterals; serial and parallel."""
import sys, types
import numpy as np
W = "/home/bitteal/pyTEC3D/build/wt-pymfem/python/src"
pkg = types.ModuleType("pytec3d"); pkg.__path__ = [W + "/pytec3d"]; sys.modules["pytec3d"] = pkg
from pytec3d.fem._mfem import MPI, mfem
from pytec3d.fem import entities as E
from pytec3d.fem import periodic
comm = MPI.COMM_WORLD
bad = []


def ints(call, *a):
    x = mfem.intArray(); call(*a, x); return sorted(E._decode(x.ToList()).tolist())


def check(name, ok):
    if not ok:
        bad.append(name)


meshes = {
    "hex curved": lambda: (lambda m: (m.SetCurvature(2), m)[1])(mfem.Mesh.MakeCartesian3D(3, 2, 2, mfem.Element.HEXAHEDRON)),
    "tet": lambda: mfem.Mesh.MakeCartesian3D(2, 2, 2, mfem.Element.TETRAHEDRON),
    "wedge": lambda: mfem.Mesh.MakeCartesian3D(2, 2, 2, mfem.Element.WEDGE),
    "hex periodic": lambda: (lambda m: periodic.make_periodic(m, periodic.vertex_map(
        m, lambda x: np.abs(x[:, 0]) < 1e-9, lambda x: np.abs(x[:, 0] - 1) < 1e-9, periodic.translation([1.0, 0, 0]))))(
        mfem.Mesh.MakeCartesian3D(4, 2, 2, mfem.Element.HEXAHEDRON)),
    "tri": lambda: mfem.Mesh.MakeCartesian2D(3, 2, mfem.Element.TRIANGLE),
    "quad curved": lambda: (lambda m: (m.SetCurvature(2), m)[1])(mfem.Mesh.MakeCartesian2D(3, 2, mfem.Element.QUADRILATERAL)),
}
for mname, make in meshes.items():
    serial = make()
    for par in (False, True):
        mesh = mfem.ParMesh(comm, serial) if par else serial
        t = E.Topology(mesh)
        tag = f"{mname} {'par' if par else 'serial'}"
        # tables
        check(f"{tag} elem-vertex", all(sorted(t.sub("vertex", "elem").J[t.sub("vertex", "elem").I[e]:t.sub("vertex", "elem").I[e + 1]]) == sorted(mesh.GetElementVertices(e)) for e in range(mesh.GetNE())))
        check(f"{tag} elem-edge", all(sorted(t.sub("edge", "elem").J[t.sub("edge", "elem").I[e]:t.sub("edge", "elem").I[e + 1]]) == sorted(mesh.GetElementEdges(e)[0]) for e in range(mesh.GetNE())))
        check(f"{tag} edge-vertex", all(sorted(t.sub("vertex", "edge").J[2 * i:2 * i + 2]) == sorted(mesh.GetEdgeVertices(i)) for i in range(t.n["edge"])))
        if t.dim == 3:
            fv = t.sub("vertex", "face")
            check(f"{tag} face-vertex", all(sorted(fv.J[fv.I[f]:fv.I[f + 1]]) == sorted(mesh.GetFaceVertices(f)) for f in range(t.n["face"])))
        # layouts and closures
        for fam, order in (("h1", 1), ("h1", 2), ("h1", 3), ("nd", 1), ("nd", 2)):
            fes = t.space(fam, order)
            lay = t.layout(fes)
            calls = {"vertex": fes.GetVertexDofs, "edge": fes.GetEdgeInteriorDofs, "face": fes.GetFaceInteriorDofs,
                     "elem": fes.GetElementInteriorDofs}
            for kind, I in lay.items():
                ok = all(list(range(I[i], I[i + 1])) == ints(calls[kind], i) for i in range(t.n[kind]))
                check(f"{tag} {fam}{order} layout {kind}", ok)
            if fam == "h1":
                cl = t.closure_dofs(fes, "edge")
                check(f"{tag} {fam}{order} edge closure", all(sorted(cl.J[cl.I[i]:cl.I[i + 1]]) == ints(fes.GetEdgeDofs, i) for i in range(t.n["edge"])))
                if t.dim == 3:
                    cl = t.closure_dofs(fes, "face")
                    check(f"{tag} {fam}{order} face closure", all(sorted(cl.J[cl.I[i]:cl.I[i + 1]]) == ints(fes.GetFaceDofs, i) for i in range(t.n["face"])))
            if par:
                lt = t.ldof_to_ltdof(fes)
                check(f"{tag} {fam}{order} ltdof", all(lt[d] == fes.GetLocalTDofNumber(d) for d in range(fes.GetVSize())))
        # centres (an edge / face of a periodic cut: either copy, x or x +- 1)
        shifts = [np.zeros(t.sdim)] + ([np.eye(t.sdim)[0], -np.eye(t.sdim)[0]] if "periodic" in mname else [])
        same = lambda p, q: any(np.allclose(p + d, q, atol=1e-12) for d in shifts)
        ip = mfem.IntegrationPoint()
        ce = t.centres("edge")
        ok = True
        for i in range(t.n["edge"]):
            ip.Set1w(0.5, 1.0); p = np.asarray(mesh.GetEdgeTransformation(i).Transform(ip))[: t.sdim]
            ok &= same(p, ce[i])
        check(f"{tag} edge centres", ok)
        cel = t.centres("elem"); c = mfem.Vector()
        ok = True
        for e in range(mesh.GetNE()):
            mesh.GetElementCenter(e, c); ok &= np.allclose(c.GetDataArray()[: t.sdim], cel[e], atol=1e-12)
        check(f"{tag} element centres", ok)
        if t.dim == 3:
            cf = t.centres("face"); ok = True
            for f in range(t.n["face"]):
                g = mesh.GetFaceGeometry(f); cc = 1 / 3 if g == mfem.Geometry.TRIANGLE else 0.5
                ip.Set2(cc, cc); p = np.asarray(mesh.GetFaceTransformation(f).Transform(ip))[: t.sdim]
                ok &= same(p, cf[f])
            check(f"{tag} face centres", ok)
        # reduction: the number of ranks sharing each vertex / edge / face, consistent on every copy
        if par:
            for kind in t.kinds()[:-1]:
                r = t.reduce(kind, np.ones(t.n[kind]))
                check(f"{tag} reduce {kind}", bool(np.all(r >= 1)) and bool(np.all(r <= comm.size)))
bad = sorted(set().union(*comm.allgather(set(bad))))
if comm.rank == 0:
    print("entities: all checks passed" if not bad else f"entities: FAILED {bad}")
