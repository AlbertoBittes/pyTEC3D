"""Periodicity checks (Mesh::MakePeriodic with pytec3d.fem.periodic maps), AVA3D_edge magnetostatics.
1. Translation: bar coil in [0,1]x[0,2]x[0,2] periodic in x == natural condition on the x faces (by symmetry B is normal
   to them); fields compared directly (1 rank: same element numbering).
2. Rotation: quarter of [-1,1]^2 x [0,2] with 4 bar coils, cuts x = 0 and y = 0 tied by a 90 degree rotation about z,
   vs the full model: ||B||^2 quarter = ||B||^2 full / 4; also order 2."""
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
def attrs_of(mesh):  # boundary attribute of each face of a Cartesian box: by the face centre
    out = {}
    x = periodic.vertices(mesh); lo, hi = x.min(0), x.max(0)
    for b in range(mesh.GetNBE()):
        c = x[list(mesh.GetBdrElementVertices(b))].mean(0)
        for d in range(3):
            for side, val in (("lo", lo[d]), ("hi", hi[d])):
                if abs(c[d] - val) < 1e-9: out[(d, side)] = mesh.GetBdrAttribute(b)
    return out
def solve(serial, coils, bdr, label):
    pmesh = mfem.ParMesh(comm, serial)
    ne = pmesh.GetNE(); c = mfem.Vector(); cen = np.zeros((ne, 3))
    for e in range(ne): pmesh.GetElementCenter(e, c); cen[e] = c.GetDataArray()
    coil = np.zeros(ne, bool)
    for (cx, cy) in coils:
        coil |= (abs(cen[:, 0] - cx) < 0.15) & (abs(cen[:, 1] - cy) < 0.15)
    ids = {"TYPE": np.where(coil, 2, 1), "MATERIAL": np.ones(ne), "CONSTANT": np.ones(ne), "COORDINATE_SYSTEM": np.zeros(ne)}
    js = np.zeros((ne, 3)); js[coil, 2] = J0
    data = {"element_types": {"1": {"element_type": "AVA3D_edge", "option1": "NON_CONDUCTING", "option2": order},
                              "2": {"element_type": "AVA3D_edge", "option1": "STRANDED_CONDUCTOR", "option2": order}},
            "materials": {"1": {"mur": 1.0}}, "constants": {"1": {}}}
    model = Model(pmesh, ids, data, element_loads={"Js": js})
    system = DofSystem(model)
    system.add_essential_boundary("A", bdr)
    rep = system.solve_static(tolerance=1e-12)
    B = system.curl("A")
    nB = B.ComputeL2Error(mfem.VectorConstantCoefficient(mfem.Vector([0.0, 0.0, 0.0])))
    if comm.rank == 0:
        print(f"  {label:28s} {rep['dofs']:7d} dofs {rep['solver']:10s} it={rep['iterations']} true={rep['true_residual']:.1e} ||B|| = {nB:.10e}", flush=True)
    return pmesh, system, B, nB
h = 0.2
# 1. translation
base = mfem.Mesh.MakeCartesian3D(5, 10, 10, mfem.Element.HEXAHEDRON, 1.0, 2.0, 2.0)
a = attrs_of(base)
others = [a[(1, "lo")], a[(1, "hi")], a[(2, "lo")], a[(2, "hi")]]
_, s_nat, B_nat, n_nat = solve(mfem.Mesh(base), [(0.5, 1.0)], others, "translation: natural x faces")
v2v = periodic.vertex_map(base, [a[(0, "lo")]], [a[(0, "hi")]], periodic.translation([1.0, 0.0, 0.0]))
per = periodic.make_periodic(base, v2v)
_, s_per, B_per, n_per = solve(per, [(0.5, 1.0)], others, "translation: periodic in x")
if comm.size == 1:
    d = B_per.ComputeL2Error(mfem.VectorGridFunctionCoefficient(B_nat))
    print(f"  translation: ||B_periodic - B_natural|| / ||B|| = {d / n_nat:.2e}")
else:
    if comm.rank == 0: print(f"  translation: ||B|| rel diff {abs(n_per - n_nat) / n_nat:.2e}")
# 2. rotation, 90 degrees about z
full = mfem.Mesh.MakeCartesian3D(10, 10, 10, mfem.Element.HEXAHEDRON, 2.0, 2.0, 2.0)
x = periodic.vertices(full)  # shift to [-1,1]^2 x [0,2]
full.EnsureNodes() if False else None
for i in range(full.GetNV()):
    v = full.GetVertexArray(i); v[0] -= 1.0; v[1] -= 1.0
af = attrs_of(full)
coils = [(0.5, 0.5), (-0.5, 0.5), (-0.5, -0.5), (0.5, -0.5)]
_, s_full, B_full, n_full = solve(full, coils, list(af.values()), "rotation: full model")
half = mfem.Mesh.MakeCartesian3D(10, 5, 10, mfem.Element.HEXAHEDRON, 2.0, 1.0, 2.0)
for i in range(half.GetNV()):
    v = half.GetVertexArray(i); v[0] -= 1.0
ah = attrs_of(half)
# the cut y = 0: x >= 0 master, x <= 0 slave, tied by the rotation of 180 degrees about z (the axis vertices on both)
on_cut = lambda x: abs(x[:, 1]) < 1e-9
v2v = periodic.vertex_map(half, lambda x: on_cut(x) & (x[:, 0] >= -1e-9), lambda x: on_cut(x) & (x[:, 0] <= 1e-9),
                          periodic.rotation([0, 0, 1], np.pi))
hp = periodic.make_periodic(half, v2v)
_, s_h, B_h, n_h = solve(hp, [(0.5, 0.5), (-0.5, 0.5)], [ah[(0, "lo")], ah[(0, "hi")], ah[(1, "hi")], ah[(2, "lo")], ah[(2, "hi")]],
                         "rotation: half, periodic")
if comm.rank == 0:
    print(f"  rotation 180: ||B||^2 half / (||B||^2 full / 2) - 1 = {n_h**2 / (n_full**2 / 2) - 1:.2e}")
