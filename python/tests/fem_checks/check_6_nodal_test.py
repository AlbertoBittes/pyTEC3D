"""AVA3D_nodal (vector H1 A, Coulomb gauge penalty nu_gauge div A div v) vs AVA3D_edge magnetostatics: a bar coil in
a box with an (anisotropic: tensor mur) iron block, B . n = 0 on the box: edge n x A = 0; nodal either A = 0 on all
the faces ("all") or the tangential components only, per face ("tangential": the component conditions). Compares B
(nodal A is known to be poor at the iron corners: the errors converge slowly with the iron, fast without)."""
import sys, types, time
import numpy as np
W = "/home/bitteal/pyTEC3D/build/wt-pymfem/python/src"
pkg = types.ModuleType("pytec3d"); pkg.__path__ = [W + "/pytec3d"]; sys.modules["pytec3d"] = pkg
from pytec3d.fem._mfem import MPI, mfem
from pytec3d.fem.model import Model
from pytec3d.fem.system import DofSystem
comm = MPI.COMM_WORLD
n, order = int(sys.argv[1]), int(sys.argv[2])
MUR = float(sys.argv[3]) if len(sys.argv) > 3 else 100.0
mu0, J0 = 4e-7 * np.pi, 1e6
mur_iron = [[MUR, 0.0, 0.0], [0.0, MUR / 2, 0.0], [0.0, 0.0, MUR]] if MUR != 1.0 else 1.0
def build(etype, order):
    pmesh = mfem.ParMesh(comm, mfem.Mesh.MakeCartesian3D(n, n, n, mfem.Element.HEXAHEDRON, 2.0, 2.0, 2.0))
    ne = pmesh.GetNE(); c = mfem.Vector(); cen = np.zeros((ne, 3))
    for e in range(ne): pmesh.GetElementCenter(e, c); cen[e] = c.GetDataArray()
    coil = (np.abs(cen[:, 0] - 0.6) < 0.2) & (np.abs(cen[:, 1] - 1) < 0.2)
    iron = (np.abs(cen[:, 0] - 1.4) < 0.2) & (np.abs(cen[:, 1] - 1) < 0.6) & (np.abs(cen[:, 2] - 1) < 0.6)
    tid = np.where(coil, 2, np.where(iron, 3, 1))
    ids = {"TYPE": tid, "MATERIAL": np.where(iron, 2, 1), "CONSTANT": np.ones(ne), "COORDINATE_SYSTEM": np.zeros(ne)}
    js = np.zeros((ne, 3)); js[coil, 2] = J0
    data = {"element_types": {"1": {"element_type": etype, "option1": "NON_CONDUCTING", "option2": order},
                              "2": {"element_type": etype, "option1": "STRANDED_CONDUCTOR", "option2": order},
                              "3": {"element_type": etype, "option1": "SOFT_MAGNETIC", "option2": order}},
            "materials": {"1": {"mur": 1.0}, "2": {"mur": mur_iron}}, "constants": {"1": {}}}
    model = Model(pmesh, ids, data, element_loads={"Js": js})
    return pmesh, model, DofSystem(model)
zero = mfem.VectorConstantCoefficient(mfem.Vector([0.0, 0.0, 0.0]))
pmesh, model, sa = build("AVA3D_edge", order)
sa.add_essential_boundary("A", list(range(1, pmesh.bdr_attributes.Max() + 1)))
t0 = time.perf_counter(); ra = sa.solve_static(tolerance=1e-10); ta = time.perf_counter() - t0
BA = sa.curl("A")
nB = BA.ComputeL2Error(zero)
if comm.rank == 0:
    print(f"n={n} order={order} mur={MUR}: edge {ra['dofs']} dofs {ra['solver']} it={ra['iterations']} {ta:.2f}s", flush=True)
for variant in ("all", "tangential"):
    pm2, m2, sn = build("AVA3D_nodal", order)
    if variant == "all":
        sn.add_essential_boundary("A", list(range(1, pm2.bdr_attributes.Max() + 1)))
    else:
        # MakeCartesian3D faces: 1 z=0, 2 y=0, 3 x=2, 4 y=2, 5 x=0, 6 z=2: fix the two tangential components
        normal = {1: 2, 6: 2, 2: 1, 4: 1, 3: 0, 5: 0}
        for attr, nc in normal.items():
            for comp in range(3):
                if comp != nc:
                    sn.add_essential_boundary("A", [attr], component=comp)
    t0 = time.perf_counter(); rn = sn.solve_static(tolerance=1e-10); tn = time.perf_counter() - t0
    Bn = mfem.CurlGridFunctionCoefficient(sn.solution["A"])
    d = BA.ComputeL2Error(Bn)
    divA = mfem.DivergenceGridFunctionCoefficient(sn.solution["A"])
    z0 = mfem.ConstantCoefficient(0.0)
    dv = sn.solution["A"].ComputeL2Error(z0) if False else None
    if comm.rank == 0:
        print(f"  nodal ({variant}): {rn['dofs']} dofs {rn['solver']} it={rn['iterations']} true={rn['true_residual']:.1e} "
              f"{tn:.2f}s | ||B_edge - B_nodal|| / ||B_edge|| = {d / nB:.2e}", flush=True)
