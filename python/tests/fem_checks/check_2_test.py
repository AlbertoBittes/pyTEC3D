"""Phase 2 check: transient A-V (AVA3D_edge, SOLID_CONDUCTOR block + STRANDED_CONDUCTOR bar in air), theta method.
Compares the solvers: CG on the symmetrized blocks, GMRES on the unsymmetric ones, MUMPS monolithic."""
import sys, types, time
import numpy as np
W = "/home/bitteal/pyTEC3D/build/wt-pymfem/python/src"
pkg = types.ModuleType("pytec3d"); pkg.__path__ = [W + "/pytec3d"]; sys.modules["pytec3d"] = pkg
from pytec3d.fem._mfem import MPI, mfem
from pytec3d.fem.model import Model
from pytec3d.fem.system import DofSystem
comm = MPI.COMM_WORLD
n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
order = int(sys.argv[2]) if len(sys.argv) > 2 else 1
solvers = sys.argv[3].split(",") if len(sys.argv) > 3 else ["auto", "gmres", "mumps"]
J0 = 1e6
TOL = float(sys.argv[5]) if len(sys.argv) > 5 else 1e-8
RHO = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-6
def build():
    serial = mfem.Mesh.MakeCartesian3D(n, n, n, mfem.Element.HEXAHEDRON, 2.0, 2.0, 2.0)
    pmesh = mfem.ParMesh(comm, serial)
    ne = pmesh.GetNE(); c = mfem.Vector(); cen = np.zeros((ne, 3))
    for e in range(ne):
        pmesh.GetElementCenter(e, c); cen[e] = c.GetDataArray()
    coil = (np.abs(cen[:, 0] - 0.6) < 0.2) & (np.abs(cen[:, 1] - 1) < 0.2)
    plate = (np.abs(cen[:, 0] - 1.4) < 0.2) & (np.abs(cen[:, 1] - 1) < 0.6) & (np.abs(cen[:, 2] - 1) < 0.6)
    tid = np.where(coil, 2, np.where(plate, 3, 1))
    ids = {"TYPE": tid, "MATERIAL": np.where(plate, 2, 1), "CONSTANT": np.ones(ne), "COORDINATE_SYSTEM": np.zeros(ne)}
    js = np.zeros((ne, 3))
    data = {"element_types": {"1": {"element_type": "AVA3D_edge", "option1": "NON_CONDUCTING", "option2": order},
                              "2": {"element_type": "AVA3D_edge", "option1": "STRANDED_CONDUCTOR", "option2": order},
                              "3": {"element_type": "AVA3D_edge", "option1": "SOLID_CONDUCTOR", "option2": order}},
            "materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0, "rho": RHO}}, "constants": {"1": {}}}
    model = Model(pmesh, ids, data, element_loads={"Js": js})
    system = DofSystem(model)
    system.add_essential_boundary("A", list(range(1, pmesh.bdr_attributes.Max() + 1)))
    return pmesh, model, system
results = {}
import os; CURL = os.environ.get("NOCURL") is None; B0 = None
for solver in solvers:
    pmesh, model, system = build()
    t0 = time.perf_counter(); out = []; tb = time.perf_counter() - tb0 if False else 0
    times = [0.0, 1e-3, 2e-3, 3e-3, 5e-3, 7e-3]
    for k, t in enumerate(times):
        model.element_loads["Js"][model.attributes == 2, 2] = J0 if t > 0 else 0.0
        rep = system.step(t, transient_effects=k > 0, theta=1.0, tolerance=TOL, solver=solver)
        B = system.curl("A") if CURL else B0
        zero = mfem.VectorConstantCoefficient(mfem.Vector([0.0, 0.0, 0.0]))
        out.append((rep, B.ComputeL2Error(zero), system.u["A"].GetDataArray().copy()))
        if comm.rank == 0:
            print(f"{solver:6s} t={t:.0e} {rep['solver']:28s} sym={rep['symmetric']!s:5s} reused={rep['reused']!s:5s} "
                  f"it={rep.get('iterations','-')!s:4s} ref={rep.get('refinements','-')} true={rep['true_residual']:.1e} |B|={out[-1][1]:.6e}", flush=True)
    results[solver] = (out, B, system)
    if comm.rank == 0: print(f"{solver}: {time.perf_counter() - t0:.2f}s, {rep['dofs']} dofs", flush=True)
ref = solvers[0]
for s in solvers[1:]:
    d = [abs(a[1] - b[1]) / max(b[1], 1e-300) for a, b in zip(results[s][0], results[ref][0])]
    Bd = mfem.ParGridFunction(results[s][1].ParFESpace()); Bd.Assign(results[s][1]); Bd -= results[ref][1]
    zero = mfem.VectorConstantCoefficient(mfem.Vector([0.0, 0.0, 0.0]))
    rel = Bd.ComputeL2Error(zero) / results[ref][1].ComputeL2Error(zero)
    if comm.rank == 0: print(f"{s} vs {ref}: max rel |B| norm diff over steps {max(d):.2e}; last-step ||dB||/||B|| = {rel:.2e}")
