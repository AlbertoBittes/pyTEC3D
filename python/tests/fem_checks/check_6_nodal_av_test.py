"""AVA3D_nodal vs AVA3D_edge eddy currents: a conducting plate (tensor resistivity) in a uniform field B0 e_z switched
on at t = 0, n x A = n x B0/2 (-y, x, 0) on the box: edge, its tangential trace; nodal, the tangential components per
face (component conditions; the normal one free: the natural condition nu div A = 0 of the gauge). Fixing all the
components instead ("all" as 3rd argument) leaves div A harmonic but not zero: a gauge error of ~1% that does not
converge. Compares the reaction field ||B - B0 e_z|| and the eddy currents Jt (derived fields of the library) per step."""
import sys, types, time
import numpy as np
W = "/home/bitteal/pyTEC3D/build/wt-pymfem/python/src"
pkg = types.ModuleType("pytec3d"); pkg.__path__ = [W + "/pytec3d"]; sys.modules["pytec3d"] = pkg
from pytec3d.fem._mfem import MPI, mfem
from pytec3d.fem.model import Model
from pytec3d.fem.system import DofSystem
comm = MPI.COMM_WORLD
n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
order = int(sys.argv[2]) if len(sys.argv) > 2 else 2
mu0, B0 = 4e-7 * np.pi, 1.0
rho = [[1e-6, 0.0, 0.0], [0.0, 2e-6, 0.0], [0.0, 0.0, 1e-6]]
times = [0.0, 0.01, 0.02, 0.03, 0.05, 0.08]
class Ramp: on = 0.0
class APot(mfem.VectorPyCoefficient):
    def EvalValue(self, x): return [-Ramp.on * B0 / 2 * (x[1] - 1), Ramp.on * B0 / 2 * (x[0] - 1), 0.0]
class AComp(mfem.PyCoefficient):
    def __init__(self, c): super().__init__(); self.c = c
    def EvalValue(self, x): return [-Ramp.on * B0 / 2 * (x[1] - 1), Ramp.on * B0 / 2 * (x[0] - 1), 0.0][self.c]
ALL = len(sys.argv) > 3 and sys.argv[3] == "all"
def build(etype):
    pmesh = mfem.ParMesh(comm, mfem.Mesh.MakeCartesian3D(n, n, n, mfem.Element.HEXAHEDRON, 2.0, 2.0, 2.0))
    ne = pmesh.GetNE(); c = mfem.Vector(); cen = np.zeros((ne, 3))
    for e in range(ne): pmesh.GetElementCenter(e, c); cen[e] = c.GetDataArray()
    # the plate [0.6, 1.4]^2 x [0.8, 1.2]: the same for n multiple of 10
    plate = (np.abs(cen[:, 0] - 1) < 0.4) & (np.abs(cen[:, 1] - 1) < 0.4) & (np.abs(cen[:, 2] - 1) < 0.2)
    ids = {"TYPE": np.where(plate, 2, 1), "MATERIAL": np.where(plate, 2, 1), "CONSTANT": np.ones(ne), "COORDINATE_SYSTEM": np.zeros(ne)}
    data = {"element_types": {"1": {"element_type": etype, "option1": "NON_CONDUCTING", "option2": order},
                              "2": {"element_type": etype, "option1": "SOLID_CONDUCTOR", "option2": order}},
            "materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0, "rho": rho}}, "constants": {"1": {}}}
    model = Model(pmesh, ids, data, element_loads={"Js": np.zeros((ne, 3))})
    return pmesh, model, DofSystem(model)
bz = mfem.VectorConstantCoefficient(mfem.Vector([0.0, 0.0, B0])); zero3 = mfem.VectorConstantCoefficient(mfem.Vector([0.0, 0.0, 0.0]))
res = {}
for etype in ("AVA3D_edge", "AVA3D_nodal"):
    pmesh, model, system = build(etype)
    if etype == "AVA3D_edge" or ALL:
        system.add_essential_boundary("A", list(range(1, pmesh.bdr_attributes.Max() + 1)), APot(3))
    else:   # MakeCartesian3D faces: 1 z=0, 2 y=0, 3 x=2, 4 y=2, 5 x=0, 6 z=2
        for attr, nc in {1: 2, 6: 2, 2: 1, 4: 1, 3: 0, 5: 0}.items():
            for comp in range(3):
                if comp != nc:
                    system.add_essential_boundary("A", [attr], AComp(comp), component=comp)
    out = []; t0 = time.perf_counter()
    for k, t in enumerate(times):
        Ramp.on = 1.0 if t > 0 else 0.0
        rep = system.step(t, transient_effects=k > 0, tolerance=1e-10)
        system.field_coefficients.refresh()
        B, _ = system.field_coefficients.coefficient("B"); J, _ = system.field_coefficients.coefficient("Jt")
        # norms by projection on the L2 space of the solution order (exact for curl A)
        gB = system.field_coefficients.project("B"); gJ = system.field_coefficients.project("Jt")
        out.append((gB.ComputeL2Error(bz if t > 0 else zero3), gJ.ComputeL2Error(zero3), gB, gJ))
        if comm.rank == 0:
            print(f"{etype} t={t}: {rep['solver']} it={rep['iterations']} true={rep['true_residual']:.1e} "
                  f"||B-B0||={out[-1][0]:.5e} ||J||={out[-1][1]:.5e}", flush=True)
    res[etype] = out
    if comm.rank == 0:
        print(f"  {etype}: {rep['dofs']} dofs, {time.perf_counter() - t0:.2f}s", flush=True)
if comm.rank == 0:
    for k, t in enumerate(times[1:], 1):
        a, b = res["AVA3D_edge"][k], res["AVA3D_nodal"][k]
        print(f"t={t}: rel diff ||B-B0|| {abs(a[0] - b[0]) / a[0]:.2e}, ||J|| {abs(a[1] - b[1]) / a[1]:.2e}")
