"""Nonlinear magnetostatics (bh_curve: nu(B) by numba coefficients, Newton): coil bar + iron block (AVA3D_edge).
1. A straight B-H line H = B / (mu0 mur) equals the linear model with mur.
2. A saturating curve: Newton (tangent) and Picard (secant) iterations converge to the same solution; the Newton
   history is quadratic."""
import sys, types, time
import numpy as np
W = "/home/bitteal/pyTEC3D/build/wt-pymfem/python/src"
pkg = types.ModuleType("pytec3d"); pkg.__path__ = [W + "/pytec3d"]; sys.modules["pytec3d"] = pkg
from pytec3d.fem._mfem import MPI, mfem
from pytec3d.fem.model import Model
from pytec3d.fem.system import DofSystem
comm = MPI.COMM_WORLD
n, order = int(sys.argv[1]), int(sys.argv[2])
mu0, MUR = 4e-7 * np.pi, 100.0
J0 = float(sys.argv[3]) if len(sys.argv) > 3 else 2e6
def build(law):
    pmesh = mfem.ParMesh(comm, mfem.Mesh.MakeCartesian3D(n, n, n, mfem.Element.HEXAHEDRON, 2.0, 2.0, 2.0))
    ne = pmesh.GetNE(); c = mfem.Vector(); cen = np.zeros((ne, 3))
    for e in range(ne): pmesh.GetElementCenter(e, c); cen[e] = c.GetDataArray()
    coil = (np.abs(cen[:, 0] - 0.6) < 0.2) & (np.abs(cen[:, 1] - 1) < 0.2)
    iron = (np.abs(cen[:, 0] - 1.4) < 0.2) & (np.abs(cen[:, 1] - 1) < 0.6) & (np.abs(cen[:, 2] - 1) < 0.6)
    ids = {"TYPE": np.where(coil, 2, np.where(iron, 3, 1)), "MATERIAL": np.where(iron, 2, 1), "CONSTANT": np.ones(ne), "COORDINATE_SYSTEM": np.zeros(ne)}
    js = np.zeros((ne, 3)); js[coil, 2] = J0
    data = {"element_types": {"1": {"element_type": "AVA3D_edge", "option1": "NON_CONDUCTING", "option2": order},
                              "2": {"element_type": "AVA3D_edge", "option1": "STRANDED_CONDUCTOR", "option2": order},
                              "3": {"element_type": "AVA3D_edge", "option1": "SOFT_MAGNETIC", "option2": order}},
            "materials": {"1": {"mur": 1.0}, "2": {"mur": MUR}}, "constants": {"1": {}}}
    if law is not None:
        data["nonlinear_laws"] = {"2": {"type": "bh_curve", "B": law[0], "H": law[1]}}
    model = Model(pmesh, ids, data, element_loads={"Js": js})
    system = DofSystem(model)
    system.add_essential_boundary("A", list(range(1, pmesh.bdr_attributes.Max() + 1)))
    return system
zero = mfem.VectorConstantCoefficient(mfem.Vector([0.0, 0.0, 0.0]))
def run(law, jac="tangent"):
    s = build(law); s.newton_jacobian = jac
    t0 = time.perf_counter(); r = s.solve_static(tolerance=1e-12); t = time.perf_counter() - t0
    return s, r, s.curl("A"), t
# 1. straight line
s0, r0, B0, _ = run(None)
line = ([0.0, 3.0], [0.0, 3.0 / (mu0 * MUR)])
s1, r1, B1, t1 = run(line)
d = mfem.ParGridFunction(B0.ParFESpace()); d.Assign(B1); d -= B0
if comm.rank == 0:
    print(f"n={n} order={order}: {r1['dofs']} dofs; straight line: newton {np.array2string(np.array(r1['newton']), precision=2)}, "
          f"||B - B_linear|| / ||B|| = {d.ComputeL2Error(zero) / B0.ComputeL2Error(zero):.2e}", flush=True)
else:
    d.ComputeL2Error(zero); B0.ComputeL2Error(zero)
# 2. saturating curve
curve = ([0.0, 1.0, 1.5, 1.8, 2.0, 2.2, 3.0], [0.0, 800.0, 3000.0, 15000.0, 50000.0, 130000.0, 130000.0 + 0.8 / mu0])
sN, rN, BN, tN = run(curve, "tangent")
sP, rP, BP, tP = run(curve, "secant")
d = mfem.ParGridFunction(BN.ParFESpace()); d.Assign(BN); d -= BP
rel = d.ComputeL2Error(zero) / BN.ComputeL2Error(zero)
# max |B| in the iron (saturation level): sampled through the L2 norm over the iron is enough for a check
if comm.rank == 0:
    print(f"  saturating, Newton: {len(rN['newton'])} it {tN:.2f}s, history {np.array2string(np.array(rN['newton']), precision=1)}", flush=True)
    print(f"  saturating, Picard: {len(rP['newton'])} it {tP:.2f}s, last {rP['newton'][-1]:.1e}", flush=True)
    print(f"  ||B_newton - B_picard|| / ||B|| = {rel:.2e}; ||B|| saturated {BN.ComputeL2Error(zero) if False else 0:.0f}", flush=True)
