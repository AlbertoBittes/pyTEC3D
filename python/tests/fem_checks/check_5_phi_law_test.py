"""PHI3D_nodal (H = Hs - grad phi, Hs: curl Hs = Js) vs AVA3D_edge magnetostatics: a bar coil in a box, B . n = 0 on
the box in both (n x A = 0; the natural condition of phi, phi fixed at one vertex). Compares B."""
import sys, types, time
import numpy as np
W = "/home/bitteal/pyTEC3D/build/wt-pymfem/python/src"
pkg = types.ModuleType("pytec3d"); pkg.__path__ = [W + "/pytec3d"]; sys.modules["pytec3d"] = pkg
from pytec3d.fem._mfem import MPI, mfem
from pytec3d.fem.model import Model
from pytec3d.fem.system import DofSystem
comm = MPI.COMM_WORLD
n, order = int(sys.argv[1]), int(sys.argv[2])
mu0, J0, MUR = 4e-7 * np.pi, float(sys.argv[3]) if len(sys.argv) > 3 else 3e7, 100.0
CURVE_B = [0.0, 1.0, 1.5, 1.8, 2.0, 2.2, 3.0]
CURVE_H = [0.0, 800.0, 3000.0, 15000.0, 50000.0, 130000.0, 130000.0 + 0.8 / mu0]
def build(etype):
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
            "materials": {"1": {"mur": 1.0}, "2": {"mur": MUR}}, "constants": {"1": {}},
            "nonlinear_laws": {"2": {"type": "bh_curve" if etype.startswith("AVA") else "bh_curve_h", "B": CURVE_B, "H": CURVE_H}}}
    model = Model(pmesh, ids, data, element_loads={"Js": js})
    return pmesh, model, DofSystem(model)
zero = mfem.VectorConstantCoefficient(mfem.Vector([0.0, 0.0, 0.0]))
pmesh, model, sa = build("AVA3D_edge")
sa.add_essential_boundary("A", list(range(1, pmesh.bdr_attributes.Max() + 1)))
t0 = time.perf_counter(); ra = sa.solve_static(tolerance=1e-10); ta = time.perf_counter() - t0
BA = sa.curl("A")
pmesh2, model2, sp = build("PHI3D_nodal")
fp = sp.fields["PHI"]; pin = []
for i in range(pmesh2.GetNV()):
    if np.allclose(pmesh2.GetVertexArray(i), 0.0):
        t = fp.fes.GetLocalTDofNumber(i)
        if t >= 0: pin.append(t)
sp.essential_tdofs["PHI"] = np.array(pin, dtype=np.int32)
t0 = time.perf_counter(); rp = sp.solve_static(tolerance=1e-10); tp = time.perf_counter() - t0
fh = sp.fields["Hs"]
g = mfem.ParDiscreteLinearOperator(fp.fes, fh.fes); g.AddDomainInterpolator(mfem.GradientInterpolator()); g.Assemble(); g.Finalize(); G = g.ParallelAssemble()
h = mfem.Vector(fh.fes.GetTrueVSize()); G.Mult(sp.u["PHI"], h); h *= -1.0; h += sp.u["Hs"]
H = mfem.ParGridFunction(fh.fes); H.SetFromTrueDofs(h)
# compare H: A side H = the "H" field of AVA3D (nu(B) curl A, the law), phi side H = Hs - grad phi
HA = sa.field_coefficients.project("H")
nHA = HA.ComputeL2Error(zero); dH = HA.ComputeL2Error(mfem.VectorGridFunctionCoefficient(H)) if False else None
if comm.rank == 0:
    print(f"n={n} order={order} J0={J0:.0e}: A newton {len(ra['newton'])} it ({ra['newton'][-1]:.0e}), PHI3D newton {len(rp['newton'])} it ({rp['newton'][-1]:.0e})", flush=True)
nHphi = H.ComputeL2Error(zero)
if comm.rank == 0:
    print(f"   ||H|| A formulation {nHA:.6e}, PHI3D {nHphi:.6e}, rel diff {abs(nHA - nHphi) / nHA:.2e}", flush=True)
sys.exit(0)
mur = np.where(model2.ids["MATERIAL"] == 2, MUR, 1.0) * mu0
l2 = mfem.L2_FECollection(0, 3); l2s = mfem.ParFiniteElementSpace(pmesh2, l2); mg = mfem.ParGridFunction(l2s); mg.GetDataArray()[:] = mur
Bphi = mfem.ScalarVectorProductCoefficient(mfem.GridFunctionCoefficient(mg), mfem.VectorGridFunctionCoefficient(H))
nB = BA.ComputeL2Error(zero); d = BA.ComputeL2Error(Bphi)
if comm.rank == 0:
    print(f"n={n} order={order}: A {ra['dofs']} dofs {ra['solver']} it={ra['iterations']} true={ra['true_residual']:.1e} {ta:.2f}s | "
          f"PHI3D {rp['dofs']} dofs {rp['solver']} it={rp['iterations']} true={rp['true_residual']:.1e} {tp:.2f}s | "
          f"||B_A|| = {nB:.5e}, ||B_A - B_phi|| / ||B_A|| = {d / nB:.2e}", flush=True)
