"""Cross-formulation check: a conducting plate in a uniform field B0 e_z switched on at t = 0.
RING VERSION (phase 4): a square ring, T-phi with a CUT_LAYER across the hole (the ring current a scalar unknown).
A-V (AVA3D_edge, n x A = B0/2 (-y, x, 0) on the box) vs T-phi (TPHI3D_edge, phi = -H0 z on the box, n x T = 0 on
the plate surface). Compared: the reaction field ||B - B0 e_z|| and the eddy current norm ||J|| per step."""
import sys, types, time, os
import numpy as np
W = "/home/bitteal/pyTEC3D/build/wt-pymfem/python/src"
pkg = types.ModuleType("pytec3d"); pkg.__path__ = [W + "/pytec3d"]; sys.modules["pytec3d"] = pkg
from pytec3d.fem._mfem import MPI, mfem
from pytec3d.fem.model import Model
from pytec3d.fem.system import DofSystem
comm = MPI.COMM_WORLD
n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
order = int(sys.argv[2]) if len(sys.argv) > 2 else 1
mu0, B0, rho = 4e-7 * np.pi, 1.0, 1e-6
times = [0.0, 0.01, 0.02, 0.03, 0.05, 0.08]

class Ramp:  # B0 on for t > 0
    on = 0.0
class APot(mfem.VectorPyCoefficient):
    def EvalValue(self, x): return [-Ramp.on * B0 / 2 * (x[1] - 1), Ramp.on * B0 / 2 * (x[0] - 1), 0.0]
class Phi(mfem.PyCoefficient):
    def EvalValue(self, x): return -Ramp.on * B0 / mu0 * x[2]
class MinusBn(mfem.PyCoefficient):   # -B . n on the box, B = B0 e_z: -B0 on top (z = 2), +B0 on the bottom
    def EvalValue(self, x): return -Ramp.on * B0 if x[2] > 1.999 else (Ramp.on * B0 if x[2] < 1e-3 else 0.0)
NEUMANN = len(sys.argv) > 3 and sys.argv[3] == "neumann"

def build(etype):
    pmesh = mfem.ParMesh(comm, mfem.Mesh.MakeCartesian3D(n, n, n, mfem.Element.HEXAHEDRON, 2.0, 2.0, 2.0))
    ne = pmesh.GetNE(); c = mfem.Vector(); cen = np.zeros((ne, 3))
    for e in range(ne): pmesh.GetElementCenter(e, c); cen[e] = c.GetDataArray()
    m = np.maximum(np.abs(cen[:, 0] - 1), np.abs(cen[:, 1] - 1))
    plate = (m > 0.2) & (m < 0.6) & (np.abs(cen[:, 2] - 1) < 0.2)          # the ring
    layer = (m < 0.2) & (np.abs(cen[:, 2] - 0.9) < 0.1) if etype.startswith("TPHI") else np.zeros(ne, bool)
    ids = {"TYPE": np.where(plate, 2, np.where(layer, 4, 1)), "MATERIAL": np.where(plate, 2, 1), "CONSTANT": np.ones(ne), "COORDINATE_SYSTEM": np.zeros(ne)}
    data = {"element_types": {"1": {"element_type": etype, "option1": "NON_CONDUCTING", "option2": order},
                              "2": {"element_type": etype, "option1": "SOLID_CONDUCTOR", "option2": order},
                              "4": {"element_type": etype, "option1": "CUT_LAYER", "option2": order}},
            "materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0, "rho": rho}}, "constants": {"1": {}}}
    model = Model(pmesh, ids, data, element_loads={"Js": np.zeros((ne, 3))})
    return pmesh, model, DofSystem(model)

def plate_mass(system, f, attribute):
    one = mfem.ConstantCoefficient(1.0); form = mfem.ParBilinearForm(f.fes)
    marker = system.model.marker({attribute}); form.AddDomainIntegrator(mfem.VectorFEMassIntegrator(one), marker)
    form.Assemble(); form.Finalize(); M = form.ParallelAssemble(); system.keep.extend([one, form, marker]); return M

def gradient(system, h1, nd):
    g = mfem.ParDiscreteLinearOperator(h1.fes, nd.fes); g.AddDomainInterpolator(mfem.GradientInterpolator()); g.Assemble(); g.Finalize()
    system.keep.append(g); return g.ParallelAssemble()

def qform(M, x):
    y = mfem.Vector(x.Size()); M.Mult(x, y); return comm.allreduce(float(x.GetDataArray() @ y.GetDataArray()))

bz = mfem.VectorConstantCoefficient(mfem.Vector([0.0, 0.0, B0])); zero3 = mfem.VectorConstantCoefficient(mfem.Vector([0.0, 0.0, 0.0]))
res = {}
ETYPES = os.environ.get("ETYPES", "AVA3D_edge,TPHI3D_edge").split(",")
for etype in ETYPES:
    pmesh, model, system = build(etype)
    bdr = list(range(1, pmesh.bdr_attributes.Max() + 1))
    plate_attr = [r.attribute for r in model.regions if r.domain == "SOLID_CONDUCTOR"][0]
    if etype.startswith("AVA3D_edge"):
        system.add_essential_boundary("A", bdr, APot(3))
        fa, fv = system.fields["A"], system.fields["V"]; G = gradient(system, fv, fa); M = plate_mass(system, fa, plate_attr)
    else:
        if NEUMANN:
            # B . n = B0 n_z on the box (as the A-V box), phi fixed at one vertex (the origin)
            system.add_boundary_load("PHI", bdr, MinusBn())
            fp = system.fields["PHI"]; v = mfem.Vector(); pin = []
            for i in range(pmesh.GetNV()):
                if np.allclose(pmesh.GetVertexArray(i), 0.0):
                    t = fp.fes.GetLocalTDofNumber(i)
                    if t >= 0: pin.append(t)
            system.essential_tdofs["PHI"] = np.array(pin, dtype=np.int32)
        else:
            system.add_essential_boundary("PHI", bdr, Phi())
        system.add_essential_interface("T")
        layer_attr = [r.attribute for r in model.regions if r.domain == "CUT_LAYER"]
        cut = system.add_cut("T", set(layer_attr), lambda x: np.abs(x[:, 2] - 1.0) < 1e-9)
        ft, fp = system.fields["T"], system.fields["PHI"]; G = gradient(system, fp, ft)
    out = []; t0 = time.perf_counter()
    for k, t in enumerate(times):
        Ramp.on = 1.0 if t > 0 else 0.0
        rep = system.step(t, transient_effects=k > 0, tolerance=1e-10)
        if etype.startswith("AVA3D_edge"):
            B = system.curl("A"); dB = B.ComputeL2Error(bz if t > 0 else zero3)
            e = mfem.Vector(fa.fes.GetTrueVSize()); G.Mult(system.u["V"] if False else system.v.get("V", system.u["V"]), e)
            # J = -sigma (dA/dt + grad V)
            e2 = mfem.Vector(fa.fes.GetTrueVSize()); G.Mult(system.u["V"], e2); e2 += system.v["A"]
            J = np.sqrt(qform(M, e2)) / rho
        else:
            h = mfem.Vector(ft.fes.GetTrueVSize()); G.Mult(system.u["PHI"], h); h *= -1.0; h += system.u["T"]
            Hgf = mfem.ParGridFunction(ft.fes); Hgf.SetFromTrueDofs(h)
            Bc = mfem.ScalarVectorProductCoefficient(mu0, mfem.VectorGridFunctionCoefficient(Hgf))
            # ||mu0 H - B0 e_z||: as a grid function difference
            Bgf = mfem.ParGridFunction(ft.fes); Bgf.Assign(Hgf); Bgf *= mu0
            dB = Bgf.ComputeL2Error(bz if t > 0 else zero3)
            J = system.curl("T").ComputeL2Error(zero3)
            if comm.rank == 0: print(f"    ring current (cut scalar) I = {cut.value:.6e} A", flush=True)
        out.append((dB, J))
        if comm.rank == 0:
            print(f"{etype:12s} t={t:.2f} {rep['solver']:42s} it={rep.get('iterations','-')!s:4s} ref={rep.get('refinements','-')} true={rep['true_residual']:.1e} "
                  f"||B-B0||={dB:.5e} ||J||={J:.5e}", flush=True)
    if comm.rank == 0: print(f"{etype}: {time.perf_counter()-t0:.2f}s, {rep['dofs']} dofs", flush=True)
    res[etype] = out
    if comm.rank == 0: print("transforms (alpha, mismatch):", system.transform_report, flush=True)
if comm.rank == 0:
    for k, t in enumerate(times[1:], 1):
        a, b = res[ETYPES[0]][k], res[ETYPES[1]][k]
        print(f"t={t:.2f}: reaction field rel diff {abs(a[0]-b[0])/a[0]:.2e}, eddy current rel diff {abs(a[1]-b[1])/a[1]:.2e}")
