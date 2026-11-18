"""2D cross-formulation check: a conducting bar in a uniform in-plane field B0 e_x switched on at t = 0.
AVA2D_nodal (A_z = B0 (y - 1) on the box) vs TPHI2D_edge (B . n = B0 n_x on the box, phi fixed at a vertex, n x T = 0 on
the bar surface); planar (thickness 0.3). Compared: ||B - B0|| and ||J|| per step."""
import sys, types
import numpy as np
W = "/home/bitteal/pyTEC3D/build/wt-pymfem/python/src"
pkg = types.ModuleType("pytec3d"); pkg.__path__ = [W + "/pytec3d"]; sys.modules["pytec3d"] = pkg
from pytec3d.fem._mfem import MPI, mfem
from pytec3d.fem.model import Model
from pytec3d.fem.system import DofSystem
comm = MPI.COMM_WORLD
n, order = int(sys.argv[1]), int(sys.argv[2])
mu0, B0, rho, t_ = 4e-7 * np.pi, 1.0, 1e-6, 0.3
times = [0.0, 0.01, 0.02, 0.03, 0.05, 0.08]
class Ramp: on = 0.0
class Az(mfem.PyCoefficient):
    def EvalValue(self, x): return Ramp.on * B0 * (x[1] - 1.0)   # zero mean on the bar: no net current drive
class MinusBn(mfem.PyCoefficient):
    def EvalValue(self, x): return -Ramp.on * B0 if x[0] > 1.999 else (Ramp.on * B0 if x[0] < 1e-3 else 0.0)
def build(etype):
    pm = mfem.ParMesh(comm, mfem.Mesh.MakeCartesian2D(n, n, mfem.Element.QUADRILATERAL, True, 2.0, 2.0))
    ne = pm.GetNE(); c = mfem.Vector(); cen = np.zeros((ne, 2))
    for e in range(ne): pm.GetElementCenter(e, c); cen[e] = c.GetDataArray()
    bar = (np.abs(cen[:, 0] - 1) < 0.4) & (np.abs(cen[:, 1] - 1) < 0.4)
    ids = {"TYPE": np.where(bar, 2, 1), "MATERIAL": np.where(bar, 2, 1), "CONSTANT": np.ones(ne), "COORDINATE_SYSTEM": np.zeros(ne)}
    et = {"element_type": etype, "option2": order}
    data = {"element_types": {"1": {**et, "option1": "NON_CONDUCTING"}, "2": {**et, "option1": "SOLID_CONDUCTOR"}},
            "materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0, "rho": rho}}, "constants": {"1": {"thickness": t_}}}
    model = Model(pm, ids, data, element_loads={"Js": np.zeros((ne, 3))})
    return pm, model, DofSystem(model)
def h1_mass(system, f, attrs):
    one = mfem.ConstantCoefficient(1.0); form = mfem.ParBilinearForm(f.fes); mk = system.model.marker(attrs)
    form.AddDomainIntegrator(mfem.MassIntegrator(one), mk); form.Assemble(); form.Finalize(); system.keep += [one, form, mk]; return form.ParallelAssemble()
def qform(M, x):
    y = mfem.Vector(x.Size()); M.Mult(x, y); return comm.allreduce(float(x.GetDataArray() @ y.GetDataArray()))
def grad_op(system, h1, nd):
    g = mfem.ParDiscreteLinearOperator(h1.fes, nd.fes); g.AddDomainInterpolator(mfem.GradientInterpolator()); g.Assemble(); g.Finalize()
    system.keep.append(g); return g.ParallelAssemble()
res = {}
for etype in ("AVA2D_nodal", "TPHI2D_edge"):
    pm, model, system = build(etype)
    bdr = list(range(1, pm.bdr_attributes.Max() + 1))
    bar_attr = [r.attribute for r in model.regions if r.domain == "SOLID_CONDUCTOR"][0]
    if etype == "AVA2D_nodal":
        system.add_essential_boundary("A", bdr, Az())
        fa = system.fields["A"]; Mbar = h1_mass(system, fa, {bar_attr})
        ndc = mfem.ND_FECollection(order, 2); nds = mfem.ParFiniteElementSpace(pm, ndc)
        class _F: pass
        nd = _F(); nd.fes = nds; G = grad_op(system, fa, nd)
    else:
        system.add_boundary_load("PHI", bdr, MinusBn()); system.add_essential_interface("T")
        fp, ft = system.fields["PHI"], system.fields["T"]; pin = []
        for i in range(pm.GetNV()):
            if np.allclose(pm.GetVertexArray(i), 0.0):
                k = fp.fes.GetLocalTDofNumber(i)
                if k >= 0: pin.append(k)
        system.essential_tdofs["PHI"] = np.array(pin, dtype=np.int32); G = grad_op(system, fp, ft)
    out = []
    for k, t in enumerate(times):
        Ramp.on = 1.0 if t > 0 else 0.0
        rep = system.step(t, transient_effects=k > 0, tolerance=1e-10)
        if etype == "AVA2D_nodal":
            g = mfem.Vector(nds.GetTrueVSize()); G.Mult(system.u["A"], g); gf = mfem.ParGridFunction(nds); gf.SetFromTrueDofs(g)
            dB = gf.ComputeL2Error(mfem.VectorConstantCoefficient(mfem.Vector([0.0, B0 * Ramp.on])))   # |grad A - (0, B0)| = |B - B0 e_x|
            J = np.sqrt(qform(Mbar, system.v["A"])) / rho
        else:
            h = mfem.Vector(ft.fes.GetTrueVSize()); G.Mult(system.u["PHI"], h); h *= -1.0; h += system.u["T"]
            gf = mfem.ParGridFunction(ft.fes); gf.SetFromTrueDofs(h); gf *= mu0
            dB = gf.ComputeL2Error(mfem.VectorConstantCoefficient(mfem.Vector([B0 * Ramp.on, 0.0])))
            J = system.curl("T").ComputeL2Error(mfem.ConstantCoefficient(0.0))
        out.append((dB, J))
        if comm.rank == 0:
            print(f"{etype:12s} t={t:.2f} {rep['solver'][:48]:48s} it={rep.get('iterations')} ref={rep.get('refinements')} true={rep['true_residual']:.1e} ||B-B0||={dB:.5e} ||J||={J:.5e}", flush=True)
    res[etype] = out
if comm.rank == 0:
    for k, t in enumerate(times[1:], 1):
        a, b = res["AVA2D_nodal"][k], res["TPHI2D_edge"][k]
        print(f"t={t:.2f}: reaction field rel diff {abs(a[0]-b[0])/a[0]:.2e}, eddy current rel diff {abs(a[1]-b[1])/a[1]:.2e}")
