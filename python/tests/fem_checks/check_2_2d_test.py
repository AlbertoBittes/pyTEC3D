"""2D checks: AVA2D_nodal planar / axisymmetric with exact solutions; Js source vs a hand-built reference."""
import sys, types
import numpy as np
W = "/home/bitteal/pyTEC3D/build/wt-pymfem/python/src"
pkg = types.ModuleType("pytec3d"); pkg.__path__ = [W + "/pytec3d"]; sys.modules["pytec3d"] = pkg
from pytec3d.fem._mfem import MPI, mfem
from pytec3d.fem.model import Model
from pytec3d.fem.system import DofSystem
comm = MPI.COMM_WORLD
mu0 = 4e-7 * np.pi

class Exact(mfem.PyCoefficient):
    def __init__(self, f): mfem.PyCoefficient.__init__(self); self.f = f
    def EvalValue(self, x): return self.f(x)

def mesh2d(n, r0):
    serial = mfem.Mesh.MakeCartesian2D(n, n, mfem.Element.QUADRILATERAL, True, 1.0, 1.0)
    pm = mfem.ParMesh(comm, serial); pm.EnsureNodes()
    nodes = pm.GetNodes(); d = nodes.GetDataArray(); nd = nodes.FESpace().GetNDofs()
    if nodes.FESpace().GetOrdering() == mfem.Ordering.byNODES: d[:nd] += r0
    else: d[0::2] += r0
    return pm

def run(n, order, axi, exact, js=None, thickness=1.0, mur=1.0):
    pm = mesh2d(n, 0.5)
    ne = pm.GetNE(); c = mfem.Vector(); cen = np.zeros((ne, 2))
    for e in range(ne): pm.GetElementCenter(e, c); cen[e] = c.GetDataArray()
    coil = (np.abs(cen[:, 0] - 1.0) < 0.2) & (np.abs(cen[:, 1] - 0.5) < 0.2) if js else np.zeros(ne, bool)
    ids = {"TYPE": np.where(coil, 2, 1), "MATERIAL": np.ones(ne), "CONSTANT": np.ones(ne), "COORDINATE_SYSTEM": np.zeros(ne)}
    J = np.zeros((ne, 3)); J[coil, 2] = js or 0.0
    et = {"element_type": "AVA2D_nodal", "order": order, "axisymmetric": int(axi)}
    data = {"element_types": {"1": {**et, "domain": "NON_CONDUCTING"}, "2": {**et, "domain": "STRANDED_CONDUCTOR"}},
            "materials": {"1": {"mur": mur}}, "constants": {"1": {"thickness": thickness}}}
    model = Model(pm, ids, data, element_loads={"Js": J})
    system = DofSystem(model)
    bc = Exact(exact) if exact else None
    system.add_essential_boundary("A", list(range(1, pm.bdr_attributes.Max() + 1)), bc)
    rep = system.solve_static(tolerance=1e-12)
    return pm, model, system, rep, coil, J, bc

for axi, name, f in ((False, "planar x+2y", lambda x: x[0] + 2 * x[1]), (True, "axi r", lambda x: x[0]), (True, "axi r z", lambda x: x[0] * x[1])):
    for order in (1, 2):
        pm, model, system, rep, *_ , bc = run(8, order, axi, f, thickness=0.3)
        err = system.solution["A"].ComputeL2Error(bc)
        if comm.rank == 0: print(f"{name:12s} order {order}: {rep['solver']}, it {rep['iterations']}, L2 error {err:.2e}", flush=True)

# source: reference by hand (axisymmetric: weights 2 pi t r; curl curl in the A_theta form)
for axi in (False, True):
    t = 0.3
    pm, model, system, rep, coil, J, _ = run(12, 2, axi, None, js=1e6, thickness=t, mur=2.0)
    f = system.fields["A"]; fes = f.fes
    nu = 1 / (2.0 * mu0)
    pm.EnsureNodes(); rc = mfem.GridFunctionCoefficient(pm.GetNodes(), 1)
    L = 2 * np.pi * t if axi else t
    a = mfem.ParBilinearForm(fes)
    if axi:
        # nu int [ (dA/dz)^2 + (dA/dr + A/r)^2 ] 2 pi t r   (expanded by hand)
        w = mfem.ProductCoefficient(nu * L, rc)
        a.AddDomainIntegrator(mfem.DiffusionIntegrator(w))
        c1 = mfem.VectorConstantCoefficient(mfem.Vector([nu * L, 0.0]))
        a.AddDomainIntegrator(mfem.MixedDirectionalDerivativeIntegrator(c1))
        a.AddDomainIntegrator(mfem.TransposeIntegrator(mfem.MixedDirectionalDerivativeIntegrator(c1)))
        rinv = mfem.PowerCoefficient(rc, -1.0); w2 = mfem.ProductCoefficient(nu * L, rinv)
        a.AddDomainIntegrator(mfem.MassIntegrator(w2))
    else:
        nuc = mfem.ConstantCoefficient(nu * L); a.AddDomainIntegrator(mfem.DiffusionIntegrator(nuc))
    a.Assemble(); a.Finalize()
    l2 = mfem.L2_FECollection(0, 2); l2s = mfem.ParFiniteElementSpace(pm, l2)
    jg = mfem.ParGridFunction(l2s); jg.GetDataArray()[:] = J[:, 2] * L
    jc = mfem.GridFunctionCoefficient(jg)
    jw = mfem.ProductCoefficient(jc, rc) if axi else jc
    b = mfem.ParLinearForm(fes); b.AddDomainIntegrator(mfem.DomainLFIntegrator(jw)); b.Assemble()
    ess = mfem.intArray(); f.fes.GetEssentialTrueDofs(mfem.intArray([1] * pm.bdr_attributes.Max()), ess)
    x = mfem.ParGridFunction(fes); x.Assign(0.0)
    A_, X, B = mfem.HypreParMatrix(), mfem.Vector(), mfem.Vector()
    a.FormLinearSystem(ess, x, b, A_, X, B)
    amg = mfem.HypreBoomerAMG(A_); amg.SetPrintLevel(0)
    cg = mfem.CGSolver(comm); cg.SetRelTol(1e-13); cg.SetMaxIter(500); cg.SetPreconditioner(amg); cg.SetOperator(A_); cg.Mult(B, X)
    a.RecoverFEMSolution(X, b, x)
    zero = mfem.ConstantCoefficient(0.0)
    d = mfem.ParGridFunction(fes); d.Assign(system.solution["A"]); d -= x
    rel = d.ComputeL2Error(zero) / x.ComputeL2Error(zero)
    if comm.rank == 0: print(f"Js source {'axi' if axi else 'planar'}: ||A|| = {x.ComputeL2Error(zero):.4e}, rel diff vs hand-built {rel:.2e}", flush=True)
    else: x.ComputeL2Error(zero)
