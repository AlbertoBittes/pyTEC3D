"""Phase 1 check: magnetostatics from the element library (AVA3D_edge) vs a hand-built MFEM reference (eps-regularized, MUMPS)."""
import sys, types, time
import numpy as np
W = "/home/bitteal/pyTEC3D/build/wt-pymfem/python/src"
pkg = types.ModuleType("pytec3d"); pkg.__path__ = [W + "/pytec3d"]; sys.modules["pytec3d"] = pkg   # skip the VTK-based __init__
from pytec3d.fem._mfem import MPI, mfem
from pytec3d.fem.model import Model
from pytec3d.fem.system import DofSystem
import pt3d_ext
comm = MPI.COMM_WORLD
n = int(sys.argv[1]) if len(sys.argv) > 1 else 8
J0, mu0 = 1e6, 4e-7 * np.pi
for order in (1, 2):
    serial = mfem.Mesh.MakeCartesian3D(n, n, n, mfem.Element.HEXAHEDRON, 2.0, 2.0, 2.0)
    serial.Transform(lambda x: x - 1.0) if False else None
    pmesh = mfem.ParMesh(comm, serial)
    # element ids: the bar |x - 1| < 0.3, |y - 1| < 0.3 is the stranded conductor (TYPE 2)
    ne = pmesh.GetNE()
    centers = np.array([pmesh.GetElementCenterArray(e) for e in range(ne)]) if hasattr(pmesh, "GetElementCenterArray") else None
    if centers is None:
        c = mfem.Vector(); centers = []
        for e in range(ne):
            pmesh.GetElementCenter(e, c); centers.append(c.GetDataArray().copy())
        centers = np.array(centers)
    coil = (np.abs(centers[:, 0] - 1) < 0.3) & (np.abs(centers[:, 1] - 1) < 0.3)
    ids = {"TYPE": np.where(coil, 2, 1), "MATERIAL": np.ones(ne), "CONSTANT": np.ones(ne), "COORDINATE_SYSTEM": np.zeros(ne)}
    js = np.zeros((ne, 3)); js[coil, 2] = J0
    data = {"element_types": {"1": {"element_type": "AVA3D_edge", "option1": "NON_CONDUCTING", "option2": order},
                              "2": {"element_type": "AVA3D_edge", "option1": "STRANDED_CONDUCTOR", "option2": order}},
            "materials": {"1": {"mur": 1.0}}, "constants": {"1": {}}}
    t0 = time.perf_counter()
    model = Model(pmesh, ids, data, element_loads={"Js": js})
    system = DofSystem(model)
    system.add_essential_boundary("A", list(range(1, pmesh.bdr_attributes.Max() + 1)))
    report = system.solve_static(tolerance=1e-12)
    B = system.curl("A")
    t1 = time.perf_counter()

    # Reference: curl curl / mu0 + eps mass, Js as a piecewise vector coefficient, MUMPS
    f = system.fields["A"]
    a = mfem.ParBilinearForm(f.fes)
    nu = mfem.ConstantCoefficient(1 / mu0); eps = mfem.ConstantCoefficient(1e-8 / mu0)
    a.AddDomainIntegrator(mfem.CurlCurlIntegrator(nu)); a.AddDomainIntegrator(mfem.VectorFEMassIntegrator(eps)); a.Assemble(); a.Finalize()
    l2 = mfem.L2_FECollection(0, 3); l2s = mfem.ParFiniteElementSpace(pmesh, l2, 3, mfem.Ordering.byVDIM)
    jg = mfem.ParGridFunction(l2s); jg.GetDataArray()[:] = js.reshape(-1); jc = mfem.VectorGridFunctionCoefficient(jg)
    b = mfem.ParLinearForm(f.fes); b.AddDomainIntegrator(mfem.VectorFEDomainLFIntegrator(jc)); b.Assemble()
    ess = mfem.intArray(); bdr = mfem.intArray([1] * pmesh.bdr_attributes.Max()); f.fes.GetEssentialTrueDofs(bdr, ess)
    x = mfem.ParGridFunction(f.fes); x.Assign(0.0)
    A_, X, Bv = mfem.HypreParMatrix(), mfem.Vector(), mfem.Vector()
    a.FormLinearSystem(ess, x, b, A_, X, Bv)
    s = pt3d_ext.mumps_solver(A_, symmetric=True); s.Mult(Bv, X); a.RecoverFEMSolution(X, b, x)
    rt = B.ParFESpace(); op = mfem.ParDiscreteLinearOperator(f.fes, rt); op.AddDomainInterpolator(mfem.CurlInterpolator()); op.Assemble(); op.Finalize()
    Bref = mfem.ParGridFunction(rt); op.Mult(x, Bref)
    zero = mfem.VectorConstantCoefficient(mfem.Vector([0.0, 0.0, 0.0]))
    nB = Bref.ComputeL2Error(zero)
    d = mfem.ParGridFunction(rt); d.Assign(B); d -= Bref
    rel = d.ComputeL2Error(zero) / nB
    # B at the bar side (Ampere): |B| ~ mu0 I / (perimeter) order of magnitude
    if comm.rank == 0:
        print(f"order {order}: {report['dofs']} dofs, AMS-CG {report['iterations']} it (res {report['true_residual']:.1e}), "
              f"{t1 - t0:.2f}s; ||B|| = {nB:.4e}; ||B - B_ref|| / ||B_ref|| = {rel:.2e}", flush=True)
