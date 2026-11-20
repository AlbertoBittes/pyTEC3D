"""2D circuit-coupled conductor (AVA2D_nodal, CIRCUIT_COUPLED_CONDUCTOR: V a scalar per conductor, AMPS its load).
Static: V = R I = I rho L / area, B equal to the STRANDED_CONDUCTOR model with Js = I / area. Planar and axisymmetric
(L = 2 pi r t: R = rho integral(1 / (2 pi r t)) ... compared with the Js model only). Transient: total current kept
(the scalar equation) while the current density redistributes (skin effect)."""
import sys, types
import numpy as np
W = "/home/bitteal/pyTEC3D/build/wt-pymfem/python/src"
pkg = types.ModuleType("pytec3d"); pkg.__path__ = [W + "/pytec3d"]; sys.modules["pytec3d"] = pkg
from pytec3d.fem._mfem import MPI, mfem
from pytec3d.fem.model import Model
from pytec3d.fem.system import DofSystem
comm = MPI.COMM_WORLD
n, order = int(sys.argv[1]), int(sys.argv[2])
I, rho, t_ = 1000.0, 1e-6, 0.3
def build(domain, axi):
    serial = mfem.Mesh.MakeCartesian2D(n, n, mfem.Element.QUADRILATERAL, True, 2.0, 2.0)
    pm = mfem.ParMesh(comm, serial)
    if axi:
        pm.EnsureNodes(); nodes = pm.GetNodes(); d = nodes.GetDataArray(); nd = nodes.FESpace().GetNDofs()
        if nodes.FESpace().GetOrdering() == mfem.Ordering.byNODES: d[:nd] += 0.5
        else: d[0::2] += 0.5
    ne = pm.GetNE(); c = mfem.Vector(); cen = np.zeros((ne, 2))
    for e in range(ne): pm.GetElementCenter(e, c); cen[e] = c.GetDataArray()
    x0 = 1.5 if axi else 1.0
    bar = (np.abs(cen[:, 0] - x0) < 0.2) & (np.abs(cen[:, 1] - 1) < 0.2)
    area = comm.allreduce(int(bar.sum())) * (2.0 / n) ** 2
    ids = {"TYPE": np.where(bar, 2, 1), "MATERIAL": np.where(bar, 2, 1), "CONSTANT": np.ones(ne), "COORDINATE_SYSTEM": np.zeros(ne)}
    js = np.zeros((ne, 3)); js[bar, 2] = I / area
    et = {"element_type": "AVA2D_nodal", "order": order, "axisymmetric": int(axi)}
    data = {"element_types": {"1": {**et, "domain": "NON_CONDUCTING"}, "2": {**et, "domain": domain}},
            "materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0, "rho": rho}}, "constants": {"1": {"thickness": t_}}}
    model = Model(pm, ids, data, element_loads={"Js": js})
    system = DofSystem(model)
    system.add_essential_boundary("A", list(range(1, pm.bdr_attributes.Max() + 1)))
    return pm, model, system, area, bar, cen
for axi in (False, True):
    pm, model, ref, area, bar, cen = build("STRANDED_CONDUCTOR", axi)
    ref.solve_static(tolerance=1e-12)
    pm2, model2, cc, *_ = build("CIRCUIT_COUPLED_CONDUCTOR", axi)
    V = cc.scalar("V", 1)
    V.load = I
    rep = cc.solve_static(tolerance=1e-12)
    zero = mfem.ConstantCoefficient(0.0)
    d = mfem.ParGridFunction(ref.solution["A"].ParFESpace()); d.Assign(cc.solution["A"]); d -= ref.solution["A"]
    rel = d.ComputeL2Error(zero) / ref.solution["A"].ComputeL2Error(zero)
    if axi:  # R = rho / (t int 1/(2 pi r) dA)^... : conductance G = int (1 / (rho 2 pi r t)) dA over the bar (parallel fibres)
        r = cen[bar, 0]; Gl = comm.allreduce(float(np.sum((2.0 / n) ** 2 / (rho * 2 * np.pi * r * t_))))
        R_ex = 1.0 / Gl   # midpoint rule: approximate
    else:
        R_ex = rho * t_ / area
    if comm.rank == 0:
        print(f"{'axi' if axi else 'planar'} order {order}: {rep['solver']}, it {rep['iterations']}, true {rep['true_residual']:.1e}; "
              f"V = {V.value:.8e}, R I = {R_ex * I:.8e} (rel {abs(V.value - R_ex * I) / (R_ex * I):.1e}); "
              f"||A - A_Js|| / ||A_Js|| = {rel:.2e}", flush=True)
    # transient: the current switched on at t = 0 (V free, AMPS = I): total current kept, J redistributes
    pm3, model3, tr, *_ = build("CIRCUIT_COUPLED_CONDUCTOR", axi)
    Vt = tr.scalar("V", 1); Vt.load = I
    for k in range(1, 4):
        r3 = tr.step(k * 1e-3, transient_effects=True, tolerance=1e-12)
        if comm.rank == 0:
            print(f"   t={k*1e-3:.0e} {r3['solver'][:46]:46s} it={r3['iterations']} true={r3['true_residual']:.1e} V = {Vt.value:.6e} "
                  f"(R I = {R_ex * I:.6e})", flush=True)
