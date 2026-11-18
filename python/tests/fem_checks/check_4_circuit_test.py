"""Circuit check: a square loop coil (STRANDED_COIL, VOLT + EMF scalar unknowns) in a box, T = (1, 0, 0) in per-element
coordinate systems following the loop.
1. Static, CURR = I0 on VOLT: B equal to the STRANDED_CONDUCTOR model with Js = N I0 / S T.
2. Transient, VOLT = V0 fixed from zero (no conductor): the discrete system is a lumped RL circuit, L = Psi / I0 from
   the static solution: I_n = (V0 dt + L I_{n-1}) / (R dt + L) (backward Euler), I = (VOLT - EMF) / R = reaction."""
import sys, types
import numpy as np
W = "/home/bitteal/pyTEC3D/build/wt-pymfem/python/src"
pkg = types.ModuleType("pytec3d"); pkg.__path__ = [W + "/pytec3d"]; sys.modules["pytec3d"] = pkg
from pytec3d.fem._mfem import MPI, mfem
from pytec3d.fem.model import Model
from pytec3d.fem.system import DofSystem
comm = MPI.COMM_WORLD
n, order = int(sys.argv[1]), int(sys.argv[2])
N, R, I0, V0 = 100.0, 2.0, 100.0, 50.0
PLATE = None   # "rho" of a conducting plate beside the coil (3.)
BAR = False    # 3.: a straight bar coil through the box (T divergence free: current conserved exactly)
def build(domain):
    pmesh = mfem.ParMesh(comm, mfem.Mesh.MakeCartesian3D(n, n, n, mfem.Element.HEXAHEDRON, 2.0, 2.0, 2.0))
    ne = pmesh.GetNE(); c = mfem.Vector(); cen = np.zeros((ne, 3))
    for e in range(ne): pmesh.GetElementCenter(e, c); cen[e] = c.GetDataArray()
    dx, dy = cen[:, 0] - 1, cen[:, 1] - 1
    ring = (np.maximum(abs(dx), abs(dy)) > 0.2) & (np.maximum(abs(dx), abs(dy)) < 0.6) & (abs(cen[:, 2] - 1) < 0.2)
    if BAR:
        ring = (abs(dx + 0.4) < 0.2) & (abs(dy) < 0.2)
    xbar = abs(dy) >= abs(dx)
    angle = np.where(xbar, np.where(dy < 0, 0.0, np.pi), np.where(dx > 0, np.pi / 2, -np.pi / 2))
    rot = np.zeros((ne, 3, 3)); rot[:, 0, 0] = np.cos(angle); rot[:, 1, 0] = np.sin(angle); rot[:, 0, 1] = -np.sin(angle); rot[:, 1, 1] = np.cos(angle); rot[:, 2, 2] = 1
    if BAR:   # local x along z
        rot[:] = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    vol = comm.allreduce(int(ring.sum())) * (2.0 / n) ** 3
    S = 0.4 * 0.4
    plate = (abs(dx - 0.4) < 0.2) & (abs(dy) < 0.6) & (abs(cen[:, 2] - 1) < 0.6) if PLATE else np.zeros(ne, bool)
    ids = {"TYPE": np.where(ring, 2, np.where(plate, 3, 1)), "MATERIAL": np.where(plate, 2, 1), "CONSTANT": np.ones(ne), "COORDINATE_SYSTEM": np.zeros(ne)}
    js = np.zeros((ne, 3)); js[ring, 0] = N * I0 / S       # local x: along the loop
    data = {"element_types": {"1": {"element_type": "AVA3D_edge", "option1": "NON_CONDUCTING", "option2": order},
                              "2": {"element_type": "AVA3D_edge", "option1": domain, "option2": order},
                              "3": {"element_type": "AVA3D_edge", "option1": "SOLID_CONDUCTOR", "option2": order}},
            "materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0, "rho": PLATE or 1.0}},
            "constants": {"1": {"turns": N, "resistance": R, "cross_section": S, "volume": vol, "symmetry": 1.0, "T": [1.0, 0.0, 0.0]}}}
    model = Model(pmesh, ids, data, element_loads={"Js": js}, element_rotations=rot)
    system = DofSystem(model)
    system.add_essential_boundary("A", list(range(1, pmesh.bdr_attributes.Max() + 1)))
    return pmesh, model, system
zero = mfem.VectorConstantCoefficient(mfem.Vector([0.0, 0.0, 0.0]))
# reference: the Js model
pm, model, ref = build("STRANDED_CONDUCTOR")
rr = ref.solve_static(tolerance=1e-12)
Bref = ref.curl("A")
b = ref.assemble_loads()["A"]
L_ungauged = comm.allreduce(float(b.GetDataArray() @ ref.u["A"].GetDataArray())) / I0 ** 2   # b . A: sees the gauge of A
L = Bref.ComputeL2Error(zero) ** 2 / (4e-7 * np.pi) / I0 ** 2                           # 2 W / I0^2: gauge invariant
# 1. static circuit, CURR = I0
pm2, model2, sysc = build("STRANDED_COIL")
volt, emf = sysc.scalar("VOLT", 1), sysc.scalar("EMF", 1)
volt.load = I0
r1 = sysc.solve_static(tolerance=1e-12)
B = sysc.curl("A")
d = mfem.ParGridFunction(B.ParFESpace()); d.Assign(B); d -= Bref
rel = d.ComputeL2Error(zero) / Bref.ComputeL2Error(zero)
if comm.rank == 0:
    print(f"n={n} order={order}: {r1['dofs']} dofs, scalars {[s.name for s in sysc.scalars]}")
    print(f"static: {r1['solver']}, it {r1['iterations']}, true {r1['true_residual']:.1e}; VOLT = {volt.value:.6f} (R I0 = {R*I0}), "
          f"EMF = {emf.value:.2e}; ||B - B_Js|| / ||B_Js|| = {rel:.2e}; L = {L:.6e} H (b.A / I0^2 = {L_ungauged:.6e})", flush=True)
# 2. transient RL, VOLT = V0 from zero
pm3, model3, syst = build("STRANDED_COIL")
v3, e3 = syst.scalar("VOLT", 1), syst.scalar("EMF", 1)
v3.fixed = V0
dt, I_prev, worst = 1e-4, 0.0, 0.0
for k in range(1, 8):
    rep = syst.step(k * dt, transient_effects=True, tolerance=1e-12)
    I_ex = (V0 * dt + L * I_prev) / (R * dt + L)
    I_h = (v3.value - e3.value) / R
    worst = max(worst, abs(I_h - I_ex) / abs(I_ex), abs(v3.reaction - I_ex) / abs(I_ex))
    if comm.rank == 0:
        print(f"  t={k*dt:.1e} {rep['solver'][:40]:40s} it={rep['iterations']} true={rep['true_residual']:.1e}  I=(VOLT-EMF)/R={I_h:.8f} "
              f"reaction={v3.reaction:.8f} RL={I_ex:.8f}", flush=True)
    I_prev = I_ex
if comm.rank == 0: print(f"transient RL: worst relative deviation {worst:.2e}")

# 3. bar coil + conducting plate: the bordered system with eddy currents, Krylov vs MUMPS
PLATE, BAR = 1e-7, True
res = {}
for solver in ("auto", "mumps", "gmres"):
    pm4, model4, s4 = build("STRANDED_COIL")
    v4, e4 = s4.scalar("VOLT", 1), s4.scalar("EMF", 1)
    v4.fixed = V0
    out = []
    for k in range(1, 6):
        rep = s4.step(k * dt, transient_effects=True, tolerance=1e-12, solver=solver)
        out.append((v4.value - e4.value) / R)
    res[solver] = np.array(out)
    if comm.rank == 0:
        print(f"plate, {solver:5s}: {rep['solver'][:50]:50s} it={rep['iterations']} true={rep['true_residual']:.1e} "
              f"I = {np.array2string(res[solver], precision=8)}", flush=True)
if comm.rank == 0:
    print(f"plate: |I_auto - I_mumps| / |I| = {np.max(abs(res["auto"] - res["mumps"]) / abs(res["mumps"])):.2e}, gmres {np.max(abs(res["gmres"] - res["mumps"]) / abs(res["mumps"])):.2e}"
          )
