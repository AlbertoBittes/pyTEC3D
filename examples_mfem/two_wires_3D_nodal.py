"""two_wires_3D_nodal on the MFEM solver: the large case of the Krylov MOR study (benchmarks suites/krylov_mor), the
cube |x|, |y|, |z| <= 0.5 with an active bar (Js along z) and a passive bar (rho = 2e-6), AVA3D_nodal_timint, HEX8
meshes of 26 k / 1 M / 2.27 M unknowns; backward Euler from rest, dt -10 % and Js +10 % per step (no reuse of a
factorization: the old solver refactorizes MUMPS at every step). Compared with the fields of the old C++ solver
(workspace/krylov_mor/runs/scaling/<size>/np<N>/fom_variable/fields.npz), with the time per phase.

The model as the old macro (suites/krylov_mor/common/two_wires_case.py):

  1. the VTU converted to the model files, read;
  2. A = 0 on x = +-0.5, y = +-0.5; A_x = A_y = 0 on z = +-0.5; V = 0 on the end faces of the passive bar;
  3. per step Js on the active bar, one backward Euler step.

Run (from the repository): mpiexec -n 16 python examples_mfem/two_wires_3D_nodal.py [small|1M|2M] [steps] [ref np]
[auto|mumps]  (mumps: MUMPS LDL^T on the free DOFs, MUMPS default settings, the analysis reused;
MUMPS_PRINT=2 for MUMPS's statistics)
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bench as bench                                                      # noqa: E402
from pytec3d.fem import convert, vtu                                        # noqa: E402
from pytec3d.fem import selection as sel                                    # noqa: E402
from pytec3d.fem.model import Model                                         # noqa: E402
from pytec3d.fem.system import DofSystem                                    # noqa: E402

comm = bench.comm
SIZE = sys.argv[1] if len(sys.argv) > 1 else "small"
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 10
REF_NP = sys.argv[3] if len(sys.argv) > 3 else "16"
SOLVER = sys.argv[4] if len(sys.argv) > 4 else "auto"      # "mumps": the old solver's direct solve (free DOFs only)
ACTIVE, PASSIVE, TOL = 2, 3, 1e-6
SUITE = os.path.join(bench.BENCH, "suites", "krylov_mor", "cases", "two_wires_3D_nodal", "models", "pytec3d")
REF = os.environ.get("REF_DIR") or os.path.join(bench.BENCH, "workspace", "krylov_mor", "runs", "scaling", SIZE,
                                                f"np{REF_NP}", "fom_variable")
# another model data (e.g. a nonlinear variant: MODEL_DATA=.../model_data_iron.json), its own model files
DATA = os.environ.get("MODEL_DATA") or os.path.join(SUITE, "model_data.json")
TAG = "" if "MODEL_DATA" not in os.environ else "_" + os.path.splitext(os.path.basename(DATA))[0]
clock = {}


def tick(name, t0):
    comm.Barrier()
    clock[name] = clock.get(name, 0.0) + time.perf_counter() - t0
    return time.perf_counter()


# ---- 1. the model ------------------------------------------------------------------------------------------------------
t = time.perf_counter()
stem = os.path.join(bench.WORK, f"two_wires_3D_nodal_{SIZE}{TAG}", "model")
data = json.load(open(DATA))
grid = None
if comm.rank == 0:
    grid = vtu.read(os.path.join(SUITE, f"two_wires_3D_nodal_{SIZE}.vtu"))
    if not os.path.exists(stem + ".mesh"):
        convert.to_mfem(grid, data, stem)
t = tick("convert (once)", t)
model = Model.read(stem + ".mesh", comm=comm)
t = tick("read + distribute", t)

# ---- 2. boundary conditions -------------------------------------------------------------------------------------------
sel.select_pos(model, 0, (0.5 - TOL, 0.5 + TOL))
sel.select_pos(model, 0, (-0.5 - TOL, -0.5 + TOL), mode="a")
sel.select_pos(model, 1, (0.5 - TOL, 0.5 + TOL), mode="a")
sel.select_pos(model, 1, (-0.5 - TOL, -0.5 + TOL), mode="a")
sel.set_boundary_condition(model, "A", 0.0)                       # all the components
sel.select_pos(model, 2, (0.5 - TOL, 0.5 + TOL))
sel.select_pos(model, 2, (-0.5 - TOL, -0.5 + TOL), mode="a")
sel.set_boundary_condition(model, "A", 0.0, component=0)
sel.set_boundary_condition(model, "A", 0.0, component=1)
for z in (-0.5, 0.5):
    sel.select(model, "MATERIAL", PASSIVE, location="elem")
    sel.nsle(model)
    sel.select_pos(model, 2, (z - TOL, z + TOL), mode="r")
    sel.set_boundary_condition(model, "V", 0.0)
t = tick("selections + BCs", t)
system = DofSystem(model)
system.mumps_print_level = int(os.environ.get("MUMPS_PRINT", "0"))
system.mumps_ordering = os.environ.get("MUMPS_ORDERING", system.mumps_ordering)
system.law_fused = os.environ.get("LAW_FUSED", "1") != "0"
system.newton_residual_reference = os.environ.get("NEWTON_REFERENCE", system.newton_residual_reference)
if os.environ.get("LAW_ORDER"):
    system.law_quadrature_order = int(os.environ["LAW_ORDER"])
t = tick("DofSystem", t)

# ---- 3. the time history -----------------------------------------------------------------------------------------------
k = np.arange(STEPS)
dts = 1e-3 * 0.9 ** k
times, js = np.cumsum(dts), 1e6 * 1.1 ** k
ref = np.load(os.path.join(REF, "fields.npz")) if comm.rank == 0 and os.path.exists(os.path.join(REF, "fields.npz")) else None
old_steps = json.load(open(os.path.join(REF, "steps.json")))["steps"] if comm.rank == 0 and ref is not None else None
match = None
worst = {}
record = []
for i in range(STEPS):
    t = time.perf_counter()
    sel.select(model, "MATERIAL", ACTIVE, location="elem")
    sel.set_load(model, "Js", js[i], component=2)
    rep = system.step(float(times[i]), transient_effects=True, theta=1.0, tolerance=1e-10, solver=SOLVER)
    t_step = time.perf_counter() - t
    t = tick("steps", t)
    # fields: A at the nodes (all), B and Jt element means
    sel.select_all(model, "node")
    A = sel.get_selection_values(system, "A", None, "node")
    X = model.topology.node_coordinates
    sel.select_all(model, "elem")
    B, Jt = sel.get_selection_values(system, "B", None, "elem"), sel.get_selection_values(system, "Jt", None, "elem")
    t = tick("fields", t)
    parts = comm.gather((X, A, model.element_numbers, B, Jt), root=0)
    if comm.rank:
        continue
    X = np.concatenate([p[0] for p in parts]); A = np.concatenate([p[1] for p in parts])
    num = np.concatenate([p[2] for p in parts])
    Bg, Jg = np.zeros((len(grid.types), 3)), np.zeros((len(grid.types), 3))
    Bg[num] = np.concatenate([p[3] for p in parts]); Jg[num] = np.concatenate([p[4] for p in parts])
    line = (f"step {i + 1} t={times[i]:.4f} dt={dts[i]:.2e} {rep['solver'][:34]:34s} it={rep['iterations']} "
            f"true={rep['true_residual']:.0e} wall {t_step:6.2f} s"
            + (f" newton {rep.get('newton_iterations', len(rep['newton']))}" if "newton" in rep else "")
            + (f" (R evals {rep['residual_evaluations']})" if "residual_evaluations" in rep else ""))
    if SOLVER == "mumps" and system.mumps_stats:
        m = system.mumps_stats
        line += (f" [MUMPS N={m['unknowns']} RAP {m['rap']:.2f} s analysis+factorization {m['factorization']:.2f} s"
                 f"{' (analysis reused)' if m['reused_analysis'] else ''}]")
    if ref is not None and f"A_{i}" in ref.files:
        if match is None:   # the old points (VTU order) among the new nodes, by coordinates (vectorised)
            q = lambda p: np.round(np.asarray(p, float) * 1e7).astype(np.int64)
            keys, inv = np.unique(np.concatenate([q(grid.points), q(X)]), axis=0, return_inverse=True)
            inv = inv.reshape(-1)
            where = np.full(len(keys), -1)
            where[inv[len(grid.points):]] = np.arange(len(X))
            match = where[inv[: len(grid.points)]]
        eA = bench.rel(A[match], ref[f"A_{i}"])
        eB, eJ = bench.rel(Bg, ref[f"B_{i}"]), bench.rel(Jg, ref[f"Jt_{i}"])
        for name, e in (("A", eA), ("B", eB), ("Jt", eJ)):
            worst[name] = max(worst.get(name, 0.0), e)
        line += f" (old {old_steps[i]['wall']:6.2f} s) | A {eA:.1e} B {eB:.1e} Jt {eJ:.1e}"
    prev = getattr(system, "_profile_prev", {})
    phases = {k: v - prev.get(k, 0.0) for k, v in getattr(system, "law_profile", {}).items()}
    system._profile_prev = dict(getattr(system, "law_profile", {}))
    record.append({"step": i + 1, "wall": t_step, "newton": rep.get("newton_iterations", len(rep.get("newton", []))) or None, "phases": phases})
    if os.environ.get("LAW_PROFILE") and phases:
        line += " | " + ", ".join(f"{k} {v:.2f}" for k, v in phases.items())
    print(line, flush=True)
if comm.rank == 0:
    print(f"two_wires_3D_nodal {SIZE}: {rep['dofs']} DOFs, {len(grid.types)} elements, {comm.size} ranks; "
          f"worst vs old solver {', '.join(f'{k} {v:.1e}' for k, v in worst.items())}")
    print("time per phase: " + ", ".join(f"{k} {v:.1f} s" for k, v in clock.items()))
    if os.environ.get("OUT_JSON"):
        json.dump({"clock": clock, "steps": record, "worst": worst, "ranks": comm.size}, open(os.environ["OUT_JSON"], "w"),
                  indent=1)
    if getattr(system, "law_profile", None):
        print("law assembly (rank 0): " + ", ".join(f"{k} {v:.2f} s" for k, v in system.law_profile.items()))
