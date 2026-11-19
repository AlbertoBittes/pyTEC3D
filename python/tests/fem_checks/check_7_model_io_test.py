"""Model files: a model set up with the selections (A = 0 on the external nodes, the coil circuit driven by CURR,
then by a fixed VOLT; MATERIAL changed by set_attribute) written (Model.write: serial MFEM mesh + grid functions +
model data JSON) and read back (Model.read), possibly on another number of ranks: the same solution.

Run: mpiexec -n 2 python check_7_model_io_test.py write <dir>; mpiexec -n 3 python check_7_model_io_test.py read <dir>
(write: solves the original model and keeps its results in <dir>/ref.json; read: solves the read model, compares)."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "/home/bitteal/pyTEC3D/build/wt-pymfem/examples_mfem")
import _bench as bench                                                      # noqa: E402
from pytec3d.fem import selection as sel                                    # noqa: E402
from pytec3d.fem.model import Model                                         # noqa: E402
from pytec3d.fem.system import DofSystem                                    # noqa: E402

comm = bench.comm
mode, d = sys.argv[1], sys.argv[2]
say = (lambda *a: print(*a, flush=True)) if comm.rank == 0 else (lambda *a: None)


def run(model):
    system = DofSystem(model)
    out = []
    for t in (0.01, 0.02):
        rep = system.step(t, tolerance=1e-12)
        sel.select(model, "TYPE", 106, location="elem")   # the coil (the passive ring is MATERIAL 2 too here)
        sel.nsle(model)
        v = sel.get_selection_values(system, "VOLT")
        v = v[~np.isnan(v)]
        volt = max(comm.allgather(float(v[0]) if len(v) else -1e300))
        sel.select_all(model, "elem")
        b = sel.get_selection_values(system, "B", None, "elem")
        nb = sum(comm.allgather(float((b ** 2).sum())))
        out.append([volt, nb, rep["dofs"]])
        sel.select(model, "TYPE", 106, location="elem")
        sel.nsle(model)
        sel.set_boundary_condition(model, "VOLT", 3000.0)   # the second step: VOLT fixed
    return out


def components(model):
    """Global counts: the coil, the rim edges, coil + MATERIAL 3 (cmsel 'a' on a selection)."""
    out = []
    sel.cmsel(model, "coil", "elem")
    out.append(int(sel.selection_mask(model, "elem").sum()))
    sel.select(model, "TYPE", 105, location="elem")
    sel.cmsel(model, "coil", "elem", mode="a")
    out.append(int(sel.selection_mask(model, "elem").sum()))
    sel.cmsel(model, "rim", "edge")
    out.append(float(sel.selection_mask(model, "edge").sum()))
    return [sum(comm.allgather(c)) for c in out]


if mode == "write":
    case = bench.Case("coil_2D_avoltemf")
    model = case.model()
    sel.select_all(model)
    sel.nsel_ext(model)
    sel.set_boundary_condition(model, "A", 0.0)
    sel.select_pos(model, 1, (0.4, 1.0), location="elem")
    sel.select(model, "MATERIAL", 3, location="elem", mode="r")
    sel.set_attribute(model, "MATERIAL", 2)    # the upper ring: the active conductor's material (rho)
    sel.select(model, "TYPE", 106, location="elem")
    sel.nsle(model)
    sel.set_load(model, "CURR", 100.0)
    # components: the coil (elements), the outer edges (edges); combined: coil or passive ring
    sel.select(model, "TYPE", 106, location="elem")
    sel.cm(model, "coil", "elem")
    sel.select_all(model, "elem")
    sel.select_ext(model, "edge")
    sel.cm(model, "rim", "edge")
    counts = components(model)
    model.write(os.path.join(d, "model"))
    ref = run(model)
    if comm.rank == 0:
        json.dump({"steps": ref, "components": counts}, open(os.path.join(d, "ref.json"), "w"))
    say(f"write ({comm.size} ranks): {ref}")
else:
    model = Model.read(os.path.join(d, "model.mesh"), comm=comm)
    counts = components(model)
    got = run(model)
    if comm.rank == 0:
        saved = json.load(open(os.path.join(d, "ref.json")))
        ref = saved["steps"]
        diffs = [abs(a - b) / max(abs(b), 1e-300) for r, g in zip(ref, got) for a, b in zip(g[:2], r[:2])]
        print(f"read ({comm.size} ranks): {got}\n  max rel diff vs the written model {max(diffs):.1e}, "
              f"dofs {[g[2] for g in got]} vs {[r[2] for r in ref]}; components {counts} vs {saved['components']}"
              f" ({'same' if counts == saved['components'] else 'DIFFERENT'})", flush=True)
