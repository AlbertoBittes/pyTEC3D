"""The 2D cases of the simple benchmark suite on the MFEM solver (AVA2D_nodal), compared with the MAPDL references
(PLANE233 / PLANE13) by field matching - the fields and tolerances of each case's reference manifest:

  coil_2D_js                  axisymmetric about y (x = r): active ring STRANDED_CONDUCTOR, Js per step
  coil_2D_avolt(_ferr)        active ring CIRCUIT_COUPLED_CONDUCTOR, its V a circuit scalar (AMPS or V per step)
  coil_2D_avoltemf(_ferr)     active ring STRANDED_COIL, VOLT / EMF circuit scalars (CURR or VOLT per step)
  coil_2D_avolt(emf)_timint   the same with AVA2D_nodal_timint (V, VOLT time integrals)
  two_wires_2D                planar, QUAD8 + TRI6, Js-driven wire and a passive wire
  sphere_coil_2D              axisymmetric, linear TRI3 + QUAD4

The model is set up with the selection commands, as the pyTEC3D macros of the cases (macros/pytec3d/<case>.py):
A = 0 on the external nodes; per step the loads of the active conductor (MATERIAL 2). No DOF coupling: the circuit
scalars are one per conductor (its CONSTANT id), any of its nodes selects it.

Quadratic cells: MFEM's order 2 is the full Q2 (9 nodes), MAPDL's the serendipity QUAD8; A_z differs by ~3e-4 (air)
to ~4e-3 (iron), and orders 3 and 4 stay as far from MAPDL as order 2 (the QUAD8 solution's own error).

Run (from the repository): mpiexec -n 2 python examples_mfem/simple_2D.py <case> [order]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _bench as bench                                                      # noqa: E402
from pytec3d.fem import selection as sel                                    # noqa: E402
from pytec3d.fem.system import DofSystem                                    # noqa: E402

comm = bench.comm
CASE = sys.argv[1] if len(sys.argv) > 1 else "coil_2D_avoltemf"
case = bench.Case(CASE, order=int(sys.argv[2]) if len(sys.argv) > 2 else None)
ACTIVE = 2

# ---- 1. the model: the MFEM mesh of the case (converted from its VTU) and the model data ------------------------------
model = case.model()

# ---- 2. boundary condition: A_z = 0 on the external boundary (axis and far boundary) ---------------------------------
sel.select_all(model)
sel.nsel_ext(model)
sel.set_boundary_condition(model, "A", 0.0)

# ---- 3. the loads of the active conductor, by its domain ------------------------------------------------------------
domain = {3: "Js", 4: "AMPS/V", 6: "CURR/VOLT"}
cells = case.grid.cell_data
row = case.data["element_types"][str(int(np.unique(cells["TYPE"][cells["MATERIAL"] == ACTIVE])[0]))]
kind = domain[row["domain"]]


def apply_step_loads(step):
    sel.select(model, "MATERIAL", ACTIVE, location="elem")
    if kind == "Js":
        sel.set_load(model, "Js", step["Js"], component=2)
        return
    current, voltage = ("AMPS", "V") if kind == "AMPS/V" else ("CURR", "VOLT")
    sel.nsle(model)
    if step[current] is not None:
        sel.set_load(model, current, step[current])
        sel.set_boundary_condition(model, voltage, None)
    else:
        sel.set_load(model, current, 0.0)
        sel.set_boundary_condition(model, voltage, step[voltage])


# ---- 4. the solver and the time history ------------------------------------------------------------------------------
system = DofSystem(model)
terminals = [f for f in case.manifest["fields"] if f["pytec3d"] in sel.SCALAR_FIELDS]
for k, step in enumerate(case.history, start=1):
    apply_step_loads(step)
    rep = system.step(step["time"], transient_effects=step["transient_effects"], theta=step["theta"], tolerance=1e-10)
    # the comparison with MAPDL
    ref = case.reference(k) if comm.rank == 0 else None
    pts = comm.bcast(ref.points if comm.rank == 0 else None, root=0)
    A = case.node_field(system, "A", pts)
    B, Jt = case.element_field(system, "B"), case.element_field(system, "Jt")
    sel.select(model, "MATERIAL", ACTIVE, location="elem")
    sel.nsle(model)
    mine = {f["pytec3d"]: sel.get_selection_values(system, f["pytec3d"]) for f in terminals}
    mine = {n: comm.allgather(v[~np.isnan(v)][:1].tolist()) for n, v in mine.items()}
    if comm.rank:
        continue
    rows = case.ref_rows(ref)
    assert not np.isnan(A).any(), "MAPDL nodes not found"
    errs = {"A_z": bench.rel(A, ref.point_data["A"][:, 2]), "B": bench.rel(B[rows], ref.cell_data["B"][:, :2]),
            "Jt": bench.rel(Jt[rows], ref.cell_data["Jt"][:, 2])}
    coil_pts = np.unique(np.concatenate([ref.cell(i) for i in np.nonzero(ref.cell_data["MATERIAL"] == ACTIVE)[0]]))
    line = []
    for f in terminals:
        ours = next(v[0] for v in mine[f["pytec3d"]] if v)
        r = float(np.mean(ref.point_data[f["reference"]][coil_pts]))
        errs[f["name"]] = abs(ours - r) / max(abs(r), 1e-300)
        line.append(f"{f['pytec3d']} {ours:.6e} (MAPDL {r:.6e})")
    case.compare(k, errs)
    print(f"step {k} t={step['time']:.2f} {rep['solver'][:30]:30s} it={rep['iterations']} "
          f"newton={len(rep.get('newton', []))} true={rep['true_residual']:.0e} | "
          + "  ".join(f"{n} {e:.2e}" for n, e in errs.items()) + " | " + "  ".join(line), flush=True)
if comm.rank == 0:
    print(case.summary(f" ({kind}): {rep['dofs']} DOFs, {case.n_cells} elements, {comm.size} ranks"))
