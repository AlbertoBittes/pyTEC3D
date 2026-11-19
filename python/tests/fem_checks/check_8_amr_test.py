"""Adaptive refinement (DofSystem.refine): the two-wires nodal case (small mesh, linear: A vector H1, V in the passive
bar), one step, the elements of the largest recovery error indicators refined (non-conforming hexahedra), the state
carried by MFEM's transfer operators, the next step solved on the refined mesh.

Checks: the refined mesh has more elements; the carried solution equals the old one at the same points (exact: a
refinement interpolates the coarse field); the next step solves (residual) and the boundary conditions still hold
(A = 0 on x = +-0.5).

Run: mpiexec -n 4 python check_8_amr_test.py [fraction]
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "examples_mfem"))
import _bench as bench                                                     # noqa: E402
from pytec3d.fem import convert, locate, vtu                             # noqa: E402
from pytec3d.fem import selection as sel                                   # noqa: E402
from pytec3d.fem.model import Model                                        # noqa: E402
from pytec3d.fem.system import DofSystem                                   # noqa: E402

comm = bench.comm
FRACTION = float(sys.argv[1]) if len(sys.argv) > 1 else 0.3
SUITE = os.path.join(bench.BENCH, "suites", "krylov_mor", "cases", "two_wires_3D_nodal", "models", "pytec3d")
stem = os.path.join(bench.WORK, "two_wires_3D_nodal_small", "model")
if comm.rank == 0 and not os.path.exists(stem + ".mesh"):
    convert.to_mfem(vtu.read(os.path.join(SUITE, "two_wires_3D_nodal_small.vtu")),
                    json.load(open(os.path.join(SUITE, "model_data.json"))), stem)
comm.Barrier()
model = Model.read(stem + ".mesh", comm=comm, nonconforming=True)
TOL = 1e-6
sel.select_pos(model, 0, (0.5 - TOL, 0.5 + TOL))
sel.select_pos(model, 0, (-0.5 - TOL, -0.5 + TOL), mode="a")
sel.select_pos(model, 1, (0.5 - TOL, 0.5 + TOL), mode="a")
sel.select_pos(model, 1, (-0.5 - TOL, -0.5 + TOL), mode="a")
sel.set_boundary_condition(model, "A", 0.0)
sel.select_pos(model, 2, (0.5 - TOL, 0.5 + TOL))
sel.select_pos(model, 2, (-0.5 - TOL, -0.5 + TOL), mode="a")
sel.set_boundary_condition(model, "A", 0.0, component=0)
sel.set_boundary_condition(model, "A", 0.0, component=1)
for z in (-0.5, 0.5):
    sel.select(model, "MATERIAL", 3, location="elem")
    sel.nsle(model)
    sel.select_pos(model, 2, (z - TOL, z + TOL), mode="r")
    sel.set_boundary_condition(model, "V", 0.0)
sel.select(model, "MATERIAL", 2, location="elem")
sel.set_load(model, "Js", 1e6, component=2)
system = DofSystem(model)
rep = system.step(1e-3, transient_effects=True, theta=1.0, tolerance=1e-10)
ne0 = int(comm.allreduce(model.mesh.GetNE()))
rng = np.random.default_rng(0)
probe_pts = rng.uniform(-0.45, 0.45, (40, 3))
before = locate.probe(system.solution["A"], probe_pts) if locate._gslib() else None
eta = system.error_indicators("A")
system = system.refine(fraction=FRACTION, field="A")
ne1 = int(comm.allreduce(model.mesh.GetNE()))
after = locate.probe(system.solution["A"], probe_pts) if locate._gslib() else None
rep2 = system.step(2e-3, transient_effects=True, theta=1.0, tolerance=1e-10)
# A = 0 on x = +-0.5 after the refinement: the boundary DOFs of the carried constraint
bc = model.constraint("A")
fixed = bc.fixed != 0
u = system.solution["A"].GetDataArray()
worst_bc = float(np.abs(u[fixed] - bc.values[fixed]).max()) if fixed.any() else 0.0
worst_bc = comm.allreduce(worst_bc, op=bench.MPI.MAX)
if comm.rank == 0:
    transfer = (np.nanmax(np.abs(after - before)) / np.nanmax(np.abs(before))) if before is not None else float("nan")
    print(f"elements {ne0} -> {ne1} (fraction {FRACTION}); carried A vs coarse at 40 points: {transfer:.1e}; "
          f"step 2 {rep2['solver']} true residual {rep2['true_residual']:.1e}; fixed DOFs off by {worst_bc:.1e}")
    ok = ne1 > ne0 and (before is None or transfer < 1e-10) and rep2["true_residual"] < 1e-8 and worst_bc < 1e-12
    print("AMR check:", "PASS" if ok else "FAIL")
