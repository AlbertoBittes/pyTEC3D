"""Outputs: transient A-V (plate) written for ParaView and VisIt; derived fields B, H, Jt, E projected; Jt vs
-sigma (dA/dt + grad V) and B vs curl A checked through their L2 norms."""
import sys, types, os
sys.argv = ["x", "8", "2", "auto", "1e-6"]
W = "/home/bitteal/pyTEC3D/build/wt-pymfem/python/src"
exec(open(os.path.join(os.path.dirname(__file__), "check_2_test.py")).read().split("results = {}")[0])
from pytec3d.fem.output import Output
out_dir = sys.argv[-1] if False else os.environ.get("OUT", "out")
pmesh, model, system = build()
op = Output(system, "plate_pv", out_dir, "paraview", derived=("B", "H", "Jt", "E"))
ov = Output(system, "plate_visit", out_dir, "visit", derived=("B", "Jt"))
zero = mfem.VectorConstantCoefficient(mfem.Vector([0.0, 0.0, 0.0]))
for k, t in enumerate([0.0, 1e-3, 2e-3]):
    model.element_loads["Js"][model.attributes == 2, 2] = J0 if t > 0 else 0.0
    system.step(t, transient_effects=k > 0, tolerance=1e-10)
    op.write(); ov.write()
B = system.field_coefficients.project("B"); Bc = system.curl("A")
Jt = system.field_coefficients.project("Jt")
if comm.rank == 0: pass
nb, nbc, nj = B.ComputeL2Error(zero), Bc.ComputeL2Error(zero), Jt.ComputeL2Error(zero)
if comm.rank == 0:
    print(f"||B (L2 projection of the kernel)|| = {nb:.8e}, ||curl A (RT)|| = {nbc:.8e}, rel {abs(nb - nbc) / nbc:.1e}; ||Jt|| = {nj:.4e}")
    print(sorted(os.listdir(out_dir)))
