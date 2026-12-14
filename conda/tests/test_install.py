"""Test of an installed pyTEC3D (conda/recipe.yaml): a 2D magnetostatic solve with an exact solution, through the public
API, in serial or on MPI ranks (mpiexec -n 2 python test_install.py); exit code 0 when it passes.

The unit square of stranded conductors (planar A_z, order 2) carries a uniform Js = 2 nu; A_z = 0 on x = 0 and x = 1,
free on y = 0, 1: A_z = x (1 - x) exactly (order 2 holds it). Checked: the integral of A_z (1/6), a second step with
twice the load (a load g(t)), the prebuilt native helpers, PyMFEM's numba JIT (the load function).
"""

import sys

import mfem.par as mfem
import numpy as np
from mpi4py import MPI

from pytec3d import AV, Domain, Field, LinearSystem, Material, Model
from pytec3d._native import Native

NU = 1.0 / (4e-7 * np.pi)

comm = MPI.COMM_WORLD
model = Model(mfem.Mesh.MakeCartesian2D(4, 4, mfem.Element.QUADRILATERAL, True, 1.0, 1.0))
model.materials = {1: Material(Domain.STRANDED_CONDUCTOR, {"mur": np.eye(3)})}
model.add_set("all", [1])
model.add_set("sides", [2, 4], boundary=True)
system = LinearSystem(model, AV(dim=2, order=2))
system.boundary_condition(Field.A, "sides", 0.0)
system.body_load(Field.JS, "all", lambda x, t: 2.0 * NU * t)
failed = False
for t in (1.0, 2.0):
    system.step(t, static=True)
    lf = mfem.ParLinearForm(system.spaces[Field.A])
    lf.AddDomainIntegrator(mfem.DomainLFIntegrator(mfem.ConstantCoefficient(1.0)))
    lf.Assemble()
    total = comm.allreduce(float(np.dot(lf.GetDataArray(), system.solution[Field.A].GetDataArray())))
    if not np.isclose(total, t / 6.0, rtol=1e-8):
        print(f"FAILED: the integral of A_z is {total}, not {t / 6.0}", file=sys.stderr)
        failed = True
prebuilt = Native.module().__name__.startswith("pytec3d.")
if comm.rank == 0 and not failed:
    print(f"pyTEC3D install test passed on {comm.size} rank(s); native helpers "
          f"{'prebuilt' if prebuilt else 'compiled on first use'}")
sys.exit(1 if failed else 0)
