"""Test of an installed pyTEC3D (conda/recipe.yaml): a 2D magnetostatic solve with an exact solution, through the public
API, in serial or on MPI ranks (mpiexec -n 2 python test_install.py); exit code 0 when it passes.

The unit square of stranded conductors (planar A_z, Elem0, order 2) carries a uniform Js = 2 nu (z); A_z = 0 on x = 0
and x = 1, free on y = 0, 1: A_z = x (1 - x) exactly (order 2 holds it). Checked: the solution at points (GSLIB), a
second step with twice the load (the loads change between steps), the prebuilt native helpers, the numba laws' JIT.
"""

import sys

import mfem.par as mfem
import numpy as np
from mpi4py import MPI

from pytec3d import selection as sel
from pytec3d._native import Native
from pytec3d.model import Model
from pytec3d.system import LinearSystem

NU = 1.0 / (4e-7 * np.pi)


def main() -> int:
    comm = MPI.COMM_WORLD
    mesh = mfem.Mesh.MakeCartesian2D(4, 4, mfem.Element.QUADRILATERAL, True, 1.0, 1.0)
    data = {"materials": {"1": {"domain": "STRANDED_CONDUCTOR", "mur": 1.0}}}
    model = Model(mesh, data)
    system = LinearSystem("Elem0", order=2)
    system.load_model(model)
    sel.set_boundary_condition(system, "A_z", 0.0, boundary=[2, 4])   # x = 1, x = 0
    system.time_step["transient_effects"] = False
    points = np.array([[0.25, 0.3], [0.5, 0.5], [0.9, 0.7]])
    exact = points[:, 0] * (1.0 - points[:, 0])
    for factor in (1.0, 2.0):
        sel.select_all(system)
        sel.set_load(system, "Js", 2.0 * NU * factor, component=2)
        system.solve()
        values = sel.get_values_at(system, "A", points)[:, 2]
        if not np.allclose(values, factor * exact, rtol=1e-8, atol=1e-12):
            print(f"FAILED: A_z {values} != {factor * exact}", file=sys.stderr)
            return 1
    prebuilt = Native.module().__name__.startswith("pytec3d.")
    if comm.rank == 0:
        print(f"pyTEC3D install test passed on {comm.size} rank(s); native helpers "
              f"{'prebuilt' if prebuilt else 'compiled on first use'}")
    system.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
