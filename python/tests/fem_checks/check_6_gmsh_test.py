"""Gmsh import (MFEM's reader; physical groups -> attributes -> ids, convert.ids_from_attributes): MFEM's
data/nested_cubes.msh (an inner cube, attribute 2, in the unit cube, attribute 1), AVA3D_edge magnetostatics with
n x A of a uniform field B0 e_z on the outer faces (selected by coordinates). mur = 1 in both: B = B0 exactly (in the
space); mur > 1 in the inner cube: reported (smoke test), on 1 or more ranks (convert.distribute)."""
import sys, types
import numpy as np
W = "/home/bitteal/pyTEC3D/build/wt-pymfem/python/src"
pkg = types.ModuleType("pytec3d"); pkg.__path__ = [W + "/pytec3d"]; sys.modules["pytec3d"] = pkg
from pytec3d.fem._mfem import MPI, mfem
from pytec3d.fem.model import Model
from pytec3d.fem.system import DofSystem
from pytec3d.fem import boundary, convert
comm = MPI.COMM_WORLD
order = int(sys.argv[1]) if len(sys.argv) > 1 else 2
path = "/home/bitteal/pyTEC3D/.deps/src/mfem-4.10/data/nested_cubes.msh"
B0 = 1.0
class APot(mfem.VectorPyCoefficient):
    def EvalValue(self, x): return [-B0 / 2 * x[1], B0 / 2 * x[0], 0.0]
for mur in (1.0, 100.0):
    serial = convert.read_mfem(path)
    pmesh, _ = convert.distribute(serial, comm)
    ids = convert.ids_from_attributes(pmesh, {1: {"TYPE": 1, "MATERIAL": 1}, 2: {"TYPE": 1, "MATERIAL": 2}})
    data = {"element_types": {"1": {"element_type": "AVA3D_edge", "option1": "NON_CONDUCTING", "option2": order}},
            "materials": {"1": {"mur": 1.0}, "2": {"mur": mur}}, "constants": {"1": {}}}
    model = Model(pmesh, ids, data, element_loads={"Js": np.zeros((pmesh.GetNE(), 3))})
    s = DofSystem(model)
    # the outer faces: their centre on a face of the unit cube
    outer = boundary.boundary(pmesh, lambda x: np.any((np.abs(x) < 1e-9) | (np.abs(x - 1) < 1e-9), axis=1),
                            all_vertices=False)
    s.add_essential_boundary("A", [outer], APot(3))
    rep = s.solve_static(tolerance=1e-12)
    Bz = mfem.VectorConstantCoefficient(mfem.Vector([0.0, 0.0, B0]))
    B = s.field_coefficients.project("B")
    d = B.ComputeL2Error(Bz)
    ne = pmesh.GetGlobalNE()   # collective: on all the ranks
    if comm.rank == 0:
        print(f"mur={mur:g}: {ne} elements, {rep['dofs']} dofs {rep['solver']} it={rep['iterations']} "
              f"true={rep['true_residual']:.1e} ||B - B0|| = {d:.3e}", flush=True)
