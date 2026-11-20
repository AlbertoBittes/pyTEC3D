"""Helpers of the benchmark examples (not part of the API): the inputs of a case of the simple suite, its model on
the MFEM solver, and the field matching against the MAPDL references (the fields and tolerances of its manifest)."""
import json
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if "pytec3d" not in sys.modules:   # the MFEM API without the VTK-based package __init__ (transition)
    pkg = types.ModuleType("pytec3d")
    pkg.__path__ = [os.path.join(ROOT, "python", "src", "pytec3d")]
    sys.modules["pytec3d"] = pkg
from pytec3d.fem._mfem import MPI                                           # noqa: E402
from pytec3d.fem import convert, vtu                                        # noqa: E402
from pytec3d.fem import selection as sel                                    # noqa: E402
from pytec3d.fem.model import Model                                         # noqa: E402

BENCH = os.environ.get("PYTEC3D_BENCHMARKS", os.path.join(os.path.dirname(os.path.dirname(ROOT)), "pyTEC3D_APDL_benchmarks"))
WORK = os.environ.get("PYTEC3D_WORK", os.path.join(HERE, "output"))
CORNERS = {5: 3, 9: 4, 10: 4, 12: 8, 13: 6, 14: 5, 22: 3, 23: 4, 24: 4, 25: 8, 26: 6, 27: 5, 29: 8, 32: 6}
comm = MPI.COMM_WORLD


class Case:
    """A case of the simple suite: inputs, mesh grid, references."""

    def __init__(self, name, suite="simple", order=None):
        self.name = name
        self.case_dir = os.path.join(BENCH, "suites", suite, "cases", name)
        self.ref_dir = os.path.join(BENCH, "references", suite, "standard", name, "mapdl")
        inputs = os.path.join(BENCH, "suites", suite, "inputs", "standard")
        # the benchmark inputs are those of the old solver too: named keys (domain, order, axisymmetric) here
        self.data = convert.model_data(json.load(open(os.path.join(inputs, "model_data.json"))))
        self.history = json.load(open(os.path.join(inputs, "time_history.json")))["steps"]
        self.manifest = json.load(open(os.path.join(self.ref_dir, "manifest.json")))
        if order is not None:
            for row in self.data["element_types"].values():
                row["order"] = order
        self.grid = vtu.read(os.path.join(self.case_dir, "models", "pytec3d", name + ".vtu"))
        self.worst = {}
        self._ref_rows = None

    def model(self, cell_data=None, periodic=None):
        """The model of the case: its VTU converted once to the model files (an MFEM mesh + the model data JSON, in
        the work directory; @p periodic(serial mesh) -> periodic mesh), then read (Model.read, distributed)."""
        for k, v in (cell_data or {}).items():
            self.grid.cell_data[k] = v
        stem = os.path.join(WORK, self.name, self.name)
        if comm.rank == 0:
            convert.to_mfem(self.grid, self.data, stem, periodic=periodic)
        comm.Barrier()
        self.mesh_file = stem + ".mesh"
        return Model.read(self.mesh_file, comm=comm)

    @property
    def n_cells(self):
        return len(self.grid.types)

    def reference(self, k):
        return vtu.read(os.path.join(self.ref_dir, f"{self.name}_ref_{k}.vtu"))

    # ---- gathering -----------------------------------------------------------------------------------------------

    @staticmethod
    def _cell_keys(g):
        return np.round(np.array([g.points[g.cell(i)[:CORNERS[int(g.types[i])]]].mean(axis=0)
                                  for i in range(len(g.types))]), 7)

    def element_field(self, system, name):
        """Element means of a field (rank 0: per cell of the case grid, else None)."""
        model = system.model
        sel.select_all(model, "elem")
        v = sel.get_selection_values(system, name, None, "elem")
        parts = comm.gather((model.element_numbers, v), root=0)
        if comm.rank:
            return None
        num = np.concatenate([p[0] for p in parts])
        vals = np.concatenate([p[1] for p in parts])
        out = np.zeros((len(self.grid.types),) + vals.shape[1:])
        out[num] = vals
        return out

    def node_field(self, system, name, points, transform=None):
        """A field at given points (rank 0, the mesh nodes matched by coordinates; @p transform(x, v) -> [(x, v), ...]
        images of the nodes and their values, e.g. periodic images: a node shared by two cuts has the coordinates of
        one copy)."""
        model = system.model
        sel.select_all(model, "node")
        v = sel.get_selection_values(system, name, None, "node")
        x = model.topology.node_coordinates
        parts = comm.gather((x, v), root=0)
        if comm.rank:
            return None
        X = np.concatenate([p[0] for p in parts])
        V = np.concatenate([p[1] for p in parts])
        if X.shape[1] < points.shape[1]:
            X = np.hstack([X, np.zeros((len(X), points.shape[1] - X.shape[1]))])
        tables = [(np.round(X, 6), V)] + [(np.round(x, 6), v) for x, v in (transform(X, V) if transform else [])]
        lookup = [({tuple(k): i for i, k in enumerate(x)}, v) for x, v in tables]
        out = np.full((len(points),) + V.shape[1:], np.nan)
        for j, p in enumerate(np.round(points, 6)):
            for table, v in lookup:
                i = table.get(tuple(p))
                if i is not None:
                    out[j] = v[i]
                    break
        return out

    @staticmethod
    def terminal(system, name, material=2):
        """The circuit scalar @p name of the conductor of MATERIAL @p material (all ranks)."""
        model = system.model
        sel.select(model, "MATERIAL", material, location="elem")
        sel.nsle(model)
        v = sel.get_selection_values(system, name)
        v = v[~np.isnan(v)]
        return next(x[0] for x in comm.allgather(v[:1].tolist()) if x)

    # ---- comparison ------------------------------------------------------------------------------------------------

    def compare(self, k, errors):
        """Records the relative errors of step @p k ({manifest field name: error}); rank 0."""
        for n, e in errors.items():
            self.worst[n] = max(self.worst.get(n, 0.0), e)

    def ref_rows(self, ref):
        if self._ref_rows is None:
            ours = {tuple(c): i for i, c in enumerate(self._cell_keys(self.grid))}
            self._ref_rows = np.array([ours[tuple(c)] for c in self._cell_keys(ref)])
        return self._ref_rows

    def summary(self, extra=""):
        rtol = {f["name"]: f["rtol"] for f in self.manifest["fields"]}
        ok = all(e <= rtol.get(n, np.inf) for n, e in self.worst.items())
        return (f"{self.name}{extra}: worst " + ", ".join(f"{n} {e:.2e} (tol {rtol.get(n, float('nan')):.0e})"
                                                       for n, e in self.worst.items()) + f" -> {'PASS' if ok else 'FAIL'}")


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))
