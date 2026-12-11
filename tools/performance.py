"""Time three small models and compare with an earlier run: the performance tracking of the weekly CI job.

    python tools/performance.py now.json                  measure
    python tools/performance.py now.json --old old.json   also compare; exit 1 on a regression

Each model is solved several times and the shortest time of each phase counts (the least disturbed one). Two kinds of
numbers: seconds, which depend on the machine (a regression: LIMIT_SECONDS times slower, phases above 0.05 s only), and
counts (operations and entries of the factorization, Newton iterations), which do not (a regression: LIMIT_COUNTS).
"""
import argparse
import json
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests"))

from grids import hex20, quad8  # noqa: E402

from pytec3d import Solver, mesh  # noqa: E402

REPEATS = 3
LIMIT_SECONDS = 1.5
LIMIT_COUNTS = 1.05
MUR = {"mur": np.eye(3).tolist()}
RHO = {"rho": (1e-7 * np.eye(3)).tolist()}


def model(solver, formulation, inside_option, inside, order=1):
    """TYPE and MATERIAL 2 inside, 1 outside."""
    grid = solver.model.mesh
    row = {"element_type": formulation, "option1": "NON_CONDUCTING", "option2": order, "option3": 0}
    solver.model.data = {"element_types": {"1": row, "2": row | {"option1": inside_option}},
                         "materials": {"1": MUR, "2": MUR | RHO}, "constants": {"1": {"thickness": 1.0}}}
    solver.model.update_grid()
    for name in ("TYPE", "MATERIAL"):
        mesh.array_values(grid, name, "elem")[:] = np.where(inside, 2, 1)


def boundary_field(solver):
    """A uniform field along z from A on the outer faces."""
    grid = solver.model.mesh
    xyz = mesh.points(grid)
    outer = np.abs(xyz).max(axis=1) > 1 - 1e-9
    mesh.array_values(grid, "_A", "node")[outer] = 0.5 * np.column_stack((-xyz[:, 1], xyz[:, 0], 0 * xyz[:, 0]))[outer]


def block_3d(solver):
    """Eddy currents in a block: 3D nodal A, V."""
    inside = np.abs(mesh.cell_centroids(solver.model.mesh)).max(axis=1) < 0.4
    model(solver, "AVA3D_nodal", "SOLID_CONDUCTOR", inside)
    boundary_field(solver)
    centre = np.abs(mesh.points(solver.model.mesh)).max(axis=1) < 1e-9
    mesh.array_values(solver.model.mesh, "_V", "node")[centre] = 0.0
    solver.time_step.update(transient_effects=True)


def conductor_2d(solver):
    """Eddy currents in a square: 2D A."""
    inside = np.abs(mesh.cell_centroids(solver.model.mesh)).max(axis=1) < 0.4
    model(solver, "AVA2D_nodal", "SOLID_CONDUCTOR", inside, 2)
    grid = solver.model.mesh
    xyz = mesh.points(grid)
    outer = np.abs(xyz[:, :2]).max(axis=1) > 1 - 1e-9
    mesh.array_values(grid, "_A", "node")[outer, 2] = xyz[outer, 0]
    solver.time_step.update(transient_effects=True)


def iron_2d(solver):
    """Iron with a B-H curve (Newton): 2D A."""
    conductor_2d(solver)
    solver.model.set_nonlinear_law(2, "bh_curve", H=[0.0, 1e3, 1e4, 1e5, 1e6], B=[0.0, 1.0, 1.5, 2.0, 3.2])


MODELS = {"block_3d": (lambda: hex20(12), block_3d), "conductor_2d": (lambda: quad8(120), conductor_2d),
          "iron_2d": (lambda: quad8(80), iron_2d)}


def measure(name):
    make_grid, setup = MODELS[name]
    seconds, counts = {}, {}
    for _ in range(REPEATS):
        with Solver.from_grid(make_grid(), mesh_name=name) as solver:
            setup(solver)
            solver.load_model_into_solver()
            solver.time_step["time"] = 1e-3
            solver.solve()
            step = solver.steps[-1]
        timings = dict(step["report"]["seconds"], total=step["wall_seconds"])
        seconds = {k: min(v, seconds.get(k, v)) for k, v in timings.items()}
        factorization = step["report"]["factorization"]
        counts = {"flops": factorization["flops"], "factor_entries": factorization["factor_entries"],
                  "newton_iterations": step["newton_iterations"]}
    return {"seconds": seconds, "counts": counts}


def regressions(now, old):
    for name in now:
        for kind, limit in (("seconds", LIMIT_SECONDS), ("counts", LIMIT_COUNTS)):
            for key, value in now[name][kind].items():
                before = old.get(name, {}).get(kind, {}).get(key)
                if before is None or (kind == "seconds" and max(before, value) < 0.05):
                    continue
                if value > limit * before:
                    yield f"{name} {key}: {before:.4g} -> {value:.4g}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output")
    parser.add_argument("--old")
    arguments = parser.parse_args()
    output = os.path.abspath(arguments.output)
    old = {}
    if arguments.old and os.path.isfile(arguments.old):
        with open(arguments.old, encoding="utf-8") as handle:
            old = json.load(handle)
    with tempfile.TemporaryDirectory() as folder:
        os.chdir(folder)
        now = {name: measure(name) for name in MODELS}
        os.chdir(os.path.dirname(output))
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(now, handle, indent=1)
    for name, result in now.items():
        print(f"{name}: " + ", ".join(f"{k} {v:.3g} s" for k, v in result["seconds"].items() if v > 0.01)
              + "; " + ", ".join(f"{k} {v:.4g}" for k, v in result["counts"].items()))
    found = list(regressions(now, old))
    for line in found:
        print(f"REGRESSION {line}")
    print("compared with the earlier run" if old else "no earlier run to compare with")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
