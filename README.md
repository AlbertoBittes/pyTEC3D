# pyTEC3D

python Tokamak Eddy-currents Code 3D: a finite-element code for the electromagnetic simulation of plasma equilibria
and disruptions.

This branch (`pymfem-api`) is the new major version: a pure Python solver on MFEM through PyMFEM (no VTK, no C++
solver). The previous implementation (pyTEC3D 0.5: VTK API, C++ / libMesh / MFEM solver, conda packages, examples and
documentation) lives on `main` and in the history of this branch.

## Structure

- `src/pytec3d/`: the package (one distribution, `pyproject.toml`). The model (`model.py`: the mesh, the material of
  each element as its attribute, the model data; serial until loaded), the selections (`selection.py`: also probes and
  integrals), the solver (`solver.py`: the orchestrator of an analysis - formulation, order, `load_model`,
  `time_step`, output), the systems (`system.py`: linear and Newton solves, time steps), the element library lowered
  to MFEM integrators (`library.py`, `coefficients.py`, `forms.py`, `blocks.py`), nonlinear laws (`laws.py`),
  couplings, periodic boundaries (`periodic.py`), outputs (`outputs.py`, `output.py`: ParaView / VisIt), the model
  files (`storage.py`), mesh conversion to MFEM (`convert.py`, serial), coordinate systems (`coordinate_system.py`).
- `src/pytec3d/element_library/`: the JSON element library: domains, fields, element types (the formulations),
  nonlinear laws.
- `src/pytec3d/resources/model_data.json`: the model data template.
- `tools/build_mfem.sh`: the build of the parallel MFEM and PyMFEM; `tools/set_version.py`: the version copies.
- `tests/`: the tests of the solver (`pytest`, also under `mpirun -np N`).
- `pyTEC3D_APDL_benchmarks/`: the MAPDL benchmarks (submodule).
- `docs/design_pymfem_api.md`: the design of the transition and its decisions.

## Usage

```python
from pytec3d import selection as sel
from pytec3d.solver import Solver

solver = Solver("Elem8", order=2)               # the formulation (element type) and the order
model = solver.load_model("coil")               # the model files (an MFEM data collection); materials fixed from here
sel.select_all(model)
sel.select_ext(model, "edge")
sel.set_boundary_condition(model, "A", 0.0)
solver.solve()
solver.write_output("coil")
```

Model data (JSON): `materials` (per material id: its `domain`, its properties, its `coordinate_system`),
`dof_couplings`, `nonlinear_laws` (per material id), `coordinate_systems`, stored with the mesh and the arrays in the model files: one MFEM data collection (VisIt / GLVis
open it). ANSYS `.cdb`, VTU and Gmsh meshes are converted to it (`python -m pytec3d.convert mesh.cdb`: the mesh,
the materials, the components).

## Requirements

Python 3.12, NumPy, mpi4py, numba, MFEM 4.10 (parallel, with hypre and MUMPS) and PyMFEM 4.10 built against it.
