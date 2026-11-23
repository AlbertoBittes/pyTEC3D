# pyTEC3D

python Tokamak Eddy-currents Code 3D: a finite-element code for the electromagnetic simulation of plasma equilibria
and disruptions.

This branch (`pymfem-api`) is the new major version: a pure Python solver on MFEM through PyMFEM (no VTK, no C++
solver). The previous implementation (pyTEC3D 0.5: VTK API, C++ / libMesh / MFEM solver, conda packages, examples and
documentation) lives on `main` and in the history of this branch.

## Structure

- `python/src/pytec3d/fem/`: the solver. The model (`model.py`: an MFEM parallel mesh, the material of each element as
  its attribute, the model data), the selections (`selection.py`), the solver (`solver.py`: the orchestrator of an
  analysis - formulation, order, `load_model`, steps, output), the systems (`system.py`: linear and Newton solves,
  time steps), the element library lowered to MFEM integrators
  (`library.py`, `coefficients.py`, `forms.py`, `blocks.py`), nonlinear laws (`laws.py`), couplings, periodicity,
  outputs (`outputs.py`, `output.py`: ParaView / VisIt), mesh conversion to MFEM (`convert.py`, serial).
- `python/src/pytec3d/coordinate_system.py`: coordinate systems (for the element rotations of an analysis).
- `python/src/pytec3d/resources/model_data.json`: an example of model data.
- `element_library/`: the JSON element library (distribution `pytec3d-element-library`): domains, fields, element types
  (the formulations), nonlinear laws.
- `tests/`: the tests of the solver (`pytest`, also under `mpirun -np N`).
- `pyTEC3D_APDL_benchmarks/`: the MAPDL benchmarks (submodule).
- `docs/design_pymfem_api.md`: the design of the transition and its decisions.

## Usage

```python
from pytec3d.fem import selection as sel
from pytec3d.fem.solver import Solver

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
open it). ANSYS `.cdb`, VTU and Gmsh meshes are converted to it (`python -m pytec3d.fem.convert mesh.cdb`: the mesh,
the materials, the components).

## Requirements

Python 3.12, NumPy, mpi4py, numba, MFEM 4.10 (parallel, with hypre and MUMPS) and PyMFEM 4.10 built against it.
