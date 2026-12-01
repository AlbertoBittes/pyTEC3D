# pyTEC3D

python Tokamak Eddy-currents Code 3D: a finite-element code for the electromagnetic simulation of plasma equilibria
and disruptions.

This branch (`pymfem-api`) is the new major version: a pure Python solver on MFEM through PyMFEM (no VTK, no C++
solver). The previous implementation (pyTEC3D 0.5: VTK API, C++ / libMesh solver) lives on `main`; its examples and
documentation are being ported here (`examples/`, `docs/`).

## Structure

- `src/pytec3d/`: the package (one distribution, `pyproject.toml`). The public API: the system (`system.py`: the
  orchestrator of an analysis - formulation, order, `load_model`, `time_step`, solves, output), the model
  (`model.py`: the mesh, the material of each element as its attribute, the element arrays, the model data; serial
  until loaded), the selections (`selection.py`: selections, attributes and sets, generated boundaries, boundary
  conditions and fluxes, point loads, DOF values, loads, frames, probes, integrals), circuits (`circuit.py`),
  periodic boundaries (`periodic.py`), coordinate systems (`coordinate_system.py`), probes
  (`locate.py`), mesh conversion (`convert.py`) and the exceptions (`errors.py`). The internals are private modules
  (`_forms.py`, `_newton.py`, `_library.py`, ...: see `docs/design_pymfem_api.md`, "Python package structure").
- `src/pytec3d/element_library/`: the JSON element library: domains, fields, element types (the formulations),
  nonlinear laws.
- `src/pytec3d/resources/model_data.json`: the model data template.
- `conda/`: the conda packages (recipe, build scripts, install test); `native/`: the prebuilt native helpers.
- `tools/build_mfem.sh`: MFEM and PyMFEM from source; `tools/set_version.py`: the version copies;
  `tools/convert_examples.py`: the model files of the examples.
- `examples/`: annotated analyses; `docs/`: the documentation (Sphinx).
- `tests/`: the tests of the package (`pytest`, also under `mpirun -np N`).
- `pyTEC3D_APDL_benchmarks/`: the MAPDL benchmarks (submodule).
- `docs/design_pymfem_api.md`: the design of the transition and its decisions.

## Usage

```python
from pytec3d import selection as sel
from pytec3d.model import Model
from pytec3d.system import LinearSystem

model = Model.read("coil")                      # the model files (an MFEM data collection), serial
sel.select_attribute(model, 2)                  # the coil: material 2
sel.set_attribute_set(model, "coil")
sel.select_all(model)
sel.generate_boundary(model, 1, other="exterior")   # the outer boundary: boundary attribute 1
sel.set_attribute_set(model, "box", location="boundary")
system = LinearSystem("Elem8", order=2)         # the formulation (element type) and the order
system.load_model(model)                        # distributed; materials fixed from here
sel.set_boundary_condition(system, "A", 0.0, boundary="box")
sel.select_attribute_set(system, "coil")
sel.set_load(system, "Js", [0.0, 0.0, 1e6])
system.solve()
system.write_output("coil")
```

Model data (JSON): `materials` (per material id: its `domain`, its properties) and `nonlinear_laws` (per material
id), stored with the mesh (its attributes, boundary elements and
attribute sets) and the element arrays in the model files: one MFEM data collection (VisIt / GLVis open it). ANSYS
`.cdb`, VTU and Gmsh meshes are converted to it (`python -m pytec3d.convert mesh.cdb`: the mesh, the materials, the
element components). Coordinate systems are analysis data: `selection.set_coordinate_system` gives the selected
elements their frame (their material properties and element loads are given in it), before the model is loaded.

## Installation

Linux and Windows (conda packages, `conda/recipe.yaml`, built by `.github/workflows/conda.yml`):

```bash
conda create -n pytec3d -c <channel> -c conda-forge pytec3d     # + paraview for the GUI (pytec3d.gui)
```

`pytec3d` brings `pytec3d-mfem` (MFEM 4.10: MPI, hypre, METIS, MUMPS, GSLIB), `pytec3d-pymfem` (PyMFEM 4.10, parallel),
NumPy, SciPy, numba, mpi4py and Open MPI. Windows: the same command (MFEM and PyMFEM compiled in MSYS2, MS-MPI), or
the Linux packages in WSL2.
Development: `environment.yml`, then `pip install --no-deps -e .` (the native helpers compile on first use); MFEM and
PyMFEM from source: `tools/build_mfem.sh`. Details: `docs/installation.rst`; examples: `examples/`.
