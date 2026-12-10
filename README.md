# pyTEC3D

python Tokamak Eddy-currents Code 3D: a finite-element code for the electromagnetic simulation of plasma equilibria
and disruptions.

This branch (`pymfem-api`) is the new major version: a pure Python solver on MFEM through PyMFEM (no VTK, no C++
solver). The previous implementation (pyTEC3D 0.5: VTK API, C++ / libMesh solver) lives on `main`; its examples and
documentation are being ported here (`examples/`, `docs/`).

## Structure

- `src/pytec3d/`: the package (one distribution, `pyproject.toml`). The public API: the system (`system.py`: the
  orchestrator of an analysis - formulation, order, `load_model`, `time_step`, solves, output), the model
  (`model.py`: the mesh, the material of each element as its attribute, the element arrays, the materials; serial
  until loaded), the selections (`selection.py`: selections, attributes and sets, generated boundaries, boundary
  conditions and fluxes, point loads, DOF values, loads, frames, probes, integrals), circuits (`circuit.py`),
  periodic boundaries (`periodic.py`), coordinate systems (`coordinate_system.py`), probes
  (`locate.py`), mesh conversion (`convert.py`) and the exceptions (`errors.py`). The internals are private modules
  (`_forms.py`, `_newton.py`, `_library.py`, ...: see `docs/design_pymfem_api.md`, "Python package structure").
- `src/pytec3d/formulations/`: the formulations (A-V, T-PHI, reduced PHI), written with the weak form builder
  (`weakform.py`), and their nonlinear laws (`laws.py`); `domains.py`: the domains and the physical fields.
- `conda/`: the conda packages (recipe, build scripts, install test); `native/`: the prebuilt native helpers.
- `tools/build_mfem.sh`: MFEM and PyMFEM from source; `tools/set_version.py`: the version copies;
  `tools/convert_examples.py`: the model files of the examples.
- `examples/`: annotated analyses; `docs/`: the documentation (Sphinx).
- `tests/`: the tests of the package (`pytest`, also under `mpirun -np N`).
- `pyTEC3D_APDL_benchmarks/`: the MAPDL benchmarks (submodule).
- `docs/design_pymfem_api.md`: the design of the transition and its decisions.

## Usage

```python
from pytec3d.formulations import AV
from pytec3d.domains import Domain
from pytec3d.materials import Material
from pytec3d.model import Model
from pytec3d.system import LinearSystem
from pytec3d.transient import Static

model = Model.read("coil")                      # the model files (an MFEM data collection), serial
model.assign({1: Material(), 2: Material(Domain.STRANDED_CONDUCTOR)})   # the materials: air, the coil (material 2)
box = model.generate_boundary(1, around=model.elements, other="exterior")   # the outer boundary
model.add_set("box", on=box)
system = LinearSystem(AV(dim=3), order=2)       # the formulation and the order
system.load_model(model)                        # distributed; materials fixed from here
system.fix("A", 0.0, on="box")                  # boundary condition
system.load("Js", [0.0, 0.0, 1e6], on=2)        # the coil's source current density
system.step(1.0, Static())                      # one static step (march: many, with time histories)
system.write_output("coil")
```

Materials are plain objects given by the script (`pytec3d.materials`: `Material` - domain, properties, nonlinear laws -
and `Coil` - with its current direction, one vector or one per element, computed by `coil_direction` for any shape).
The model files hold the mesh (its attributes, boundary elements and attribute sets) and the element arrays: one MFEM
data collection (VisIt / GLVis open it). ANSYS `.cdb`, VTU and Gmsh meshes are converted to it (`python -m pytec3d.convert mesh.cdb`:
the mesh, the materials, the element components). The formulations are named (`pytec3d.formulations`: `AV`, `TPhi`,
`ReducedPhi`), the steps take time schemes and the analysis data time histories (`pytec3d.transient`). The
select-then-act functions of `pytec3d.selection` remain as a thin layer (the benchmark macros).

## Installation

Linux and Windows (conda packages, `conda/recipe.yaml`, built by `.github/workflows/conda.yml`):

```bash
conda create -n pytec3d -c <channel> -c conda-forge pytec3d
```

`pytec3d` brings `pytec3d-mfem` (MFEM 4.10: MPI, hypre, METIS, MUMPS, GSLIB), `pytec3d-pymfem` (PyMFEM 4.10, parallel),
NumPy, SciPy, numba, mpi4py and Open MPI. Windows: the same command (MFEM and PyMFEM compiled in MSYS2, MS-MPI), or
the Linux packages in WSL2.
Development: `environment.yml`, then `pip install --no-deps -e .` (the native helpers compile on first use); MFEM and
PyMFEM from source: `tools/build_mfem.sh`. Details: `docs/installation.rst`; examples: `examples/`.
