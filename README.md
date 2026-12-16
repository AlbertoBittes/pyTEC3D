# pyTEC3D

python Tokamak Eddy-currents Code 3D: a finite-element code for the electromagnetic simulation of plasma equilibria
and disruptions.

Documentation: <https://pytec3d-m.readthedocs.io/en/latest/>

This branch (`pymfem-api`) is the new major version: a pure Python solver on MFEM through PyMFEM (no VTK, no C++
solver). The previous implementation (pyTEC3D 0.5: VTK API, C++ / libMesh solver) lives on `main`; its examples and
documentation are being ported here (`examples/`, `docs/`).

## Structure

- `src/pytec3d/`: the package (one distribution, `pyproject.toml`). The public API: the systems (`system.py`:
  `LinearSystem`, `NonlinearSystem` - a formulation on a model: conditions, loads, steps, harmonic, outputs), the
  formulations (`formulation.py`: `AV`, `AStar`, `TPhi`, `ReducedPhi`, `Formulation` - fields, MFEM integrators,
  coefficients), the model (`model.py`: the MFEM mesh, attribute = material), the selections (`selection.py`:
  `Selection`, made by `Model.select`), the materials (`materials.py`), the domains and fields (`domain.py`,
  `field.py`), the records of the loads and conditions (`loads_boundary_conditions.py`), circuits (`circuit.py`),
  periodic boundaries (`periodic.py`), mesh conversion (`convert.py`), the optional viewer (`gui/`, `pytec3d-gui`) and
  the exceptions (`errors.py`). The internals
  are private modules (`_mfem.py`, `_native.py`, `_source_field.py`, `_coil_direction.py`, ...).
- `conda/`: the conda packages (recipe, build scripts, install test).
- `tools/build_mfem.sh`: MFEM and PyMFEM from source; `tools/set_version.py`: the version copies;
  `tools/convert_examples.py`: the model files of the examples.
- `examples/`: annotated analyses; `docs/`: the documentation (Sphinx); `docs/roadmap.md`: the state of the port, its
  decisions and open points.
- `tests/`: the tests of the package (`pytest`, also under `mpirun -np N`).
- `pyTEC3D_APDL_benchmarks/`: the MAPDL benchmarks (submodule).

## Usage

```python
import numpy as np
from pytec3d import AV, Domain, Field, LinearSystem, Material, Model

model = Model.read("coil.mesh")                 # the MFEM mesh: attribute = material
model.materials = {1: Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)}),
                   2: Material(Domain.STRANDED_CONDUCTOR, {"mur": np.eye(3)})}   # air, the coil
box = model.select(where=lambda p: np.abs(p).max(axis=1) > 0.999, kind="vertices")
model.set_attribute(box.boundary(), 10)         # the outer faces: boundary attribute 10
model.add_set("box", [10], boundary=True)
model.add_set("coil", [2])
system = LinearSystem(model, AV(dim=3, order=2))    # distributed; the MFEM spaces and forms
system.boundary_condition(Field.A, "box", [0.0, 0.0, 0.0])
system.body_load(Field.JS, "coil", [0.0, 0.0, 1e6])  # the coil's source current density
system.step(1.0, static=True)                   # one static step (transients: step(t) again; harmonic(f))
system.write("coil")                            # ParaView / VisIt (MFEM data collection)
```

Materials are plain objects (`Material`: domain, properties, nonlinear laws; `StrandedCoil`: its current direction
solved from its shape). ANSYS `.cdb`, VTU and Gmsh meshes are converted to MFEM meshes
(`python -m pytec3d.convert mesh.cdb`). Selections (`Model.select`, combined with `|`, `&`, `-`) are the targets of
the commands; conditions and loads are on attribute sets, as in MFEM.

## Installation

Linux and Windows (conda packages, `conda/recipe.yaml`, built by `.github/workflows/conda.yml`):

```bash
conda create -n pytec3d-m -c bitteal -c conda-forge pytec3d-m
```

`pytec3d-m` brings `pytec3d-mfem` (MFEM 4.10: MPI, hypre, METIS, MUMPS, GSLIB), `pytec3d-pymfem` (PyMFEM 4.10,
parallel), the viewer (`pytec3d-gui`: pygfx, PySide6), NumPy, SciPy, numba, mpi4py and Open MPI. It is the MFEM
pyTEC3D; the libMesh one (branch `main`) is the package `pytec3d`: both install the Python package `pytec3d`, so they go
in separate environments (conda refuses to mix them). Releases of `pytec3d-m` are the tags `m-v<X>`. Windows: the same command (MFEM and PyMFEM compiled in MSYS2, MS-MPI), or
the Linux packages in WSL2.
Development: `environment.yml`, then `pip install --no-deps -e .` (the native helpers compile on first use); MFEM and
PyMFEM from source: `tools/build_mfem.sh`. Details: `docs/installation.rst`; examples: `examples/`.

## License

pyTEC3D (the solver, the Python API and the element library) is licensed under the
[European Union Public Licence v. 1.2](LICENSE) (EUPL-1.2, SPDX `EUPL-1.2`). MFEM and PyMFEM keep their own licence
(BSD-3-Clause), as do the conda-forge dependencies.
