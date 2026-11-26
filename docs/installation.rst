Installation
============

pyTEC3D is a Python package on `MFEM <https://mfem.org>`_ through `PyMFEM <https://github.com/mfem/PyMFEM>`_: the
finite elements, the parallel linear algebra (`hypre <https://github.com/hypre-space/hypre>`_, `MUMPS
<https://mumps-solver.org/>`_) and the mesh are MFEM's, the formulations, the analysis driver and the model preparation
are Python. It runs in serial and on MPI ranks (``mpiexec -n 4 python macro.py``).

Conda packages (Linux)
----------------------

The conda packages are built by the GitHub workflow ``.github/workflows/conda.yml`` from ``conda/recipe.yaml`` for
Linux (x86_64), and published on the channel of the project; the dependencies come from `conda-forge
<https://conda-forge.org/>`_:

.. code-block:: bash

   conda create -n pytec3d -c <channel> -c conda-forge pytec3d
   conda activate pytec3d
   python -c "import pytec3d; print(pytec3d.__version__)"

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Package
     - Content
   * - ``pytec3d``
     - The Python package (the API, the element library) and its native helpers, compiled. Depends on the two below,
       NumPy, SciPy, numba, mpi4py and Open MPI: ``conda install pytec3d`` installs everything.
   * - ``pytec3d-pymfem``
     - PyMFEM 4.10, parallel (the module ``mfem.par``), built against ``pytec3d-mfem``.
   * - ``pytec3d-mfem``
     - MFEM 4.10 as a shared library: MPI, hypre, METIS, MUMPS, GSLIB (probes), OpenMP, zlib (compressed output).

**MPI.** Open MPI, with the ``mpi4py`` built for it (conda-forge installs the matching one). In parallel:
``mpiexec -n 4 python macro.py``; inside containers or on a single machine with more ranks than cores add
``--oversubscribe``.

**BLAS.** MFEM, hypre and MUMPS are linked against the BLAS / LAPACK interfaces of conda-forge: the implementation is
chosen when installing (OpenBLAS by default; ``conda install "libblas=*=*mkl"`` for MKL).

**Optional packages.** ``paraview`` (6.2 or later) for the model in the ParaView GUI (:doc:`user_manual/gui`), and
``vtk`` / ``pyvista`` for the mesh converter of ANSYS ``.cdb`` files (``pytec3d-convert``):

.. code-block:: bash

   conda install -c conda-forge paraview          # in the pytec3d environment

Windows
-------

There is no Windows package: PyMFEM does not build on Windows. pyTEC3D runs on Windows in **WSL2** (Windows Subsystem
for Linux), with the Linux packages, and its graphical tools (ParaView) open as ordinary windows on the Windows
desktop (WSLg, Windows 11 and Windows 10 22H2 or later):

.. code-block:: powershell

   wsl --install -d Ubuntu          # once, in a PowerShell as administrator; then restart

then, in the Ubuntu terminal:

.. code-block:: bash

   curl -L -O https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
   bash Miniforge3-Linux-x86_64.sh -b && ~/miniforge3/bin/conda init && exec bash
   conda create -n pytec3d -c <channel> -c conda-forge pytec3d paraview
   conda activate pytec3d
   paraview &                       # opens on the Windows desktop

The Windows drives are under ``/mnt/c``, ``/mnt/d``, ... (work in the Linux home folder for speed). On a Linux server,
the same graphical tools show on a Windows desktop through a remote desktop (VNC, X2Go) or X11 forwarding (MobaXterm;
slower for large meshes).

Development
-----------

* **The environment**: ``environment.yml`` (conda-forge, Python 3.12) has the dependencies of the package, MFEM and
  PyMFEM (the packages of the project), the tools of the repository (pytest, ruff, mypy, Sphinx) and rattler-build:

  .. code-block:: bash

     git clone https://github.com/AlbertoBittes/pyTEC3D.git && cd pyTEC3D
     git submodule update --init pyTEC3D_APDL_benchmarks     # the benchmarks of the validation
     conda env create -f environment.yml
     conda activate pytec3d-dev
     pip install --no-deps -e .                               # the package from the sources, editable

  From the sources the native helpers (``src/pytec3d/_native.cpp``) are compiled on first use, with the compilers and
  SWIG of the environment (once per MFEM build, into ``~/.cache/pytec3d``).

* **MFEM and PyMFEM from source** instead of the packages (another MFEM version, a debug build):
  ``tools/build_mfem.sh`` builds them against the libraries of the active conda environment.

* **The packages** (``conda/recipe.yaml``; MFEM and PyMFEM compile in 30 to 60 minutes):

  .. code-block:: bash

     rattler-build build -r conda/recipe.yaml -c conda-forge --output-dir output
     conda create -n test -c ./output -c conda-forge pytec3d     # a fresh environment from them

* **Tests and checks**: ``pytest`` (also ``mpiexec -n 2 python -m pytest``), ``ruff check .``,
  ``python tools/set_version.py --check`` (the version: ``VERSION`` is the single source).

A first run
-----------

A first analysis, on a copy of an example (see :doc:`examples/index`):

.. code-block:: bash

   cp -r examples/coil_2D_avolt ~/first_run && cd ~/first_run
   python macro.py
   ls output          # the ParaView files of the steps, and the run log
