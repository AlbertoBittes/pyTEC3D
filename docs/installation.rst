Installation
============

pyTEC3D is a Python package on `MFEM <https://mfem.org>`_ through `PyMFEM <https://github.com/mfem/PyMFEM>`_: the
finite elements, the parallel linear algebra (`hypre <https://github.com/hypre-space/hypre>`_, `MUMPS
<https://mumps-solver.org/>`_) and the mesh are MFEM's, the formulations, the analysis driver and the model preparation
are Python. It runs in serial and on MPI ranks (``mpiexec -n 4 python macro.py``).

Conda packages
--------------

The conda packages are built by the GitHub workflow ``.github/workflows/conda.yml`` from ``conda/recipe.yaml`` for
Linux and Windows (x86_64), and published on the anaconda.org channel ``bitteal``; the dependencies come from
`conda-forge <https://conda-forge.org/>`_. The releases are the git tags ``m-v<X>``. ``pytec3d-m`` is the MFEM pyTEC3D;
the libMesh pyTEC3D (branch ``main``, tags ``v<X>``) is the package ``pytec3d``: both install the Python package
``pytec3d``, so they go in separate environments (conda refuses to install both in one):

.. code-block:: bash

   conda create -n pytec3d-m -c bitteal -c conda-forge pytec3d-m
   conda activate pytec3d-m
   python -c "import pytec3d; print(pytec3d.__version__)"

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Package
     - Content
   * - ``pytec3d-m``
     - The Python package ``pytec3d`` (the API, the element library), its native helpers, compiled, and the viewer
       (``pytec3d-gui``: pygfx, PySide6, qtconsole). Depends on the two below, NumPy, SciPy, numba, mpi4py and MPI:
       ``conda install pytec3d-m`` installs everything.
   * - ``pytec3d-pymfem``
     - PyMFEM 4.10, parallel (the module ``mfem.par``), built against ``pytec3d-mfem`` (Linux); on Windows with its
       own MFEM (below).
   * - ``pytec3d-mfem``
     - Linux: MFEM 4.10 as a shared library: MPI, hypre, METIS, MUMPS, GSLIB (probes), OpenMP, zlib (compressed
       output).

**MPI.** Open MPI on Linux, MS-MPI on Windows, with the ``mpi4py`` built for it (conda-forge installs the matching
one). In parallel: ``mpiexec -n 4 python macro.py``; on Linux, inside containers or on a single machine with more
ranks than cores, add ``--oversubscribe``.

**BLAS.** On Linux, MFEM, hypre and MUMPS are linked against the BLAS / LAPACK interfaces of conda-forge: the implementation is
chosen when installing (OpenBLAS by default; ``conda install "libblas=*=*mkl"`` for MKL).

**Optional packages.** ``vtk`` / ``pyvista`` for the mesh converter of ANSYS ``.cdb`` files (``pytec3d-convert``):

.. code-block:: bash

   conda install -c conda-forge vtk pyvista       # in the pytec3d-m environment

The viewer (``pytec3d-gui``, :doc:`user_manual/viewer`), installed with ``pytec3d-m``, needs a graphics driver with
Vulkan (Linux), Direct3D 12 (Windows) - or Mesa's software one, slower.

The results are files (:doc:`user_manual/outputs`): any ParaView or VisIt opens them, no need to install it in the
pyTEC3D environment.

Windows
-------

The Windows packages are installed the same way, in a conda environment (Miniforge):

.. code-block:: bat

   conda create -n pytec3d-m -c bitteal -c conda-forge pytec3d-m
   conda activate pytec3d-m
   mpiexec -n 4 python macro.py

They need the MS-MPI runtime of Microsoft (``msmpisetup.exe``) for ``mpiexec`` on several ranks. PyMFEM's build system
does not support Windows, so the CI compiles MFEM, PyMFEM and the native helpers itself in MSYS2 UCRT64 with MinGW-w64
GCC (``conda/build_windows.sh``), against the MS-MPI, hypre (2.33) and METIS of MSYS2. This MFEM is a DLL without
MUMPS, which pyTEC3D does not use. ``libmfem.dll`` and the MinGW runtime DLLs it needs are private to the package
``mfem`` (``site-packages/mfem/_par``). From the sources, the native helpers do not compile on first use on Windows:
use the packages.

**WSL2** is the alternative: the Linux packages in the Windows Subsystem for Linux (Windows 11 and Windows 10 22H2 or
later):

.. code-block:: powershell

   wsl --install -d Ubuntu          # once, in a PowerShell as administrator; then restart

then, in the Ubuntu terminal:

.. code-block:: bash

   curl -L -O https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
   bash Miniforge3-Linux-x86_64.sh -b && ~/miniforge3/bin/conda init && exec bash
   conda create -n pytec3d-m -c bitteal -c conda-forge pytec3d-m
   conda activate pytec3d-m

The Windows drives are under ``/mnt/c``, ``/mnt/d``, ... (work in the Linux home folder for speed); a ParaView
installed on Windows opens the results through ``\\wsl$``.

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
     conda create -n test -c ./output -c conda-forge pytec3d-m   # a fresh environment from them

  On Windows, first ``conda/build_windows.sh`` in an MSYS2 UCRT64 shell (its header lists the MSYS2 packages and the
  environment it needs; the ``windows`` job of the workflow runs it), then the same ``rattler-build`` with
  ``PYTEC3D_WINDOWS_STAGE`` set to its stage directory.

* **Tests and checks**: ``pytest`` (also ``mpiexec -n 2 python -m pytest``), ``ruff check .``,
  ``python tools/set_version.py --check`` (the version: ``VERSION`` is the single source).

A first run
-----------

A first analysis, on a copy of an example (see :doc:`examples/index`):

.. code-block:: bash

   cp -r examples/coil_2D_avolt ~/first_run && cd ~/first_run
   python macro.py
   ls output          # the ParaView files of the steps
