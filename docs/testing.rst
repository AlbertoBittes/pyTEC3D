Testing and Benchmarks
======================

An installation of pyTEC3D is **validated** against the benchmark references with
``python pyTEC3D_APDL_benchmarks/bench.py validate`` (:doc:`installation`): the installed code runs the benchmark cases
and is compared with stored ANSYS Mechanical APDL results, about 10 minutes, without ANSYS. The validation fails when a
case is out of tolerance, and prints one summary table per suite (three suites):

* the **field formulations** against MAPDL on 23 analyses: 2D and 3D, nodal and edge elements on hexahedra, prisms
  and pyramids, stranded coils, massive and circuit-coupled conductors, time-integrated formulations, iron with a B-H
  curve;
* the **scalar-potential formulations** (``PHI3D_nodal``, ``TPHI3D_edge``, ``TPHI2D_edge``) against analytical
  solutions, the A, V-A types and MAPDL: magnetostatics with B-H curves and magnets, eddy currents with cuts and
  fixed-T coils, superconductor power laws (Bean's and Norris's AC losses, Jc(B));
* the **plasma algorithm** (:mod:`pytec3d.algorithm`) against `APEC <https://github.com/Fusion4Energy/APEC>`_, the
  APDL implementation of the same algorithm [APEC2018]_ [APEC2019]_ [APEC2020]_, on ITER equilibria and vertical
  displacements in 2D and 3D, with halo currents and stranded coils.

The same validation runs again with ``pytest tests/test_benchmarks.py -s``.

Besides the benchmarks there are small, fast **unit tests**:

* Python (``tests/``, ``pytest tests --ignore tests/test_benchmarks.py``, a few seconds): selections, meshes, tree
  gauge, cuts and the parser of the element library; with the solver installed also boundary conditions, couplings,
  restart, threads, the symmetry check and failed solves (skipped without it).
* C++ (``solver/tests/``, built with ``-DPYTEC3D_BUILD_TESTS=ON``, run by ``ctest``): curves, expressions, kernels, time
  schemes and the symmetry check.

The CI (``.github/workflows``) runs ruff, mypy and the Python tests without the solver (``checks.yml``), and on the
packages it builds the C++ tests, all the Python tests and the benchmarks (``conda.yml``). The benchmark repository is
private: the CI reads it with the secret ``BENCHMARKS_TOKEN``.

Once a week (``weekly.yml``) the tests also run on a solver compiled with **sanitizers** (memory errors, undefined
behaviour: ``-DPYTEC3D_SANITIZE=address,undefined``) and with **coverage** counters (``-DPYTEC3D_COVERAGE=ON``), and
``tools/performance.py`` times three small models and compares them with the last good run. With Open MPI the address
sanitizer needs ``OMPI_MCA_memory=^patcher``.

Everything else about the benchmarks (the cases and their inputs, the MAPDL / APEC models, the stored references, the
tolerances, the options of the validation, the parametric studies, the assumptions and the open points) lives in the
benchmark repository `pyTEC3D_APDL_benchmarks <https://github.com/AlbertoBittes/pyTEC3D_APDL_benchmarks>`_, the git
submodule ``pyTEC3D_APDL_benchmarks`` of pyTEC3D. Start from its `README
<https://github.com/AlbertoBittes/pyTEC3D_APDL_benchmarks/blob/main/README.md>`_; the comparison choices are in
`ASSUMPTIONS.md <https://github.com/AlbertoBittes/pyTEC3D_APDL_benchmarks/blob/main/ASSUMPTIONS.md>`_ and what is
still open in `OPEN_POINTS.md <https://github.com/AlbertoBittes/pyTEC3D_APDL_benchmarks/blob/main/OPEN_POINTS.md>`_.
