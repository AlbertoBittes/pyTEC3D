# MFEM solver checks (development, pre-pytest)

MPI scripts checking the Python solver on PyMFEM (`pytec3d.fem`). They run without the VTK-based `pytec3d/__init__`
(a stub package) and need PyMFEM and the extension `_mfem_ext` (python/ext/mfem_ext.cpp) on `PYTHONPATH`:

    E=$CONDA_PREFIX   # the pytec3d env (MPI, hypre, pybind11)
    mpicxx -O2 -shared -fPIC -std=c++17 -I<dir of swigpyrun.h> python/ext/mfem_ext.cpp -o <ext dir>/_mfem_ext$(python3-config --extension-suffix) \
        -I.deps/mfem-4.10/include -I$E/include $(python -m pybind11 --includes) -L.deps/mfem-4.10/lib -lmfem \
        -Wl,-rpath,.deps/mfem-4.10/lib -L$E/lib -lHYPRE -Wl,-rpath,$E/lib
    PYTHONPATH=build/pymfem-site:<ext dir>:element_library mpiexec -n 2 python python/tests/fem_checks/check_1_test.py 10

| script | checks | expected |
|---|---|---|
| check_1_test.py n | AVA3D_edge magnetostatics vs hand-built MFEM (curl curl + 1e-8 mass, MUMPS) | B equal to 1.7e-9, orders 1-2 |
| check_2_test.py n order solvers rho tol | transient A-V: CG / GMRES / MUMPS | B equal to ~1e-9 |
| check_2_perf.py n order solver | timing of the transient A-V steps | |
| check_2_2d_test.py | AVA2D_nodal planar / axisymmetric: exact solutions, Js source vs hand-built | 1e-13 |
| check_2_tphi_test.py n order [neumann] | AVA3D_edge vs TPHI3D_edge (ETYPES=... also AVA3D_edge_timint) | converge to each other (neumann: same box condition) |
| check_2_tphi2d_test.py n order | AVA2D_nodal vs TPHI2D_edge | 3e-6 at 40, order 2 |
| check_2_phi_test.py n order | PHI3D_nodal vs AVA3D_edge magnetostatics with iron | converge to each other |
| check_4_circuit_test.py n order | coil circuit (VOLT, EMF scalars): static == Js model; RL transient == lumped recurrence; coil + plate Krylov == MUMPS == GMRES | 1e-15; 1e-14; 3e-13 |
| check_4_periodic_test.py n order | MakePeriodic: translation == natural faces; 180 degree rotation == full model | 7e-13; 1e-16 |
| check_4_ring_test.py n order neumann | ring in a switched field: A-V vs T-phi with a CUT_LAYER (ring current scalar) | converge to each other (~1e-3 at n 20 order 2) |
| check_4_cc2d_test.py n order | AVA2D circuit-coupled conductor: V = R I, A == Js model (planar); axisymmetric V vs log formula | 1e-16 |
| check_5_law_test.py n order J0 | bh_curve (numba): straight line == linear model; saturation: Newton quadratic (Picard for comparison) | 8e-16; 7 it to 1e-14 |
| check_5_phi_law_test.py n order J0 | nonlinear AVA3D_edge (bh_curve) vs PHI3D_nodal (bh_curve_h), coil + saturated iron | 4% -> 0.24% |
| check_5_output_test.py | ParaView / VisIt collections; B (L2, solution order) == curl A | exact |
| check_6_nodal_test.py n order [mur] | AVA3D_nodal (vector H1, gauge penalty) vs AVA3D_edge magnetostatics, anisotropic iron; A = 0 on all the faces or the tangential components (component conditions) | air: 4e-11 (tangential); iron: 7.5% -> 3.3% (n 8 -> 16, nodal A at iron corners) |
| check_6_nodal_av_test.py n order [all] | AVA3D_nodal vs AVA3D_edge eddy currents, tensor rho, switched uniform field; tangential conditions (all: every component, a non-converging gauge error ~1%) | t = 0.08: 1.2e-3 -> 8.4e-5 (n 10 -> 20) |
| check_6_nodal_periodic_test.py n order | rotational periodicity of vector H1 on MakePeriodic meshes: cylindrical components (set_rotation_axis) vs full model; annulus 90 degrees, box 180 degrees with the axis; Cartesian components for comparison | annulus 3e-5 -> 1.6e-6, box with axis 4.8e-4 -> 8.3e-5 (n 6 -> 12); Cartesian 10%, 30% |
| check_7_model_io_test.py write\|read dir | model files (Model.write / read: serial MFEM mesh + grid functions + model data JSON) of a model set up with the selections; written on 2 ranks, read on 1 / 3 | the same solution: 1.8e-15 / 4e-14 |
| check_8_amr_test.py [fraction] | adaptive refinement (Model.read(nonconforming=True), DofSystem.refine: recovery indicator, non-conforming hexahedra, MFEM transfer of the model and the state) on the two-wires nodal case, 4 ranks | more elements; carried A = coarse A at random points (GSLIB probe) 1e-16; next step solved; fixed DOFs exact |
| check_6_gmsh_test.py [order] | Gmsh import (MFEM reader, physical groups -> ids_from_attributes), MFEM data/nested_cubes.msh, uniform field | mur = 1: B = B0 to 7e-13 (1, 3 ranks) |

Laws need numba (and scipy for its linear algebra) on PYTHONPATH: `pip install --no-deps --target build/numba-site numba llvmlite scipy`.

Benchmark ports (examples_mfem/, vs the MAPDL references of pyTEC3D_APDL_benchmarks, fields and tolerances of each
case's manifest): `coil_3D_avoltemf_edge.py` (np 1, 4), `coil_3D_avoltemf.py` (np 1, 4), `simple_2D.py <case>` (the
9 2D cases of the simple suite, np 2). They are written with the selection commands (fem/selection.py), as the old
macros, and read the cases through MFEM model files (convert.to_mfem, Model.read; work files in examples_mfem/output).
