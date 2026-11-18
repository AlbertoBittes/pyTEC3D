# pyTEC3D on MFEM + PyMFEM: design of the transition

Branch `pymfem-api` (from `mfem-backend` cf5a005b). Status and decisions as of 2026-11-17.

## Goal

Replace the VTK unstructured grid as the data model of pyTEC3D with MFEM objects shared between the Python API (PyMFEM)
and the C++ solver, and work with finite element spaces of arbitrary order (H1, Nedelec, Raviart-Thomas, L2) instead of
VTK cells and point/cell arrays. VTK and ParaView become optional viewers; GLVis and VisIt read MFEM output natively.

Results are compared with the MAPDL benchmarks by matching fields (sampling), not by reproducing the APDL elements:
serendipity cells (HEX20, WEDGE15, PYRAMID13) are no longer represented; meshes are converted.

## Decisions

| Topic | Decision |
|---|---|
| Data model | `mfem.ParMesh` (PyMFEM) + finite element spaces + `ParGridFunction` fields; ids and parameters per element as NumPy arrays (element attributes for regions). No VTK in the API. |
| Python <-> C++ | One shared `libmfem.so` (MFEM 4.10). The pybind11 solver module borrows PyMFEM objects through SWIG's runtime (`SWIG_TYPE_TABLE=PyMFEM`, type-checked `SWIG_ConvertPtr`). Python owns the objects. |
| Element orders | Arbitrary order H1 / ND / RT / L2, per field, from the element library weak forms (trial/test operators unchanged). |
| BCs and loads | Selection -> coefficient: selections are entity sets (elements, boundary faces, edges, vertices); a constant, a Python function of x or a GridFunction is assigned to a selection and projected by the solver (essential DOFs / linear forms). |
| Periodicity | Topological, `Mesh::MakePeriodic` with a vertex map built from a translation or a rotation (sector cuts on any plane). Exact at any order for H1 scalars and Nedelec (edge circulations are rotation invariant). |
| Anti-periodicity | Signed constraint between the matched DOFs of the two cuts (MFEM `ConstrainedSolver` family or the existing reduced system x = P_c y). |
| Circuits | No CP arrays. Global scalar unknowns (VOLT, EMF, V of circuit-coupled conductors, currents) as an extra block of the system (`BlockOperator`, `HypreParMatrixFromBlocks` for the monolithic MUMPS path); coupling vectors assembled as `ParLinearForm`s over the coil regions; AMPS / CURR become loads on these unknowns. |
| CP couplings | Removed from the API: periodic -> MakePeriodic, circuits / floating conductors -> scalar unknowns, other ties -> typed constraints. |
| 3D nodal A | `AVA3D_nodal`, `AVA3D_nodal_timint` dropped; node rotations dropped (only needed for nodal vector A on rotated cuts). |
| Nodal / centroid outputs | Dropped: derived fields are GridFunctions in their natural space (B = curl A exactly in RT_{p-1} via the discrete curl, H, E, J in ND / L2 by projection), evaluated by the viewers. |
| Viewers | GLVis (exact, live socket), VisIt (MFEM reader), ParaView via `ParaViewDataCollection` (high-order VTU) or, later, vtkCellGrid. |
| Platforms | Linux, macOS and Windows (Windows PyMFEM source build is a risk item). |

## Verified so far (2026-11-17)

- MFEM v4.10 builds with `solver/mfem/build_mfem.sh` (`MFEM_REF=v4.10`, prefix `.deps/mfem-4.10`); the solver of
  `mfem-backend` compiles against it without changes (`build/solver-pymfem`).
- PyMFEM 4.10.0.1 (no 4.9 release exists) builds from source against that MFEM, parallel only:
  `pip install --no-deps --target build/pymfem-site .deps/src/PyMFEM -C"with-parallel=Yes" -C"no-serial=Yes"
  -C"mfem-prefix=.deps/mfem-4.10" -C"mfem-source=.deps/src/mfem-4.10" -C"hypre-prefix=$CONDA_PREFIX"
  -C"metis-prefix=$CONDA_PREFIX" -C"CC=..." -C"CXX=..." -C"MPICC=..." -C"MPICXX=..."` (MPI wrappers of the env);
  imports without numba / scipy. It links the same libmfem, hypre and MPI as the solver.
- Interop spike (2 MPI ranks): C++ reads a PyMFEM `ParMesh` and writes a `ParGridFunction` in place, seen in Python
  through `GetDataArray()`; wrong types raise `TypeError`.
- Pitfalls: `int(obj.this)` is not the C++ address; PyMFEM does not keep FE collections alive (hold references);
  SWIG runtime header from SWIG 4.5.1 (`swig -python -external-runtime`) with `#define SWIG_TYPE_TABLE PyMFEM`.

## Architecture: a Python solver on PyMFEM (decided 2026-11-17)

The C++ solver (`solver/`, ~14k lines: VTK import, DOF numbering, point addressing, assembly loops, reduced system) is
retired. Everything it did that MFEM already does is done by MFEM, driven from Python:

| Concern | Python + MFEM |
|---|---|
| Mesh, partition | `mfem.ParMesh` (converters from VTU / cdb / Gmsh; `MakePeriodic`) |
| Regions | element attribute = one id per unique (TYPE, MATERIAL, CONSTANT, COORDINATE_SYSTEM) combination; the model keeps the table attribute -> ids |
| Spaces | `ParFiniteElementSpace` per field: H1 / ND / RT / L2 at the element-type order (`option2`), restricted to the regions where the field is active |
| Weak forms | the element library JSON terms mapped to MFEM integrators (table below), coefficients piecewise per attribute (`PWConstCoefficient`, `PWMatrixCoefficient`, ...) |
| Transient | theta scheme on K u + C du/dt (+ M d2u/dt2) = F in Python; K, C, M assembled once when linear |
| Nonlinear laws | Newton in Python; nu(B) and dnu/dB as numba-compiled coefficients depending on curl A (PyMFEM `mfem.jit`) |
| Circuits | scalar unknowns as extra blocks (`BlockOperator`; `HypreParMatrixFromBlocks` for the direct solver) |
| Constraints | essential true DOFs (`FormLinearSystem`), anti-periodic ties as signed constraints |
| Linear solvers | MUMPS (MFEM's `MUMPSSolver`), hypre AMS / BoomerAMG + PCG / GMRES |
| Outputs | `ParGridFunction`s; derived fields by MFEM projections / discrete operators (B = curl A in RT) |

Term mapping (u trial, v test; families of the spaces):

| Term | ND x ND | H1 x H1 | H1 -> ND |
|---|---|---|---|
| (c curl u, curl v) | `CurlCurlIntegrator` (scalar / matrix c) | 2D out-of-plane: `DiffusionIntegrator` (R^T c R) | |
| (c u, v) | `VectorFEMassIntegrator` | `MassIntegrator` / `VectorMassIntegrator` | |
| (c grad u, grad v) | | `DiffusionIntegrator` | |
| (c grad u, v), (c u, grad v) | | | `MixedVectorGradientIntegrator`, its transpose |
| (f, v), (f, curl v), (f, grad v) | `VectorFEDomainLFIntegrator`, `VectorFEDomainLFCurlIntegrator` | `DomainLFIntegrator`, `DomainLFGradIntegrator` | |

dt(...) terms go to C; the same term kinds give M. Axisymmetric 2D: r weights in the coefficients.

The only compiled code left: a small pybind11 extension (`pytec3d._mfem_ext`) for what PyMFEM lacks - MFEM's
`MUMPSSolver` handed to PyMFEM as an `mfem.Solver` (prototype: 30 lines, SWIG runtime interop) - and, if numba is not
acceptable, the nonlinear law coefficients.

Prototype (2026-11-17, scratchpad `curlcurl.py`): curl curl E + E = f on the unit cube, ND orders 1-3, pure Python +
MUMPS extension, 2 ranks: correct convergence (L2 error / 4, 8, 16 per halving of h), 45k DOFs order 3 assembled in
1.3 s (Python callback coefficients) and factorized in 0.5 s.

## Decisions on solvers and laws (2026-11-17)

- No gauge: singular curl-curl systems are solved with hypre AMS + Krylov on a right-hand side made compatible
  (b <- b - M G L^-1 G^T b). The preconditioner is reused while the matrix does not change (same criteria as the
  current solver), so a step costs a few iterations. To check: AMS on the circuit-coupled systems; if it works
  there, MUMPS can be dropped.
- Nonlinear laws: numba (PyMFEM JIT coefficients).
- Element library expressions: no compiled expression code. Values constant per region are evaluated once in Python
  (expressions.py) into MFEM piecewise coefficients; anything varying in space or with the solution is built from
  MFEM objects (coefficient algebra: Product / Sum / MatrixVectorProduct coefficients, GridFunction coefficients) and
  `mfem.jit` (numba) for the laws.

## Linear solvers: findings (2026-11-17, phase 2)

Ungauged systems, solved by Krylov + AMS / AMG (scripts: `python/tests/fem_checks/`):

- **Potential transform.** Block-diagonal AMS / AMG fails on ungauged A-V and T-phi (the kernel (grad phi, -c phi)
  couples the blocks). With A' = A + alpha G V the system is block diagonal where both fields exist (V redundant);
  the preconditioner T diag(AMS, AMG) T^T (Python `PyIterativeSolver`) captures it. alpha is found from the blocks
  (A-V 1/c_v, A-V time-integrated 1, T-phi -1) and checked to 1e-8; potentials whose gradient touches an essential DOF
  of the edge field (phi on the conductor surface, n x T = 0) are left out of the transform.
- **Zero-conductivity regions.** AMS of a block with mass in the conductors only is singular: built on the block +
  1e-4 relative mass in the other regions (an SPD preconditioner of the exact block). hypre's own option
  (`HYPRE_AMSSetInteriorNodes`, wrapped in the extension) is slower.
- **Consistency.** History terms are consistent with the kernel only to the tolerance of the last step: the
  right-hand side is projected exactly (b_V -= b_V - alpha G^T b_A on the redundant potentials; the edge-field
  right-hand side cleaned of the gradients vanishing on the conductors). Without it CG drifts and diverges.
- **Stopping.** The V rows scaled (A-V: theta dt) make the systems symmetric: CG. Zero initial guess (a warm start
  makes the relative tolerance meaningless); iterative refinement on the TRUE residual (the preconditioned one is
  inflated by AMS near-kernels), stopped when no progress. MUMPS: regularized (1e-10 mass on singular blocks, LDL^T)
  + refinement on the exact operator.
- **Block triangular systems** (static A-V, static T-phi, PHI3D): exact block substitution with one CG per block -
  PHI3D at 270k DOFs: 185 s (GMRES) -> 3.8 s.
- **MPI**: cache keys over local DOF lists must be global (allgather): a mismatch deadlocks (one rank assembling
  collectively).
- 270k DOFs, 8 ranks, A-V order 1: AMS-CG 2.5 s first step, 1.5 s after a dt change, 0.66 s per reused step; MUMPS 10 s
  per factorization, 0.17 s per reused step.
- Open: T-phi with a pure Neumann phi (pinned at one vertex) takes more iterations (100-220); circuit-coupled systems
  (phase 4).

Verification (all orders 1-2, 2-8 ranks):

| check | result |
|---|---|
| AVA3D_edge magnetostatics vs hand-built MFEM | 1.7e-9 |
| transient A-V: CG vs GMRES vs MUMPS | 1.4e-9 |
| AVA2D planar / axisymmetric exact solutions; Js source vs hand-built | 1e-13 |
| AVA3D_edge vs TPHI3D_edge, plate in a switched field, same box condition | 1e-4 at n 20 order 2 (24% -> 1e-4 with refinement) |
| AVA3D_edge vs AVA3D_edge_timint | 3e-16 |
| AVA2D_nodal vs TPHI2D_edge | 3e-6 at 40 x 40 order 2 |
| PHI3D_nodal vs AVA3D_edge, coil + iron mur 100 | 28% -> 3.7% (corner singularities) |

## Status

`python/src/pytec3d/fem/`: expressions.py, library.py, model.py, coefficients.py, system.py, time_scheme.py;
`python/ext/mfem_ext.cpp` (MUMPS solver, AMS interior nodes; built by hand for now); checks in
`python/tests/fem_checks/`.

- Phase 1 done.
- Phase 2 done: K / C / M blocks of any number of fields, theta method and Newmark (as the C++ solver), state u, v,
  a; matrix / preconditioner reuse; element loads refreshed per step; all element types except the circuit domains
  (STRANDED_COIL, CIRCUIT_COUPLED_CONDUCTOR: phase 4) and CUT_LAYER couplings (phase 4): AVA3D_edge(_timint),
  AVA2D_nodal(_timint) planar and axisymmetric (out-of-plane A: R^T c R diffusion, axisymmetric cross terms and
  1/r mass as MFEM coefficient algebra on the mesh nodes), TPHI3D_edge, TPHI2D_edge, PHI3D_nodal. Terms apply only
  where their fields exist (as the C++ generator).
- Early phase 3 helpers: `add_essential_boundary` (value coefficient), `add_essential_interface` (n x T = 0 on the
  conductor surface: DOFs touched by both sides, from mass diagonals), `add_boundary_load` (natural conditions,
  2D weighted), `essential_tdofs` (fixed DOFs).
- Phase 4 (2026-11-17):
  - **Scalar unknowns** (`ScalarUnknown`): a group of DOFs of a field sharing one value through a shape vector z,
    u = u_free + sum z_k s_k - the MFEM-native replacement of the CP couplings. VOLT / EMF of a coil (z = 1 on its H1
    DOFs, one group per CONSTANT id), V of a 2D circuit-coupled conductor, the current of a T-phi cut layer
    (`add_cut`: z = grad c on the layer). `fixed` (imposed value), `load` (CURR / AMPS), `value`, `reaction`.
  - **Bordered solve**: the field system S (Krylov + AMS, unchanged) gives u = S^-1 (b - B s); the scalar equations a
    small dense system (D - C^T S^-1 B) s = g - C^T S^-1 b; S^-1 B is reused with S. AMS never sees the circuit, so
    the "AMS on unsymmetric circuit systems" question is answered: CG (symmetrized) and GMRES (unsymmetric) with AMS
    agree with MUMPS to 3e-13. The rows (C^T, and the C / M rows of the history) act through their part consistent with
    the kernels: a gauge component of the solution must not enter the circuit equations (RL recurrence exact to
    1e-14 only then).
  - Per-element coordinate systems (rotated vector / tensor parameters as L2 coefficients): coil T along a loop.
  - **Periodicity**: `fem/periodic.py`, vertex maps of translations and rotations (cuts by boundary attributes or
    coordinate predicates, maps composed), `Mesh::MakePeriodic` on the serial mesh. Exact for Nedelec at any order
    (no node rotation). Limit: an element cannot touch both cuts (a quadrant with one element at the axis).
  - **Anti-periodicity: not done (phase 4b).** Design: reduction u = P y, P (+-1) from the element DOF maps of the
    periodic and non-periodic meshes (same partition), operator P^T S P (hypre RAP); AMS with the reduced discrete
    gradient P^+ G P_h1 (and Pi matrices at order > 1) through the extension (HYPRE_AMSSetDiscreteGradient /
    SetInterpolations).
  - Open: T-phi with pure Neumann phi and cuts takes 100-300 CG iterations (AMG on the phi block); MUMPS needs the same
    consistency treatment as Krylov (done: transforms computed for both).

- Phase 5 (2026-11-17):
  - **Expressions are Python** (user decision): the element library and the laws hold Python expressions on numbers
    and numpy arrays (`np.linalg.inv(mu0 * mur)`, `nu @ b_r`, `curve.value(b) / b if b > 1e-14 else curve.slope(0)`,
    `np.outer(B, B)`); the C-like language and its parser are gone (converted once, `expressions.py` evaluates with
    `eval`). Region-constant values are evaluated once with numpy; the laws put the same text in a generated function
    compiled by numba (`curve.value` -> table helpers) - no code generation of C++, no interpretation per point.
    Note: the retired C++ generator (`solver/tools/generate_registries.py`) no longer reads the library.
  - **Laws** (`laws.py`): selections from the model data (MATERIAL / CONSTANT / TYPE ids), secant / tangent as numba
    MFEM coefficients (`mfem.jit.matrix(..., dependency=(input,))`) of the input field coefficient (`fields.py`),
    compiled once and cached. Terms with a replaced coefficient leave the linear matrices; Newton: each iteration a
    linear step with the Jacobian and the extra right-hand side (K_T - K_S) u_k + (C_T - C_S) v_k (all the machinery
    - bordering, consistency, AMS - unchanged); `newton_jacobian = "secant"` gives Picard. numba + scipy (BLAS for
    numba) installed outside the env (`build/numba-site`).
  - **Derived fields** (`fields.py`): any nodal / element field of the library (B, H, E, Jt) as an MFEM coefficient
    built from its kernels (Curl/Gradient/GridFunction coefficients x piecewise coefficients) - the law inputs and
    the outputs; projected on L2 of the solution order (exact for curl / grad of the solution).
  - **Outputs** (`output.py`): `ParaViewDataCollection` (high-order VTU series) and `VisItDataCollection` (VisIt, GLVis),
    the DOF fields in their spaces + derived fields.
  - Verified: straight-line B-H == linear (8e-16); Newton quadratic in saturation (7 iterations to 1e-14); nonlinear
    A vs H formulations converge to each other (4% -> 0.24%).
  - Not done: laws on F terms, curves with arguments (power_law_jb), analytic curves, laws in 2D axisymmetric curl
    cross terms, Newton damping / line search; preconditioner reuse across Newton iterations.

- Phase 6 (in progress, 2026-11-18):
  - `vtu.py`: VTK XML reader in numpy (no VTK): ascii / base64 / appended, zlib; checked equal to VTK.
  - `convert.py`: VTU -> MFEM mesh, corner topology, orientation fixed, quadratic geometry kept (order-2 nodes from
    the cell's own serendipity / P2 map: HEX20, WEDGE15, TETRA10, PYRAMID13, QUAD8, TRI6), ids and cell data,
    element rotations of the coordinate systems (pytec3d.coordinate_system, numpy). Exact sector volume. `distribute`:
    ParMesh + local -> serial element map (by centres: GetGlobalElementNum is NOT the serial index).
  - `select.py`: boundary faces / elements / vertices by coordinate predicates (`cylindrical()`), selections ->
    boundary attributes. Points from the element transformations (the vertex array is wrong on periodic ParMeshes).
  - Rotational periodicity and AMS: the vector auxiliary space of AMS is interpolated from a rotation invariant
    frame (e_r, e_theta, e_axis; `set_rotation_axis`, extension `ams_set_interpolations`): with Cartesian
    components AMS is inconsistent on the cut and CG breaks down.
  - First benchmark on the new solver (`examples_mfem/coil_3D_avoltemf_edge.py`): 30 degree sector, stranded coil
    circuit (VOLT / EMF), passive ring, cyclic symmetry, 4 transient steps vs MAPDL: B 1.6 %, Jt <= 6e-4,
    VOLT / EMF <= 9e-4 (tolerances 2 % / 2 % / 1e-3), the same on 1, 4, 8 ranks; a full 360 model (12 copies) gives
    the same per sector.
  - Pitfalls found: PyMFEM `ElementTransformation.Transform(ip, x)` does not fill x (it returns the point); collective
    MFEM calls must run in the same order on all ranks (no iteration over sets of strings: hash randomization per
    process swapped VOLT / EMF halo exchanges); per-element coefficient decisions must be global. Splitting axis
    wedges makes the mesh non-conforming (not needed: MakePeriodic accepts elements touching one cut and the axis).
  - (fixed 2026-11-18, see phase 6b) 4 ranks, steps 2-3 of the coil case: CG reached the iteration cap;
    VTK volumes: vtkCellSizeFilter treats curved HEX20 / HEX27 as straight (no factor 12 seen in VTK 9.7).

## Phases

0. Foundation (done): MFEM 4.10, PyMFEM from source, shared-object interop, MUMPS extension, H(curl) prototype.
1. Python solver core: model (mesh + ids -> attributes), spaces from the element library, term -> integrator assembly,
   static linear solve, DOF fields as grid functions. First target: AVA3D_edge magnetostatics vs the current solver.
2. Transient (theta scheme, C, M), all element types (2D, axisymmetric, A-V, T-phi, phi).
3. Boundary conditions and loads on selections (coefficients, essential DOFs, linear forms).
4. Periodicity (MakePeriodic + rotation mapper), anti-periodic constraints, circuits (scalar unknown blocks).
5. Nonlinear laws (Newton, curves), derived fields, outputs (GLVis, VisIt, ParaView data collections).
6. Python API: mesh import / converters (VTU, cdb, Gmsh), selections, model editing, examples, tests.
7. Algorithms (plasma equilibrium, toroidal maps) on MFEM.
8. Benchmarks: field matching against MAPDL by sampling.
9. Packaging: conda recipes (MFEM 4.10 + PyMFEM from source + extension; Linux, macOS, Windows), CI.
   User request (2026-11-17): first a **single-node pip wheel**, threads only, no MPI headaches, the user works on the
   whole grid; then the fully parallel conda / cluster build. Plan: the same code and the same PyMFEM *parallel*
   build run as ONE process (no mpirun: MPI singleton init), hypre and MFEM built with OpenMP; the wheel bundles MPI
   (the PyPI mpich / impi_rt wheels, mpi4py wheels) - a truly serial MFEM build (mfem.ser) has no hypre, so no AMS /
   BoomerAMG, which the solver needs. On one rank ParMesh holds the whole grid (no partition logic for the user);
   threading: hypre AMG / AMS setup and solve (OpenMP), MFEM partial assembly where available, numba laws (parallel
   loops). Verified 2026-11-17: the solver runs as a plain `python` process (no mpiexec, MPI singleton), same results.
   The current hypre / MFEM builds have no OpenMP; MFEM's legacy OpenMP mode is deprecated (threads through the "omp"
   device backend, partial-assembly kernels only), so the threads would be hypre's (built with OpenMP: AMG / AMS
   setup and solve) plus numba. To check: the OpenMP speed-up of hypre AMS; the wheel build (cibuildwheel,
   scikit-build-core) with bundled MPICH.

- Phase 6b (2026-11-18): **vector H1 fields** (AVA3D_nodal back; the space of displacements for elasticity).
  - `vector_h1.py`: a nodal vector field is an `H1^dim` space byNODES; every operand is a linear map of
    w = [u, grad u] (value, grad, curl = eps grad, div), a term w_v^T D w_t with D = P_v^T C P_t, split per
    (test, trial) component into Mass / MixedDirectionalDerivative (and transpose) / Diffusion integrators on the
    scalar space, the blocks joined by HypreParMatrixFromBlocks (= the byNODES true DOFs). Exact for tensor
    coefficients (verified against VectorCurlCurl / Elasticity(lambda, 0) and an exact tensor energy to 1e-16).
    Loads the same with a trial of width 1. BoomerAMG with SetSystemsOptions.
  - Component conditions: `add_essential_boundary(..., component=c)` (tangential A on box faces, symmetry planes).
  - **Rotational periodicity on MakePeriodic meshes** (MFEM ties DOF values only: right for scalars, Nedelec, RT,
    and translations of vector fields; wrong for Cartesian components under a rotation; MFEM has no rotated
    identification - its alternatives are constraint solvers / a prolongation with RAP, off the periodic mesh):
    with `set_rotation_axis` the field is in cylindrical components, u = Q(x) u~, so the tied values are the same
    rotated vector at any sector angle. D~(x) = L_v^T D L_t (grad u = Q grad u~ + grad Q u~) as numba coefficients of
    the region data packed in vector coefficients (four compiled kernels; ~0.15 s per block coefficient). On the
    axis u~_r = u~_theta = 0 (exact for (anti)periodic fields). Derived fields (value, curl, div) map back to Cartesian.
  - Results: nodal vs edge magnetostatics in air 4e-11 (tangential conditions); with iron the known nodal-A error at
    iron corners, 7.5 % -> 3.3 % (n 8 -> 16); eddy currents (tensor rho) 1.2e-3 -> 8.4e-5 (n 10 -> 20). Sector vs full
    model: annulus 90 degrees 3e-5 -> 1.6e-6, box 180 degrees with the axis 4.8e-4 -> 8.3e-5 (n 6 -> 12); Cartesian
    components on the same meshes 10 % / 30 % wrong.
  - Boundary conditions of the gauge: fixing all the components of A on a box (A_n too) over-constrains the penalty
    gauge (div A harmonic, not zero): 41 % (magnetostatic bar coil through the box), ~1 % non-converging (eddy case).
    Fix the tangential components; the natural condition nu div A = 0 holds then.
  - Newton convergence is measured in the energy norm of the step operator: the kernel (gradient) component of an
    ungauged edge solution moves with round-off changes of the law matrices (B does not), ||du|| never converged.
  - Open: laws on vector H1 terms; tangential (non-component) conditions on oblique faces in cylindrical components;
    elasticity element types on this machinery; AMG iterations of the gauged nodal A (100-350) - try
    SetElasticityOptions / a nodal auxiliary space.
  - **CG criterion** (fixed the 4-rank iteration caps of the coil case: 10000 / 14006 -> 17 / 74 iterations): MFEM's
    CGSolver stops on the preconditioned norm (B r, r) relative to its start; AMS on a singular block (regularized by
    a 1e-4 mass) amplifies the round-off kernel part of r by ~1e4, that norm stalls above the tolerance. `_PCG`
    (system.py): the same iteration in Python, stopping on |b - A x| <= rel |b|; refinement corrections ask only
    the reduction they need. The consistency projections themselves were converged (checked).
  - Gmsh: MFEM reads .msh (2.2 / 4.1) itself (`convert.read_mfem`); physical groups are attributes, their names in
    `mesh.attribute_sets` (`attribute_names`, `boundary_attributes`), the Model ids from them `ids_from_attributes`.
  - Second benchmark: `examples_mfem/coil_3D_avoltemf.py` (AVA3D_nodal, 30 degree sector, vector H1 A in
    cylindrical components on the MakePeriodic mesh, A = 0 on the outer faces as the MAPDL model, V = 0 at one ring
    DOF) vs MAPDL SOLID97, the fields of its manifest: A at the nodes 1.15e-3 (tol 3e-3), B 3.0e-3 (2e-2),
    Jt 1.8e-3 (2e-2); the same on 1 and 4 ranks (the C++ solver: 1.83e-3, 2.74e-3, 1.83e-3). Point values on a
    periodic mesh: FindPoints misses the slave cut (its vertex coordinates are the master copies) - evaluated at the
    master image, A(R x) = R A(x). The MAPDL nodal reference has no terminal VOLT / EMF (not compared).
