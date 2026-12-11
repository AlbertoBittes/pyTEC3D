# pyTEC3D on PyMFEM: state, decisions, open points (2026-12-11)

The branch `pymfem-api` is pyTEC3D as a pure Python code on MFEM through PyMFEM. It has no VTK, no libMesh and no C++
solver. The port went in two series of steps, both done:

* the de-APDL steps 1-12 of 2026-12-04 to 12-09: nodal 3D A dropped, coils as circuit elements, named formulations,
  selections as values, no coordinate systems, typed materials, time, results, divergence-free sources, the
  formulations in Python;
* the minimal-API steps 1-11 of 2026-12-09 to 12-10 (branch api-minimal, merged): plain dataclasses with public
  attributes, few classes, MFEM objects where possible, selections that follow the model.

Since then (2026-12-10 / 11) there are:

* generic nonlinear laws;
* one quadrature rule for every integrator;
* the block lower-triangular preconditioner;
* loads that follow the lists;
* coil directions at the quadrature points;
* T0 sources;
* MFEM classes in place of our own (user, standing rule: "use as much as possible already existing mfem stuff, even
  if you have to adapt a bit what you do").

This file is the current state. The history of every step (the APDL layer removed, the intermediate designs, the
measurements behind the choices) is in git: the previous roadmap and the transition design
(`docs/design_pymfem_api.md`, deleted) at commit ab239bab.

## 1. State

### Model and selections

* `Model(mesh, materials)`: the public MFEM `mesh` (serial until a system distributes it), `materials` (dict by
  attribute: attribute = material = domain) and `comm`.
  - Methods: `read` / `write` (MFEM `.mesh` only: attributes, boundary elements, attribute sets), `select`,
    `set_attribute`, `add_set` / `sets` (MFEM attribute sets), `generate_boundary`, `make_periodic` (MFEM's
    `MakePeriodic` with the vertex mapping of a `PeriodicBoundary`), `refine` (MFEM `GeneralRefinement`).
  - Mesh conversion: `python -m pytec3d.convert` (ANSYS .cdb, VTU, Gmsh -> .mesh).
* `Selection`: entities of one kind (elements, boundary elements, vertices) by a rule on the model, made by
  `model.select(attribute=, where=, nearest=, kind=)`.
  - Combined by `| & - ~` and converted by `vertices()`, `elements()`, `boundary()`.
  - The mask follows the model: it is evaluated again when the entities of its kinds change (distribution,
    refinement, periodicity, generated boundary).
  - The internals are MFEM's tables as NumPy: positions from the vertex array, vertex consistency over the ranks by
    an order-1 H1 prolongation.

### Materials and laws

* `Material(domain, properties, laws)` and `StrandedCoil` (+ `entry`, `exit`, `cut`: boundary attribute set names of
  the direction solve), `CutLayer(side)`. Plain dataclasses, nothing checked.
* Properties: numbers, 3x3 tensors or `f(x)`. There are no defaults: a missing property is a ModelError naming it.
  `M` is the remanent magnetization (B = mu0 mur H + mu0 M), required in HARD_MAGNETIC, optional (0) in the
  conductors.
* `NonlinearLaw(coefficient, inputs, curve, variables)` (`Curve`: N-D points or a function): it replaces a
  coefficient and its `_t` tangent.
  - Secant: isotropic. Tangent: along the first variable, by a forward difference.
  - Newton reassembles only the forms of law coefficients that changed.

### Formulations

`Formulation` with its records `DofField`, `Integrator`, `Term` is data:

* time order, geometry, axisymmetric;
* domains, constants;
* the DOF fields (MFEM collection, components, domains, carrier, density);
* the integrators: MFEM classes with coefficient functions and a tangent;
* body loads, boundary fluxes, vertex loads;
* output fields;
* `optional` properties;
* `t0` / `t0_walls`.

The built-in formulations are `AV(dim, axisymmetric, time_integrated, order, t0)`, `TPhi(dim, axisymmetric, order)`
(3D: t0 always) and `ReducedPhi(order, t0)`. A user derives their own.

### The system

`LinearSystem(model, formulation, lz, circuit, comm)` / `NonlinearSystem`: the constructor distributes the model and
builds everything:

* the MFEM spaces;
* the inactive DOFs (off a field's domains);
* the scalar instances (ICOIL, 2D V, ICUT, SOURCES);
* the coefficients:
  - PW coefficients by attribute where constant;
  - QuadratureFunction coefficients on one QuadratureSpace (order 2p + mesh order; +1 with pyramids) where they vary:
    laws, `f(x)`, coil directions;
* the forms (one rule for every integrator, `_native` geometry-rule wrapper).

The public API:

* the settings `rel_tol` (1e-8), `max_iter`, `newton_*`, `line_search`, `max_bisections`;
* the state `solution`, `rate`, `acceleration`, `time`;
* the methods `boundary_condition`, `boundary_flux`, `body_load` (on attribute set names), `vertex_load`,
  `vertex_constraint`, `element_constraint` (on selections), `step(to, static, theta, beta, gamma)`,
  `harmonic(frequency, phase)`, `adapt`, `integrate`, `write`, `assemble`.

### Conditions and loads

* The records live in lists on the system (`boundary_conditions`, `boundary_fluxes`, `body_loads`, `vertex_loads`,
  `vertex_constraints`, `element_constraints`), read at each step. A record removed or a value assigned changes the
  next step.
* Values: numbers, vectors, `f(x, t)` / `g(t)` (numba via `mfem.jit`; their exceptions raise a ModelError after the
  call) or MFEM coefficients.
* Boundary conditions: `GetEssentialTrueDofs` of the attribute set, `ProjectBdrCoefficient(Tangent|Normal)`.
* Body loads and fluxes: linear forms of their own.
* Floating potentials are grounded by the user (`vertex_constraint`).

### Sources

* 3D stranded coil directions: an electrokinetic solve on the coil (electrodes or a cut, `_coil_direction`), its
  current at the quadrature points. A material `T` skips it.
* T0 (`_source_field`): curl T0 = J by CurlCurl + HypreAMS + CG.
  - Walls: n x T0 = 0 on the walls of `t0_walls`' boundary conditions, free elsewhere.
  - A coil's density through the carrier (P = T0 per unit current).
  - Carried loads: the unknown SOURCES fixed to 1, recomputed when timed.
  - AV's integrator loads: curl T0.
* T-phi cuts: ICUT carried by T, P = G zeta on the layer (zeta: the same cut function as the coil cut).

### Circuits

`Circuit`: modified nodal analysis with sources (current or voltage, switched between steps), R, L, C and coils.
A coil's current is its ICOIL. The circuit is one dense block with the scalars.

### Solvers

* One HypreParMatrix: the field blocks plus a dense block on rank 0 (scalars, circuit), merged by
  `HypreParMatrixFromBlocks`. The dense couplings come from `ToHypreParCSR`.
* Gradient kernel (own, `_kernel` / `_project`):
  - the kernel gradients found from the matrix (coupled with the scalar fields);
  - the right-hand side, the Newton residual and the dense rows and columns projected M-orthogonally off them;
  - one gradient left out when all are in the kernel;
  - the harmonic keeps only the vectors free in K' and C apart.
* Preconditioners by space: ND `HypreAMS` (`TripleProductOperator(P, AMS, P^T)` on a field's active DOFs), RT
  `HypreADS` (3D), H1 / L2 `HypreBoomerAMG`, the dense block `DenseMatrixInverse` (rank 0).
  - One field: CG.
  - Several: FGMRES with `BlockLowerTriangularPreconditioner`.
* Newton is our own loop:
  - guarded extrapolated start;
  - inexact inner solves;
  - backtracking `line_search`;
  - `max_bisections` time-step halving.

### Time and harmonic

* `step`: theta method (time order 1), Newmark (time order 2), static. The step matrix K + c_v C + c_a M is cached
  and reused. The loads are evaluated at the step's end time.
* `harmonic(frequency, phase)`: (K - w^2 M + jwC) U = F with `ComplexHypreParMatrix` and FGMRES with
  `BlockDiagonalPreconditioner` diag(P, P).
  - The phasors are kept per frequency.
  - The state is set at the phase, so every reading works.
  - Loads are amplitudes at phase 0.

### Outputs

* Per output field, an L2 ParGridFunction of the order, set after each step: the terms at the quadrature points,
  L2-projected by `QuadratureLFIntegrator` / `VectorQuadratureLFIntegrator` and `InverseIntegrator` (the inverse
  mass, block diagonal).
* The field values at the points come from sparse operators made once (MFEM has no operator to the points for ND).
* `write`: ParaView collection (high-order cells; refined linear cells with pyramids).
* `integrate(field, on, dl)`. Further post-processing is the user's MFEM code.

### Adaptivity

`adapt(fraction, tolerance, field)`: a Zienkiewicz-Zhu estimate.

* eta_e = || F - P F ||_e, P the global L2 projection on continuous H1 (ParBilinearForm mass, CG + Jacobi).
* Threshold marking, `Model.refine`, the system made again in place.
* The loads, conditions and state are applied again by the user's loop.

### Around the code

* Logging as on main (`PYTEC3D_LOG_LEVEL`).
* Tests: `tests/`, serial and 2 ranks.
* Docs: user manual and theory manual on the current API; the formulations page generated.
* conda recipe: Linux + Windows; Windows untested.
* Benchmarks (pyTEC3D_APDL_benchmarks, branch pymfem-api): simple suite 26/26 and formulations suite 28/28 (with
  closed_core's t0 variants). The ITER suite is not portable.

## 2. Decisions to review

These were taken autonomously and are still live. The user's own decisions are not listed.

1. **Coil row signs.**
   - AV: `-s n T . dA/dt - (s R / V_c) ICOIL = -U` (diagonal -R, as the circuit's KVL rows; U sign -1).
   - T-phi: `sym EMF + R I = U` (U sign +1). The circuit follows each formulation's sign.
   - The time-integrated AV: ICOIL is the charge.
2. **Circuit source**: `Circuit.source(nodes, voltage=, current=)` switched by `set_voltage` / `set_current`. Its
   current is the one it delivers out of node a.
3. **Time schemes stay ours**, not MFEM's ODESolver; see section 3.
4. **Harmonic**: loads are real amplitudes (phase 0), the state is put at a phase angle, and a result's phasor is
   q(0) - j q(pi/2). There is no phase per load (open point).
5. **Law slope** by forward difference (h = 1e-6 s; the secant slope at 0), isotropic tangent.
6. **Boundary fluxes and body loads on attribute sets by name**, like the boundary conditions (the user decided those
   for the conditions).
7. **Essential DOFs**: vertex and element constraints are applied after the boundary conditions (they win).
8. **Selection positions** of elements and boundary elements are vertex averages, not centroids. A curved mesh's
   vertex array may lag its nodes.
9. **The gradient-kernel rules** (section 1, Solvers): kernel found from the matrix, one gradient pinned, `each`
   filter in the harmonic.
10. **T0**:
    - the wall rule (n x T0 = 0 only where H x n = 0);
    - T0 on the whole mesh;
    - the SOURCES unknown for carried fixed loads;
    - t0 off by default in AV and ReducedPhi.
11. **Cut layers**: ICUT carried by T with P = G zeta on all the layer's DOFs, T's own DOFs on the conductors only.
12. **adapt** remakes the system in place and transfers nothing; static loops only.
13. **Outputs are zero where the formulation has no term.**
14. **Linear tolerance 1e-8** (relative to the right-hand side; `rel_tol`); exactness tests set 1e-12.

## 3. Own code instead of MFEM, and why

Checked against PyMFEM 4.10 (2026-12-11). Everything else uses MFEM's classes.

* **Gradient-kernel projection.**
  - MFEM's `DivergenceFreeProjector` (miniapps/common) is the same projection and is not wrapped by PyMFEM.
  - AMS `SetSingularProblem` still needs a consistent right-hand side, and MFEM has no tree gauge.
  - `OrthoSolver` was tried: its inner CG stalled.
  - Fallbacks: an epsilon mass, or a tree-cotree gauge.
* **The monolithic matrix with dense rows and columns.**
  - `ComplexHypreParMatrix`, `EliminateRowsCols`, the kernel detection and hypre's matvec need one HypreParMatrix.
  - The dense vectors are projected off the kernel.
  - A `BlockOperator` route would need ConstrainedOperator / ComplexOperator compositions in Python.
* **Time schemes.**
  - MFEM's `ODESolver` would call `ImplicitSolve(dt, x, k)` on a `TimeDependentOperator` (a Python director) that
    must rebuild what the system does now: the cached step matrix, Newton on the step residual, essential values and
    circuit switches changing between steps, time-integrated unknowns.
  - The gain would be other implicit schemes (SDIRK, generalized-alpha); none is needed now.
* **Restricted AMS setup** (P^T G Q and the coordinates of a field on part of the mesh): MFEM has no class for it.
* **`_native`.**
  - PyMFEM integrators take one rule, so a wrapper is needed for meshes of several geometries.
  - It checks the QuadratureFunction coefficients.
  - It projects gradients on mixed meshes.
* **Values at the points**: sparse operators of our own. `QuadratureInterpolator` refuses ND, and
  `DiscreteLinearOperator` maps to spaces.
* **ZZ estimator.**
  - `L2ZienkiewiczZhuEstimator` needs an RT flux for ND fields, where curl A is already H(div): zero indicator.
  - `ThresholdRefiner` needs an ErrorEstimator, which PyMFEM cannot subclass in Python.
  - The H1 smoothing itself is MFEM forms and solvers. Only the per-element sum and the marking are NumPy.
* **Krylov stopping**: the absolute tolerance comes from a reference (MFEM's `SetAbsTol`). An
  `IterativeSolverController` would be a Python director called every iteration.

## 4. Open points

Numerics and solvers:

1. **norris_wire** Q / Norris 1.28 / 1.19 (pymfem-api 2026-11-26: 1.22 / 1.11). Bisect pymfem-api -> api-minimal.
2. **T-phi harmonic**: a coil fixed to 1 A vs the same current from a circuit source gives plate losses 5e-4 apart
   (A-V: identical). Is it the kernel projection of the dense column?
3. **Newton from H = T0** (closed_core TPHI3D_edge_t0_nonlinear): T0 on the whole frame saturates the first state, and
   line search 6 needs 26 iterations. Options: T0 confined near the coil, or a first iterate at the unsaturated secant.
4. **Higher order**: AMS on second-order Nedelec is costly per iteration. Try MFEM `LORSolver` or p-multigrid.
5. **No direct solver**: the PyMFEM build has no MUMPS / STRUMPACK / SuperLU / PETSc. A rebuild with MUMPS would serve
   moderate 3D models.
6. **Outputs at every step**: all output fields are computed even when nothing reads them. Compute on demand.
7. **Coil direction**: an intermittent "direction vanishes" failure and an overflow warning at
   `_coil_direction.py:236`, seen only under the suites' parallel load.
8. T0 on the whole mesh: many coils mean a column each, reassembled with the laws in T-phi.

Features:

9. **Phase per load** in the harmonic (complex amplitudes in the loads and the circuit sources), for a full global
   circuit representation.
10. **Transient adaptivity**: carry the state through `Model.refine(gridfunctions=)` (MFEM's `Update`) in `adapt`.
11. Partial assembly (needs matrix-free preconditioners first); curved high-order geometry (untested).
12. Periodicity as DOF constraints (sector meshes with elements on the axis touching both cuts); anti-periodicity.
13. Laws: exact slopes; anisotropic base tensors are replaced, not scaled; the axisymmetric A_z directional
    derivative assumes a symmetric nu. The cross-coupling Jacobian is set aside (user).
14. Features of main not ported: A*-A, the tree gauge, restart and solver states, the run log + steps CSV, OpenMP, the
    plasma equilibrium / evolution (so the ITER suite cannot run).
15. A system on a sub-communicator: `_hypre` sizes over COMM_WORLD.

Validation and packaging:

16. ring_two_sigma and coil_astar not ported. coil_core could use the T-phi coils (StrandedCoil + t0) instead of
    the fixed T.
17. The Windows conda package is untested.
18. Manual: PyMFEM lifetimes (an inline FE collection freed: segfault), the one-point default rule of order-0 test
    spaces. User guide: start from a static step (magnets switch on in the first step otherwise), what a law's curve
    maps in each formulation, n x T = 0 on T-phi conductor surfaces.
19. `docs/main_vs_pymfem.md`: its speed tables are of 2026-12-10 (before the solver changes); to measure again.
