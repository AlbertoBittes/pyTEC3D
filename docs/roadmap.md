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
* A*-A (`AStar`), a phase per load in the harmonic, transient adaptivity, the run log file;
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
    `MakePeriodic` with the vertex mapping of a `PeriodicBoundary`; the periodic harmonic solve is verified),
    `refine` (MFEM `GeneralRefinement`, conforming or with hanging nodes by MFEM's choice).
  - Curved meshes (MFEM nodes of order 2 / 3, isoparametric) are supported: the curved patch tests are exact.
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

The built-in formulations are `AV(dim, axisymmetric, time_integrated, order, t0)`, `AStar(order, t0)` (A*-A: AV
without V, A* = A + grad of the time integral of V; the same B, E, J as AV), `TPhi(dim, axisymmetric, order)` (3D: t0
always) and `ReducedPhi(order, t0)`. A user derives their own.

### The system

`LinearSystem(model, formulation, lz, circuit, threads)` / `NonlinearSystem`: the constructor distributes the model and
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

Mistakes are errors before MFEM sees them (MFEM aborts, which closes the viewer, or gives wrong results;
`tests/test_checks.py`):

* the files: a format MFEM does not read, a Gmsh version other than 2.2 / 4.1, VTK cell types MFEM's reader aborts on
  (the serendipity quad8, hex20, wedge15, pyramid13: legacy and XML files, any encoding); `write` into a folder made,
  the file checked;
* the mesh: inverted elements (a Jacobian determinant not positive anywhere: MFEM integrates |det J| without a word),
  e.g. VTK wedges whose vertices 0, 1, 2 turn towards 3, 4, 5;
* the settings: the formulation's dimension against the mesh's, the order, `lz`, the threads;
* the materials: none for an attribute, a property not finite or of a shape other than a number, a 3-vector or a
  3 x 3 tensor (one shape per property over the attributes), a property function that raises (named by material) or
  gives other shapes, a law's curve points (axes strictly increasing, of 2 points or more; values finite, of the
  axes' lengths);
* periodicity: an element touching both sides (MFEM's `MakePeriodic` aborts);
* the selections and attributes: the kind, a predicate's length, `nearest`'s coordinates, the set names, attributes
  integers >= 1;
* the loads: a field the method does not take, a set or a selection where the other is expected, another model's
  selection, a set with attributes not in the mesh, a constant of other components, a function of other arguments or
  that numba cannot compile; a body load or flux that fails is taken off its list;
* the solves: a right-hand side or a preconditioned residual not finite; a NaN residual hints at a singular system;
  a Krylov solve that reports convergence is checked by its true residual (solved on, then an error);
* the circuit (at each step and harmonic solve): nodes off the ground, loops of voltage sources (static: and
  inductors), nodes fed only by current sources (static: and capacitors), nodes that are not two integers; a source
  that is not a number or not finite at a step (named, with the time); `values` of a system of another circuit;
* a stranded coil's T zero;
* the times and frequencies: finite, frequencies >= 0; a static step (or a harmonic at 0) of a time-integrated
  formulation with a circuit (its currents are rates: zero, against its sources and resistors);
* `integrate`: a set name or a selection, an output field; `write`: a folder that cannot be made (MFEM only warns);
* the model changed after its system was made (the mesh refined or made periodic, an element's attribute, a
  material's domain, a material removed, a circuit's branch added or changed): the system's next call (`adapt` makes it again; a property changed is
  taken at the next step).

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
  - a potential fixed at one vertex counts as free (a gauge): eliminated, it would hide the gradient of 1 on its
    conductor, which the projection would then load;
  - the fixed values are eliminated after the projection;
  - the harmonic keeps only the vectors free in K' and C apart.
* Preconditioners by space: ND `HypreAMS` (`TripleProductOperator(P, AMS, P^T)` on a field's active DOFs; singular
  unless a mass term covers the field's whole domain, else its diagonal scaled by 1 + 1e-4), RT
  `HypreADS` (3D), H1 / L2 `HypreBoomerAMG`, the dense block `DenseMatrixInverse` (rank 0).
  - One field: CG.
  - Several: FGMRES with `BlockLowerTriangularPreconditioner`.
  - hypre's AMS on a singular problem breaks down on first-order tetrahedra without a Dirichlet face (NaN, or huge
    values that stagnate): the solve is made again with AMS on A + eps M (eps = 1e-3 sum diag A / sum diag M; 1e-4
    stagnates on finer second-order tetrahedra), the operator itself unchanged; T0's curl-curl solve likewise.
  - The tolerance is relative to max(||b||, ||r0||) on the free rows (a start already near the solution: no target
    below the rounding).
  - The harmonic's preconditioner is built on the matrix with its fixed rows and columns eliminated (it was not: wrong
    harmonic fields with fixed values).
  - A static step of a time-integrated formulation fixes its unknowns that have only rates (no K row: V, the
    integrated currents) at their values.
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
  - A constant load, condition or circuit source is a phasor at phase 0; one given as a function of time is its
    waveform, a constant plus a sinusoid at the frequency: F = q(t) - j (q(t+T/4) - (q(t) + q(t+T/2)) / 2), from
    the right-hand side and essential values made at three times. A body load carried through T0 has no phase
    (an error: drive the coil from a circuit source).

### Outputs

* Per output field, an L2 ParGridFunction of the order, set after each step: the terms at the quadrature points,
  L2-projected by `QuadratureLFIntegrator` / `VectorQuadratureLFIntegrator` and `InverseIntegrator` (the inverse
  mass, block diagonal).
* The field values at the points come from sparse operators made once (MFEM has no operator to the points for ND).
* `write`: ParaView collection (high-order cells; refined linear cells with pyramids).
* `integrate(field, on, dl)`. Further post-processing is the user's MFEM code.

### Adaptivity

`adapt(fraction, tolerance, field, coarsen)`: a Zienkiewicz-Zhu estimate, refinement and coarsening.

* eta_e = || F - P F ||_e, P the global L2 projection on continuous H1 (ParBilinearForm mass, CG + Jacobi).
* Threshold marking, `Model.refine`; `coarsen`: MFEM `DerefineByError` with the indicator carried to the children
  (an order-0 L2 grid function); `Rebalance` on a distributed non-conforming mesh, the fields moved
  element by element (`_mfem.rebalance`: MFEM 4.10's own transfer is wrong for edge and face fields).
* The system is made again in place with its loads and conditions; the time and the state are carried (MFEM's space
  updates, then the true DOFs on the new spaces, inactive DOFs zero), so a transient goes on. Tested with T-phi
  and A-V (V fixed at a vertex: a floating V drifts and slows the solver).

### The viewer

`pytec3d.gui` (optional, serial; `docs/user_manual/viewer.rst`): the live MFEM mesh and grid functions, no VTK.

* `View`: plain attributes and `replot()`. `triangles.py` takes the faces, sections and isosurfaces from MFEM;
  `field_mesh.py` extends pygfx's mesh shader: each pixel evaluates the element's polynomial (Legendre coefficients,
  any order).
* `Window` (Qt): the view, the lists, an in-process IPython console. Widgets only run lines in the console.
* Forms (`forms.py`) and the object tree (`objects.py`) are made from the signatures, documentation and attributes of
  the public API: a new class, method or argument appears by itself.
* `circuit_view.py`: the schematic, a rail per node and a column per branch.
* For the set-up: the mesh checked in the *Model* list (geometries, extent, edges, `quality`: the scaled Jacobian, the
  inverted and distorted elements selected by a click), the attributes without a material, the selection's extent,
  the distance between picks, the stranded coils' current directions before a step (`view.coils`). Outputs are for ParaView: the viewer is mainly for preparing an analysis.
* GLVis was the alternative: it draws linear colors on subdivided elements, has no picking and sends nothing back.

### Around the code

* Logging as on main (`PYTEC3D_LOG_LEVEL`, `set_log_level`); `set_log_file(path)` also writes it to a file with
  the run's wall time and warning / error counts at exit.
* Tests: `tests/`, serial and 2 ranks. `tests/test_sweep.py` sweeps the features (196 cases, about a minute): every
  formulation with each of its loads (Js, a coil fixed or in a circuit by a voltage or current source, a 2D
  circuit-coupled conductor by AMPS or V, eddy currents, a magnet, nonlinear iron) in each mode (static, transient,
  harmonic), the cell kinds (hexahedra, tetrahedra, wedges, pyramids, a hexahedra | pyramids | wedges mesh, curved
  hexahedra; quadrilaterals, triangles, quadrilaterals | triangles) and orders 1 and 2 taken in turn; a magnet's B.H
  integrates to zero. Wider sweeps (mesh files of every VTK cell type and geometry order, 3570 cases) found the checks
  above; they live outside the repository.
* Mesh positions: a curved mesh's vertices from its nodes (MFEM keeps the vertex array of before a `Transform`): the
  selections, the AMS coordinates, the viewer.
* Docs: user manual and theory manual on the current API; the formulations page generated.
* conda recipe: Linux + Windows, both tested by the workflow (serial and 2 ranks).
* Benchmarks (pyTEC3D_APDL_benchmarks, branch pymfem-api): simple suite 26/26 and formulations suite 28/28 (with
  closed_core's t0 variants, the AA3D_edge variants of ring and eddy_sphere, the PHI3D_nodal curved and high-order
  patch tests). The sphere_coil_3D* fields stay reported, not asserted: the e_theta Js of the faceted coarse ring
  is not divergence free, and neither code converges in order on that mesh (re-checked 2026-12-11). The ITER suite
  is not ported (user: not for now).

## 2. Decisions to review

These were taken autonomously and are still live. The user's own decisions are not listed.

1. **Coil row signs.**
   - AV: `-s n T . dA/dt - (s R / V_c) ICOIL = -U` (diagonal -R, as the circuit's KVL rows; U sign -1).
   - T-phi: `sym EMF + R I = U` (U sign +1). The circuit follows each formulation's sign.
   - The time-integrated AV: ICOIL is the charge.
2. **Circuit source**: `Circuit.source(nodes, voltage=, current=)` switched by `set_voltage` / `set_current`. Its
   current is the one it delivers out of node a.
3. **Time schemes stay ours**, not MFEM's ODESolver; see section 3.
4. **Harmonic**: the state is put at a phase angle and a result's phasor is q(0) - j q(pi/2). A load's phase comes
   from its value as a function of time (its waveform), not from a complex amplitude: no new API, the same loads
   in the transient and the harmonic.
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
12. **adapt** remakes the system in place and carries the loads, the time and the state; `coarsen` is a fraction of
    the largest indicator, like `fraction`.
13. **Outputs are zero where the formulation has no term.**
14. **The viewer's toolkit**: pygfx (WebGPU) + Qt + qtconsole, in the solver's process: a solve blocks the window. It
    depends on the text of pygfx's shader, hence the pinned version (an error tells if it changed).
15. **Linear tolerance 1e-8** (relative to the right-hand side; `rel_tol`); exactness tests set 1e-12.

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
* **Values at the points**: the elements' DOFs times the reference shapes and the Jacobians (NumPy, nothing assembled).
  `QuadratureInterpolator` refuses ND; projecting MFEM's grid-function coefficients stores nothing either but takes
  8 times longer for A.
* **ZZ estimator.**
  - `L2ZienkiewiczZhuEstimator` needs an RT flux for ND fields, where curl A is already H(div): zero indicator.
  - `ThresholdRefiner` needs an ErrorEstimator, which PyMFEM cannot subclass in Python.
  - The H1 smoothing itself is MFEM forms and solvers. Only the per-element sum and the marking are NumPy.
* **Krylov stopping**: the absolute tolerance comes from a reference (MFEM's `SetAbsTol`). An
  `IterativeSolverController` would be a Python director called every iteration.

## 4. Open points

Only what needs new code. Settings, documentation, testing, builds and measurements are not listed. For example, T-phi
with T0 and saturating iron may need ``line_search`` in its first step (closed_core TPHI3D_edge_t0_nonlinear: 6
halvings, 26 iterations); that is a setting, not a defect.

Performance:

1. **Threading**: `LinearSystem(..., threads=n)` sets OpenMP's threads at each call of the system; they reach hypre
   only when it is built with OpenMP (conda-forge's 3.2 is not; MSYS2's 2.33 is, with an out-of-bounds sparse add
   when a rank has fewer nonzero rows than threads, fixed in 3.0). A hypre 3.2.1 with OpenMP, built in a trial
   (`.deps/trial-hypre-omp`), measured on coil_core (AV order 2, 493k A DOFs, 3 steps; total time):

   | ranks x threads | 1x1 | 1x8 | 1x32 | 8x1 | 16x1 | 32x1 | 4x8 | 8x4 |
   |---|---:|---:|---:|---:|---:|---:|---:|---:|
   | s | 58 | 44 | 41 | 10.6 | 5.8 | 4.7 | 15.8 | 8.9 |

   hypre is about 3.5 s of an 8 s step; the rest is serial NumPy and MFEM work. Ranks win at any count; threads help
   only the viewer (one rank), by up to 1.4x. Left: hypre with OpenMP in the packages (Linux recipe; the Windows
   build instead of MSYS2's), if the viewer's gain is worth it.

Features:

2. Laws: exact slopes; anisotropic base tensors scaled, not replaced; a non-symmetric nu in the axisymmetric A_z
   directional derivative.
3. Periodicity: sector meshes with elements on the axis touching both cuts (MFEM's topological periodicity cannot;
   coil_3D_avoltemf_edge_prisms and _prism21 skipped); anti-periodicity (missing on main too).
4. From main, not now: restart and solver states.
5. Viewer: several ranks.
6. **Plasma equilibrium and evolution** (main's `algorithm.py`, VTK arrays), MFEM's way, after the solver and the
   viewer are solid: the plasma current density a function (a coefficient of the flux), the control coils' currents
   functions; in 3D the vacuum chamber of a 2D section as boundary elements (a thin conducting shell); the halo
   currents as boundary fluxes (vertex loads are not complete at high order); AV at any order, stranded coils, every
   feature of the system.

Left out by decision:

* **MFEM's errors as Python exceptions**: it needs MFEM built with `MFEM_USE_EXCEPTIONS` and a patch around every
  PyMFEM wrapper (most have no catch), and on several ranks (the usual run) the abort must stay anyway: the other ranks
  would wait for the one that failed. Too easy to get wrong for a simple viewer: an error inside MFEM closes it, and the
  session's lines are kept in `~/.cache/pytec3d/session.py`.
* **A direct solver**: it needs a gauge, and there is none for order > 1. The iterative solvers work at any order.
* The tree gauge, for the same reason.
* Scaling the circuit's rows against the fields' in the solve's tolerance: harmonic T-phi with a current source is within
  5e-4 (losses) of the same current fixed at ``rel_tol`` 1e-8, 2e-5 at 1e-10. Lower ``rel_tol`` if it matters.
* **Partial assembly**: the cost of order 3 and above is that of its many DOFs; AMS keeps its iterations up to order 4
  (11-15 on hexahedra, 14-20 on tetrahedra), so nothing is wrong with the solver. MFEM's LOR-AMS gives the same
  iterations on hexahedra and crashes on tetrahedra.
* The ITER suite.
