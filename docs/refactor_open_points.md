# Element library refactor: open points

State after the JSON element library refactor (branch `operator-version`, commits `df88eae`, `a84fca2`).
Reference for the physics: `main` at `3e16de0`; the comparison tests (no CREATE / APEC) match it.

## Decisions taken

- **Element field average:** JxW-weighted mean (sum JxW v / sum JxW, without the 2 pi r and thickness factor),
  so that sum(Jt * area) is the current through a section (`ElementEvaluator::mean_weights`).
- **Stranded coil volume:** as ANSYS (A-VOLT-EMF): Vc is the real coil volume (`volume`, or from `radius`), the
  modelled part is accounted for by `symmetry`; J = N i / S exactly only when symmetry * V_model = Vc.

## Deferred on purpose

- **Nonlinear nodal loads (`mn.`).** Linear for now; the generator rejects a law on a nodal parameter.
- **Law inputs other than a field at the quadrature points** (element means, circuit / global quantities).
- **Cross-coupling Jacobian blocks.** The Jacobian of a law term holds the derivative of the law's output with
  respect to its first variable only. When the output also depends on other unknowns (another variable of the law,
  `power_law_jb`: rho(J, B), B from T and PHI; or a term whose trial is not the law input, sigma(T) on `dt(A)`), the
  blocks d(rho)/dB . J (of the T rows on the PHI and T columns through B) are missing: J uses the tangent at fixed B.
  A solution-dependent F term gets a residual but no Jacobian. Newton converges more slowly (linearly where the
  missing blocks matter: `kim_slab` 15-18 iterations per step against 8 without B), not to a wrong answer. Adding them
  needs the derivative of each output with respect to each extra input (generated from a "tangent_<input>" entry)
  and the kernels of the extra input's trials in the rows of the replaced coefficient.
- **History-dependent laws (hysteresis).** Laws are pointwise and stateless.
- **State variables of the laws.** Where the equation holds the time derivative of a quantity a law gives from the
  state (T-phi with a B-H law: dt(B(H)), B = mu(H) H), the residual of the term is the rate of the law's output by the
  time scheme (`Stage::RateResidual`, chosen by the generator when a kernel's trial is dt() of the law's own state
  input), not S(u) times the rate of u. The rates of the output are stored per element (any theta, Newmark): the
  storage is per element and per DOF of the output's block, not general state variables. Hysteresis (Preisach,
  Jiles-Atherton, play models) would need state variables per quadrature point, kept across steps and restarts.
- **Implicit laws.** A law's expressions are closed-form C++, evaluated in order: no local iteration. A law given as
  the inverse of another (sigma(E) of rho(J) with a floor, |E| = rho(J) |J|) cannot be written exactly; `power_law_e`
  is the closed-form inverse, exact only without floor. A generic implicit local in nonlinear_laws.json (residual,
  derivative, start, compiled into a safeguarded Newton loop) would allow it without hard-coding a law.

## Scalar potentials and superconductors: gaps (2026-11-12)

Measured on the `formulations` suite of pyTEC3D_APDL_benchmarks; user decisions in parentheses.

- **Circuits of the T-phi types.** No circuit unknowns: a conductor's net current is its cut DOF (current imposed by
  `_T`, voltage by `VLTG`, or free). Conductors in series share a coupling id; conductors in parallel at the same
  voltage each have their own DOF loaded by the same `VLTG`. Not available: a total current shared by conductors in
  parallel, a resistor or a supply impedance in series, an external network (a circuit of cut DOFs, as the coils of
  A, V-A have). Superconducting coils are usually the conductors themselves (cut + current or voltage drive), so this
  matters only for protection circuits, supplies with an impedance and current sharing between parallel tapes.
- **Cuts.** `pytec3d.cut` makes the constraints of a cut from its layer of cells and the points of one face; the layer
  itself is chosen by the user. No cohomology basis. One free cut DOF per independent hole; an extra free cut on the
  same loop is singular.
- **Automatic cut layers (on hold, user 2026-12-04).** Today the user picks the layer (cells, by position in the
  examples) and the points of one face; `cut()` only sorts the edges and writes the constraints. Two possible steps:
  (1) a check of the user's layer before the solve: it blocks every loop around the conductor, one cut per hole, one
  cell thick with complete faces; (2) layers found from the mesh alone: one per hole of the non-conducting region
  (a cohomology basis, as Gmsh's homology plugin / GetDP), needed on real geometry (many coils, linked loops,
  conductors touching the boundary). A wrong layer gives no error today: a wrong current or a singular system.
- **T0 of a coil given as fixed T by hand** (user: kept so). No helper building T0 from a winding on a general mesh.
- **PHI3D_nodal is static** (user: on purpose); its Hs adds an unknown per edge of the mesh (user: accepted; the
  workaround is Hs given on the edges).
- **Laws.** Generic (2026-12-10): inputs (fields and parameters), variables (expressions of the inputs), one curve
  of the variables' magnitudes (points, a table of up to MAX_CURVE_ARGS + 1 axes, or an analytic law), the secant and
  tangent along the first variable written by the generator; the expressions of a replaced coefficient follow the law
  (nu_br). `power_law_jb`: E(J, B), B = mu0 |H| (non-magnetic conductor). Not available: the cross-coupling Jacobian
  (above); variables that are not magnitudes (Jc(B_par, B_perp), angular anisotropy of REBCO), temperature (no thermal
  model, no quench). Tabulated curves only (user: a fine table is the answer); the curve extends along its last segment, so
  E-J tables should end with a normal-state segment (`power_law_table(..., e_max=, rho_n=)`).
- **Hysteresis** of iron and magnets (user: deferred).
- **Nonlinear convergence at high n** (n = 30-100). A relative residual tolerance is relative to the first residual of
  the step, huge when the starting guess has J > Jc: it accepted E = 1e20 Ec at n = 100. An absolute tolerance must
  be scaled to the problem by the user (about Ec curl(w) V per T row): no automatic scale. A predictor (the previous
  rate extrapolated) as the first iterate would reduce the first residual; not implemented. Picard does not converge
  on the power law. `require_residual_reduction` is needed when a load changes sharply at a few cells (a transport
  current through a cut: `wire_2D_tphi` fails at its third step without it), but it stalls a step that starts from a
  current-free conductor in a changing field (`bulk_2D_tphi_axisym` after its field-cooled static step: the tangent at
  J = 0 is the floor, the first full step overshoots 1e4-1e5 times, the line search cannot reduce it): no single
  setting fits both, the user chooses (user manual, "Superconductors: the nonlinear settings"). A fallback (retry the
  step with the other choice, or a predictor) is not implemented. Adaptive time stepping (user: later).
- **Static steps and persistent currents.** A T-phi static step has T = 0 in the conductors (the model sets it):
  a static step after a transient wipes the induced currents; trapped fields and persistent currents need transient
  steps only.
- **2D.** `TPHI2D_edge` (planar, axisymmetric) is the 2D H-formulation. Not implemented: the T-A formulation of thin
  tapes (T on 1D lines, the tapes, in a 2D A mesh; 2D shells in 3D). It needs element types of a lower dimension
  than the mesh (EDGE3 cells inside a QUAD8 mesh: the mesh reader accepts mixed dimensions, the element types and the
  out-of-plane weight do not yet), the tangential derivative of A along the line (a vector coefficient, the tape
  direction) and a law on the sheet current.
- **Multidimensional curves** (implemented as tables of x and the args, and analytic laws; `power_law_b`, two 1D
  curves E0(J / s(|B|)), was removed 2026-12-10: the same law is a `power_law_jb` table). A table on a
  rectangular grid of N axes (multilinear interpolation, the value and the slope along each axis; the 1D curve its
  one-axis case, existing laws unchanged) would give non-separable laws: Jc(B, theta) of REBCO (anisotropy), Jc(B, T),
  n(B). Keep the steep E0(J) as its own 1D table (fine log spacing in J); make the scaling s(B, theta, ...) the N-D
  table. The slopes along the axes are also what the cross-coupling Jacobian needs. Costs: the grid is rectangular,
  the data grows as the product of the axis sizes, each axis needs its own extension rule.
- **PHI2D_nodal** (in `ffb6b1dd`, not in the redesigned library). 2D coils and iron are the A_z types (`AVA2D_nodal`:
  one scalar unknown, no gauge, no cancellation); current-free 2D scalar-potential problems are `TPHI2D_edge` without
  conductors (`phi2d` benchmarks). A 2D twin of `PHI3D_nodal` (in-plane Hs, curl Hs = Js_z) would add nothing over
  A_z; to be restored only on request.
- **Edge values by the user.** Cuts, fixed-T coils and given Hs need the edge values in the solver's orientation:
  `tree_gauge.edges()` / `edge_circulations()` give them, and `set_value_on_selection` takes one value per selected
  id. No helper builds a cut layer or classifies its edges (the examples do it by position).
- **Integrals from cell means** (Joule power, AC loss as sum E . J V) are slightly low where the fields vary inside a
  cell (2 % on the ring of tutorial_tphi_cuts, 4 cells across); no quadrature-point integration of products is offered.
- **A, V-A with power_law_e** does not converge or oscillates at real superconductor parameters (slab benchmark):
  superconductors are a T-phi model.
- **PHI3D_nodal**: Hs carries the solenoidal part of Js, a non-divergence-free Js is used without a warning.
- **Setup errors not detected**: a missing or broken cut (the conductor is modelled cut open), wrong static-step
  gauges, two free cuts on one hole (singular).
- **Validation coverage**: no comparison with an independent H-formulation code on the published HTS benchmarks
  (HTS modelling workgroup); MAPDL references only for the reduced potential and A-V eddy currents.
- **Accuracy.** First order (no second-order Nedelec): the error decreases linearly with h (normal finite-element
  behaviour; refine). Power-law AC loss tends to the critical state as n grows (1.22 at n = 30, 1.09-1.11 at n = 100
  times Bean / Norris).

## A*-A (2026-12-03)

- **No nodal type** (user): tried and removed, 46 % off on J in a square ring (the normal jump of A* at the surface).
- **Not tested:** iterative solvers, `AA3D_edge` against MAPDL beyond `eddy_sphere`, TET / WEDGE / PYRAMID conductor cells,
  second order in time. Several processes: only the edge coil with iron (4 processes, 1e-8).
- **No laws of sigma** (`power_law_e`) and no terminals on solid conductors.

## Sparks of A with edge elements (2026-12-04)

Manual: "Sparks in A with edge elements" (outputs.rst); test `tests/test_gauge_sparks.py`.

- **Cause** (`ITER_3D_evol_coils_edge`, static step): the tree gauge sets A = 0 on the tree edges, so a cotree edge
  carries the whole flux through its tree loop. The tree grows from the outer sphere; where the fronts meet, a loop
  goes around the plasma and one edge holds the whole toroidal flux of the poloidal plasma current (largest edge value
  0.7585 Wb = flux of B_phi 0.7585 Wb). Without poloidal current the largest A_Z is 0.0005 instead of 6.7. B, J and
  the fluxes are correct; A_phi and the poloidal flux too (toroidal edges are closed by the periodic coupling, always
  cotree). The sparks are a gradient: removing it takes the largest in-plane A from 5.7 to 0.08.
- **Source not divergence-free** (second effect): J_p = F'B_p, constant per cell, misses up to 39 A at a node; it
  changes B_phi by at most 0.001 T (1 %) and the sparks by a few %. Made exactly divergence-free: largest A_Z 6.58.
- **Possible fixes** (none implemented, user to decide): (1) remove the gradient after the solve (Coulomb projection,
  one scalar solve per output, B unchanged; needs a new output array) - general; (2) a tree grown from the magnetic
  axis that touches the sphere once (compatible with n x A = 0: the sphere counts as one node) - helps only in thin
  symmetric sectors, with several toroidal layers the poloidal flux would spark too; (3) Coulomb gauge with a
  multiplier; (4) no gauge + iterative solver, which needs an exactly divergence-free source; (5) a divergence-free
  J_p (1 % on B_phi).
- **Not tested:** steps with halo currents (t > 0.41 s), where the current put into the wall may enlarge the source
  error.

## Not verified

- **CREATE_* tests and the full APEC algorithm tests** were not run (too long). Their `model_data.json` were edited
  (`Az` -> `A`, laws in `nonlinear_laws`, 3D conductors `CIRCUIT_COUPLED_CONDUCTOR` -> `SOLID_CONDUCTOR`). Reduced
  runs of `ITER_2D`, `ITER_2D_evol` and `ITER_3D_evol_coils` (30 ms steps) are done by the plasma tutorials.
- **Second-order (Newmark) time scheme**: runs, but `main` has no reference to compare with.

## Known limits

- One FE order for all the Lagrange FEs of an element type (no mixed orders such as P2 / P1).
- No second-order Nedelec element: the edge fields are first order whatever option2. TPHI3D_edge and PHI3D_nodal are
  first order only ("second_order": false, checked by the Python validation: the Whitney pair of PHI and T, of PHI
  and Hs); AVA3D_edge* may run second-order V, VOLT, EMF (as MAPDL SOLID236).
- TPHI3D_edge has no source current and no circuit: a coil is T fixed on its edges (current drive only; the induced
  voltage from the flux afterwards). Voltage-driven coils are an A, V-A model.
- PHI3D_nodal is static: Hs adds one unknown per edge of the whole mesh, and with a B-H law Newton refactors the
  Hs block at each iteration (block-triangular, unsymmetric matrix).
- Coefficients constant over the element, or per quadrature point only through a law.
- 2D vector fields need a mesh whose dimension is that of the elements (no mixed 2D / 3D meshes).
- Coefficients of K, C, M are assumed constant in time between matrix rebuilds.

## Possible optimizations

- Two nodal fields with identical kernels each solve their columns (no cache per field term list).
- Kernels differing only by sign or a constant factor (`coil_av`, `-coil_av`) are computed twice.
- Transposed kernels (`sigma grad(V) . A` and `sigma A . grad(V)`) are computed separately.
- Algebraic relations between fields (H = nu B on linear elements) are not detected.
- The element matrix phase is about 0.4 s slower than `main` on the edge test (M^-1 K column solves done once per
  rebuild instead of a solve per output); the output phases are 3-4x faster, and the total is lower.

## Found while documenting the tests (2026-10-17)

- **Output rates for theta < 1** (resolved 2026-10-20). Derived fields used the mean rate `(u - u_n)/dt`, the
  equations the theta velocity: `coil_2D_avolt` with theta = 0.5 gave element `Jt` sums of +-2 MA for a 100 A load.
  They now use the scheme velocity (as MAPDL): 100.0 A. Theta = 1 is documented for sudden changes.

## Found while writing the plasma tutorials (2026-10-18)

- **Position control is proportional.** `Algorithm._apply_control_currents` sets `Js = base + I_corr / a` with the
  base fixed at the first call, and `I_corr` is recomputed from the residual field at the target at every iteration:
  the correction replaces the previous one instead of accumulating. The converged field at the target is not zero
  (`ITER_2D`: (1.6, 5.2) mT, axis 5 cm above the target, correction currents settled at +42 / -48 kA). An integral
  scheme (`base += I_corr / a`) would put the axis on the target.
- **`b*_value` of `ITER_2D` vs gains.** The values are the fields of unit gains (2x the response of the coils with
  the gains 0.5 used): the gains act as a 0.5 under-relaxation.
- **Halo fraction.** With `halo_delta1 = 0.04` the halo carries 20-40 kA of 15 MA (profile ~0 near psi_2): the halo
  force J_pol x B_phi is negligible against the eddy force (~30 MN at 0.63 s).

## Code review (2026-12-03)

Review of the solver core, the Python API, the packaging and the CI on branch `element-library` (not every file).
Measured points say so; the others were read in the code. Timings: one EPYC 9254, other jobs running.

### Fixed

- **A failed linear solve did not stop the run** (measured: GMRES limited to 3 iterations left a 37 % residual, exit
  code 0). `Solver.solve()` now raises `ConvergenceError`, as for Newton.
- **A failed MUMPS factorization only warned**, and Newton ignored it inside its iterations. Now `ConvergenceError`;
  an unrecoverable Newton failure too (it was a `RuntimeError`, and an MPI abort in parallel). If the solution is not
  finite, the values at the start of the solve are restored. Tests: `tests/test_solve_failure.py`. Null pivots (only
  detected when asked for, ICNTL(24)) and a large true residual still only warn.
- **Too many jobs in one place**: the system, the constraints, the registry generator, the plasma algorithm and
  `ElementType` are split, same results.
- **LU for symmetric matrices**: `pc_type` "auto" (the default) uses LDL^T when the matrix is symmetric. Measured on
  A\*-A cubes (8 to 32 cells a side, 32 = 33 000 cells): half the operations, half the entries, results equal to LU to
  rounding. Not symmetric, so still LU: circuit unknowns, transient T-phi, PHI with Hs, transient A-V in 3D.
- **Output fields at every Picard iteration**: computed once, when the step has converged. `ITER_2D_evol_fine2`: 637
  steps in 441 s; before, 666 s were not enough for 624. Same results (1.5e-12).
- **The history of the rate laws** loops on all the threads.
- **Unit tests** (Python and C++), ruff and mypy clean, all of it in the CI; weekly sanitizers, coverage, performance.

### Robustness

- A step that failed can be retried (`get_state()` / `set_state()`) and a run restarted (`save_restart()` /
  `read_restart()`); the choice of the step and of the loads is left to the user.
- **PETSc options leak between solvers of a process**: the options of a closed `Solver` stay set for the next one
  (measured with `-mat_mumps_icntl_23`).

### Architecture

- Laws are stateless, and their cross-coupling Jacobian blocks are missing (see "Deferred on purpose").

### CI, tests, packaging

- The CI files (`checks.yml`, `conda.yml`, `weekly.yml`) have not run on GitHub yet. The benchmarks need the secret
  `BENCHMARKS_TOKEN`: the benchmark repository is private.
- The fast tests do not run the plasma code (the benchmarks do), the mesh converter and the ParaView plugin.
- CI builds libMesh `master`, not the commit of the submodule: the same pyTEC3D version can change.
- The release upload no longer uses `--force` (fixed 2026-12-04): a published version is never replaced, on anaconda.org or
  on the GitHub release (`overwrite_files: false`).

### Performance

- 3D edge coil, matrices, 1 / 4 / 8 threads: 1.03 / 0.27 / 0.20 s. `ITER_2D_fine2`, whole run: 11.4 / 7.0 / 7.4 s.
- No hypre AMS data (discrete gradient, coordinates) is given to PETSc: large 3D models rely on the direct solver.
- **Iterative solvers: not on this branch (user, 2026-12-04).** AMS would need four things: the circuit unknowns as a
  separate block, a small mass term in the preconditioner (A-V systems), the gradient part removed from the
  right-hand side, and the edge-to-node map built by hand. Too much work for the gain: MUMPS runs well in parallel.
  The iterative route lives on `pymfem-api`, where MFEM builds the map itself and the rest is done.
- **MUMPS on large models (measured 2026-12-04, user manual "Large models: time and memory of MUMPS").** Cube of
  80^3 HEX20, AVA3D_edge, 1.6 million unknowns, 8 processes: analysis 11.7 s, factorization 19.5 s, 16.7 GB.
  - Block low-rank (`-mat_mumps_icntl_35 1`, `-mat_mumps_cntl_7 1e-10`): factorization 11.9 s, 14.3 GB, B changes by
    2e-7 (1e-8: 6e-5). With GMRES (rtol 1e-12) around it, 2-3 iterations: 13.2 s, B exact to 1e-12. MUMPS's own
    iterative refinement (ICNTL(10)) changed nothing. Setting `linear.block_low_rank` (default False, precision
    1e-10); choosing `ksp_type` gmres to correct it is the user's job (user, 2026-12-04).
  - Parallel ordering (ICNTL(28) = 2): analysis 3-5x faster, but worse orderings: ParMETIS 27 s and 18.8 GB,
    PT-Scotch 44 s and 25 GB per factorization. A loss at 8 processes; not on by default.
  - Out of core: done again automatically when MUMPS reports INFOG(1) = -13 or -19 (`ReducedPetscLinearSolver`,
    test `tests/test_mumps.py`), files in the working folder, not /tmp. Reliable only with a memory budget
    (ICNTL(23)): without it the system may kill the process before MUMPS sees an error (-13 could not be produced
    with ulimit: PETSc's own allocations fail first). With a budget MUMPS takes more than it needs (3 GB of 5 GB for
    a 1 GB factorization), so pyTEC3D does not set one by itself. Not measured on a large model.
  - The ITER edge sector (256 000 unknowns) factorizes in 0.25 s with 0.55 GB: far from any limit.
- **Schur complement of the circuit unknowns (studied 2026-12-04, not implemented).** It would be easy: PETSc's
  PCFIELDSPLIT (type schur, full, the Schur complement computed exactly: one solve per circuit unknown, a few dozen),
  and the circuit unknowns found automatically (the columns of P with many entries: a coupling of many nodes). About
  100-150 lines. But it pays only when the rest of the matrix is symmetric, so that it gets LDL^T: A-only models with
  coils. A-V models are not symmetric even without circuits (measured: static step of the cube, LU without the coil
  circuit too), so ITER-like models would gain nothing. MUMPS's own Schur option (ICNTL(19)) needs the whole matrix
  symmetric, so it does not help either. Scaling the V rows of transient A-V by dt (as a time-integrated potential)
  would make that block symmetric: a formulation change, to decide first.
- Memory: dense field operators per element; the whole mesh in Python on every rank, gathered output arrays.

### Gaps against general FEM codes

High: adaptive time steps, automatic choice of the cut layers of T-phi. Medium: circuits of T-phi, thermal and
force coupling on `main` (branch `thermomech`), temperature-dependent laws and quench, frequency domain, hysteresis,
error estimates and adaptive meshes, infinite domain, second-order T-phi. Low: moving parts, GPU and matrix-free.
