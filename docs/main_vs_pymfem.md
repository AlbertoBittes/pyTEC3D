# main (libMesh, 0.6.0) vs pymfem-api (PyMFEM, minimal API): speed, behaviour, gaps

2026-12-10 (gaps 1, 2 updated 2026-12-11). main = `/home/bitteal/pyTEC3D` at 0.6.0 plus the uncommitted generic-law
work; pymfem-api = this branch (the former api-minimal) at `c7668a83`. Both run on the same interpreter
(`~/.conda/envs/pytec3d`), single-threaded (`OMP_NUM_THREADS=1`), serial.

## 1. Speed

Measured 2026-12-10 on the 96-core machine, each run serial and single-threaded, the two branches side by side (one
process each). Two sets of numbers: the whole benchmark cases (all their variants, as the validation runs them) and a
mesh-scaling study of one problem (eddy_sphere: a conducting ball in a field switched on, 10 backward Euler steps)
with phase timers on the pymfem side.

### Summary

* **Small 2D / 3D cases** (simple suite, the patch and 2D formulations cases): pymfem-api is **1.0 - 1.5x** the time of
  main. The fixed costs dominate: importing PyMFEM (1.2 s against 0.16 s for main), compiling each `f(x, t)` with
  numba (about 2 s for the first function), building the forms.
* **3D transient cases**: pymfem-api is **2 - 7x** slower (ring 5.2x, closed_core 7.2x, coil_core 13x). At equal
  meshes and order 1 the assembly and the Krylov solves are fast; the time goes to
  (a) the output fields, recomputed at every step at every quadrature point (40 - 80 % of a step),
  (b) the macros' own post-processing in Python / MFEM linear forms at every step,
  (c) the linear solver stagnating at the tolerances the macros ask (below).
* **eddy_sphere, eddy_sphere_static (33x)**: the AV variant runs `AV(order=2)`, a full second-order Nedelec A
  (117k DOFs), where main's "order 2" (`option2 = 2`) is a first-order Nedelec A with quadratic V and geometry (20k
  DOFs). Not the same discretization: see the scaling table.
* Main's direct solver (MUMPS) makes every step one factorization reuse; pymfem-api is iterative only.
* **A 1.1 M-DOF transient** (coil_core, A-V order 1, same mesh and DOFs): pymfem-api is **1.5x faster** than main
  (1.7x per step), with 0.6x the memory (7.8 GB against 12.7; since 2026-12-14).

### Whole cases (validation runs, 2026-12-10)


**simple** (wall time of the whole case, s; the variants run may differ, see below)

| case | main | pymfem-api | ratio |
|---|---:|---:|---:|
| coil_2D_avolt | 2.6 | 2.6 | 1.0 |
| coil_2D_avolt_ferr | 2.6 | 2.9 | 1.1 |
| coil_2D_avolt_timint | 2.6 | 2.5 | 0.9 |
| coil_2D_avoltemf | 2.6 | 2.9 | 1.1 |
| coil_2D_avoltemf_ferr | 2.8 | 3.9 | 1.4 |
| coil_2D_avoltemf_timint | 2.6 | 2.9 | 1.1 |
| coil_2D_js | 2.5 | 3.8 | 1.5 |
| coil_3D_avoltemf | 3.6 | 4.2 | 1.2 |
| coil_3D_avoltemf_edge | 5.0 | 4.5 | 0.9 |
| coil_3D_avoltemf_edge_ferr | 9.3 | 17.7 | 1.9 |
| coil_3D_avoltemf_edge_prisms | 4.9 | - | - |
| coil_3D_avoltemf_edge_pyramids | 10.1 | 17.6 | 1.7 |
| coil_3D_avoltemf_edge_timint | 5.0 | 4.4 | 0.9 |
| coil_3D_avoltemf_ferr | 7.5 | 17.7 | 2.4 |
| coil_3D_avoltemf_timint | 3.5 | 4.3 | 1.2 |
| coil_3D_js | 3.5 | 5.1 | 1.5 |
| coil_3D_js_edge | 4.9 | 5.2 | 1.1 |
| sphere_coil_2D | 2.5 | 3.6 | 1.4 |
| sphere_coil_3D | 2.6 | 3.9 | 1.5 |
| sphere_coil_3D_extruded | 2.6 | 3.9 | 1.5 |
| sphere_coil_3D_period | 2.6 | 3.9 | 1.5 |
| sphere_coil_3D_test_1 | 2.6 | 3.9 | 1.5 |
| two_wires_2D | 2.7 | 3.6 | 1.3 |
| two_wires_3D | 7.3 | 10.6 | 1.4 |
| two_wires_3D_edge_2order_hex27 | - | 4.0 | - |
| two_wires_3D_edge_el | 2.9 | 4.0 | 1.4 |
| two_wires_3D_edge_el_2order | 3.1 | 4.0 | 1.3 |
| **common cases, total** | **99** | **143** | **1.4** |

**formulations** (wall time of the whole case, s; the variants run may differ, see below)

| case | main | pymfem-api | ratio |
|---|---:|---:|---:|
| bean_slab | 10.4 | 26.5 | 2.5 |
| bh_analytic | 21.8 | 120.1 | 5.5 |
| bh_slab | 2.8 | 3.6 | 1.3 |
| closed_core | 49.3 | 355.9 | 7.2 |
| coil_astar | 12.5 | - | - |
| coil_core | 34.4 | 450.3 | 13.1 |
| eddy_sphere | 15.5 | 506.2 | 32.7 |
| eddy_sphere_static | 11.0 | 376.3 | 34.1 |
| kim_slab | 3.5 | 5.1 | 1.5 |
| kim_slab_forms | 4.2 | 5.5 | 1.3 |
| magnet_bh | 7.1 | 35.5 | 5.0 |
| norris_wire | 54.6 | 107.9 | 2.0 |
| patch2d | 2.6 | 4.0 | 1.5 |
| patch3d_scalar | 3.1 | 5.6 | 1.8 |
| patch3d_vector | 4.3 | 6.5 | 1.5 |
| patch_lagrange | - | 4.1 | - |
| patch_quadratic | 3.1 | 2.7 | 0.9 |
| phi2d_axisym | 2.5 | 2.8 | 1.1 |
| phi2d_cylinder | 2.5 | 2.8 | 1.1 |
| phi3d_magnet | 3.7 | 5.8 | 1.6 |
| phi3d_sphere | 3.6 | 5.6 | 1.5 |
| phi_bh_2d | 2.6 | 4.3 | 1.7 |
| phi_bh_sphere | 12.3 | 62.9 | 5.1 |
| powerlaw_hts | 2.8 | 3.9 | 1.4 |
| powerlaw_slab | 3.6 | 6.1 | 1.7 |
| ring | 43.5 | 224.2 | 5.2 |
| ring_transport | 8.6 | 24.8 | 2.9 |
| ring_two_sigma | 20.1 | - | - |
| stranded_sphere | 4.7 | 13.5 | 2.9 |
| two_rings | 4.5 | 9.9 | 2.2 |
| **common cases, total** | **323** | **2378** | **7.4** |

The cases run the same physics and checks on both branches, but not always the same variants: main's eddy_sphere and
ring also run AA3D_edge and the `_o1` variants (more work on main), pymfem-api's AV runs `order=2` (more work on
pymfem); patch3d_vector and patch_quadratic run the nodal 3D A variants on main only.

### Scaling: eddy_sphere, one variant, 10 steps (s, whole script)

| mesh (m) | cells | main AV o1 (DOFs) | pymfem AV o1 (DOFs) | main T-phi | pymfem T-phi | main AV "o2" (DOFs, A first order) | pymfem AV o2 (DOFs, A second order) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 3,584 | 3.3 (13k) | 27.1 (15k) | 2.6 | 9.3 | 4.7 (20k) | 496 (117k) |
| 12 | 8,640 | 6.3 (32k) | 25.7 (36k) | 4.9 | 21.1 | 10.5 (49k) | > 3000 (~390k, stopped) |
| 16 | 16,384 | 11.6 (62k) | 43.6 (68k) | 8.8 | 39.1 | 21.3 (94k) | 330 (534k) |

pymfem phase timers, AV order 1:

| | m = 8, rel_tol 1e-10 (as the macro) | m = 8, rel_tol 1e-6 | m = 16, rel_tol 1e-6 |
|---|---:|---:|---:|
| whole script | 26.6 | 9.5 | 39.4 |
| steps (`step`) | 21.2 | 4.1 | 18.6 |
| of which Krylov solves | 17.5 | 0.3 | 1.6 |
| of which output fields (`_outputs`) | 3.3 | 3.4 | 15.1 |
| set-up (`__init__`: spaces, coefficients, forms, coil directions) | 0.4 | 0.4 | 1.9 |
| the rest: import (1.2), numba compilation of the boundary function (2.2), mesh, the macro's per-step post-processing | 5 | 5 | 19 |

FGMRES iterations of the first step, m = 8: **1,625 at 1e-10, 8 at 1e-6** (then 4 - 8 per step): the block-diagonal
preconditioner (AMS on A, BoomerAMG on V) of the gauge-free A-V system reaches ~1e-7 quickly and then stagnates. The
order-2 AV takes 1,323 iterations in its first step at 1e-10, ~0.15 s each (AMS on a second-order Nedelec space):
this is the "3D AV order 2 is slow" of the earlier sessions.

### A realistic transient at 1.1 M DOFs: coil_core, A-V order 1 (2026-12-11)

The formulations suite's coil_core (a square solenoid ramped around a conducting core, 10 backward Euler steps) on
the same O-grid refined to dx = 1/15, dz = 0.1 (356k hexahedra), A-V of the first order in both codes: main 0.7.0
(`AVA3D_edge`, `option2 = 1`, tree gauge, MUMPS LDL^T; its benchmark driver) and pymfem-api (`AV(order=1)`, CG +
AMS, rel_tol 1e-8; the suite's macro, `snap_full` of 2026-12-11). Both serial, single-threaded, one after the other on
the shared machine (load ~98 on 96 cores by other users: the ratios count, not the seconds).

| | main | pymfem-api |
|---|---:|---:|
| A DOFs | 1,101,464 | 1,101,464 |
| set-up and first step | 73 s (factorization) | 57 s (9.6 s set-up, 47 s step: AMS set-up, kernel) |
| each later step | 12.8 - 13.5 s | 7.1 - 8.1 s (7 - 9 CG iterations) |
| 10 steps from the solver session / system | 200 s | 134 s |
| peak memory | 12.7 GB | 7.8 GB (24.0 before 2026-12-14) |

The cell means of B and of Jt in the core agree to better than 5e-6 at every step. At this size pymfem-api is
**1.5x faster** overall and **1.7x per step**; it takes **0.6x the memory**: 24 GB went down to
7.8 (2026-12-14) by freeing the matrices PyMFEM returns without owning them, evaluating the fields at the points from
the reference shapes and the Jacobians instead of assembled matrices, and storing no zeros in the A-V couplings.

## 2. Key behavioural differences

### Discretization and solvers

| | main | pymfem-api |
|---|---|---|
| Edge order | Nedelec of the first kind, **first order only** (second order removed in 0.5.2); `option2 = 2` makes V and the geometry quadratic, A stays first order | Any order (MFEM's collections): `AV(order=2)` is a full second-order Nedelec A |
| Nodal 3D A | `AVA3D_nodal` (with the gauge-free nodal pitfalls) | None: the nodal cases run edge A |
| A*-A (`AA3D_edge`) | Yes (0.6.0) | None |
| Gauge of edge fields | Tree gauge (A; T optional) | Gauge-free: the right-hand side projected off the discrete gradients; floating V grounded by the user |
| Linear solver | MUMPS direct (BLR, out of core, parallel ordering) through PETSc; iterative optional | Iterative only: CG + AMS / BoomerAMG for one field, FGMRES with MFEM's block lower-triangular preconditioner by field otherwise. The PyMFEM build has no MUMPS / STRUMPACK / SuperLU / PETSc |
| Parallelism | MPI + OpenMP threads | MPI only |
| Time schemes | theta method, Newmark | theta method, Newmark, and a time-harmonic solve (`harmonic`) |
| Adaptivity | None | Zienkiewicz-Zhu estimate + local refinement (`adapt`) |

### Model and analysis data

| | main | pymfem-api |
|---|---|---|
| API | `Solver` + model data dict (TYPE / MATERIAL / CONSTANT rows by id) + VTK arrays, selection functions | Plain objects: `Model`, `Material`, `Selection`, `LinearSystem` / `NonlinearSystem`, `Formulation` |
| Model file | VTU (libMesh / VTK) with element and point arrays | MFEM `.mesh`: attributes, boundary elements, attribute sets; no arrays |
| Material | MATERIAL id + TYPE id + options; `M` defaults to 0 everywhere | Attribute = material = domain; no defaults: `mur` etc. required, `M` required in HARD_MAGNETIC, optional (0) in conductors |
| Properties in a local frame | Coordinate systems (element frames) | Properties as functions of the points `f(x)` |
| Boundary conditions | Arrays on nodes / edge midpoints (`_A`, `_PHI`, NaN = free), any subset | Only on whole boundary attribute sets (`boundary_condition`), plus vertex / element constraints on selections |
| Loads | Element arrays (Js per element), point loads | `body_load` on attribute sets (a value or `f(x, t)`), vertex loads on selections |
| Coil direction (3D) | `T` in the CONSTANT row (a vector per row: one per coil part) | Solved by the system from the coil's shape (electrodes or cut): any shape |
| Circuits | Point loads and DOF couplings; no lumped elements | `Circuit`: MNA with sources, R, L, C, coils in series / parallel |
| Cuts (T-phi) | CUT_LAYER cells with `ICUT` | `CutLayer(side)`, ICUT carried by T |
| Periodicity | DOF couplings (CP) in coordinate systems | MFEM topological periodicity (`make_periodic`); no anti-periodicity on either branch |
| Time histories | Arrays changed between steps | `g(t)`, `f(x, t)` (numba-compiled by `mfem.jit`), evaluated at the end of each step |

### Nonlinear laws

| | main | pymfem-api |
|---|---|---|
| Definition | Compiled from `nonlinear_laws.json`, selected by name (`set_nonlinear_law(id, "bh_curve", H=..., B=...)`); a new law needs a solver rebuild | At runtime: `NonlinearLaw(coefficient, inputs, curve, variables)` with a NumPy `variables` function |
| Curve | Table of up to 3 axes, or an analytic string with its derivative | `Curve`: N-D points or any Python function |
| Slope | Exact table slope or the given analytic derivative | Finite difference |
| Applicability | Per-law `element_types` list; a mismatch is a validation error | Any formulation with the coefficient and its tangent; else `ModelError` |
| Same on both | B = mu0 mur H + mu0 M; the A law reads B - mu0 M (the magnet load follows the law); tangent along the first variable only; a static step for the initial state | |

### Outputs and post-processing

| | main | pymfem-api |
|---|---|---|
| Fields written | VTU with nodal (averaged) and element arrays | L2 grid functions of the order (no averaging), ParaView collection with high-order cells |
| Readings | Node and element arrays of the grid, run log `<name>.log` + steps CSV, restart files, in-memory states (`get_state` / `set_state`) | `outputs`, `integrate`; the rest is the user's MFEM post-processing; no run log file, no restart, no saved state |
| Plasma | Grad-Shafranov equilibrium and evolution (Picard), plasma current maps, control coils | None |

## 3. Gaps

### pymfem-api (to fix later)

1. **Output fields at every step**: all the output fields are computed after every step even when nothing reads them
   (since 2026-12-11 by operators made once and an L2 projection: eddy_sphere m = 16 1.4 s of a 12 s run, was
   40 - 80 %). On demand would remove the rest.
2. **Linear solver**: the gauge-free A-V system stagnated below ~1e-7 with the block-diagonal preconditioner. Since
   2026-12-11: one quadrature rule for every integrator, a tolerance of 1e-8 and MFEM's block lower-triangular
   preconditioner (eddy_sphere m = 16: A-V 67, T-phi 151 iterations, as fast as main). Open: the A-V coupling in the
   AMS auxiliary space, a direct solver.
3. **No direct solver**: the PyMFEM build has no MUMPS / STRUMPACK / SuperLU / PETSc (main relies on MUMPS with BLR and
   out of core). Rebuild MFEM with MUMPS for moderate 3D models.
4. **Higher order**: AMS on a second-order Nedelec space costs ~0.15 s per iteration at 117k DOFs; a low-order
   refined (MFEM `LORSolver`) or p-multigrid preconditioner is the usual fix.
5. **Fixed costs**: PyMFEM import 1.2 s; numba compilation ~2 s per `f(x, t)` (cache them: `cache=True`, or a
   vectorized NumPy coefficient instead of a jitted point function).
6. **Periodicity**: MFEM's topological periodicity cannot make sector meshes with elements on the axis touching both
   cuts periodic (coil_3D_avoltemf_edge_prisms and _prism21 skipped): periodicity as DOF constraints is missing.
   Anti-periodicity: missing on both branches.
7. **Features of main not ported**: nodal 3D A (`AVA3D_nodal`), A*-A (`AA3D_edge`, coil_astar), the tree gauge,
   restart files and solver states, the run log + steps CSV, OpenMP threads, the plasma equilibrium / evolution
   (Grad-Shafranov), boundary values on arbitrary node / edge subsets (only whole boundary attributes), the exact
   slopes of the laws (finite differences here).
8. **Validation coverage**: ring_two_sigma and coil_astar not ported; the nodal variants of patch3d_vector /
   patch_quadratic and the AA3D_edge / `_o1` variants of eddy_sphere and ring not run.
9. **Post-processing semantics**: norris_wire's loss from the quadrature of the projected E and Jt is 5 - 7 % above
    the cell-mean product main and the tolerances use (the macro now uses cell means, as main).

### main (vs pymfem-api)

1. Edge elements of first order only (second-order Nedelec removed in 0.5.2); arbitrary order on pymfem-api.
2. No time-harmonic solve, no adaptive refinement, no lumped-element circuits.
3. New nonlinear laws or formulations need the JSON element library and a solver rebuild; no properties as
   functions of the points (coordinate systems instead).
4. APDL-style data (TYPE / MATERIAL / CONSTANT rows, arrays with NaN = free) rather than objects.
5. The coil direction must be given (a T vector per CONSTANT row); pymfem solves it from the coil's shape.
6. The tutorial notebooks cannot be rebuilt on this machine (pyvista off-screen rendering crashes, no Xvfb).
7. Direct factorization memory grows fast in 3D (mitigated by BLR and out of core, measured in the manual).

### Both

* The tangent of a law is taken along its first variable only (no cross-coupling Jacobian for E(J, B)).
* No anti-periodicity.
