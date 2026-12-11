# Roadmap: from main's design to a Python + PyMFEM code (2026-12-04)

The numerics of the pymfem branch are already modern: MFEM spaces of any order, stock integrators, hypre AMS / ADS,
block preconditioning, `Mesh::MakePeriodic`. So is its data model: attributes as materials and boundary markers,
MFEM attribute sets, selections as NumPy masks. What it still carries over from main (and from APDL behind it) is the
**user-facing model**: a global current selection that commands act on, numbered element types, DOF labels for the
circuit unknowns, loads switched step by step, results read as element means.

The steps below remove that layer, one at a time, each its own commit with the tests and the examples passing. The
order is chosen so that the early steps remove the most legacy code with the least change for the user.

| # | Step | Status |
|---|------|--------|
| 1 | Drop nodal 3D A | done |
| 2 | Coils as circuit elements: one current per coil | done |
| 3 | Named formulations with options instead of `ElemN` | planned |
| 4 | Selections as values, the set_* commands with explicit targets | done |
| 5 | No coordinate-system objects: geometry helpers, periodic transforms, orientations | done (the legacy selection API keeps them) |
| 6 | Typed materials, orientation on the materials, computed coil directions | done |
| 7 | Time integrators, time-dependent loads, time-harmonic analysis | planned |
| 8 | Results as fields and functionals | planned |
| 9 | Divergence-free sources | planned |
| 10 | Python weak-form front end, tangents derived from the laws | planned |
| 11 | More of MFEM: error estimators and AMR, partial assembly | planned |

Implementation order (agreed 2026-12-04): 1, 4 (with the selection and periodicity parts of 5), 2, then 6 (with the
orientation part of 5), 3, 7 - 11. The benchmark suite follows each step (its 3D nodal cases now run edge A against
the MAPDL nodal references: fields compared, not A).

## 1. Drop nodal 3D A (done)

H1 components of A with a penalty div(A) gauge force the normal component of A to be continuous at material
interfaces: at the re-entrant corners and edges of iron the discrete field converges to a wrong one (Costabel-Dauge).
Edge (ND) A has no such problem, needs no gauge (AMS with the right-hand side made consistent) and gives B = curl A in
RT exactly. The nodal types also were the only users of the 3D cylindrical components (A_r, A_phi, A_z about an axis)
needed to make a nodal A continuous through a cyclic cut; edge DOFs are circulations, which a rotationally periodic
mesh identifies as they are.

Removed: Elem6, Elem7, Elem9, Elem10 (Elem8 and Elem11 are standalone definitions, their kernels unchanged); the 3D
axisymmetric geometry of the library (frame vectors e_r, e_phi, e_a, the cylindrical component expansion and labels);
the `axis` argument of the systems and `Loaded.axis`; the conditions on the axis of a sector; the gauge coefficient of
the B-H law. Examples: `coil_3D_avoltemf` is the edge model (was `_edge`), `coil_3D_avoltemf_ferr` (was
`_edge_ferr`), `coil_3D_avoltemf_timint` on Elem11. 2D axisymmetric formulations are unchanged. The lowering of 3D H1
vector fields stays (a general capability: displacements), tested on a test-only type.

## 2. Coils as circuit elements (done)

Chosen design: each stranded coil has one unknown, its current I, which is its circuit branch current. The A rows get
-n T I; the coil row is R I + symmetry d/dt int n T . A = the terminal voltage (phi_a - phi_b of the circuit). Every
coil sits in a circuit; a source drives it, its mode switching between steps (`supply.current = 100.0`, then
`supply.voltage = 1e4`). VOLT, EMF and CURR leave the library; the benchmark driver translates the CURR / VOLT time
history into sources. (The 2D circuit-coupled conductor keeps its voltage unknown V.)

Today each A-V formulation carries scalar DOFs per stranded coil material (`VOLT`, `EMF`), the point loads `CURR` /
`AMPS` / `VLTG`, and the coil parameters `symmetry` and `volume` of the APDL coupling. The circuit block already exists
(pytec3d.circuit). A coil becomes a circuit element only: `Coil(region, turns, area, resistance)` contributes its flux
linkage and resistance to the circuit, sources drive it (current or voltage, switched on the source, not by setting
and unsetting labels). The formulations lose the `coil_*` expressions and half of their kernels; the drive of the
examples becomes `source.current = 100.0`.

### Decisions (2026-12-07, taken autonomously; to review)

* The coil unknown is named `ICOIL`, not `I`: `I` is the identity matrix in the library's expressions.
* The coil row is written with sign -1 (`-s n T . dA/dt - (s R / V_c) ICOIL = -U`): its diagonal is `-R`, as the
  KVL rows of the circuit block. The voltage drive without a circuit is the point load `U` (sign -1, the new key
  `"quantity": "voltage"` of a point load); the current drive without a circuit is `fix("ICOIL", I, instance=)`.
  CURR, VOLT and EMF are gone from the library.
* In the time-integrated types (Elem2, Elem3, Elem11) ICOIL is the time integral of the current (the charge, A s),
  all three coil terms in C: the pair (K, C) stays symmetric for symmetry 1. `System.coil` reads the current from
  its rate.
* Not every coil must sit in a circuit (the design said so): a coil alone is driven by `fix` / `U`, which keeps the
  benchmark driver simple. A coil in a circuit is a branch whose current is its own ICOIL (no branch current added);
  its row gets `-(phi_a - phi_b)`. The 2D circuit-coupled conductor keeps its voltage unknown V and its branch
  current.
* The switchable source is `Circuit.source(nodes, voltage=None, current=None, name=)`, switched by
  `set_voltage` / `set_current` (methods, not properties: the circuit is a builder; a `Source` object with
  properties can come with step 8). In current mode its current is an essential DOF of the circuit block (its row
  carries an explicit structural zero diagonal, so that elimination works); its current is the one it delivers, out
  of node a into the circuit (as a battery: positive when it feeds the coil at node a).
* The EMF and the flux linkage are output fields (`emf_density = coil_sn @ dt(A)`, `psi_density = coil_sn @ A`,
  integrated over the coil by `System.coil`): output terms may now be vector @ vector (a scalar).
* `System.coil(material) -> CoilState(material, current, linkage, emf, resistance)`, `voltage = R I + EMF`. The
  resistance is the region value of `coil_r` times the integrated coil volume (the discrete one, so that
  `voltage` matches the solved equation exactly).
* The Newton tangent forms (`K_t`, `C_t`) get the circuit stamps of their base forms (they were missing: a
  nonlinear model with a circuit was singular).

## 3. Named formulations with options (done)

`Elem0` ... `Elem13` are mostly a parent plus a flag (axisymmetric, time-integrated V): APDL KEYOPT thinking. They become
a few named formulations with options, e.g. `AV(dim=3)`, `AV(dim=2, axisymmetric=True, time_integrated=True)`,
`TPhi(...)`, `ReducedPhi()`. The JSON stays the place each variant is written down; the user does not see numbers.

### Decisions (2026-12-07, taken autonomously; to review)

- `pytec3d.formulations`: frozen dataclasses `AV(dim, axisymmetric, time_integrated)`, `TPhi(dim, axisymmetric)`,
  `ReducedPhi()` on a base `Formulation` (values: hashable, equal by fields - a GUI can list and compare them). The
  map formulation -> element type is one table in that module (`Formulation.TYPES`), not a descriptor in
  element_types.json: ten entries, readable at a glance, and the JSON parser stays untouched. A new library type gets
  its name by one line there; `Formulation.of(type)` is the inverse.
- The time-integrated option is a bool `time_integrated`, not `V="time_integrated"`: it applies to V and ICOIL
  together (as Elem2/Elem11 do), so a per-unknown string would promise more than the library has.
- Invalid combinations fail at construction (`AV(dim=3, axisymmetric=True)`, `ReducedPhi(dim=2)`); a valid one
  with no library type (none now) fails with LibraryError when used.
- `Library.element_type` accepts a formulation, so the systems and `Model._load` take one with no other change;
  the strings `"Elem8"` / indices stay accepted (the benchmark harness, old scripts). `System.formulation` gives the
  named formulation (None for a type without one); the run log prints `AV(...) = Elem8: description`; the generated
  element-library page has a Formulation row per type.
- All the examples use the named formulations. (Superseded by step 12: no element type numbers at all.)

## 4. Selections as values (done)

The data model is unchanged (masks, attributes, attribute sets, boundary generation); selections are passed as values.
`pytec3d.entities.Entities` is an immutable set of local entities of one kind (elements, boundary elements, vertices)
of one mesh; queries return new sets, operators combine them, every command takes its target - no hidden current
selection, no mode strings, no APDL names:

```python
from pytec3d.geometry import Y, angle, radius
from pytec3d.periodic import Periodic

model.set_coordinate_system(YAxisCylindricalCoordinateSystem(), on=model.elements.attribute(COIL))
cut = model.vertices.where(lambda p: np.isclose(angle(p, axis=Y), 0.0, atol=TOL))
model.make_periodic(Periodic.rotation(np.deg2rad(30.0), axis=Y), on=cut, tolerance=TOL)
far = model.vertices.where(lambda p: np.isclose(radius(p, axis=Y), SIZE, atol=TOL) | np.isclose(abs(p[:, 1]), SIZE))
model.set_attribute(FAR, on=far.boundary())
system.load_model(model)
system.fix("A", 0.0, on=FAR)
system.fix("V", 0.0, on=system.elements.attribute(PASSIVE).vertices().lowest())
system.point_load("CURR", 100.0, instance=COIL)
current = system.average("Jt", on=COIL, component="magnitude") * S / N
```

* `Model`: `elements`, `boundary`, `vertices`, `set_attribute`, `add_set`, `add_boundary_set`, `remove_set`, `sets`,
  `generate_boundary(around= | on=)` (returns the generated boundary elements), `make_periodic`, `add_cut`,
  `set_coordinate_system(cs, on=)`.
* `System`: `elements`, `boundary`, `vertices`, `fix` / `free` (the target decides: boundary -> a boundary condition,
  elements -> their DOFs, vertices -> vertex DOFs, `instance=` -> a scalar unknown), `flux`, `load`, `point_load`,
  `values`, `probe`, `integrate`, `average`.
* `pytec3d.geometry`: radius, angle (radians), axial, radial, azimuthal, distance, rotation; `pytec3d.periodic.Periodic`
  translation / rotation.
* Every example uses them (the printed results unchanged); the benchmark macros still use pytec3d.selection.

### Decisions (2026-12-04, taken autonomously; to review)

1. **Commands live on the object that owns the data.** The setup of the serial mesh (attributes, sets, boundary
   elements, periodicity, cuts, frames) on `Model`; the analysis data and the readings (conditions, loads, values) on
   `System` - not on `Model` as the old functions allowed, so that a GUI can show the model tree and the analysis tree
   apart.
2. **One `fix` instead of `set_boundary_condition` + `set_dof_value`.** The kind of the target decides what is fixed;
   `instance=` for the scalar unknowns of a material (VOLT, ICUT, 2D V). `free(...)` = `fix(..., None)`. A boundary set
   must hold whole attributes (MFEM conditions are per attribute): partial sets raise and say how to fix it.
3. **Targets accept a set, an attribute set name or attribute numbers** (a string is a set name, an int / list are
   attributes), so scripts can keep using named surfaces.
4. **A set belongs to its mesh**: using it after `make_periodic`, loading or refining raises (`ModelError`); sets made
   on the serial model are made again from the system after loading (each rank has its own entities).
5. **Angles in radians** in the geometry helpers and `Periodic.rotation` (degrees remain only inside the legacy
   coordinate systems); `geometry.angle` about Y from X is positive towards -z (as the Y-axis cylindrical system).
6. **`average` is a volume average** (2D axisymmetric: weighted by 2 pi r); element means stay available through
   `values`. The 2D coil examples keep the unweighted element mean of their cross-sections (unchanged results).
7. **pytec3d.selection stays** as the implementation layer (the methods install their sets into it for one call:
   `entities.Scope`) and for the benchmark macros; it is no longer documented as the user API. To be folded into the
   classes once the benchmark macros are ported.
8. **Vertex targets only for H1 fields** (grounding a potential); edge and higher-order DOFs are fixed through
   boundary conditions or functions on elements.
9. `generate_boundary` returns the generated boundary elements, so the next command can refine them (the side of a
   cut) without a position query on the whole boundary.

Open points: port the benchmark macros (suites/simple) and the drivers to the methods; fold pytec3d.selection into the
classes; `Model.refine` returns nothing that would map old sets onto the refined mesh (make them again).

## 5. No coordinate-system objects (done)

The coordinate-system objects (pytec3d.coordinate_system) are APDL's LOCAL / CSYS / ESYS. They do four jobs, each with
a more natural replacement:

| Job today | APDL origin | Replacement |
|-----------|-------------|-------------|
| Element frames (`set_coordinate_system` on the selected elements): anisotropic mur / rho, the coil direction T, Js in cylindrical components | ESYS | An orientation on the material or region: a function of position or a direction field (`Toroidal(axis)`), evaluated at the quadrature points (today: one rotation per element at its centre, an approximation). The coil direction computed (below). |
| Geometric selections (`select_position(axis=1, coordinate_system=CYL)`, degrees, axes 0 / 1 / 2) | CSYS + NSEL,LOC | Predicates with coordinate helpers: `where(lambda p: np.isclose(radius(p, axis=Y), 1.0))`. |
| Rotational periodicity (`PeriodicBoundary(dy=30, coordinate_system=CYL)`: dy a theta shift) | CP / CE in a local system | An explicit transform: `Periodic.rotation(axis, origin, angle)`, `Periodic.translation(vector)` - what the MakePeriodic vertex mapping needs. |
| The 3D axisymmetric axis | - | Gone with step 1. |

`coordinate_system` stops being a public concept; a small internal geometry helper (cylindrical and spherical
conversions, rotations) remains. Loads given in cylindrical components become functions of position or coefficients.
Caveats: the ANSYS .cdb converter turns ESYS frames into orientation data (not dropped); a public API break done
together with the selection redesign (every 3D example and the benchmark macros use YAxisCylindricalCoordinateSystem).

**Coil direction.** The real need behind the element frames is the current direction T of a stranded coil. Instead of
prescribing it through a frame, compute it with a small electrokinetic solve on the coil (Elmer's CoilSolver, GetDP):
a potential between two electrode faces (or a cut for a closed coil), T = J / |J|, divergence free by construction -
which also gives step 9 its divergence-free source for free.

## 6. Typed materials (done)

`{"materials": {"23": {"domain": "STRANDED_COIL", ...}}}` checked against the JSON becomes typed objects, validated when
built, the nonlinear law and the orientation part of the material:

```python
model.assign({AIR: Material(), IRON: MagneticMaterial(mu_r=1000.0, bh=BHCurve(h, b)), PASSIVE: Conductor(rho=2e-8),
              COIL: Coil(turns=2000, cross_section=0.04, resistance=20.0, volume=0.126, symmetry=12,
                         direction=Azimuthal(axis=Y))})
```

### Decisions (2026-12-07, taken autonomously; to review)

* `pytec3d.materials`: frozen dataclasses, one class per domain - `Material` (NON_CONDUCTING), `MagneticMaterial`,
  `Magnet`, `Winding` (STRANDED_CONDUCTOR), `Conductor`, `TerminalConductor` (2D CIRCUIT_COUPLED_CONDUCTOR), `Coil`,
  `CutLayer`. Python names (`mu_r`, `magnetization`) map to the library's (`mur`, `M`). Validated when built.
* The model data stays the storage (dicts, JSON, the model files): `model.assign({id: material})` writes it,
  `model.material(id)` reads a typed object back (`Material.from_data`). Raw dicts are still accepted
  (`Model.check_data`): the formulations' parameter tables need no change, and a GUI can edit either.
* Laws: `Law(type, tables)` generic; `BHCurve(h, b)` writes both `bh_curve` and `bh_curve_h` entries, each formulation
  takes its own (the law selection skips the other) - no "which B-H law" for the user.
* Orientations: `Rotation` and `Cylindrical(axis, origin)` on the material, stored in its data (`"orientation"`), so
  saved with the model; they become element frames at loading (the existing machinery: one rotation per element at
  its centre - quadrature-point frames stay an open point). No `Spherical` yet (nothing uses it).
* Coil direction: a vector, `Azimuthal(axis)` (= Cylindrical orientation + T = e_theta), or `ComputedDirection`
  (`entry`/`exit` electrodes, or `cut`: a boundary attribute of interior faces, the current along their normals;
  works on a sector closed by periodicity). The solve (`_coil_direction.py`): H1 order 1, unit conductivity on the
  coil, PCG + AMG; for a cut, the source chi grad(zeta) of the T-phi cut layers; normalised per element (a stranded
  coil's density is uniform). A per-element unit direction is not discretely solenoidal, and with gauge-free edge A a
  direction 1e-5 off e_theta stalled GMRES on coil_3D_avoltemf (the analytic Azimuthal passes only by the mesh's
  symmetry): so it is made solenoidal, T = t - grad psi (psi: H1 Poisson on the coil, natural on its surface, 0 on
  electrodes, integrated with the forms' rules: exact), and T is replaced at the quadrature points (a coefficient
  override, as the laws'): no new field or parameter, no frame. The same projection is the obvious tool of step 9
  (Js, Azimuthal coils).
* `Model.set_coordinate_system` is removed; `selection.set_coordinate_system` and `pytec3d.coordinate_system` stay for
  the legacy selection API (the benchmark macros); a material with an orientation refuses a selection frame.
* Every rank evaluates every frame used over the ranks (a computed direction solves collectively, even on a rank
  without coil elements).

## 7. Time (done)

The system gives its semi-discrete operator (M, C, K, R(u)) as an `mfem.TimeDependentOperator`; the time integration is
pluggable (MFEM's ODE solvers, generalized-alpha, adaptive steps) instead of `system.time_step[...]` with theta /
Newmark built in. Loads are functions of time (`Js=lambda x, t: ...`, ramps, tables), not values reset before each
`solve()`. The same operator gives the time-harmonic analysis (ParSesquilinearForm / ComplexOperator), missing today.

### Decisions (2026-12-07, taken autonomously; to review)

- `pytec3d.transient`: schemes as frozen values - `Static()`, `Theta(theta)` (`BackwardEuler()`, `CrankNicolson()`),
  `Newmark(beta, gamma)` - and `System.step(to, scheme)` / `System.march(times, scheme)` (a generator: the loop body
  reads results, writes output, changes data between steps). `time_step` stays as the record behind them (`solve()`
  unchanged; the benchmark harness uses it).
- The schemes stay pyTEC3D's own (`_time_scheme.TimeScheme`: K + c_v C + c_a M with the history vectors), not MFEM's
  `ODESolver` on a `TimeDependentOperator`: the step matrix is cached and reused, Newton works on the step residual,
  essential values and circuit switches change between steps, and the time-integrated unknowns rely on the same
  algebra. MFEM's ODE solvers would need an `ImplicitSolve(dt, x, k)` that rebuilds the same thing for one gain: other
  implicit schemes (SDIRK, generalized-alpha). Deferred (open point): a new scheme is one more `Scheme` mapping to
  coefficients; adaptive steps can sit on `march`.
- Time histories, not callables of t: `Ramp`, `Step`, `Table`, `Sine`, `TimeFunction(f)`, composable (`+`, `*`;
  `history * value` scales a vector or a function of the coordinates). A bare callable already means "function of
  the coordinates" in `fix`, so time needs its own type. `fix` / `load` / `flux` / `point_load` and the circuit's
  `set_current` / `set_voltage` / `set_source` take them; the system re-applies them (by command and target) at each
  step's end time - the time of the unknowns of the implicit schemes - through the existing commands, so every
  target kind works. A plain value at the same command and target replaces the history.
- Examples: all use `step` / `march`; wire_2D_tphi drives ICUT and the box PHI by `TimeFunction` histories (results
  unchanged to the printed digits).
- Time-harmonic: `LinearSystem.solve_harmonic(f)` solves (K + j omega C - omega^2 M) U = F in real form
  `[[K', -wC], [wC, K']]` with FGMRES and diag(P, P), P the system's own preconditioner of K' + wC (AMS / AMG / the
  field split) - the existing assembled K and C and no complex MFEM forms (ParSesquilinearForm would need every
  kernel lowered twice). The eigenvalues of (K + jwC)(K + wC)^-1 lie on the segment 1 -> j: measured 37-88
  iterations from 0.01 Hz to 1 kHz (2D axisymmetric, 3D edge A with a solid conductor and a circuit). The right-hand
  sides are cleaned with the gradient kernel of K' + wC (exact for the air gradients; the coupled A-V kernel vectors
  of the complex matrix differ - (G psi, -j w psi) - an open point if a source ever reaches a conductor's gradients).
- The analysis data are the amplitudes at phase 0 (real phasors); a phase per load is not offered yet (open point:
  complex values in `load` / `fix` / sources). The result is kept as `system.harmonic`; `set_phase(angle)` puts
  Re(U e^(j angle)) and its rates into the state, so every result (values, probes, integrals, coils, circuit, output
  files) works unchanged; `phasor(quantity)` reads a linear result at phases 0 and -90 degrees. Nonlinear systems
  refuse (harmonic balance is another method).
- New example coil_2D_harmonic (impedance sweep of the coil of coil_2D_avoltemf with its passive ring).

## 8. Results (done)

Derived fields in their natural spaces (B = curl A in RT exactly, H and J by L2 projection) instead of quadrature-point
means; first-class functionals (flux linkage, Joule loss, magnetic energy, force and torque by Maxwell stress or
virtual work, the circuit quantities); point probes on FindPoints. The examples stop computing a coil current as
`mean(Jt) * S / N`.

### Decisions (2026-12-07, taken autonomously; to review)

- Functionals are System methods next to `values` / `probe` / `integrate` (one place for a script and a GUI to find
  them): `joule_loss`, `magnetic_energy` (1/2 B . H: exact for linear materials, documented as the secant energy
  otherwise), `lorentz_force` (int J x B) and `torque` (its moment about an axis), `current` (2D net current through
  a cross-section). They check that the formulation has the output fields they read.
- Forces on currents only, by J x B: exact for conductors and coils in air. Maxwell stress / virtual work for
  magnetized iron need a surface integral or a mesh derivative - left open (the roadmap's item stays open there).
- `integrate` gains `measure="area"` (2D without dl: a net current is not a volume integral in axisymmetry, where
  `average(Jt) * S` is r-weighted) and the point coordinates `"x"` for functions (torques, moments).
- `field(name)`: an MFEM ParGridFunction - B of a 3D edge A exactly curl A in RT (DiscreteLinearOperator with the
  curl interpolator; the probed B agrees to round-off), DOF fields in their spaces, other output fields L2-projected
  as in the output files. Kept as MFEM objects: the natural currency for further PyMFEM work and a future GUI.
- Point probes were on GSLIB FindPoints already (`probe`, `PointLocator`).
- Examples: no more `mean(Jt) * area`; `current`, `joule_loss` and `average` instead. coil_2D_harmonic's ring current
  moved by 0.1 % (it was the r-weighted average); the other examples print the same digits.

## 9. Divergence-free sources (done for coils; Js see below)

`Js` as an order-0 L2 element array (APDL's BFE) is not divergence free: the root of the A sparks seen with the tree
gauge. Sources become coefficients or grid functions projected into RT with div = 0, or the result of an electrokinetic
sub-solve (Elem13's Hs points that way).

### Decisions (2026-12-07, taken autonomously; to review)

- `_solenoidal.solenoidal(model, quadrature, t, attributes, electrodes)`: T = t - grad psi, psi in H1 of the MODEL
  ORDER on the regions (the step 6 coil projection used order 1: orthogonal only to the order-1 gradients, a latent
  inconsistency at order 2 - fixed), integrated at the forms' points (exact). Boundary rule: natural on interfaces and
  on boundary faces t runs along; psi = 0 on electrodes and on the mesh-boundary faces t crosses (|t . n| > |t| / 2:
  a symmetry plane, where the current must keep crossing - a natural condition there would delete a sector's
  current); nothing fixed: one DOF (closed coil, periodic sector).
- Applied to EVERY stranded coil of a 3D formulation at loading (vector, Azimuthal, computed): an Azimuthal coil's
  element-centre frames are solenoidal only on meshes symmetric about the axis; the projection makes any mesh work
  (tested on a skewed mesh at orders 1 and 2, where the raw direction is off by > 1e-6). Examples unchanged (their
  meshes are symmetric).
- `Js` stays an element load: the gradient kernel (`_gradient_kernel.py`) already makes every step's right-hand side
  consistent (the M-orthogonal projection off the kernel gradients), and the tree gauge that suffered from it is gone
  from this branch. A per-step H1 projection of Js would repeat that work; open point if a non-solenoidal Js on a
  conducting region (where it drives a real gradient current) ever matters.
- Face normals from the element transformations (`CalcOrtho`), not from the vertex array: a periodic mesh identifies
  its vertices (its geometry is in its nodes), so vertex-based normals were wrong next to the seam - fixed also in the
  cut faces of `ComputedDirection` (a cut on the seam would have been mis-oriented).

## 10. Python weak-form front end (first part done)

Formulations written as Python term objects instead of JSON strings with domain filters and hand-written tangents
(`K_t`, `C_t`, `M_t`): the tangent comes from the law (dH/dB of the B-H curve). The lowering table (quantity pair ->
stock integrator) stays; only the front end changes. Last, once the formulations have settled.

### Decisions (2026-12-07, taken autonomously; to review)

- `pytec3d.weakform.WeakForm`: a Python builder of the SAME definition the JSON library holds (constants,
  parameters, loads, expressions, fields, kernels by form, outputs, fluxes, point loads), parsed by the library's own
  Parser (same checks, same lowering) into an ElementType the systems take. Operands are objects (`grad(V)`,
  `curl(A)`, `div(B)`); coefficients stay NumPy strings - the parser's expression machinery (ranks, numba kernels)
  works on them, and a symbolic layer would duplicate it.
- `WeakForm.from_library("Elem8", name=...)` copies a resolved library type to change it; `definition()` gives the
  JSON entry back. Names of their own (not `Elem<index>`), index -1.
- Not done (open): tangents derived from the laws (dH/dB of a B-H curve; today `K_t` kernels are written, or fall
  back to the secant), which needs a symbolic derivative of the coefficient expressions; replacing the JSON library
  by Python modules (the JSON stays the source of the shipped formulations: the docs page is generated from it);
  laws bound by type name do not attach to a new formulation (nonlinear_laws.json lists types by name).
- Tested: Elem13 rebuilt term by term equals its JSON definition; a new electrostatics formulation (H1 V, eps grad V
  . grad v) gives the exact uniform field; a library type extended without touching the library's copy.

## 12. The formulations in Python, no JSON (done, 2026-12-09)

The JSON element library (`element_library/*.json`: domains, fields, element types, nonlinear laws) and its parser
are gone: each formulation is a Python function of its options built with the weak form builder, the laws are
Python objects the formulations list, the domains and fields are enums.

### Decisions (2026-12-09, taken autonomously; to review)

- `pytec3d/formulations/` is a package: `AV`, `TPhi`, `ReducedPhi` keep their API; `_av.py`, `_tphi.py`,
  `_reduced_phi.py` each write ONE function of the formulation's options (2D/3D, axisymmetric, time-integrated are
  `if`s in it, not inherited copies). `Formulation.weak_form()` returns a new WeakForm (a copy to change),
  `.element_type` the built ElementType (cached per formulation value), `.laws` the laws it accepts,
  `Formulation.shipped()` the ten valid combinations (a GUI's list).
- Equivalence: before deleting the JSON, the ten Python-built types were compared with the JSON-parsed ones field by
  field (parameters, expressions, fields, kernels, expanded terms with their coefficient texts, outputs, law inputs,
  fluxes, point loads, laws): identical. Examples unchanged, tests unchanged in substance, simple suite rerun.
- Names: `ElementType.name` is `str(formulation)` (`"AV(dim=3)"`, `"AV(dim=2, axisymmetric=True)"`,
  `"ReducedPhi()"`: the non-default options, dim always). `ElementType.index` removed; `ElementType.formulation`
  (None for a weak form of one's own) replaces the `Formulation.TYPES` table. `"Elem8"` / `8` are no longer accepted
  anywhere (systems, `Model._load`): a LibraryError says what to pass. The benchmark harness and macros use `AV(...)`.
- `pytec3d.domains`: `Domain` and `Field` are `StrEnum`s (members compare equal to their names, so the model data
  and the materials' strings still work); `Domain.of(index)` keeps the old integer domains of model data;
  `Field.rank`. Materials' `DOMAIN` are `Domain` members. A weak form may use a physical field of its own with
  `rank=` (a temperature, a tensor): the enum is the vocabulary of the shipped physics, not a closed list.
- `pytec3d.formulations.laws`: `NonlinearLaw(name, input, curve, coefficients={name: Replacement(secant, tangent)},
  expressions, inputs, curves, description)`, `Curve(x, y, args)`; `LAWS` keeps the old order (a model data law
  `type` may be an index). Laws attach to formulations (`wf.law(BH_CURVE)`), not formulations to laws by type name:
  `LawBinding.element_types` gone. The builder checks each law: a coefficient to replace, the `<c>_t` tangent
  expression if the law has a tangent, its inputs output fields. The old "a law without type list attaches to
  every type with its coefficient" rule is gone: a weak form of one's own lists its laws (a copy keeps them).
  `materials.Law(type=...)` takes the law object or its name.
- The builder (`weakform._Builder`, the old Parser's checks and expansion) reads typed declarations
  (`ParameterSpec`, `ExpressionSpec`, `FieldSpec`, `KernelSpec`, `OutputSpec`, `FluxSpec`) - no dict format, no
  `"nu[][]"` rank suffixes, no `inherits`. Kernel operands are `Operand` objects (a string only as a field's
  name); output fields stay text (`"nu @ curl(A) - nu_br"`, `dt(...)`): an expression language like the
  coefficients - the step 3 below would replace both. `_library.py` keeps the vocabulary, the logical objects and
  `Library.element_type(formulation | WeakForm | ElementType)`.
- `WeakForm` API: `copy(name)`, `remove(form)`, redefining an expression/field/output replaces it, `law(...)`,
  `output(name, value, by_domain={Domain: text}, domains=)`, `law_input(name, by_domain)`, `point_load(...,
  quantity=)`. The systems take a WeakForm directly (`LinearSystem(wf, order=2)`).
- `resources/model_data.json` deleted (an unused sample); the model data dict stays as the model files' format
  (`Material.to_data` / `from_data`), the user writes material objects.
- Run log: "Formulation: AV(dim=3): description". The docs page (user_manual/element_library.rst, "Formulations")
  is generated from `Formulation.shipped()` and `LAWS`.
- Open (step 3): expression objects instead of NumPy strings, for derived tangents (dH/dB of the curve) and output
  fields as operand objects.

## Minimal API, step 1: materials (branch api-minimal, 2026-12-09)

User, 2026-12-09: restart from pymfem-api (3e1b10c4); minimal, almost public API; few consolidated classes, no small
helpers; MFEM objects where possible; step by step, breaking changes allowed. The class-based weak forms of step 13
(branch weakform-classes) are abandoned.

`pytec3d.materials`: `Material(domain, properties, laws)`, plain dataclass with public attributes, nothing checked;
`Coil(Material)` adds `direction`, one vector or one per element of the coil (shape (elements, 3), global
coordinates); `coil_direction(model, coil, entry=, exit= | cut=)` computes it (the electrokinetic solve of
_coil_direction.py, now a function).

### Decisions (2026-12-09, taken autonomously; to review)

- `laws` is keyed by the law object (`{BH_CURVE: {"H": h, "B": b}}`): a typo fails at once; the per-formulation choice
  of the old `BHCurve` (both bh_curve and bh_curve_h) is gone: the user gives `BH_CURVE` (AV) or `BH_CURVE_H` (T-phi,
  reduced phi).
- The model data is gone: `Model(mesh, materials=ids)`, `model.assign({id: material})` keeps the objects (not copied,
  read when the model is loaded), `model.material(id)` returns one or None. Materials are not in the model files
  (old files with a data section: ignored). `check_data`, `DATA_SECTIONS`, `data` removed.
- Removed: `Orientation`, `Rotation`, `Cylindrical`, `Azimuthal`, `ComputedDirection`, `Law`, `BHCurve`, the
  per-domain classes (`MagneticMaterial`, `Magnet`, `Winding`, `Conductor`, `TerminalConductor`, `CutLayer`), material
  validation. Element frames stay only through `selection.set_coordinate_system`.
- The old classes' defaults moved to the formulations: `mur` = identity (AV, T-phi, reduced phi), coil `symmetry` = 1.
- A per-element direction is copied at loading into a private order-0 L2 grid function (`Model._direction_field`) on
  the serial mesh, so MFEM's distribution and refinement carry it; rows: the coil's elements in mesh order (the local
  ones of a model made on a ParMesh). A (3,) direction stays the parameter `T` (rotated by element frames).
- `coil_direction` on a serial model solves on a ParMesh over COMM_SELF (every rank the whole coil, same result);
  on a loaded model, on its ParMesh (local rows). Electrodes are no longer passed to the solenoidal projection: psi = 0
  on the boundary faces the direction crosses covers electrodes on the mesh boundary.
- MFEM is imported inside `coil_direction` (importing pytec3d still does not import MFEM).
- Tests keep their old-style dicts through the test helper `fem_models.materials_of` / `model_of`.

### Open points

- Examples coil_3D_avoltemf(_ferr) build the toroidal direction from `model.elements.positions` (vertex averages);
  the old Azimuthal frame used the image of the reference centre (`Model._spaces.element_centres`), up to 2.8 mm
  apart on that mesh. Same results (6 digits), but coil_3D_avoltemf_ferr step 1 takes 523 linear iterations instead
  of 151 (151 again with the reference centres). Which centre the public API should give is open.
- An open coil whose electrodes are inside the mesh (not on its boundary) gets no psi = 0 there any more.

## Minimal API, step 2: the formulation as data (2026-12-09)

User: a formulation object with time_order, geometry (2/3), axisymmetric, domains, constants, boundary fluxes and point
loads (load field -> DOF field, sign), DOF fields (MFEM collection, active components, domains, scalar flag), all the
integrators with their coefficients and domains, the nonlinear laws and the output fields. No tests yet: fixed later.

`pytec3d/_formulation.py` (private): `Formulation`, abstract (never instantiated: abstract `__init__`), and its
subclasses `AV(dim, axisymmetric, time_integrated)`, `TPhi(dim, axisymmetric)`, `ReducedPhi()`, which set the
attributes in their constructors; records `DofField`, `Integrator`, `Term`. Integrators are MFEM classes (CurlCurl,
VectorFEMass, MixedVectorGradient, Diffusion, Mass, MixedDirectionalDerivative, the LF integrators), coefficients
functions of one dict `p`. No helper functions. The old JSON library is not restored: its parser and expressions are
more code than the Python classes (user: "do whatever requires less code").

Target flow (user, 2026-12-09; next step): the System is built on a model and a formulation; its constructor
distributes the mesh (today's load_model), reads the mesh (attributes = materials -> domains) and `model` materials
(dict id -> Material), and builds the MFEM coefficients and integrators; the formulation only gives the block
structure.

### Decisions (2026-12-09, taken autonomously; to review)

- `constants` is a dict by name (not a list): the coefficients read them by name.
- No `name`: the class and its arguments.
- Material tensor properties are 3 x 3 (the user's job; defaults `np.eye(3)`): no number -> tensor conversion. The
  examples and tests giving numbers (``"mur": 1000.0``) are to fix.
- Coefficients: `coefficients[name] = f(p)`, evaluated in order, each result added to `p` (constants, raw material
  properties, element loads, coil direction `T`, points `x`, `lz`, the earlier coefficients). Defaults and shapes live
  in the functions (`p.get("mur", 1.0)`, a number / diagonal / 3x3 tensor): no parameter declarations. A law replaces
  `c` and `c_t` at the points; the later coefficients are evaluated again.
- `Integrator(form, integrator, test, trial, coefficient, tangent, domains, transpose)`: the tangent coefficient on
  the same integrator (no separate K_t lists); `transpose` = MFEM's TransposeIntegrator. With a scalar field: a linear
  form integrator (row or column); scalar x scalar: the integral of the coefficient (`DomainLFIntegrator` against 1).
- Negative terms are named coefficients (`minus_mu`, `coil_column`, ...): no text, no parsing.
- 2D A_z: the curl written out - diffusion with R^T nu R, axisymmetric directional derivative and its transpose with
  R^T nu b0, b0 = (0, -1/r), mass with b0^T nu b0 -, all times `dl`.
- Outputs: by field, by domain (None: the others; absent: undefined there), lists of `Term(coefficient, operator,
  field, dt)`; the operators (value, grad, curl) are semantic: the system evaluates them (2D axisymmetric curl with its
  u / r term).
- `Field` gets the load names: K_s, J_in, B_in (fluxes), AMPS, U, VLTG (point loads).
- The new module sits next to the old pipeline (formulations/__init__, weakform.py, _library.py, _expressions.py,
  _native kernels), which the solver still runs on; they go when the system assembles with these integrators.

### Open points

- The system does not use `Formulation` yet (next: assembly with the MFEM integrators, the coefficients at regions /
  points, the scalar rows and columns).
- Element loads (Js) are not declared: inferred from the coefficients that read them, or an attribute to add.
- Laws: still text expressions (numba); the magnets' law input B - mu0 M (old `law_input`) is not represented.
- The cut layer's ICUT is carried by T on its layer: implicit (no carrier attribute).
- Axisymmetric A_z: one directional-derivative coefficient for both directions assumes a symmetric nu.
- Nothing is checked or tested yet (signs of the 2D circuit-coupled V terms, time-integrated couplings).
- Naming: `pytec3d._formulation` (new, private) next to `pytec3d.formulations` (old public classes, the laws).

## Minimal API, step 3: the System (2026-12-09)

`System(model, formulation, order=1, lz=1.0, comm=None)` (src/pytec3d/system.py; renamed `LinearSystem` in step 4): the
constructor distributes a serial model and builds everything - `spaces`, `inactive` (true DOFs off a field's domains),
`instances` (per scalar field, its materials), the coefficients and `forms`; `assemble()` fills `operators`.

### Decisions (2026-12-09, taken autonomously; to review)

- **The coefficients live in the integrators**: no coefficient objects of our own. A coefficient constant by material is
  an MFEM PW{Const,Vector,Matrix}Coefficient by attribute; any other (it reads the point `x`, element arrays, a coil
  direction per element) is a Python point coefficient (Py*CoefficientBase.Eval), its shape taken from one element.
- **Deleted** (the old pipeline, superseded by _formulation.py + system.py): _coefficients.py, _forms.py, _library.py
  (and the library json), weakform.py, _expressions.py, _native.py/_native.cpp, _jit.py, _quadrature.py,
  formulations/_av.py, _tphi.py, _reduced_phi.py. formulations/ keeps only laws.py.
- Model: no `_load`/`_layout`/`_region_parameters`/BC and load dicts; `Loaded(formulation, order, out_of_plane_length)`.
- `import pytec3d` now imports MFEM (System at top level).
- Material tensors (rho, mur, ...) are 3x3: user's responsibility, no conversion of scalars.
- PyMFEM pitfalls found: `T.Transform(ip, x)` leaves `x` unchanged (use `x = T.Transform(ip)`); integrators may pass
  an unsized Vector/DenseMatrix to Eval (`SetSize` first); an exception in Eval aborts the process (SWIG director).

### Open points

- Broken until rebuilt on the new System: _laws, _outputs, _newton, _gradient_kernel, _output, _fieldsplit, _blocks,
  _solenoidal (used _native), _run_log, selection (used _library), _boundary_conditions, _boundary_loads, _dof_loads,
  circuit, transient, _harmonic, _time_scheme, _report; tests and examples.
- Still to build: block operator + BCs (inactive, Dirichlet, fluxes, point loads), solve/steps, laws (tangent forms
  are built but the law evaluation is not wired), outputs, the solenoidal projection of T, the cut (ICUT) carrier.
- Python point coefficients are slow (~12 us per point): vectorize per element or numba later if they dominate.
- Only a smoke build was run (8 formulation variants, 1 and 2 ranks, assemble); no numerical check against v0.6.0.

## Minimal API, step 4: nonlinear laws, LinearSystem / NonlinearSystem, Model without Region and Loaded (2026-12-09)

User: a law has only its type and a Curve (analytical, or points in N-D NumPy arrays by the number of inputs); the
NonlinearSystem, seeing the laws of a material, makes the MFEM coefficients instead of the linear ones. Model: no
Region (attribute = material id = material, the domain is the material's), no `loaded`.

### Decisions (2026-12-09, taken autonomously; to review)

- `NonlinearLaw(type, curve)`, `Curve(function=None, axes=(), values=None)` in materials.py (Curve.__call__:
  the function, or multilinear interpolation on the grid of the axes, linear extrapolation - no SciPy in the env);
  `LawType` in domains.py: BH_CURVE (|H|(|B|) -> nu), HB_CURVE (|B|(|H|) -> mu), POWER_LAW (|E|(|J|[, |B|]) -> rho),
  POWER_LAW_E (|J|(|E|[, |B|]) -> sigma). The old POWER_LAW_B / POWER_LAW_JB are a POWER_LAW of a 2-input curve.
  `Material.laws` is a list. All exported at top level.
- Formulation.laws: {LawType: (output field it reads, coefficient it replaces)}. Every law is isotropic: secant
  y/s I, tangent + (dy/ds - y/s)/s^2 v v^T; dy/ds by a forward difference (h = 1e-6 s; at s = 0 the secant is the
  slope). The second input of a 2-input curve is |B| (the formulation's B output).
- `LinearSystem` (was System) uses the properties only; `NonlinearSystem(LinearSystem)` overrides `_find_laws` (its
  `solution` / `rate` grid functions per mesh field, set by the caller) and adds `_law_values`, `_output`: the
  replaced coefficient and the ones after it become point coefficients; the tangent forms are built.
- assemble() reassembles: bilinear forms `Update()`, `Assemble(0)`, `Finalize(0)` (MFEM adds to an assembled matrix,
  and the default skip_zeros drops entries a later solution fills).
- Deleted: formulations/ (laws.py), _laws.py (the text/numba law compiler).
- Model: `Region`, `Loaded`, `loaded`, `formulation`/`order`/`lz` properties, `_require_loaded`, `_unloaded`,
  `_build_regions`, `_n_attributes` removed; `_set_materials` sets the attributes; nothing is checked after
  distribution (user's responsibility). The system holds the formulation, order, lz.
- Checked (smoke only): a linear curve gives K and K_t equal to the LinearSystem's (1e-11); K_t d matches the finite
  difference of K(x) x to O(eps) for saturating curves (AV 3D, AV 2D axisymmetric table, ReducedPhi), 1 and 2 ranks.

### Open points

- Output terms of scalar unknowns (ICOIL in Jt of a coil) are left out of the law inputs; dt terms read `rate`.
- A law input reading the coefficient a law replaces (T-PHI B = mu H with an HB law) fails at the point (KeyError).
- Anisotropic base tensors are replaced, not scaled, by the law; laminations / anisotropic laws not covered.
- Point coefficients per integration point in Python (curve calls per point): slow; vectorize later.
- selection, circuit, _newton, _run_log, _outputs, ... still use Region / `_unloaded` / `loaded`: rebuilt later.

## Minimal API, step 5: Model and Selection (2026-12-09)

User: coordinate systems dropped; mesh and materials public; no MATERIAL array, no element arrays, no set_materials
(attribute ids only); no elements / boundary / vertices attributes (selections are independent objects); attribute and attribute-set methods on the
model; Selection is only the selection object, its class methods make selections, any number of them; loads /
conditions / fluxes on the system, taking a Selection; no _Sets. Later: circuit and cuts belong to the system (like
loads and conditions), not to the model.

### Decisions (2026-12-09, taken autonomously; to review)

- `Selection(model, kind, mask)` dataclass (selection.py; replaces entities.Entities and the APDL-style functions):
  class methods `all`, `attribute` (values, range, list, or an attribute set name), `where` (predicate of positions),
  `nearest`; operators `| & - ~`; `vertices()`, `elements()`, `boundary()`; `indices`, `positions`, `attributes`,
  `count()`. Dropped: modes s/a/r/u, select_position (use `where`), `lowest`, `^`, unique_attributes, Readings /
  get_selection_values / get_values_at / integrate (outputs rebuilt on the system later), BoundaryGenerator, _Sets.
  Positions straight from MFEM, nothing cached (user: "isn't MFEM simply providing the vertex positions and element
  centroids?"): vertices = `GetVertexArray`, elements / boundary elements = vertex averages (vectorized from MFEM's
  vertex-to-element and face tables; the exact volume centroids by linear forms dropped - not needed to select; a
  curved mesh's vertex array may lag its nodes). Kept: the vertex mask made consistent over ranks (an H1 order-1
  prolongation: MFEM has no direct call) and the boundary-element vertices from the face tables (MFEM has only a
  per-element GetBdrElementVertices; no Python loops over entities).
- `Model(mesh, materials=None)`: public `mesh`, `materials` (dict by attribute), `comm`; no stored selections (user:
  selections are independent objects given to the model's and the system's methods; MFEM's mesh gives all entities). Methods: `read`, `write`, `distributed`,
  `set_attribute(selection, value)`, `add_set(name, selection | attributes, boundary=False)`, `sets(boundary)`,
  `generate_boundary(attribute, selection, other, outward_from)` (elements: around; vertices: on), `make_periodic`,
  `refine`. Removed: assign, material(), set_materials, the MATERIAL array, add_array / array / has_array, frames,
  add_cut, the circuit and cut attributes, add_boundary_set and remove_set (MFEM's `mesh.attribute_sets` directly).
- Deleted: entities.py, coordinate_system.py, periodic.PeriodicBoundary (the coordinate-system shift).
- Deleted _blocks.py and tests/test_blocks.py (user: no longer used): the LinearSystem lays out its blocks itself
  (spaces, inactive, instances).
- Coil -> `StrandedCoil` (user), no `direction`: the system solves the 3D coils' current directions when it is built
  (the first point the operators need them; a NumPy array (local elements, 3), not a grid function); after a
  refinement a new system solves them again. Decision (to review): the electrodes / cut of that solve are fields of
  StrandedCoil (`entry`, `exit`, `cut`); user: they are the names of boundary attribute sets of boundary elements
  the user generates (Model.generate_boundary, add_set); 2D coils: e_z. coil_direction is internal
  (_coil_direction.coil_direction(mesh, attribute, entry, exit, cut) on the ParMesh). The model holds no grid
  function: `mesh`, `materials`, `comm` (a property); _setup / _set_directions / the direction field removed.
- Deleted _solenoidal.py and _gradient_kernel.py (and their tests; built on the old quadrature arrays / layout).
  Plan (user agreed): ONE private method of the system, written with the solve, projecting every source vector of an
  edge field off the gradient kernel of the step matrix: P = I - M G_k L^-1 G_k^T, L = G_k^T M G_k (M the unit edge
  mass, G MFEM's discrete gradient: ParDiscreteLinearOperator + GradientInterpolator, H1 -> ND of the order; L by
  PCG + BoomerAMG), applied to F (and boundary fluxes), to each coil column (P c) and row (P^T r). Replaces both:
  the coil direction need not be solenoidal (a direction 1e-5 off stalled GMRES). Knowledge kept from
  _gradient_kernel (git 3e1b10c4): the kernel columns G e_i found from A^T itself (||A^T G e_i|| <= 1e-12 ||D G e_i||,
  D = |diag A|: no essential edge, no mass term); A-V: coupled left-kernel vectors (G e_i, beta e_i) with V of the
  same H1 space (||A^T G e_i + beta A^T S_V e_i|| <= 1e-6 ||A^T G e_i||: different forms, different rules), the A-V
  matrices are not symmetric; built once per step matrix, nothing when there is no kernel.
- Deleted _spaces.py (the Spaces cache) and tests/test_spaces.py; _mfem.py keeps the imports, CSR (MFEM tables as
  NumPy), attribute_marker and true_dofs (the true DOFs of some elements over the ranks: element DOF table + the
  prolongation's transpose, replacing Synchronize + the local-to-true map); MfemHelpers (hypre_csr, injection,
  int_array) removed (mfem.intArray(list) directly). The model makes its one L2 grid function (coil directions)
  itself; the system its L2 space for scalar x scalar; coil_direction its spaces on its ParMesh.
- Deleted _fieldsplit.py and its test (block diagonal preconditioner extracting the field blocks from one monolithic
  matrix): the solve will use MFEM's BlockOperator / BlockDiagonalPreconditioner on the system's per-form operators.
  Knowledge to keep (see git history, 3e1b10c4): FGMRES right-preconditioned; AMS on ND blocks with a mass term on part
  of the domain needs the diagonal scaled by 1 + 1e-4 (FieldSplit.AMS_REGULARIZATION); ADS for RT in 3D; BoomerAMG
  (systems) for H1; the scalar / circuit unknowns together in one small dense block solved exactly (their rows alone
  are singular); SetOperator rebuilds it for each Newton Jacobian.
- Deleted _dof_loads.py and its test (point loads, scalar DOF values; old layout): rebuilt in the system later.
- Deleted _boundary_conditions.py, _boundary_loads.py and their tests (built on the old layout): conditions and fluxes
  will be a few lines of the system on Selections (GetEssentialTrueDofs + a boundary projection; a boundary
  integrator on a linear form).
- Deleted geometry.py (user: "all this is pure extra work"): predicates are plain NumPy in the scripts; periodic.py
  inlines the axis normalisation and the rotation matrix it needs.
- The model files carry no arrays any more (read ignores stored ones).

### Open points

- The system's setters (boundary conditions, fluxes, point loads, element loads Js, circuit, cuts) on Selections: to
  build; the formulations' element load Js is now a load, not a model array.
- coil_direction still takes boundary attributes (entry / exit / cut), not Selections.
- Modules still on the old API: _boundary_conditions, _dof_loads, circuit, _outputs, _run_log, transient,
  locate (selection.get_values_at), convert (arrays), tests, examples, docs.

## 11. More of MFEM (adaptivity done; the rest open)

Error estimators with `ThresholdRefiner` (adaptive refinement; `Model.refine` exists), curved high-order geometry,
partial assembly for large ND problems.

### Decisions (2026-12-07, taken autonomously; to review)

- `System.error_estimate(quantity="B")`: one Zienkiewicz-Zhu indicator for every formulation, on an output field:
  eta_e^2 = int_e |F - P F|^2, P the global L2 projection on continuous H1 of the model order (component by
  component, one mass matrix, CG + Jacobi), at the forms' points. MFEM's `L2ZienkiewiczZhuEstimator` was tried
  first: for edge fields its curl-curl flux needs an RT flux space (MFEM aborts on L2: ProjectCurl not implemented),
  and curl A is H(div) already, so smoothing into RT gives zero - not an indicator. The H1 smoothing works for H1 and
  ND fields alike and reads the physical field (B), not a unit-coefficient flux.
- `System.adapt(fraction)`: marks eta_e >= fraction * max (the threshold strategy of MFEM's ThresholdRefiner, done
  here because the model must refine through `Model.refine`, which carries arrays, frames and conditions), closes
  the system and returns a new one of the same class and options (`System.of`) on the refined model. The analysis
  data on the model carry over; the state starts from zero (static adaptive loops; transient AMR needs the state
  transferred - open).
- Not done (open): partial assembly (the forms combine many kernels with point coefficients into one assembled
  matrix that AMS/AMG and the field split need; PA would need matrix-free preconditioners - LOR - first), curved
  high-order geometry (Model.read of a high-order mesh is expected to work through MFEM's nodes; untested).
- The adaptive test uses a finite-energy corner singularity: a jump in a Dirichlet value (B ~ 1/r) has no convergent
  estimate.

## Open points (all steps)

* Formulations suite: closed_core and coil_core fail to run (pre-existing since the cut layers carry ICUT: their
  CUT_LAYER hole has no cut side); port the 3D curved-geometry (lagrange) and quadratic patches to PHI3D_nodal (their
  AVA3D_nodal variants are gone).
* Simple suite: re-check the sphere_coil_3D* cases (informative now) after step 9.
* Curvilinear orientations and computed coil directions are evaluated at the element centres (as the old frames):
  at the quadrature points would be exact for the analytic ones.
* The ITER suite still names AVA3D_nodal (not run on this branch).

## Minimal API, step 6: loads (body loads first)

- Js is not a material property: the formulations' Js integrators (AV 3D/2D, ReducedPhi) are gone, so is the
  coefficient ``js``.
- A body load, like a point load, belongs to a DOF field: ``Formulation.body_loads`` maps the load field (``Field.JS``)
  to (DOF field, MFEM linear form integrator): AV 3D ``A``/VectorFEDomainLFIntegrator, AV 2D ``A``/DomainLFIntegrator
  (value: the out-of-plane component, times ``dl``: lz, axisymmetric 2 pi lz r), ReducedPhi ``Hs``/
  VectorFEDomainLFCurlIntegrator.
- ``LinearSystem.body_load(field, on: Selection, value) -> BodyLoad`` (pytec3d.loads, a plain dataclass, kept in
  ``system.loads``): adds the integrator to the F form on the attributes of the selection's elements (over the ranks),
  F assembled again. Value: number/vector, ``f(x)``/``f(x, t)`` compiled by ``mfem.jit``, or an MFEM coefficient.
- Speed (measured, 90k hex, ND1, 1 core, us/element): standard assembly constant 1.3-1.5, numba 1.8-2.6, Python
  coefficient 101.5. MFEM's fast LF assembly (``UseFastAssembly(True)``, called AFTER adding the integrators: it builds
  its extension then; called before, it segfaults / "y wrong length"): constant 0.33, numba 1.17 (one call per point),
  a VectorQuadratureFunctionCoefficient filled by one vectorized NumPy f(X, t) on the quadrature points (MFEM's
  GeometricFactors COORDINATES, the rule IntRules.Get(geom, 2 order) the fast kernel uses; MFEM takes the QF by
  reference) 0.55 = 0.17 NumPy + 0.38 assembly, same |b|. No C++ needed. Caveat: MFEM's fast LF kernels are for
  tensor elements (hex/quad) of one geometry. Not built in yet (open).
- Open: the output Jt in stranded conductors (was ``Term("Js")``) must read the body loads; SetTime of the loads'
  coefficients by the time stepping; a selection made on the serial model is invalid after the system distributes it
  (selections for loads and BCs are made after the system: decided).
- BoundaryCondition / BoundaryFlux / PointLoad done the same way: ``boundary_condition(field, on, value)`` (true DOFs:
  GetEssentialTrueDofs of the selection's boundary attributes; values: ProjectBdrCoefficient / ...Tangent, private
  ``_boundary_values``), ``boundary_flux`` (BoundaryLFIntegrator / VectorFEDomainLFIntegrator as a boundary integrator
  of F, sign, 2D times dl), ``point_load`` (number at the selection's vertices: true DOFs by the restriction matrix;
  ``Formulation.point_loads`` sign). Scalar unknowns (ICOIL, 2D V, ICUT): ``on`` an element selection, the instances
  are its attributes. All restricted to whole (boundary) attributes. Kept in ``system.loads``; the solve applies
  BCs and point loads (open).

## Minimal API, step 7: the steps (linear, transient, Newton, circuit)

- Public: ``LinearSystem.step(to, static=False, theta=1.0)``; the state ``solution`` / ``rate`` (per mesh field a
  ParGridFunction, per scalar field one value per instance, ``"CIRCUIT"`` the circuit's unknowns; initial conditions:
  set them before the first step) and ``time``; ``LinearSystem(..., circuit=Circuit)``; plain class attributes
  ``rel_tol``, ``max_iter`` (linear), ``newton_rel_tol``, ``newton_abs_tol``, ``newton_max_iter``, ``line_search``
  (halvings; the backtracking line search lost with the C++ module is back, in Python). Nothing else public.
- Deleted: transient.py (schemes -> ``theta``/``static``; histories -> f(x, t) coefficients (SetTime by the step) and
  g(t) callables for point loads, scalar boundary conditions, circuit sources), _time_scheme.py (Newmark dropped: no
  second order formulation), _newton.py (Newton in the system, own loop). ``march`` dropped: a Python loop.
- One block matrix: mesh fields' HypreParMatrix blocks (ParAdd per form, structural zero diagonals) + one dense block on
  rank 0 (scalars' instances + circuit), its couplings via PyMFEM's ToHypreParCSR (row blocks: transposes of column
  blocks), merged by HypreParMatrixFromBlocks. Preconditioner diagonal blocks = the field blocks eliminated separately.
- Gradient kernel (the noted single projection): detected on the mesh-only eliminated matrix (old criteria), cached
  per (forms, essential DOFs); P = I - M G_k L^-1 G_k^T applied to the right-hand side / Newton residual and to the
  scalars' rows and columns (the 3D coil direction need not be solenoidal).
- Newton: own loop; R = K x + C v - F with v = c_v x + h; with laws of state inputs only (no ``dt`` term in the law's
  output) the C term is the rate of Q(x) = C(x) x (dB/dt), Q, Q' kept; tangent K_t + c_v C_t (K_t now holds every
  integrator, tangent coefficient where it differs). Convergence: ||R|| <= newton_rel_tol * largest residual of the
  analysis, or newton_abs_tol.
- Smoke-checked on 1 and 2 ranks (scratchpad solve1-7, no pytest): 2D Poisson exact; 3D edge B exact at element
  centres; 2D diffusion vs series (BE, CN); 3D stranded coil in a circuit I = U / (R + Rc) exact, BE switch-on
  geometric to 8 digits; time-integrated AV identical; A-V eddy (coupled kernel), T-phi (coupled kernel) and reduced
  phi converge; Newton vs analytic BH strip (1e-4, discretization); linear-curve laws reproduce LinearSystem (H, J;
  dA/dt 5e-11); saturating T-phi rank-independent.
- Open: TPhi cut layers (ICUT) still have no carrier; time-harmonic (_harmonic.py) and outputs to rebuild; laws are
  Python point coefficients (slow: 8 s for 6^3 T-phi, 3 steps) - the quadrature-array coefficients next; removing a
  body load / flux (they are integrators); tests and examples; ToHypreParCSR uses COMM_WORLD (a sub-communicator
  system is not supported).

## Minimal API, step 8: element order, point coefficients, outputs, model files (2026-12-09)

### Decisions (2026-12-09, user + taken autonomously; to review)

- **Order in the formulation**: ``AV(..., order=1)``, ``TPhi(..., order=1)``, ``ReducedPhi(order=1)``; any order
  (MFEM's collections); the system reads ``formulation.order``.
- **Point coefficients as in the old native.cpp** (restored, trimmed: _native.cpp / _native.py - geometry-rule
  integrators, checked quadrature-function coefficients, compiled on first use, cached in ``$PYTEC3D_CACHE_DIR`` or
  ~/.cache/pytec3d): a coefficient that varies inside a material is an MFEM QuadratureFunction coefficient on a
  QuadratureSpace of order 2 order + mesh order, its integrators on that rule; values by NumPy per attribute (laws
  vectorized: secant and tangent), field values at the points by MFEM's ``Coefficient.Project(QuadratureFunction)``.
  Saturating T-phi 6^3, 3 steps: 4.3 s -> 0.8 s.
- **Outputs** (user): per output field of the formulation an L2 ParGridFunction of the formulation's order (vdim 3; 1
  for the densities), set after each step: the domain's terms at the quadrature points, L2-projected element by
  element (block-diagonal inverse mass). Zero where the formulation has no term: Jt of the stranded conductors is not
  made from the body load (user: removed on purpose). ``write(name, directory)``: a ParaView data collection, a cycle
  per call, the outputs only. Deleted: _output.py, _outputs.py.
- **Model files** (user): ``Model.write(path)`` saves the mesh in MFEM's format only (``.mesh``; attributes, boundary
  elements, attribute sets; distributed: gathered on rank 0); ``Model.read(path)`` = ``mfem.Mesh`` (+ nonconforming).
  No model data JSON, no element arrays: materials, circuit, loads are analysis data. Deleted: _storage.py.
  ``convert.to_mfem``: reads with MFEM, saves the ``.mesh`` (VTU cell data other than ``material`` dropped);
  ``cdb_to_vtu`` kept.
- **Loads** (user): ``boundary_conditions``, ``boundary_fluxes``, ``vertex_loads``, ``vertex_constraints``,
  ``body_loads`` lists (no single ``loads``). New ``VertexConstraint`` / ``vertex_constraint(field, on, value)``: an H1
  field fixed (Dirichlet) at the vertex DOFs of a selection, a number or g(t); essential DOFs after the boundary
  conditions (they win).
- **Floating potentials are grounded by the user** (vertex_constraint at one vertex, as examples/coil_3D_avoltemf did):
  a floating conductor's V constant is an extra null vector whose left counterpart depends on the matrix (not a
  per-node gradient vector: the kernel detection cannot find it; dense SVD of a 6^3 case: 126 null vs 125 detected);
  the M-orthogonal projection leaks into it and Newton's inner solve stalls. No automatic grounding.
- **Bug fixed**: the output fields read the solution through a cache cleared only on assembly: a LinearSystem (no
  reassembly per step) kept the first step's B, E, H. Cleared per step now.
- Deleted as unused by the new API: _run_log.py, _report.py (the run log of the old System), locate.py (probes on the
  old ``gridfunction``; GSLIB is usable from PyMFEM directly); their tests and test_output / test_outputs /
  test_storage. _harmonic.py kept as reference for the time-harmonic step.
- Smoke-checked (1 and 2 ranks): 3D bar B, H exact at element centres; A-V linear-curve power law = LinearSystem to
  3e-11 (grounded); model write/read round trip.
- Open: time-harmonic; TPhi cut layers (ICUT); tests and examples (old API); test_convert to update.

## Minimal API, step 9: module split, plain enums, private periodic machinery (2026-12-09, user)

- "Vertex" everywhere, as MFEM names it: VertexLoad / vertex_load / vertex_loads, VertexConstraint /
  vertex_constraint / vertex_constraints, ``formulation.vertex_loads`` (the quadrature-point machinery keeps "point").
- Modules: domain.py (Domain only), field.py (Field only), LawType in materials.py with the rest of the nonlinear
  laws, loads.py -> loads_boundary_conditions.py; domains.py deleted.
- Domain, Field, LawType: plain ``Enum`` (no StrEnum: names are not accepted for members); ``Domain.of``,
  ``Field.of``, ``Field.rank`` removed (unused). Output files use ``field.value`` as the name.
- periodic.py: the user only makes ``PeriodicBoundary(kind, vector, angle=0, origin=(0, 0, 0))`` (exported); the
  images, the vertex matching and the identification are private (``_images``, ``_match``, ``_identify``), called by
  ``Model.make_periodic(boundary, on, tolerance)``. ``Periodic.translation`` / ``rotation`` removed.

## Minimal API, step 10: custom formulations, Newmark, cuts, time-harmonic, examples, performance (2026-12-10)

### Decisions (2026-12-10, user + taken autonomously; to review)

- **Formulation public** (user): formulation.py (was _formulation.py) exports Formulation, DofField, Integrator, Term
  and the built-in AV, TPhi, ReducedPhi; a user derives a Formulation (time order 0, 1 or 2) and gives it to the
  system. ``scalar_outputs``: its output fields of one component (AV: the coil densities).
- **Newmark** (user): time order 2, ``step(to, beta=1/4, gamma=1/2)``; state ``acceleration``; the M forms
  (``M``, ``M_t``) in the step matrix and the residual.
- **integrate(field, on, dl=True)** (user): the integral of an output field over a selection (2D: times dl unless
  ``dl=False``). Selection results (energy, force, torque, ...) are the user's post-processing (user).
- **ElementConstraint** (user): ``element_constraint(field, on, value)``: every DOF of the selected elements fixed to
  a value projected on the space (a number, a vector, f(x) or f(x, t)); essential DOFs after the boundary conditions.
- **Cuts** (T-phi multiply connected conductors): ``CutLayer(side=...)`` material (the side: a boundary attribute set,
  as StrandedCoil.cut); ``DofField.carrier``: ICUT carried by T, T = T' + P ICUT with P = G zeta on the DOFs of the
  layer's elements (those on the conductors too: with n x T' = 0 there the conductors carry the current; P kept off
  the other conductor edges, or a cancelling gradient appears). T's own DOFs: the conductors only. The T blocks
  folded after assembly (rows P^T A, columns A P, P^T A P); the state holds the whole T. ICUT driven by a boundary
  condition on the scalar (a current) or a vertex load VLTG (a voltage); one unknown per CutLayer material (series:
  one material).
- **Time-harmonic** (user: adapt): ``LinearSystem.harmonic(frequency, phase=0)``: the phasors of
  (K - w^2 M + jwC) U = F in real form, FGMRES with diag(P, P), P the system's preconditioner of K - w^2 M + wC
  (as _harmonic.py, deleted); the state (solution, rate, acceleration) at the phase angle, outputs included; the
  phasors kept per frequency (another phase: no solve). A phasor of a result: q(0) - j q(pi/2).
- **Bug fixes** found by the examples: (1) a law's coefficients made from replaced ones (TPhi ``rho_k``) were
  evaluated once from the material's property: the law never reached the forms (TPhi power law diverged); now the
  replaced names are dropped first, the derived coefficients become point coefficients. (2) A law of two inputs on
  TPhi reads B = mu (T - grad PHI): the coefficients the inputs need are evaluated before the laws. (3) MFEM's
  gradient projection crashes on the ranks holding one geometry of a mixed mesh too: the generic projection when the
  mesh is mixed on any rank. (4) Mixed-mesh quadrature (Native.project) for gradients.
- **Newton as before the rewrite**: the start is the extrapolated guess only if its residual is finite and lower than
  at the previous solution, which enters the reference of the test either way; the inner Krylov solves stop at a
  tenth of Newton's target at the latest (inexact Newton) and keep an iterate that stalls below its right-hand side.
  (coil_3D_avoltemf_ferr: 12 Newton its and a 2000-iteration stall -> 7 + 2, 20.5 s -> 6.0 s.)
- **Performance**: an edge field on part of the mesh (T-phi's T) is preconditioned by AMS on its active DOFs only
  (P^T B P, the discrete gradient P^T G Q on the vertices of those edges, their coordinates), the eliminated rows the
  identity: ring_3D_tphi 3.6 -> 0.4 ms per preconditioner application. ParaView files written at zlib level 1
  (a third faster, hardly larger).
- **Examples** rebuilt in the new API, all 14, results as the old ones (printed values to their digits): the
  ``.mesh`` files replace the VisIt collections (deleted); Newton iteration counts no longer printed. bulk_2D_tphi_axisym:
  the solution equals the old one (PHI to 11 digits, max |J|), the old probe of B read a different value (0.03 T off
  near the bulk); the new reading is -mu0 dPHI/dz exactly.

- **Preconditioners by space** (user): ND AMS (on the active DOFs if the field is on part of the mesh), RT ADS in 3D
  and AMS in 2D, H1/L2 BoomerAMG (vector fields: systems options, byVDIM). Multi-component H1 fields stay possible in
  a custom formulation (DofField components).
- **Logging as on main** (user: debuggable): pytec3d.system logs the system (fields, DOFs, inactive, dense unknowns,
  set-up time), each step (scheme, linear and Newton iterations, final ||R||, time) and the time-harmonic solves at
  INFO; each Newton iteration, each Krylov solve (iterations, residual, target), the preconditioners and the step
  matrix set-ups at DEBUG (PYTEC3D_LOG_LEVEL=DEBUG).
- **Time-step halving** (user: the loads are evaluated at each part's end by SetTime, so no new Newton solver):
  ``max_bisections`` (plain class attribute, default 0): a transient step whose solve fails (Newton not converged, a
  non-finite residual, a linear solve) is restored and halved, recursively, at most that many times in a row.
- Material databases: plain Python scripts of Material objects (user: no model JSON).
- **Adaptivity** (user): ``LinearSystem.adapt(fraction=0.5, tolerance=0, field=B) -> error``: Zienkiewicz-Zhu
  estimate of an output field (its distance from its global L2 projection on continuous H1, per element, at the
  quadrature points; the global value relative to ||F||); above the tolerance, the elements over ``fraction`` of the
  largest indicator are refined and the system is made again in place (formulation, circuit, lz, settings kept); the
  loads, boundary conditions and state are not ported: the user's loop applies them again (Selections made again on
  the new mesh). Below the tolerance nothing changes (the last solution kept). Hexahedra/quadrilaterals: a
  non-conforming mesh. tests/test_adaptivity.py rewritten for it (serial = 2 ranks).
- **Properties as functions of the points** (user): a property may be ``f(x)``, x (n, 3), one value per point: a
  material in a local frame is a few NumPy lines in the user's function (no frame / orientation classes). Evaluated
  once per material at its quadrature points and cached; every coefficient made from it becomes a point coefficient
  (as with the laws). Plain NumPy: no numba needed (user).

### Open points

- docs/user_manual on the new API (not done: the user asked for the theory manual only).
- The benchmark suite (benchkit) on the new API: step 11.
- The old reference worktree in the scratchpad to remove.

## Minimal API, step 11: selections that follow the model, tests, theory manual, conda test (2026-12-10)

### Decisions (2026-12-10, user + taken autonomously; to review)

- **Selections belong to the model and follow it** (user). ``model.select(attribute=, where=, nearest=, kind=)`` is
  the one factory (the class methods Selection.all / attribute / where / nearest removed: user); without arguments,
  all the entities of the kind; ``kind`` defaults to ``"vertices"`` with ``nearest``, else ``"elements"``. No
  public constructor from a raw mask (user). A Selection stores its rule (model -> mask) and the kinds of entities
  it depends on; its ``mask`` is evaluated again when the model's version of one of those kinds changed, else
  cached. ``Model._version`` is per kind (elements, boundary, vertices): distribution, refinement and periodicity
  bump all of them, ``generate_boundary`` the boundary only; ``set_attribute`` and ``add_set`` bump nothing (the
  entities are the same: a selection made before keeps its entities - the coil_3D pattern ``below`` selected by
  position, then given an attribute, then used). Operators (| & - ~) and conversions (vertices, elements,
  boundary) compose rules, their kinds the union. The meaning may shift after a refinement (a rule ``attribute=2``
  selects the children; ``where`` is evaluated on the new mesh): accepted (user). ``generate_boundary`` returns the
  selection of the generated attribute. ``adapt`` marks by a rule of the marked elements.
- **Bug fixes** found by the rewritten tests: (1) a NonlinearSystem without laws had no tangent forms (hypre setup
  error): the tangent is then the forms. (2) Newton stalled at 1e-4: the inner floor is in Newton's 2-norm, CG
  tests its preconditioned norm: the floor converted. (3) 2D RT boundary condition aborted (tangential projection of
  a 2-vector): RT fields use the normal projection. (4) Jt = Js in the stranded conductors (a regression of step 10:
  Jt was zero there).
- **Examples flat** (user): a plain sequence of standard API calls, very basic Python, one statement per line, no
  helper functions (a GUI will one day write such scripts by tracing the user's operations); only the load
  functions given to the API are ``def`` (numba-compiled).
- **Tests rewritten** on the new API (76, serial and 2 ranks): the old ones of removed modules deleted (expressions,
  jit, library, weakform, forms, coefficients, entities, functionals, analysis); tests/points.py (FindPoints
  probes) is the only helper. T-phi without a gauge: compared by its outputs (H, Jt).
- **Theory manual** on the new API (implementation.rst rewritten: integrators, coefficients, unknowns, constraints,
  schemes, solvers, own Newton, outputs, adaptivity; the old names in the other pages). The user manual: not yet.
- **Cuts unified** (user: "unify what makes sense in the same code ... minimal API"): one function builds the cut
  function zeta (H1 of order 1, 1 at the vertices of a boundary attribute set, from model.select) for both cuts -
  the stranded coil's current-direction solve (its source chi grad zeta) and T-phi's cut layer (P = G zeta on the
  layer); the coil solve takes the model (its sets and selections, no own markers / true-DOF code).
  ``generate_boundary(outward_from=)`` takes a selection of elements as well as attributes: the coil cut no longer
  needs a temporary attribute (examples coil_3D_*: ``outward_from=below``; results identical). What stays apart: the
  side of the coil's cut comes from the faces' normals (one material), the cut layer's from its own elements.
- **Bug fixes** found by the benchmarks: (5) a 2D stranded coil's ``T`` property was overwritten by (0, 0, 1): now
  the default only (axisymmetric MAPDL twins need T = -z: z is -phi). (6) ``write`` aborted on meshes with pyramids
  (MFEM's VTK has no Lagrange pyramid): high-order output only without pyramids, else refined linear cells.
- **Benchmarks, simple suite** (pyTEC3D_APDL_benchmarks, branch api-minimal): flat macros reading the run's
  model_data.json / time_history.json; the models ``<case>.mesh`` (tools/to_mfem.py); benchmark_case.py removed.
  The macros write ParaView (``system.write``) and ``globals.json`` (V, VOLT, EMF per step); the extractor takes the
  cell means of the output fields to the MAPDL mesh (Simpson weights on quadratic quadrilaterals: MAPDL's ETABLE
  values are integration-point means). A_z of the 2D cases no longer compared (write saves the output fields; B and
  Jt are compared); the comparison takes its fields from cases.json. The 3D stranded coils' direction solved through
  a cut (as the examples). 26 / 26 cases within tolerance (prisms skipped as before).
- **conda/tests/test_install.py** flat on the new API (AV 2D, stranded, a body load g(t), the integral of A_z).
- **Benchmarks, formulations suite** (2026-12-10; user: "do not add anything to the API, just add post processing
  stuff to the tests macros"): common/pytec3d_driver.py (the old selection-module API) removed; one flat macro per
  case, variants one after the other: the mesh of the settings (ogrid / patch -> mfem_mesh), Model, materials, system,
  conditions on model.select, steps; boundary values numba functions of x (and t: np.interp over the step values).
  Each macro does its own post-processing with MFEM objects (cell means: the integral of the output field over each
  element by an order-0 L2 linear form with a Gauss rule of order 8 - the default rule of an order-0 test space is one
  point -, divided by the volume; serial run: the mesh order) and writes results.npz with the old keys. Results: 26 /
  28 cases within tolerance; the patch tests exact to round-off on every shape and order (the non-affine hexahedron
  excepted, as before). Choices: the Kim law (old power_law_b, power_law_jb) is a two-input curve E(|J|, |B|) on a
  grid (``jc_curve``: the closed form on the J of the E-J table and |B| in 0..1 T); bean_slab with line_search = 16
  (n = 100 diverged without it); coil_core / closed_core: the cells where T is fixed are SOLID_CONDUCTOR (CUT_LAYER now
  means a cut); closed_core's magnetization variants: a HARD_MAGNETIC material per cell value of T0 (see open point
  2); newton_iterations no longer saved (the log has them). The ITER suite is not portable: the plasma algorithm
  (main: python/src/pytec3d/algorithm.py) was removed from the MFEM branches in 6a289b06 and never ported.

### Open points found by the formulations suite (2026-12-10; to decide with the user)

1. **Magnets with a law in A read B, not B - mu0 M** (the user's convention of 2026-11-24, ``law_inputs``, lost with the
   JSON element library in 3e1b10c4): magnet_bh AVA3D_edge B_mean 3.26e-2 > 3e-2. Fixed with ``law_inputs``, then
   **replaced** (user, 2026-12-10): laws are generic, the curve includes the magnetization (user side, nothing
   checked). **Problem found:** in A the law is H = nu_s(|B|) (B - mu0 M), so the curve including M is
   h(b) = b nu_rev(|Br - b|); nu_rev grows with saturation, so h decreases for b near Br (magnet_bh: 0.80 < b < 1.26 T):
   the tangent is indefinite, CG breaks down (NaN). **Fixed 2026-12-10** (user): a law has ``inputs`` (output fields
   and properties by name: B and M) and ``variables`` (a function of the inputs: B - mu0 M), the curve of the
   variables' magnitudes; a magnet in A reads its reversible curve. Test: test_magnetization (a law of B - mu0 M).
2. **A property given as a function of the points does not enter F** (``M = f(x)``: no source; closed_core gave B = 0).
   **Fixed 2026-12-10** (user): no defaults (mur on every attribute, air included; symmetry; the 2D coil T): a
   coefficient that misses a property is a point coefficient, a missing one a ModelError naming it; M optional (0) in
   the conductors only (``Formulation.optional``). Test: test_property_function (M = f(x)).
3. **Exceptions in numba load functions are swallowed** (ZeroDivisionError printed as "Exception ignored", wrong
   boundary values silently): should raise.
4. **norris_wire Q / Norris 1.28 / 1.19** (pymfem-api 2026-11-26: 1.22 / 1.11; the wire_2D_tphi example 1.247): not the
   cut (a DC test within 0.6 % of mu0 I / 2 pi r), not the tolerances, not the loss integral; bean_slab (3D power
   law) unchanged. To bisect pymfem-api -> api-minimal.
5. **A boundary condition acts on the attributes of its selection**, not the selection (``box & off_axis`` became all
   of attribute 1). **Fixed 2026-12-10** (user): boundary conditions given on attribute sets only, by name; taken
   autonomously: boundary fluxes and body loads too (the same whole-attribute behaviour); a name that is not a set
   (of the right kind) is a ModelError.
6. **3D AV of order 2 with V converges slowly** (eddy_sphere: up to 1323 Krylov iterations, 200 s per step for 87k A
   DOFs): the A-V block preconditioner.
8. **Body loads and boundary fluxes cannot be removed** (user): ``body_load`` / ``boundary_flux`` add their integrator to
   the load form of the DOF field and assemble it; removing the record from ``system.body_loads`` /
   ``system.boundary_fluxes`` leaves the integrator in the form, so the load keeps acting (found with the simple
   suite: step-varying loads had to become time functions f(x, t)). The lists suggest removal works, as it does for
   ``boundary_conditions``, ``vertex_loads``, ``vertex_constraints`` and ``element_constraints`` (read at every step).
   To decide: rebuild the load forms from the lists when they changed, or document that these loads are permanent.
7. Manual: PyMFEM lifetimes (an inline FE collection is freed: segfault), the one-point default rule of order-0 test
   spaces, GetElementAverages scalar only; the user manual still on the old API. User guide (user, 2026-12-10): a coil
   given as a fixed T is a SOLID_CONDUCTOR with an element constraint of T (CUT_LAYER is a cut); an analysis starts from
   a proper initial state (a static step: magnets and magnetized conductors switch on in the first step otherwise);
   what a law's curve maps in each formulation (a magnet's curve includes its magnetization).

### Decisions (2026-12-10, user)

* **Generic nonlinear laws**: ``NonlinearLaw(coefficient, inputs, curve, variables)`` - the coefficient it replaces
  (secant, and its ``_t`` tangent), its inputs (output fields, material properties by name), its variables (a NumPy
  function of the inputs; None: the inputs), the curve of the variables' magnitudes by points (N-D) or a function;
  LawType and the formulations' law tables removed; a law the formulation cannot apply is a ModelError.
* **M is the remanent magnetization**: B = mu0 mur H + mu0 M (main and the theory manual had mu0 mur M, the code mu0
  M; the macros of phi3d_magnet / closed_core convert the benchmarks' coercive field: M = mur Hc). M in HARD_MAGNETIC
  (required) and the conductors of every formulation (optional, 0). Test: test_magnetization (mur 3, every
  formulation, conducting magnets).
* **Parallel fix**: the solution's values at the points are projected on every rank before the per-attribute loops
  (``_prefetch``: MFEM's projection is collective; a rank without points of a conductor hung).
* **Main aligned** (libMesh, uncommitted): nonlinear_laws.json generic (inputs, variables, curve {x, y, args},
  coefficients; secant and tangent written by the generator); bh_curve reads B - mu0 M; an expression of a replaced
  coefficient follows the law with its secant (nu_br = nu b_r: the magnet's load nu(|B - mu0 M|) mu0 M, as here);
  b_r = mu0 M in every domain of the A types (M 0 by default); M in the T-phi SOLID_CONDUCTOR and PHI3D_nodal
  STRANDED_CONDUCTOR; Model.set_bh_curve / set_power_law and power_law_b removed (set_nonlinear_law; Kim = a
  power_law_jb table); a law selected on cells of a type it does not apply to is a validation error. Consequence:
  closed_core's nonlinear AVA3D_edge cannot have the coil as M = T0 in the iron (no M gives H = H(B) - T0 with the
  law of B - mu0 M): it has the coil current Js, as here; linear, M = mur T0 in the iron.

### Decisions (2026-12-11, user)

* **One quadrature rule for every integrator** (was: only the integrators of point coefficients; the others MFEM's
  default rule of each integrator, as before the minimal API they all had the system's rule). With different rules the
  A-V gauge pair (grad psi, -psi / dt) is a kernel vector only to ~1e-6 on curved elements: FGMRES stalled just above
  1e-10 (eddy_sphere m = 8: 1625 iterations in the first step, now 14; 27.1 -> 9.9 s). Meshes with pyramids: order
  2 order + mesh order + 1 (the rational pyramid edge bases leave the forms singular at order 3:
  coil_3D_avoltemf_edge_pyramids did not converge). Checked: the AMS regularization (unit mass, 23 November) is not
  the cause - the same iterations with it.
* **Output fields as main computes them** (same path for LinearSystem and NonlinearSystem: the terms at the
  quadrature points, L2-projected element by element - the laws' values there, no loss of precision): the value /
  gradient / curl of a field at the points is a sparse matrix on its local DOFs made once (NumPy: reference shapes of
  each geometry mapped by the Jacobians from the mesh nodes, the DOF signs and MFEM's DOF transformations; checked
  against MFEM's Coefficient::Project to 3e-15 on hexahedra straight and curved, tetrahedra, wedges, pyramids,
  quadrilaterals, triangles, orders 1 and 2), the projection a sparse matrix made once (M_e^-1 phi^T W_e). Was: MFEM's
  point-by-point Coefficient::Project and a linear form per field at every step. MFEM has no operator to the points
  (DiscreteLinearOperator maps to spaces; QuadratureInterpolator refuses Nedelec spaces), no C++ added. eddy_sphere
  m = 16 AV: outputs 15.9 -> 1.4 s over 10 steps (+ ~2 s once for the operators); the run 24.6 -> 12.1 s (main 11.6).
  The weights of the points from the same Jacobians: MFEM's QuadratureSpace::GetWeights crashes on meshes of several
  element geometries (also in adapt).
* **Linear tolerance 1e-8 by default** (was 1e-12, from MFEM's examples - MFEM itself has none: rel_tol 0, 10
  iterations; main factorizes, its iterative settings 1e-6 / 1e-10): eddy_sphere m = 16 1e-10 -> 1e-8: AV 133 -> 96,
  T-phi 354 -> 269 iterations, the moment equal to 6e-9 / 2e-8 (1e-6: 58 / 173 iterations, 1e-6). The macros 1e-10
  -> 1e-8; the exactness tests (patch, periodic, Newton = linear) set 1e-12 themselves.
* **Newton reassembles only the forms of the laws** (user: "only nonlinear ones"): a bilinear form whose domain has
  both constant and law (point) coefficients is split by attribute in two forms, the constant one assembled once, the
  law one at each iteration, the operator their sum; a form whose point coefficients did not change (the values
  written only where they differ, gathered over the ranks) is not reassembled. magnet_bh assembly 12.4 -> 9.8 s;
  formulations suite 1668 -> 1222 s with the 1e-8 tolerance.
* **Block lower-triangular preconditioner by field** (user: formulation-independent): FGMRES of a multi-field system
  preconditioned by z_i = P_i^-1 (r_i - (A z)_i) over the fields in order (the diagonal blocks' AMS / BoomerAMG /
  dense inverse as before, the couplings to the earlier fields through the matrix: one product with A per field after
  the first), no knowledge of the formulation. eddy_sphere m = 16 at 1e-8: A-V 96 -> 67, T-phi 269 -> 151 iterations
  (10.8 / 10.7 s; main 11.6 / 8.8). Both suites 1385 -> 1302 s. MFEM's BlockLowerTriangularPreconditioner then
  replaced the class of our own (user: "stick to mfem stuff as much as possible"): its off-diagonal blocks the
  matrix's below the diagonal with the essential rows and columns eliminated; the same iterations (67 / 151), suites
  26/26 and 28/28 (1270 s).
* **Loads follow the lists** (user; open point 8 of 2026-12-10): the body loads and boundary fluxes are linear forms of
  their own (no longer integrators in the formulation's F), rebuilt from ``system.body_loads`` /
  ``system.boundary_fluxes`` at a step when these changed (records, fields, sets, or a value assigned: the coefficient
  made again); else those of time-dependent value assembled again. Removing a record or assigning ``value`` changes
  what the next step applies, as for the other lists. No new method. Test: test_loads_follow_the_lists.
* Open (found 2026-12-11): coil_3D_avoltemf_edge_ferr failed once in the simple suite with "the computed current
  direction vanishes in some elements" (the electrokinetic solve of its coil); 6 runs alone and 40 hash seeds pass,
  like the one-off failure of test_computed_coil_direction. Only seen under the suite's parallel load; to revisit
  with the coil sources (the direction at the points). Clue (2026-12-11): once, numpy's "overflow in square" at
  _coil_direction.py:236 (the distances from the cut's face centres), not reproduced in 40 builds: garbage in the
  centres or the element positions, intermittently.
* **The gradient kernel: three fixes** (found with the T0 sources):
  - every gradient in the kernel (A free on every wall): L = G^T M G singular (the constants), its CG stalled
    (1e-10 by luck with the direct coil source, 3e-5 with curl T0: AV did not converge). One gradient left out (the
    same span): L regular, CG in 16 iterations. MFEM's OrthoSolver was tried first: the steps converged but its CG
    stalled at 1e-7 (AMG on the singular L).
  - the scalars' rows and columns projected off the kernel field by field: a kernel vector (G e, alpha e) (T-phi's
    T' = grad psi, phi += psi in the conductors) couples two fields, the projection of each part alone left the
    column inconsistent (T-phi with a fixed carried scalar and a conductor: FGMRES stalled). All the fields at once.
  - time-harmonic: the real form needs vectors free in K' and C apart; T-phi's (G e, c e) depends on the weight c of
    C (j omega in the harmonic: no real kernel vector), the projection off (G e, omega e) broke a consistent
    right-hand side. ``_kernel(..., each=(K', C))`` keeps the vectors every matrix leaves free (A-V's: all).
* **Errors of numba functions raise** (open point 3 of 2026-12-10): MFEM calls a load's or boundary condition's
  ``f(x, t)`` from C, where numba only prints the error and returns 0. The system's public calls (the constructor,
  assemble, the loads and conditions, step, harmonic, adapt) catch them through sys.unraisablehook (numba's only) and
  raise a ModelError after the call, on every rank (an allreduce: a function failing on one rank's points stops all).
  Test: test_a_failing_function_raises.
* **Coil directions at the quadrature points** (user: currents as functions of the position): the electrokinetic
  solve's current -(grad u + chi grad zeta) evaluated at the system's points (was: at the element centres, one value
  per element), normalised; a 3D StrandedCoil whose material gives ``T`` (a vector or f(x)) skips the solve. Both
  suites unchanged within tolerance.

### Coil and stranded-conductor sources through T0 (2026-12-11, user)

* **One current density per source**, at the quadrature points: a stranded coil's per unit current, (N/S) t(x) (t
  the electrokinetic direction or the material's ``T``); a stranded conductor's given J(x, t) (its body load).
* **Formulation flag** ``t0``: the currents enter directly (J(x), I (N/S) t(x): today's terms) or through their source
  field T0 (curl T0 = J, solved on the whole mesh, _source_field). Mandatory in T-phi (its stranded coils and
  conductors have no other way in), optional in AV and ReducedPhi (default off). The system stays formulation-free:
  a current with T0 enters through the formulation's **carrier** (the DofField.carrier mechanism of ICUT: T in
  T-phi, Hs in ReducedPhi; a coil's ICOIL carried with P = T0 per unit current, a stranded conductor's load carried
  with a fixed value), or, in a formulation that names an integrator for it (AV), as curl T0 in place of J.
* **Walls of T0**: n x T0 = 0 where H x n = 0 (the formulation names the field whose boundary conditions mean it:
  PHI in T-phi and ReducedPhi), free elsewhere (B.n = 0 walls: forcing n x T0 = 0 there can make Ampere impossible -
  a wall whose loops link the coil: the sector with the axis cut out lost 2/3 of the field). AV: free everywhere.
  Computed at the first step (the boundary conditions are known then), again when the set of fixed walls changes.
* **Checked** (scratch, ring coil): with free walls T0 and the direct source converge to the same field, the
  difference h^2 (conforming ring: energy -2.6 %, -0.6 %, -0.16 % over three refinements; staircase ring -9.7 %,
  -2.4 %, -0.6 %); curl T0 = J to 4e-13 when J is a discrete curl. With n x T0 = 0 on B.n = 0 walls: wrong.
* No ampere-turns check (user). Open: T0 lives on the whole mesh - with many coils, a column per coil, reassembled
  with the laws in T-phi (a confining layer later if it matters).
* **Done**, as data of the formulation and generic code in the system:
  - Formulation: ``t0`` and ``t0_walls`` (TPhi 3D: True, PHI; ``AV(t0=)``, ``ReducedPhi(t0=)``: False by default);
    ``DofField.density`` (column, row): a carried scalar's current density per unit (P = T0 of each); a body load
    of integrator None: carried by its DOF field. TPhi 3D gains STRANDED_COIL (ICOIL carried by T, density
    (coil_n, coil_sn); its row sym (EMF) + R I = U, U with sign +1, the circuit's coil as in AV) and
    STRANDED_CONDUCTOR (Js carried by T); ReducedPhi(t0): Hs = T0 of Js alone (Hs inactive everywhere).
  - System: with t0 the coils' direction T at the points is replaced by curl T0 of it (coil by coil, free walls -
    AV's sources; harmless where T0 is carried); P of a density made at the steps (n x T0 = 0 on the walls of
    ``t0_walls``' boundary conditions), again when those walls change; the carried loads one unknown ``SOURCES``
    fixed to 1, P = T0 of their values, made again at every step when a value depends on time (the state
    re-expressed with the new P: the theta and Newmark rates stay exact); AV's loads with an integrator: curl T0
    of the value (a CurlGridFunctionCoefficient, the T0 refreshed with time). Carried rows use P_r, columns P.
  - Suites 26/26 and 28/28 (1337 s). Checked (scratch t0b, ring coil and conductor in a box, 12^3 - 36^3, orders 1, 2): conductor energies AV, AV(t0),
    TPhi, ReducedPhi(t0) within 0.003 % at order 2 (TPhi = ReducedPhi(t0) to all digits; ReducedPhi without t0 and
    Hs free on the PHI = 0 walls: Bz -13 %, the wall rule); coil AV(t0) = TPhi 0.01 % at order 2 (4.5 % fewer
    ampere-turns than the direct source on the staircase); voltage-driven coil transient AV(t0) / TPhi within
    0.2 %; eddy plate (J(x, t) carried, coil I(t), harmonic coil and load, circuit): converging together (the plate
    under-resolved at 12^3: the dual bracket). Tests: tests/test_sources.py (order 2 on 8^3, 1 %).
  - T-phi needs n x T = 0 on the conductors' surfaces as before (the user's boundary condition), T' only:
    the carried T0 stays.
  - Open: Newton from the start H = T0 (closed_core TPHI3D_edge_t0_nonlinear: T0 on the whole frame saturates the
    iron at the first state; plain Newton wanders, a line search of 6 halvings converges in 26 iterations). Options: a
    T0 confined to the coil's neighbourhood, or a first iterate at the unsaturated secant.
  - Open: T-phi harmonic, a coil fixed to 1 A vs the same current from a circuit source: plate losses 5e-4 apart
    (A-V: identical), before and after the MFEM real form - the gradient-kernel projection of the dense column?

### MFEM classes in place of our own (2026-12-11, user: "use as much as possible already existing mfem stuff")

* The time-harmonic real form: ``mfem.ComplexHypreParMatrix(K', w C)`` (Hermitian convention: [[K', -wC], [wC,
  K']], one HypreParMatrix, rank by rank the real rows then the imaginary), w C with its essential rows and columns
  eliminated (the eliminated columns into the imaginary right-hand side); preconditioner
  ``mfem.BlockDiagonalPreconditioner`` diag(P, P). Replaces _RealForm and _BlockDiagonal; results identical.
* The dense block's inverse: ``mfem.DenseMatrixInverse`` on the first rank (``IdentityOperator(0)`` on the others),
  in place of _Dense.
* AMS on a field's active DOFs (a field on part of the mesh): ``mfem.TripleProductOperator(P, AMS, P^T)`` (zero on
  the inactive rows: essential, their residual zero), in place of _Subspace; the AMS setup on P^T G Q stays ours
  (hypre needs the restricted gradient and vertex coordinates; MFEM has no restricted-AMS class). As CG's
  preconditioner (a Solver): a one-block ``BlockDiagonalPreconditioner``.
* The output fields' L2 projection: ``QuadratureLFIntegrator`` / ``VectorQuadratureLFIntegrator`` of the points'
  values and the inverse L2 mass (``InverseIntegrator``, block diagonal, the same rule), in place of the NumPy/SciPy
  element-by-element matrix (VectorMassIntegrator with SetVDim(3): 3 components on 2D meshes too); identical to
  round-off; suites 26/26, 28/28. closed_core: TPHI3D_edge_t0, PHI3D_nodal_t0 (and _nonlinear) within 2.5 % of A,
  TPHI3D_edge_t0 = PHI3D_nodal_t0 exactly.
* Kept, with reasons:
  - the gradient-kernel projection (_kernel/_project): MFEM's own (miniapps/common DivergenceFreeProjector, tesla /
    volta) is the same M-orthogonal projection and PyMFEM does not wrap it; hypre AMS's SetSingularProblem still needs
    a consistent right-hand side; MFEM has no tree gauge. Alternatives if it keeps biting: an epsilon mass on the
    singular blocks (MFEM examples' way; the solution moved by O(eps)), or a tree-cotree gauge of our own.
  - carried scalars and the monolithic matrix: the products are MFEM's (HypreParMatrix Mult); the dense rows and
    columns stay vectors because they are projected off the gradient kernel, and HypreParMatrixFromBlocks gives the
    one HypreParMatrix that EliminateRowsCols, ComplexHypreParMatrix, the kernel and hypre's matvec need - a
    BlockOperator route would trade those for ConstrainedOperator / ComplexOperator compositions in Python.
  - the Krylov tolerance relative to the right-hand side: MFEM's own SetAbsTol from a reference; an
    IterativeSolverController would be a Python director called every iteration.
  - _native: PyMFEM 4.10 integrators take one rule (SetIntegrationRule): the geometry-rule wrapper stays for meshes
    of several geometries; MFEM's QuadratureFunctionCoefficient reads by index without a check; the projection of a
    gradient on mixed meshes.
