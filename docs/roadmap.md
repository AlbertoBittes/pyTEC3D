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
