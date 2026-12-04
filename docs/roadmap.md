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
| 2 | Coils as circuit elements: one current per coil | planned (design chosen) |
| 3 | Named formulations with options instead of `ElemN` | planned |
| 4 | Selections as values, the set_* commands with explicit targets | next |
| 5 | No coordinate-system objects: geometry helpers, periodic transforms, orientations | with 4 and 6 |
| 6 | Typed materials, orientation on the materials, computed coil directions | planned |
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

## 2. Coils as circuit elements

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

## 3. Named formulations with options

`Elem0` ... `Elem13` are mostly a parent plus a flag (axisymmetric, time-integrated V): APDL KEYOPT thinking. They become
a few named formulations with options, e.g. `AV(dim=3)`, `AV(dim=2, axisymmetric=True, V="time_integrated")`,
`TPhi(...)`, `ReducedPhi(...)`. The JSON stays the place each variant is written down; the user does not see numbers.

## 4. Selections as values

Keep the data model exactly as it is (masks, attributes, attribute sets, boundary generation); change how selections
are passed. Queries return immutable selection values combined with `|`, `&`, `~`, and every command takes its target
explicitly - no hidden current selection, no mode strings (`"s"`, `"a"`), no APDL names (`nsle`, `bsln`, `esln`):

```python
coil = model.elements.attribute(COIL)
model.set_coordinate_system(CYL, on=coil)
far = model.boundary.where(r=SIZE) | model.boundary.where(y=(-SIZE, SIZE))
model.boundary.set_attribute(FAR, far)
system.bc("A", 0.0, on=FAR)
system.load("Js", value, on=model.sets["coil"])
```

The macros stop being order dependent (no reselecting before each command). DOF values at vertices
(`set_dof_value(location="vertex")`) remain for grounding an H1 potential; edge and higher-order DOFs are fixed through
boundary conditions or functions. The current functions may stay as a thin layer on top.

## 5. No coordinate-system objects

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

## 6. Typed materials

`{"materials": {"23": {"domain": "STRANDED_COIL", ...}}}` checked against the JSON becomes typed objects, validated when
built, the nonlinear law and the orientation part of the material:

```python
air = Material(mu_r=1)
iron = Material(nu=BHCurve.from_file(...))
model.assign({AIR: air, PASSIVE: Conductor(rho=2e-8), COIL: coil})
```

## 7. Time

The system gives its semi-discrete operator (M, C, K, R(u)) as an `mfem.TimeDependentOperator`; the time integration is
pluggable (MFEM's ODE solvers, generalized-alpha, adaptive steps) instead of `system.time_step[...]` with theta /
Newmark built in. Loads are functions of time (`Js=lambda x, t: ...`, ramps, tables), not values reset before each
`solve()`. The same operator gives the time-harmonic analysis (ParSesquilinearForm / ComplexOperator), missing today.

## 8. Results

Derived fields in their natural spaces (B = curl A in RT exactly, H and J by L2 projection) instead of quadrature-point
means; first-class functionals (flux linkage, Joule loss, magnetic energy, force and torque by Maxwell stress or
virtual work, the circuit quantities); point probes on FindPoints. The examples stop computing a coil current as
`mean(Jt) * S / N`.

## 9. Divergence-free sources

`Js` as an order-0 L2 element array (APDL's BFE) is not divergence free: the root of the A sparks seen with the tree
gauge. Sources become coefficients or grid functions projected into RT with div = 0, or the result of an electrokinetic
sub-solve (Elem13's Hs points that way).

## 10. Python weak-form front end

Formulations written as Python term objects instead of JSON strings with domain filters and hand-written tangents
(`K_t`, `C_t`, `M_t`): the tangent comes from the law (dH/dB of the B-H curve). The lowering table (quantity pair ->
stock integrator) stays; only the front end changes. Last, once the formulations have settled.

## 11. More of MFEM

Error estimators with `ThresholdRefiner` (adaptive refinement; `Model.refine` exists), curved high-order geometry,
partial assembly for large ND problems.
