# pyTEC3D on MFEM + PyMFEM: design of the transition

Branch `pymfem-api` (from `mfem-backend` cf5a005b). Status and decisions as of 2026-11-17.

## Goal

Replace the VTK unstructured grid as the data model of pyTEC3D with MFEM objects shared between the Python API (PyMFEM)
and the C++ solver, and work with finite element spaces of arbitrary order (H1, Nedelec, Raviart-Thomas, L2) instead of
VTK cells and point/cell arrays. VTK and ParaView become optional viewers; GLVis and VisIt read MFEM output natively.

Results are compared with the MAPDL benchmarks by matching fields (sampling), not by reproducing the APDL elements:
serendipity cells (HEX20, WEDGE15, PYRAMID13) are no longer represented; meshes are converted.

## Python package structure (2026-11-24 cleanup)

The package was reorganized so that the documentation shows only what an analysis uses, while every internal object
stays reachable for expert use. Rules (user, 2026-11-24): every module is built around classes (no module-level
functions except the user API of ``selection`` and the ``convert`` command line); every attribute is commented
(``#:``); docstrings in the Google style of ``main`` (Args / Returns / Raises), private methods too; the names a user
does not need are private.

### Public API

| Module | What the user does with it |
|---|---|
| ``pytec3d.system`` | ``LinearSystem`` / ``NonlinearSystem(formulation, order, ..., log_file, root_only_output)`` (base ``System``): ``load_model``, ``time_step``, ``solve``, ``time``, ``write_output``, ``write_model``, ``close`` (context manager; the run summary), ``steps``, ``log_file``; expert use: forms, matrices, layout, state (2026-12-01: the former ``Solver`` merged into the system, user) |
| ``pytec3d`` | ``set_log_level`` (also ``PYTEC3D_LOG_LEVEL``; the log file ``PYTEC3D_LOG_FILE``) |
| ``pytec3d.model`` | ``Model``: ``read``, ``write``, ``check_data``, ``data``, ``mesh``, ``comm``, ``materials`` / ``set_materials``, ``add_array`` / ``array`` / ``has_array``, ``coupling``, ``refine``; read-only ``loaded``, ``element_type``, ``order``, ``lz``, ``distributed`` |
| ``pytec3d.selection`` | the selection commands (``select``, ``select_pos``, ``select_ext``, ``nsle``, ``cm`` / ``cmsel``, ...), the values (``set_material``, ``set_boundary_condition``, ``set_load``) and the readings (``get_values``, ``get_selection_values``, ``get_values_at``, ``integrate``): module functions, as in the analyses |
| ``pytec3d.periodic`` | ``PeriodicBoundary(model, dx, dy, dz, coordinate_system)`` |
| ``pytec3d.circuit`` | ``Circuit``: ``coil(material, nodes)``, ``resistor`` / ``inductor`` / ``capacitor`` / ``voltage_source`` / ``current_source``, ``set_source``, ``attach(model)`` (before loading), ``values(system)`` |
| ``pytec3d.coordinate_system`` | the coordinate systems; ``CoordinateSystem.from_dict`` / ``to_dict`` (model data) |
| ``pytec3d.convert`` | ``MeshConverter.cdb_to_vtu`` / ``to_mfem``; ``python -m pytec3d.convert FILE`` |
| ``pytec3d.locate`` | ``PointLocator.probe(gf, points)``: any grid function at physical points (GSLIB, parallel) |
| ``pytec3d.errors`` | every exception: ``PyTEC3DError`` and ``ModelError``, ``LibraryError``, ``ExpressionError``, ``LayoutError``, ``LoweringError``, ``SolveError`` (each also a ``ValueError`` / ``RuntimeError``) |

On ``Model`` the members the system needs are private (``_layout``, ``_regions``, ``_topology``, ``_constraints``,
``_loads``, ``_couplings``, ``_selection``, ``_load``, ``_constraint``, ...): the internal modules use them, a user
does not. The DOF couplings are set by the analysis after loading, ``model.coupling(name, elements)`` (by elements
only); ``dof_couplings`` is no model data any more.

### Private modules (``_name.py``: plain class names inside)

From the analysis down to MFEM:

| Module | Objects | Role |
|---|---|---|
| ``_gradient_kernel.py`` | ``GradientKernel`` | the discrete gradients in the kernel of a step matrix; right-hand sides made consistent with them |
| ``_newton.py`` | ``Residual``, ``OutputRates`` | Newton's residual operator (records the iterates); the rates of law outputs kept from step to step |
| ``_time_scheme.py`` | ``TimeScheme`` | v, a as linear functions of u (theta method, Newmark) |
| ``_fieldsplit.py`` | ``FieldSplit`` | the block-diagonal preconditioner by field of mixed systems (AMS / ADS / BoomerAMG / dense) |
| ``_forms.py`` | ``Forms``, ``KernelGroup`` | the library's terms lowered to MFEM integrators per block pair; assembly, combined step matrices |
| ``_coefficients.py`` | ``Coefficients``, ``Value`` | the kernel coefficients: region values (NumPy) or point values (numba), as MFEM coefficients |
| ``_laws.py`` | ``Laws``, ``LawSelection`` | the nonlinear laws: point overrides of the coefficients, evaluated from the output fields |
| ``_outputs.py`` | ``Outputs``, ``Projection`` | output fields at the quadrature points; element means and L2 projections |
| ``_output.py`` | ``Writer`` | ParaView / VisIt data collections of the results |
| ``_run_log.py`` | ``RunLog``, ``StepReport``, ``SolveInfo`` | the log of an analysis: log file, load summary (provenance, analysis, mesh, materials, fields), a table per step (``StepReport`` of the system: phases, matrix reuse, start, kernel, Newton iterates), run summary + steps CSV |
| ``_report.py`` | ``Table``, ``Report`` | the text tables of pyTEC3D 0.5 and the provenance of a run, printed on rank 0 and into the log file |
| ``_logging.py`` | ``Log`` | the ``pytec3d`` logger of pyTEC3D 0.5: rank 0 only, solver-style timestamps, colors, level from the environment, warning / error counts. Collective figures are computed on every rank before a call; ``Log.enabled`` guards collective diagnostics (the level is the same on all ranks) |
| ``_quadrature.py`` | ``Quadrature`` | the quadrature points of the model (rules per geometry, coordinates, weights) |
| ``_blocks.py`` | ``BlockLayout``, ``Block``, ``FieldLayout`` | the unknowns: one space per collection, one block per field / component, inactive DOFs |
| ``_boundary_conditions.py`` | ``BoundaryConditions``, ``Condition``, ``Recorder`` | essential conditions on boundary attributes (MFEM's essential DOFs and boundary projections) |
| ``_boundary_loads.py`` | ``BoundaryLoads``, ``Load`` | natural boundary fluxes of the formulation on boundary attributes |
| ``_dof_loads.py`` | ``PointLoads``, ``DofValues`` | loads and fixed values on DOFs: at vertices, at instances of scalar DOFs, in elements |
| ``_spaces.py`` | ``Spaces``, ``CSR`` | the shared finite element spaces, MFEM's tables as arrays, element geometries and centres |
| ``_native.py`` | ``Native`` | the native helpers (_native.cpp): geometry-rule integrators, checked coefficients, backtracking Newton, quadrature weights |
| ``_library.py`` | ``Library``, ``ElementType``, ``Parser``, the dataclasses (``DofField``, ``Term``, ...) | the JSON element library parsed and expanded |
| ``_expressions.py`` | ``Expressions``, ``KernelHelpers`` | evaluating the library's expressions (NumPy) and their numba sources |
| ``_jit.py`` | ``JitCache`` | numba modules compiled once per machine (disk cache) |
| ``_storage.py`` | ``ModelFiles``, ``StoredModel`` | reading / writing the model files |
| ``_mfem.py`` | ``mfem``, ``MPI``, ``MfemHelpers`` | PyMFEM / mpi4py imported once; hypre CSR, injections, int arrays, attribute markers |

### How an analysis runs through them

1. ``Model.read`` (``ModelFiles.read``) gives a serial ``Model`` (its ``Spaces``, regions, arrays); the setup -
   materials, selections, ``PeriodicBoundary`` - works on it.
2. ``LinearSystem`` / ``NonlinearSystem(formulation, order)``, then ``load_model`` loads the model (``Model._load``):
   it is distributed, frozen, its ``BlockLayout`` built; then ``Quadrature`` -> ``Coefficients`` (and the ``Laws``
   overriding them) -> ``Forms`` (the library's ``ElementType.terms`` as integrators).
3. The selections set boundary conditions and fluxes, DOF loads and values (``_boundary_conditions``,
   ``_boundary_loads``, ``_dof_loads``) and element arrays (Js).
4. ``System.solve`` (the step ``time_step``; ``_solve(dt)`` of the subclass): the ``TimeScheme`` of the step, the
   forms combined and eliminated (the scalar DOFs reduced by their prolongation, _blocks.py), solved by CG / FGMRES
   with hypre preconditioners (``FieldSplit``) or by Newton (``_newton.Residual``); the state advanced; ``RunLog``
   records the step.
5. ``System.write_output`` (``Writer``) and the readings of ``selection`` evaluate the output fields (``Outputs``,
   ``Projection``, ``locate.PointLocator``).

## Analysis setup on attributes: roadmap (2026-11-25)

**Why.** The setup layer (``selection``, ``_entities``, ``_constraint``, ``_couplings``) still assumes one DOF per
physical entity (node, edge, face, element), the APDL way. It no longer holds in MFEM: at order > 1, or when the field
order differs from the mesh order, the element holds the DOFs, and no physical node carries them. MFEM addresses every
condition by **attributes** (element attributes, boundary attributes) through **marker** arrays (``marker[a-1] = 1``:
attribute ``a`` takes part). The setup is rebuilt on that, in levels; each level uses only the one below.

| Level | Object | Changed by | Consumed by |
|---|---|---|---|
| 0 | element attributes, boundary elements + their attributes (the mesh) | selections: set attribute, generate faces | everything |
| 1 | attribute sets, boundary attribute sets (named components) | the user | markers |
| 2 | coefficients, loads, boundary conditions on sets | the analysis | integrators, ``GetEssentialTrueDofs``, ``ProjectBdrCoefficient*`` |
| 3 | submeshes of sets (later, if useful) | the solver | subdomain operators |

Selections are transient masks (the current selection, as in APDL) over **elements** and **boundary elements**
only (no nodes, edges, DOFs); attributes and sets are their persistent result, saved with the mesh (MFEM mesh v1.3:
``attribute_sets`` / ``bdr_attribute_sets``, copied to the ParMesh by MFEM). Levels 0-1 work on the serial model,
before loading.

Decisions (user, 2026-11-25):

- **Material = element attribute, one to one**, also for materials of several element geometries (2026-11-26: the
  integrators take the rule of each element's geometry, step 4 "the quadrature split").
- **Markers are the base of every subdomain**; submeshes are an optional layer built on them (separate physics,
  another discretization, surface fields, outputs per region). A field of a monolithic formulation restricted to a
  region (T, V) uses the restricted true DOFs of the parent space first.
- **Boundary elements on interior faces** (interfaces) are generated on the parent mesh: fields of the parent use
  them (``GetEssentialTrueDofs``), submeshes inherit their attributes (``SubMesh::CreateFromDomain``: a face with a
  parent boundary element takes its attribute, else ``max + 1``).

Roadmap:

1. **Level 0 - elements.** Select elements by attribute (material) or by their centroid (position, predicate,
   mask); modes s / a / r / u; set the attribute of the selected elements. *(done)*
2. **Level 0 - boundary elements and vertices.** Generate boundary elements on the faces around an element selection
   (``generate_boundary(model, attribute, other)``: faces of exactly one selected element; ``other`` = all,
   "exterior", "interior" or the neighbour's attributes), oriented outward; a face that already has one keeps it,
   relabelled (interior: reoriented); select boundary elements by boundary attribute, centroid, predicate, mask; set
   their attribute. Vertices (geometric logic only, no conditions): by position; ``nsle`` / ``esln`` /
   ``nslb`` / ``bsln``; shared vertices made consistent over the ranks on a loaded model. *(done)*
3. **Level 1 - sets.** Attribute sets and boundary attribute sets by name (``set_attribute_set``: from the selection
   only if it holds whole attributes; ``delete_attribute_set``, ``attribute_sets``); select by set; saved with the
   mesh (v1.3) through the model files, copied to the ParMesh by MFEM (and onto the gathered serial mesh when a
   loaded model is written). *(done)*

   Implementation findings (2026-11-25, MFEM 4.10 / PyMFEM): PyMFEM cannot call ``Mesh::AddBdrElements`` (no
   ``Array<Element*>`` wrapper): boundary elements are added by ``AddBdrSegment / Triangle / Quad`` then
   ``FinalizeTopology(False)`` - verified to keep the edge / face numbering and the nodes (refined, curved meshes;
   quad / tri / hex / tet), ``be_to_face`` right, no duplicate over the ranks after distribution. Face vertices
   (``GetFaceVertices``) are ordered outward from the face's ``Elem1``; ``CheckBdrElementOrientation`` (Finalize,
   reading a file) only reorients exterior boundary elements, so interior ones keep their orientation. A boundary
   ``SubMesh`` aborts when an interior boundary meets the exterior (non-manifold surface): boundary centroids are
   integrated per boundary element (transformations: ~33 us each), boundary vertices come from the face / edge
   tables. Element centroids: L2 order-0 linear forms of the coordinates, a rule per geometry (vectorized,
   ~5 us per element). Non-conforming meshes: generation refused (to be done if needed).
4. **Level 2 - analysis.** *Done (2026-11-25):* ``Constraint`` removed; essential boundary conditions the MFEM way
   (``_boundary_conditions.BoundaryConditions``; ``selection.set_boundary_condition(model, field, value,
   boundary=<set name | attribute(s)>, component)``, user decision: by name / attributes, not by the selection):
   ordered (block, attributes, value) entries, ``GetEssentialTrueDofs`` of the marker, values by
   ``ProjectBdrCoefficient`` / ``Tangent`` (MFEM's parallel projections, consistent over the ranks) / ``Normal`` (local
   in MFEM: averaged over the ranks here; no RT formulation to test it yet), functions by one vectorized call (record /
   replay), evaluated once per layout (again after refinement), later entries win, None frees attributes.
   ``System.essential`` reads them; boundary conditions are no longer saved in the model files (user). DOF loads
   (AMPS, CURR, CSG, VLTG) removed from the library, the setters and the system (user). ``set_load``: element loads
   (Js) on the selected elements. **Open points:** circuit loads (CURR, VOLT drives) -> circuit equations (scalar
   block unknowns); AMPS / CSG / VLTG -> MFEM boundary loads (boundary integrators on boundary sets) now that
   boundaries exist; a field fixed in a region (static T = 0 in conductors, prescribed Hs, global instances) -
   pending, small helper later. *Then (2026-11-25):* the readings (``get_values_at``, ``integrate``,
   ``get_selection_values``: element means) rebuilt on the new selection (``selection.Readings``);
   ``PeriodicBoundary`` takes the vertex selection; element arrays only (``Model.add_array(name, ...)``: node / edge /
   face arrays removed, VTU point data dropped by the converter); ``_entities.py`` replaced by ``_spaces.py`` (``CSR``,
   ``Spaces``: shared spaces, element geometries and centres, element DOFs by MFEM's tables + ``Synchronize``).
   **Open point (user):** the couplings (``Model.coupling``, the instances of the global fields VOLT / EMF / 2D V)
   kept as they are for now - instances perhaps on attribute sets (a square coil's parts have their own coordinate
   systems); current injection: voltage drive = Dirichlet on an electrode set (works), uniform current density =
   a boundary load (to add), equipotential electrode with a total current = a circuit equation.

   *Then (2026-11-26, user):* **coordinate systems are analysis data**: ``selection.set_coordinate_system(model,
   cs)`` gives the selected elements a frame (before loading; not model data, not in the model files; the material
   property ``coordinate_system`` and the section ``coordinate_systems`` refused). A material may have elements in
   several frames: material = attribute stays one to one. **The DOF couplings are retired** (``Model.coupling``,
   ``_couplings.py``, the reduction x = P y of the solves, ``CouplingError``): the systems refuse the global fields
   (VOLT, EMF, the 2D V of circuit-coupled conductors) until their circuit equations exist.

   **Next: the circuit block** (agreed 2026-11-26). One block of global unknowns for all the circuits (coil currents /
   voltages, massive-conductor voltages, electrode potentials), whatever their number: ``[[K, B], [B^T d/dt, R_c]]``
   with R_c a small dense matrix (the network: resistances, inductances, connections) and one column of B per
   instance - a ParLinearForm on the instance's attribute set (a stranded coil: N / S t . w, t from the element
   frames) or boundary set (an electrode). An instance is an attribute set, not a material (a coil of several
   materials, two coils of one material). The forms of the global fields (one L2 order-0 value per element) give the
   columns (B 1_instance). First case: one stranded coil driven by its current (the old CURR test). Equipotential
   faces become a global unknown with a boundary form; current / voltage drives rows of R_c.

   **Done (2026-11-26, user): the quadrature split.** MFEM 4.10's integrators take one rule
   (``Integrator::IntRule``, ``fem/integrator.hpp``) and a QuadratureFunction coefficient reads by point index
   whatever the rule (``fem/coefficient.cpp``): before, a material of several geometries got one attribute per
   (material, geometry). Rejected: one geometry per material (mixed meshes are needed), the split hidden behind sets
   (leaks into sets, files, mixed boundaries), a Python director wrapper (a Python call per element), grid-function
   coefficients (Newton's exact tangent and the exactness at the points lost), precomputed assembly maps (memory).
   Now: the native helpers (``_native.cpp``, compiled on first use against PyMFEM's MFEM and cached like the numba
   code: ``_native.py``) wrap any integrator with the rule of each element's geometry (``IntRules.Get(geometry,
   order)``: the QuadratureSpace's), one integrator per term group with its material marker - identical to the split
   (difference 0 on tri/quad and tet/hex/wedge meshes, 1-3 ranks), no measurable cost. Every QuadratureFunction
   coefficient of pytec3d is checked: off its points (a plain integrator) it gives NaN and records the error,
   raised after the assembly (no C++ exception may cross MFEM / PyMFEM: the process terminates). The quadrature
   weights of mixed meshes come from the native helpers too (MFEM's ``GetWeights`` takes the first element's rule).
   Regions are one per material: attribute = material everywhere.
   Build of the helpers (user): C API (no pybind11: it would still need SWIG's runtime to exchange PyMFEM objects);
   SWIG's runtime header generated at the first compile (``swig -python -external-runtime``, the ``swig`` package,
   pinned to PyMFEM's 4.5.1), not kept in the repo. Considered: the same classes as a small MFEM patch (PyMFEM's
   ``.i`` files include the headers: plain ``mfem.*`` classes, no native module) - kept the native helpers, which work
   with stock MFEM / PyMFEM builds; per-geometry rules could be proposed to MFEM upstream, then the helpers go.

   **Next:** the circuit block (above); the benchmark drivers (``wt-bench-pymfem``) on the new API (frames by
   ``set_coordinate_system``, no ``Model.coupling``).

   **Done (2026-11-26, user): global unknowns per material.** Each instance of a global field is a material of its
   domain (each coil its own material: one VOLT and one EMF per coil; one V per circuit-coupled conductor), added
   automatically by the layout. The forms are assembled on L2 of order 0 as before and reduced by the prolongation
   P (element -> its material's unknown, a HypreParMatrix; unknowns owned by the first rank, materials increasing):
   blocks P_t^T A P_u, right-hand side P^T b, fields x = P y (``Block.gridfunction``). Tests: two coils (2 VOLT + 2
   EMF, the reduced blocks equal the coil integrals), a floating conductor's V; 1-4 ranks. **Next:** the drives of
   the instances (a coil's current or voltage, a conductor's current) - the rows of the circuit block (R_c), with
   the network connections later.

   **Done (2026-11-26, user): natural boundary conditions and boundary elements on vertices.**
   ``set_boundary_flux(model, flux, value, boundary, total=False)``: the formulation declares its fluxes in the
   element library (``boundary_fluxes``: physical name, field, sign - ``J_in`` on V of Elem6-11, the current density
   entering a conductor; ``B_in`` on PHI of Elem4/5/12/13, the flux density entering); ``sign * int g w dS`` (times dl
   in 2D) by MFEM's ``BoundaryLFIntegrator`` on the attribute marker (interior boundary elements included), added to
   F; densities (numbers, vectorized functions: Recorder), totals spread uniformly (g = total / int dl dS);
   _boundary_loads.py. Every trace: H1 scalar (``BoundaryLFIntegrator``), H1 vector (a component per block), ND
   (the tangential trace: ``VectorFEDomainLFIntegrator`` on the boundary trace elements, no normal needed), RT (the
   normal trace: ``VectorFEBoundaryFluxLFIntegrator``, oriented by the boundary elements). ``K_s`` (surface current
   density, H x n outside, n x (H2 - H1) on an interface) on A of Elem0-3 (its z component) and Elem6-11 (nodal and
   edge A). Exact tests: V = j rho (1 - x) (density and total), PHI = b / mu (1 - y) planar (dl = lz) and
   axisymmetric (total over the disc), A = B0 z e_x (nodal) and B = B0 e_y (edge) from K_s on a face, A_z = -B0 x
   (2D), the tent A_z of a current sheet on an interior interface generated from its vertices, an RT div-div solve
   with only the normal flux (u = x, 2D and 3D). Found on the way: MFEM leaves the unused coordinates of an
   integration point unset (z in 2D): the checked coefficients compare those of the element's dimension only;
   ``Native.assembling(comm)`` raises on every rank when one recorded an error (a one-rank error hung the others).
   A zero eliminated right-hand side now gives the zero solution without a solve (no target to reach).
   ``generate_boundary(model, attribute, location="vertex", outward_from=...)``: the faces whose vertices are all
   selected, oriented outward from the elements of ``outward_from`` (user: the only orientation), each checked to lie
   on their surface (exactly one side), else an error naming a face. Motivation (user): pick a surface in a CAD tool,
   select its vertices, generate its boundary elements, then conditions and fluxes on it - the way to a mature,
   commercially competitive workflow. 0.23 s for 900 faces on 27k hexahedra (face -> vertex tables, vectorized).

   **Done (2026-11-26, user): loads and values on DOFs.** The element library's ``point_loads`` (the old names, user:
   ``AMPS`` on V, ``CURR`` on a coil's VOLT; sign +1 as before): ``set_point_load(model, name, value, material=None)``
   adds ``sign * value`` to the right-hand side - on an H1 field at the selected vertices (the vertex DOF: MFEM's H1
   bases are nodal; a vector field per component; a shared vertex on its owner only; one value or one per vertex), on
   scalar DOFs at an instance (``material=`` explicit, user). ``set_dof_value(model, field, value, material)`` fixes a
   scalar DOF (a voltage-driven coil, a grounded conductor): an essential DOF of the first rank (_dof_loads.py). The
   2D ``AMPS`` keeps MAPDL's F,AMPS convention (the conductor's net current along -z: the simple suite agrees with
   MAPDL so). Tests: V = j rho (1 - x) from the consistent nodal loads of a face, VOLT = CURR R / symmetry, a voltage
   drive's Jt, a 2D conductor's net current. Found on the way: the reuse of the step matrix and of the gradient
   kernels compared local essential DOFs - a scalar DOF fixed or freed changes them on the first rank only (a hang):
   the reuse is decided on every rank now. **Open:** ``CSG`` (a current along mesh edges, on edge A) and ``VLTG`` (on
   edge T) of the old library are loads on edge DOFs - neither a vertex nor an instance; with the circuit block or
   when needed.

   **Done (2026-11-26): the circuit block and fixed DOFs on the selection.** ``pytec3d.circuit.Circuit`` (modified
   nodal analysis): nodes (0 the ground), branches - ``coil(material, nodes)`` (a model instance: the scalar DOF
   field with a point load, VOLT of a coil / V of a 2D conductor), resistors, inductors, capacitors, voltage and
   current sources (``set_source`` between steps). Given before loading (``attach``): one more layout block
   ``CIRCUIT`` on the first rank (node potentials, then the currents of the coils, voltage sources, inductors). The
   instance's row gets ``- sign I_k`` (its current: the branch's); KCL at the nodes; KVL ``phi_a - phi_b - VOLT_k``
   (in the form of the field's diagonal kernel: C for the time-integrated types), ``= U``, ``- L dI/dt``. Stamps as
   block HypreParMatrix on the first rank, added to the forms (constant), sources to F. The field split merges the
   consecutive dense fields (scalar DOFs + circuit) into one exact block (the MNA rows alone are singular). Tests:
   a current source, U + R + coil, coils in series / parallel, an R-L transient (backward Euler exact), Elem2 vs
   Elem0. ``set_dof_value(..., location="vertex" | "elem", component=)``: the vertex DOFs of the selected vertices
   (H1: a gauge), every DOF of the selected elements' closure (any field, the value projected: ``T = 0`` in the
   conductors of a static step; freed for the transient); the mesh's DOFs when set (after a refinement: set again,
   else an error). **Next:** migrate the benchmark drivers (wt-bench-pymfem) and validate; then the cut layers on
   scalar DOFs.

   **Done (2026-11-26, user): cut layers.** The cut's current ``ICUT``: a scalar DOF of the CUT_LAYER materials
   (one per cut layer material - cuts of one material in series), carried by T (library: ``"carrier": "T"``). In the
   layer T = I grad(zeta): zeta the H1 function 1 on the cut's side (``selection.set_cut(model, material, side)``,
   before loading: a boundary set on one face of the layer) and 0 elsewhere, P = G zeta (MFEM's discrete gradient,
   H1 -> ND of T's order) restricted to the layer's DOFs - the edges crossing the layer +-1, those in its faces 0, the
   conductor's surface edges in the layer included (main's collapsed DOF). The layer's T DOFs are inactive (T there
   is I grad(zeta) only), T's own DOFs those of the conductors; the forms move T's contributions to ICUT (P^T A,
   A P, P^T A P, P^T F); T = T' + P I in every readback. Drives: ``set_dof_value("ICUT", I0, material=)``,
   ``set_point_load("VLTG", V, material=)`` (the old name), free (induced). Discussed and set aside (user): a cut as
   a surface only (a jump of PHI needs split DOFs or DG interface terms; a coefficient on boundary elements is a
   source, not a cut). Tests: a ring's leg carries I0 (its sign by the side), the Joule power = V I under VLTG
   (1-3 ranks). Found: mfem.Vector(array) wraps a contiguous array's memory - the readbacks copy. The cut cases of
   the formulations suite on them (benchmarks bd35541): ring, ring_transport, two_rings (series: one material),
   norris_wire - the suite 29 / 29 within tolerance. norris_wire's steep E-J law: main's Newton halves steps that do
   not reduce the residual; here first its steps started extrapolated, with an eighth of main's time step (no line
   search), then the line search below.

   **Done (2026-11-26, user): a Newton line search.** MFEM's NewtonSolver has no line search, only its hook
   ComputeScalingFactor (and Eisenstat-Walker inexact Newton, SetAdaptiveLinRtol, unused). _native.cpp BacktrackingNewton overrides the hook:
   the step halved until the residual norm (global) decreases, at most ``newton_line_search`` halvings (0: MFEM's
   NewtonSolver, the default), else the scale of the least norm; the trial residuals by a second _Residual (not
   recorded). The run log lists it. Test: a stiff B-H curve (fewer iterations, the same solution), a mild one (the
   same iterates; 1-4 ranks). Benchmarks: main's ``require_residual_reduction`` -> 16 halvings (libMesh's minimum
   step 1e-5); norris_wire back on main's time step without extrapolation - Q / Norris 1.22 (n = 30), 1.11 (100),
   main's values, at most 13 / 18 iterations.

   **Open points: code review (2026-11-26).** (1) mypy not clean: 63 errors (union-attr 22, arg-type 11; a third in
   system.py), configured but not run - fix, then gate it with ruff. (2) No CI: ruff, mypy, pytest serial and on
   2 ranks. (3) ``Model`` as a hub of private state: 45 uses of ``model._regions / _layout / _spaces /
   _attributes / ...`` outside model.py - a small explicit loaded-model API (with the circuit block). (4) Large
   modules: done for the systems (2026-12-01: ``Solver`` merged into the public ``pytec3d.system``; GradientKernel
   -> _gradient_kernel.py, Newton's residual and output rates -> _newton.py, the step records -> _run_log.py), open:
   selection.py (selections +
   BoundaryGenerator + readings: a readings module), _library.py (large but cohesive). (5) PyMFEM is untyped:
   ``Any`` everywhere at the boundary - type aliases (``ParMesh = Any``, ...) to document intent. (6) Keep-alive of
   PyMFEM objects spread (``_kept`` lists, ``_keep``, attributes on proxies): one helper. (7) Leftovers: version
   0.4.1 in pyproject.toml (main 0.5.1); a 3D tet / hex / wedge material solve with a law; the ResourceWarning of
   the /dev/null handle of the silenced ranks (close it at exit).

   Original plan: markers from sets; essential DOFs of boundary sets (``GetEssentialTrueDofs``, values by
   ``ProjectBdrCoefficient`` / ``Tangent`` / ``Normal``); the DOFs of an element set (fixed in a region: the one
   helper MFEM lacks, ``GetElementDofs`` over the marked elements); coefficients and loads on sets (domain markers;
   per-element values as L2 order-0 grid functions); boundary loads (boundary integrators on boundary sets); field
   supports from the library's domains; conductors / circuits as scalar block unknowns instead of DOF couplings.
   Then the node / edge path is removed (``_entities`` reduced to elements + faces, CP couplings, ``location=``).
5. **Level 3 - submeshes** (when a case needs them): ``ParSubMesh`` of a set, its boundary, the signed boolean map P
   of its true DOFs into the parent's (the map of ``ParTransferMap``), contributions ``P^T K_sub P``.

Pitfalls to respect: with interior boundary elements, "every boundary attribute" (``ess_bdr = 1``, a boundary
integrator without a marker) includes the interfaces - markers always come from named sets
(``MarkExternalBoundaries`` / ``UnmarkInternalBoundaries`` exist); integrators on boundary *faces*
(``AddBdrFaceIntegrator``) **skip** the boundary elements of interior faces (``GetBdrFaceTransformations`` returns
INVALID for a true interior face) and ``AddInteriorFaceIntegrator`` has no marker - side-dependent interface terms
need our own face loop (not needed so far); boundary integrators (``AddBoundaryIntegrator`` with a marker) work on
interior boundary elements (one integral of the trace; normal-dependent loads take the sign of the boundary element's
normal, outward from the selection it was generated around); markers are kept alive by the caller (MFEM keeps pointers);
markers have size ``attributes.Max()`` on every rank. Non-conforming refinement with interior boundary elements: to
be tested.

## GUI and packaging (2026-11-26)

- **GUI** (user: the old plugin's workflow, not Catalyst): ``pytec3d.gui`` (not ``paraview.py``: the name clashes with
  ParaView's module) runs in ParaView's Python shell - ``show(model)``, ``update()``, ``pick(mode)``. The MFEM mesh stays
  the only mesh: the sources "Mesh" / "Boundary" are VTK grids rebuilt from it at each update (material / attribute,
  selections, sets, element arrays); ParaView's ids are the model's. Corners in one native call
  (``Native.element_vertices``); VTK = MFEM corner order except the wedge (0 2 1 3 5 4), checked against MFEM's
  PrintVTU. ParaView 6 selections: an AppendSelections of sources whose ``FieldType`` says points / cells.
  Tested headless (pvpython, conda-forge ParaView 6.2.1 in env ``pytec3d-pv``); tests/test_gui.py (VTK only).
- **ParaView binaries:** Kitware's 6.2.1 Linux binary cannot host the stack (its libstdc++ / libgfortran are older,
  mpi4py 3 on MPICH, NumPy 1.26: PyMFEM, built on mpi4py 4, fails to import) - dropped (user). Linux GUI optional
  (conda-forge ``paraview``); Windows through WSL2 (WSLg) or a forwarded Linux session.
- **Packages** (conda/recipe.yaml, rattler-build; Linux, and since 2026-12-01 Windows: PyMFEM's build asserts
  "Windows is not supported", so conda/build_windows.sh compiles MFEM (DLL, MSYS2 hypre 2.33 / METIS / MS-MPI, no MUMPS),
  the PyMFEM wrappers (conda/windows/: PyMFEM's SWIG steps + a CMake project for its setup.py) and the native helpers
  in MSYS2 UCRT64, as main's solver; WSL2 stays the alternative): ``pytec3d-mfem`` (MFEM 4.10, MPI / hypre / METIS / MUMPS / GSLIB / OpenMP /
  zlib; GSLIB in lib/mfem-gslib), ``pytec3d-pymfem`` (4.10.0.1, parallel, patches/pymfem-lininteg-ext.patch),
  ``pytec3d`` (the native helpers prebuilt: native/CMakeLists.txt -> ``pytec3d._pytec3d_native``; the JIT stays for
  development). Runtime deps: numpy, mpi4py 4, numba, scipy (numba's np.linalg), Open MPI; swig dev-only, vtk / pyvista
  optional. Pins in conda/variants.yaml (unpinned the solver took hypre 2.15 / MUMPS 5.1 / Open MPI 3.1; metis 5.1.0
  for MUMPS 5.8); BLAS through the netlib interface (libblas.so.3, not libopenblas.so.0). Verified: a fresh env from
  the local channel passes tests/ serial and on 2 ranks (181 + 2 GUI skips) and conda/tests/test_install.py.
  CI: .github/workflows/conda.yml (build, integration, publish on v* as main) - not run yet (no push).
- **Examples** (2026-11-26): the 14 examples of main but the ITER ones (they need the plasma algorithm), on the new
  API, standalone and commented, serial and 4 ranks checked; model files from main's VTU (tools/convert_examples.py:
  corners, attribute = MATERIAL). Found on the way: the scalar DOF fields (V, VOLT, EMF, ICUT) are outputs already
  (one value per element, written and read by get_selection_values); the edge A-V with main's dt = 1e-5 is beyond the
  iterative solver (sigma / dt 7 orders above nu: dt = 1e-3 in the edge examples; no direct solver on this branch);
  2D axisymmetric T-phi: n x T = 0 only on the conductor's faces on the air, not on the axis (bulk: 0.56 T trapped, as
  main); a CUT_LAYER material must be a cut (coil_core: the hole, T fixed, a SOLID_CONDUCTOR). Open (user: postponed):
  sel.integrate is a volume integral (axisymmetric: 2 pi r) - no area / current helper.
- **Cuts as library terms (an alternative, tried, not adopted; branch ``cut-terms``, commit ac8ad143):** instead of the
  carrier (T = T' + P ICUT, P = G zeta: forms P^T A P, readback), ICUT coupled to T and PHI by explicit kernels of
  Elem12 / Elem4 with the coefficients g (the cut field G zeta on the layer's closure) and curl g - g reaches the
  conductor's elements on the layer, where it is no gradient, so the curl terms (rho, rho_t: the power law) are needed
  too, and the mu / mu_t terms in K, K_t, C, C_t (nonlinear regions included); ICUT's instances the CUT_LAYER
  materials, the conductor's elements mapped to the cut reaching them (_cuts.py, static point overrides of the
  coefficients); T inactive on the layers; a native integrator int s (c . curl w) (MFEM has none in 3D). Same discrete
  solution (test_cuts, the T-phi examples, the formulations cut cases ring, ring_transport, two_rings, norris_wire
  within tolerance). User: more code than the carrier - kept as a possible implementation (the coupling would show in
  the formulation; cheaper per assembly if the carrier's products ever matter).
- **Next:** theory pages, and the ITER examples once the plasma algorithm is ported.

## Materials, formulation and order (2026-11-23)

Supersedes the TYPE / MATERIAL / CONSTANT ids and the model data ``element_types`` / ``constants`` described further
down (history kept below).

- One id per element, the **material**: it is the MFEM element attribute (as MFEM's readers give it: VTU ``attribute``,
  Gmsh physical group, MFEM mesh attribute). A material with elements of several geometries gets one extra internal
  attribute per further geometry (above every material id: one quadrature rule per integrator); the files keep
  attribute = material.
- A material is a flat dict of properties: its ``domain`` (NON_CONDUCTING by default; a name or its index in
  domains.json) and every parameter of the element types - the old real constants (``turns``, ``cross_section``,
  ``resistance``, ``T``, ...) are material properties.
- Model data: ``materials``, ``nonlinear_laws`` (by material id: a nonlinearity always comes from a
  material; the laws' ``source`` key removed) - nothing else (old sections refused, no translation; the
  ``coordinate_systems`` section removed later, see "API structure").
- The formulation (element type, e.g. ``Elem8``; axisymmetric = an axisymmetric formulation), the order and the
  out-of-plane length ``lz`` are system arguments: ``LinearSystem("Elem8", order=2)``, then
  ``system.load_model(model)`` (``Model.load``): from then on the materials (ids and properties: frozen read-only data)
  and the coordinate systems are fixed, the layout and the coefficients are built (material coefficients evaluated
  once; only point values reading element loads or law overrides are re-evaluated); loads, boundary conditions and
  couplings are set on the model after loading and may change between steps.
- COORDINATE_SYSTEM: a separate int id per element (not an attribute), saved as ``<stem>.COORDINATE_SYSTEM.gf``; to be
  revisited.
- Model files: ``<stem>.mesh``, ``<stem>.json`` (model data only), ``<stem>.files.json`` (the saved grid functions:
  arrays, coordinate system ids, boundary conditions and DOF loads, applied when the model is loaded).
- ``dof_couplings`` removed from the model data (2026-11-24, user): the DOF couplings are set by the analysis after
  loading, ``Model.coupling(name, elements)`` (by elements only: the DOFs of a high-order space are not mesh nodes
  MFEM exposes); old model data with the section is refused.
- No compiled code: the pybind11 extension (python/ext/mfem_ext.cpp) is removed; its only remaining use, the element
  attributes, is PyMFEM's SetAttribute per changed element + SetAttributes (_mfem.set_attributes). MUMPS, AMS options
  and the fused vector H1 integrators of the extension were unused (recoverable from history).

## API structure (2026-11-23, later)

- Model files (storage.py): one MFEM ``VisItDataCollection`` ``<stem>`` (cycle 0: ``<stem>_000000.mfem_root`` and
  ``<stem>_000000/`` with the serial mesh and one file per field, 17 digits), read by VisIt / GLVis as it is; the
  root JSON also holds ``"pytec3d"``: the model data and the kind of each field (array at a location, or a block's
  boundary condition / DOF load). The model's arrays are the fields of an MFEM ``DataCollection`` (non-owning: an
  owning collection deletes the mesh too). Pitfalls: cycle -1 breaks VisIt's root / directory names; this MFEM has no
  zlib: VTU must be uncompressed; VTK voxels are not read by MFEM.
- Mesh formats: the API reads its model files only (``Model.read``);
  ``convert.py`` is a serial format converter, independent of the rest: ANSYS ``.cdb`` -> VTU (the mesh as it is, the
  materials as ``material``, the components as +1 / -1 cell / point data) -> MFEM (MFEM reads the VTU / Gmsh mesh;
  the components saved as grid functions: L2_0 per element, H1 of the mesh order per node, matched by position).
  ``vtu.py`` and the old converter (serendipity geometry, id combinations, element matching) removed. MFEM does not
  read serendipity cells (HEX20, WEDGE15, QUAD8): to be handled when needed.
- Distribution: MFEM's partitioning (GeneratePartitioning, ParMesh with it): the local elements are the serial ones
  of the rank's part, in order; serial grid functions distributed with the same partitioning.
- No element numbers (the "ID" of the selections) and no COORDINATE_SYSTEM ids.
- Coordinate systems are analysis data (2026-11-26; before: a material property ``coordinate_system`` naming a
  definition of the model data section ``coordinate_systems``, both refused now): ``selection.set_coordinate_system(
  model, cs)`` gives the selected elements a frame, on the model before it is loaded (the coefficients are built at
  loading), not in the model files. A material may have elements in several frames (the legs and corners of a square
  coil): material = attribute stays one to one. The frame index per element is an internal order-0 L2 grid function,
  carried by the distribution, the periodic copy and the refinements. The rotation stays internal (coefficients.py):
  a region whose elements are all in one Cartesian frame is one rotation (region values); a curvilinear frame, or
  several frames in a region, a rotation per element at its centre (element values, evaluated once). The element
  loads (Js) are in the elements' frame too (rotated per element at every step: a coil current in cylindrical
  components).
  ``element_rotations`` removed.
- Components: +1 / -1 arrays, selected by > 0 (``cm`` / ``cmsel``).
- Modules: ``quadrature.py`` (Quadrature, independent of the coefficients), ``constraint.py`` (Constraint).

## Layout (2026-11-23)

One distribution at the root (``pyproject.toml``): the package ``src/pytec3d/`` with every module (the former
``pytec3d.fem`` modules at its top level: ``pytec3d.model``, ``pytec3d.solver``, ...), the element library's JSON files
in ``src/pytec3d/element_library/`` (no separate distribution), the model data template in ``src/pytec3d/resources/``;
``tests/test_<module>.py``; ``tools/``.

## Benchmark migration prerequisites (2026-11-23)

- ``Solver.time_step`` as on main (``time``, ``transient_effects``, ``theta``, ``beta``, ``gamma``; read at every
  ``solve()``: transient from the current time to ``time``, or static at ``time``).
- Probes: ``selection.get_values_at(solver, name, points)`` (GSLIB FindPointsGSLIB; a block on its own space, a field
  or an output field on the element-wise L2 projection of its quadrature values); integrals:
  ``selection.integrate(solver, name | function, fields)`` over the selected elements (2D: times dl).
- 3D axisymmetric axis: ``Solver(..., axis=<cylindrical coordinate system>)`` (its origin and local z; default the z
  axis): ``e_r``, ``e_phi``, ``e_a`` and ``r`` are point symbols of the quadrature, the frame table uses ``e_a``.
- Laws: curves as on main - points, a table with one argument (``power_law_jb``: E(J, Bt), bilinear), analytic
  (``"<y>": expression``, ``"d<y>"``: its x derivative; ``^``, the functions, ``pi``, ``e``, ``mu0``).
- ``tools/build_mfem.sh``: GSLIB, MFEM (MPI, hypre, METIS, MUMPS, GSLIB, OpenMP) and PyMFEM (parallel) from a conda
  environment (Intel oneAPI stripped; GSLIB headers copied to include/ for MFEM's finder).
- Open: T-phi cut layers (proposal: the cut as a global unknown I with the field I grad(zeta) in the layer, zeta 0 to 1
  across it - no ND coupling).

## Solver work from the 3D benchmarks (2026-11-23)

- No MUMPS, no tree gauge (user): iterative hypre preconditioners only.
- Step matrix reuse (``LinearSystem._step_matrix``): K, C, M assembled once; the combined, eliminated (and reduced)
  matrix with its Krylov solver and preconditioner set up again only when the weights (dt, theta), the essential DOF
  set or the couplings change (``System.setups`` counts them). Needed for the plasma algorithm and the ITER cases.
- Global fields: their inactive DOFs are dropped by the couplings' prolongation (one reduced unknown per instance;
  the dense solve of the field split was 3921 x 3921 on a sector).
- AMS with zero-conductivity regions: the A block's AMS works on the block with its diagonal scaled by
  1 + ``fieldsplit.AMS_REGULARIZATION`` (1e-4; no assembly - an assembled unit mass cost 3 s on 670k edges; the exact
  block is solved). hypre's interior nodes: tried, not converging without rhs projections (user: keep the diagonal). hypre's
  ``HYPRE_AMSSetInteriorNodes`` is not reachable through MFEM / PyMFEM (no MFEM patch, user); later perhaps an AMS
  on hypre's C API through ctypes (interior nodes, a cylindrical Pi for rotational sectors).
- Benchmark default rel_tol 1e-10 (the 3D edge cases stall near 1e-11 relative; pyTEC3D's default 1e-12 kept).

## Performance against main (2026-11-24)

Box case (scratchpad perf/: N^3 hexahedra, edge A-V, air + stranded bar (Js) + shorted solid bar, 5 transient steps of
equal dt; main: HEX20, tree gauge + MUMPS; same B to 1e-10). N = 80 (1.57M edges + 531k V):

| | main serial | new serial | main 8 ranks | new 8 ranks |
| assembly | 20.7 s | 7.0 s | 2.8 s | 1.2 s + ~6 s ParallelAssemble |
| first step | 154 s (factorization 112 s) | 32 s | 34.7 s (27.9 s) | 18.7 s |
| later steps (solve) | 21 s (back-substitution 0.8 s, results into the mesh 14 s) | 13-15 s (16 its) | 3.7 s (0.24 s) | 3.9 s (18 its) |
| run | 260 s | 106 s | 67 s | 41 s |

Outputs (N = 60 serial, per step): main 6.4 s into the mesh + 3.9 s VTU; new 1.95 s fields to grid functions
(operands once, NumPy element-wise L2 projections; was 5.5 s) + 3.0 s ParaView (362 MB: discontinuous L2 fields write
every element's points) or 4.1 s VisIt (152 MB, ASCII). Done: AMS regularization diagonal (no mass assembly), the field
split set up once, Newton forms split into static (assembled once) and dynamic (law regions) parts, coefficient
transforms on their regions' points only with batched products (iron sector 62 -> 40 s).

Roadmap (not done):
- AMS tuning (cycle type, smoothers, AMG coarsening): ~29 matvecs per AMS cycle, 15-18 iterations; MFEM's HypreAMS
  exposes no option - an AMS built on hypre's C API through ctypes would (and allow a cylindrical Pi).
- Linear rel_tol 1e-8 by default: 11-12 iterations instead of 15-16 (B equal to 1e-9).
- ParallelAssemble (P^T A P of the forms, hypre RAP): ~2 s (N = 60) / ~6 s (N = 80) on 8 ranks, once per run (each
  Newton iterate for the dynamic part): MFEM's other assembly levels, hypre's RAP options.
- V restricted to its conductors: **done (2026-12-01, user)**. An H1 / L2 field keeps only its active true DOFs as
  unknowns, x = P y with P the 0 / 1 prolongation (_blocks.py ``FieldLayout.unknowns``; the machinery of the scalar
  DOFs: P^T A P, P^T b, readback by ``Block.space_true_dofs``); loads and essential DOFs given on the space are
  restricted (``Block.restrict`` / ``restrict_dofs``); the gradient kernel's coupled V vectors through P^T. ND / RT
  fields keep their whole space (AMS / ADS need it). No submesh. Box case N = 60 (Elem8, 5 transient steps; V 226,981
  -> 10,309 unknowns): serial 55.0 -> 48.8 s (first step 27.7 -> 21.7 s, the later ones unchanged: A's AMS
  dominates), 8 ranks 15.9 -> 14.9 s, peak memory 6.2 -> 5.0 GB; the same B and iterations; the 14 examples'
  outputs identical (single precision).
- Output files: done - MFEM rebuilt with zlib (conda zlib): ParaView binary 32-bit, zlib level 1 by default
  (Writer precision / compression): 46.5 MB, 2.4 s per step on N = 60 (was 362 MB, 3.45 s; main ~94 MB, 3.9 s). The
  size comes from the discontinuous output fields (every element writes its own points), not from high order.
  VisIt: text (MFEM has no binary grid function format), gzipped: 24 MB, 7.6 s.
- OpenMP threads gave nothing (hypre's AMS not threaded in this build).
- Direct solver (open point, user 2026-11-24): MUMPS (in our MFEM build; PyMFEM has no wrapper: a SWIG .i like its
  strumpack.i, or petsc4py on the conda PETSc with MUMPS) on the step matrix with a small mass where it has none (the
  AMS diagonal regularization, smaller), used as the preconditioner of CG / FGMRES on the exact matrix (1-2 iterations,
  each a back-substitution): factored once per step matrix (the reuse as now), no gauge, any order; for Newton the
  stale factorization as preconditioner until the iterations grow. Memory of 3D high-order factorizations: AMS stays
  for the large cases.

## Formulations suite on the MFEM API (2026-11-24)

The benchmark suite `formulations` runs on the MFEM API (benchmarks `suites/formulations/common/pytec3d_driver.py`,
the O-grid as an MFEM mesh of order 2: `mfem_mesh.py`). Library fixes it needed:

- Linear solves: the absolute tolerance of a step was rel_tol ||b|| with the eliminated rows in b (they hold the
  fixed values: PHI on the box of a scalar potential, 1e5, against free rows of order mu H): loose by orders of
  magnitude (PHI3D patch 1e-6). Now ||b|| on the free rows.
- Right-hand side consistency restored (`system.GradientKernel`, the user's decision of 2026-11-17, lost in the
  refactor): b -= M G_k L^-1 Y_k^T b, Y_k the left kernel of the step matrix among the discrete gradients - pure
  ones (the air, magnetostatics) and, with V on the conductors, the pairs (G e_i, beta e_i) (the gauge of A in the
  conductors: A + grad psi, V - psi / dt; the A-V matrices are not symmetric, beta = -1 for the left kernel where the
  right one has -1 / dt) - found from A^T itself, once per step matrix. A cell-wise Js (not discretely solenoidal)
  made CG diverge on the ungauged curl-curl, and a coil one cell from a conductor stalled FGMRES (coil_core: 400
  iterations at 7e-4 -> 18). Not on reduced systems (couplings) yet.
- Boundary values from functions (`selection._project_function`): projected on the elements holding the DOFs only,
  the function called once on all their points (was: the whole mesh through a per-point Python callback, 13 s of a
  2.5 s step on the 117k-DOF eddy_sphere).

Then (second pass, the user's decisions):
- The rate of a law output (`NonlinearSystem.output_rates`, main's Stage::RateResidual): where the coefficients of C
  (M) come from laws of inputs without rates (mu(H) of T-phi; not sigma(E), E = -dt(A) - grad(V)), the residual is the
  rate of Q(u) = C(u) u by the time scheme, c_v Q(u) + hu_v Q(u_n) + hv_v Q'_n + ha_v Q''_n: dB(H)/dt, consistent with
  the tangent c_v C_t. Q, Q', Q'' are block vectors kept from step to step (Q' = Q'' = 0 after a static step; the
  first step from the state: C(u) u, C_t v, C_t a). bh_slab: 0-5 Newton iterations per step, 1e-3 from the analytic
  solution (it stalled).
- Permanent magnets (the user's convention, not MAPDL's coercive force): M is the remanent magnetization M0,
  B = B_rev(H) + mu0 M (linear: B = mu H + mu0 M; MAPDL's MGXX = M / mur). Scalar potentials (Elem12 / 4 / 5,
  Elem13): `b_m` = `mu0 * M`, constant, the law on H. A formulations: `b_r` = `mu0 * M`, `nu_br` = `nu @ b_r`, H =
  nu(B - b_r) (B - b_r): the reluctivity law reads B - mu0 M where M exists (`law_inputs`, the user's one exception
  to "the law reads B"; the output B stays curl A), and the tangent of the curl-curl kernels is then exact. Linear
  results change where mur != 1 (the old source was mu0 mur M). `law_inputs`: an element-type section, an output
  field as the laws read it, by domain. magnet_bh: all three formulations against B = B_rev(H) + mu0 M (AVA3D_edge
  1e-4, the first order scalar potentials 3 %).
- Newton's relative test is relative to the largest residual of the analysis so far (`max_residual`, libMesh's
  relative_residual_tolerance of pyTEC3D 0.5), not the step's first one: a step near steady state (bh_slab after the
  ramp, ||R(u_n)|| ~ 1e-10) was held to round-off.
- Transient steps start from the state extrapolated by its rates (`System.predict`, ``extrapolate``): u_n + dt v_n
  (+ dt^2 / 2 a_n) - the linear extrapolation of the last two solutions for theta = 1, any dt. The tolerances keep
  their reference (linear: ||b||; Newton: the residual at u_n, evaluated once more). On by default for the linear
  systems; off for Newton: it saves 20-35 % of the iterations (bean_slab), but undamped Newton diverged from the
  extrapolated state on one step of bean_slab n = 100 (the field reversal; MFEM aborts on the NaN) where it converges
  from u_n. With ``extrapolate=True`` the extrapolated state is kept only if its residual is finite and smaller.
- Gradient kernels kept (`System.gradient_kernel`): one per set of fixed DOFs and set of forms in the step matrix
  (K; K + C; ...), not per matrix - which gradients are in the kernel does not depend on dt, theta or the laws'
  coefficients (curl grad = 0 for any nu; the coupled A-V vectors (G e_i, -e_i) of the left kernel hold for any dt
  and sigma). The transient steps, the static steps and Newton's iterations share it (at most 4 kept). Newton's
  residual is cleaned with it (the loads' part in the kernel: no iterate removes it - Newton's test would never pass
  - and the curl-curl steps broke PCG down): closed_core's nonlinear A-V with a cell-wise Js.
- The kernel cleaning is a no-op on the simple suite (removed part <= 1.6e-14 of ||b||: its sources are discretely
  solenoidal); main's edge A had the tree gauge and a direct solve, which accept an inconsistent b (the tree rows'
  equations are dropped, the source's gradient part with them).

Open points:
- Cut layers (T-phi net currents: ring, ring_transport, two_rings, norris_wire) and the tree gauge of T
  (eddy_sphere TPHI3D_edge_tree): not migrated.

## Axisymmetric formulations: expansion in the parser (2026-11-23)

- ``axisymmetric: true`` on a ``3D`` or ``planar`` element type (``cyclic`` / ``axisymmetric`` geometries removed):
  ``Elem1`` / ``Elem3`` / ``Elem5`` / ``Elem7`` / ``Elem10`` are their planar / 3D parents plus the flag (``Elem1``,
  ``Elem3`` override ``coil_volume`` with the coil's mean ``radius``). 2D: the mesh in the x-y plane, x = r, y the axis,
  z = -phi (the meridian plane phi = 0); the unknown is A itself (no more u = r A).
- Kernels, outputs and materials stay Cartesian. The parser expands each operand on its blocks' quantities
  (``ElementType.parts``: value / grad / curl / div of an H1 / L2 component through its frame, the frame's derivatives
  adding value terms: grad e_r = e_phi e_phi^T / r, grad e_phi = -e_r e_phi^T / r, curl e_phi = e_axis / r, div e_r =
  1 / r; 2D ND / RT: div + v_r / r) and makes the kernels terms on block quantities (``ElementType.terms``: C shared by
  the kernel's terms, L_t / L_u maps). Built-ins: ``dl`` (``lz`` planar, ``lz * 2 * pi * r`` axisymmetric, written in
  the kernels), ``e_r``, ``e_phi`` (3D). Cartesian components go the same way (constant frames): forms.py has one
  constant map per quantity (``quantity_map``) and no component logic; ``operand_terms`` is gone.
- Evaluation: C as before (region / point values); the maps L by ``Coefficients.matrix`` (constant, or numba at the
  points, once); the lowering forms P_t^T L_t^T C L_u P_u with NumPy. Every quadrature point of an axisymmetric model
  at r > 0 (checked).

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
  - `select.py` (phase 6; split 2026-11-19 into `locate.py` - find_points, probe: GSLIB - and `boundary.py` -
    boundary faces by a coordinate predicate -> a boundary attribute, provisional until the boundary design; the
    element / vertex helpers removed: `selection.py` supersedes them): points from the element transformations (the
    vertex array is wrong on periodic ParMeshes).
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

- Phase 6c (2026-11-18): **the model and the selection commands** (user decisions: the old usability - select +
  set values on selections - kept; the model is the mesh with its arrays + the model data JSON; ids are integers;
  everything in MFEM objects, no duplicate copies).
  - Model (`fem/model.py`): ids = the integer element attribute (one per id combination, the region) + named
    attribute sets `"TYPE:106"`, `"MATERIAL:2"`, ... (saved in the mesh file, v1.3); `ids` / `attributes` read them
    back. Arrays = grid functions with zero-copy NumPy views: `"elem"` (L2_0, element loads such as Js, created zero
    for the `me.` parameters), `"node"` (scalar H1 of the mesh order). The model owns the field spaces (the DofSystem
    uses them). Boundary conditions = `model.constraints["A"]` (`Constraint`, apart from the arrays: no `"_A"`
    name, no clash with a field or an array): the values (a grid function of the field's space) and the fixed mask
    (MFEM's local DOF marker, an `intArray`, zero-copy int view). The DofSystem fixes them by MFEM's essential path:
    `Synchronize` (bitwise OR over the copies of shared DOFs), restriction `BooleanMult`, `MarkerToList` (as
    `GetEssentialTrueDofs`); the true values = the mean over the ranks that fixed a shared DOF (`ParallelAssemble` of
    values and mask). Saved as `<stem>.bc.<field>.values.gf` / `.fixed.gf` (0 / 1), listed in the JSON
    (`"constraints"`). Circuit drives `model.circuit[(field, CONSTANT)] = {fixed, load}`.
    Element rotations from COORDINATE_SYSTEM and the coordinate systems of the model data (recomputed on
    set_attribute).
  - Model files: the input is always an MFEM mesh (serial) + the model data JSON (`Model.read`; arrays as serial
    `.gf` files, the boundary conditions and the circuit drives listed in the JSON); `model.write` (GetSerialMesh / GetSerialGridFunction:
    `ParMesh.SaveAsOne` duplicates the vertices of the partition interfaces, a non-conforming mesh; it also drops the
    attribute sets). `convert.to_mfem` converts VTU / Gmsh (+ a periodic identification) to the model files. Outputs
    (`output.py`): ParaView, VisIt (the model data in its JSON root, key "pytec3d"; MFEM's reader skips unknown
    keys), MFEM (GLVis). Round trip: written on 2 ranks, read on 1 / 3: the same solution (1.8e-15 / 4e-14).
  - Selections (`fem/selection.py`, the old commands on the model): masks on nodes (all the geometric nodes),
    edges, faces, elements; `select`, `select_pos` (cylindrical systems), `select_where`, `select_all`,
    `unselect_all`, `inv`, `nsle`, `esln`, `nsel_ext`, `select_ext` (edges / faces / nodes on the outside of the
    selected elements), `select_from` (between locations), `select_one` (lowest global number, a vertex first);
    `set_attribute`, `set_boundary_condition` (on the entities holding the DOFs: edges / faces for edge fields, nodes
    for nodal ones; an entity is covered when selected or when all its sub-entities of the location are; circuit
    scalars VOLT / EMF / V fixed or freed per conductor), `set_load` (element loads; CURR / AMPS per conductor),
    or any other array of the model), `get_values` (views); no `set_value_on_selection` (2026-11-19, user: the three
    setters only),
    `get_selection_values` (arrays, ids, and with a DofSystem solution and derived fields at the nodes or element
    means, circuit scalars). Shared entities consistent across the ranks through H1 spaces (sums over copies, no
    orientation signs); internal layer `fem/entities.py`. The DofSystem reads the constraint grid functions and the
    circuit drives at every step; the H1 DOFs on fixed entities enter the kernel analysis of the edge fields.
  - Examples rewritten in the style of the old macros (`examples_mfem/simple_2D.py`, `coil_3D_avoltemf_edge.py`,
    `coil_3D_avoltemf.py`; benchmark helpers `_bench.py`): the same errors as before on 1, 2 and 4 ranks.
  - Pitfalls: on a periodic mesh a node shared by the cuts has the coordinates of one copy (match both images);
    `V` is a circuit scalar only in 2D circuit-coupled conductors (a nodal field in 3D A-V); a node selection may hold
    no DOF of a lower-order field (mid-edge nodes): an error; edge / face centres from their own transformations (the
    mean of the nodes of a curved edge is off the surface); PyMFEM `GeneratePartitioning` returns a raw pointer of
    another SWIG runtime (unusable): the owners of the serial elements are rebuilt from the local element numbers.
  - Vectorised (2026-11-18): no Python loop over entities - MFEM tables as CSR arrays (ctypes on GetI / GetJ),
    closures and all / any by `np.bincount`, coordinates and centres by MFEM projections, local true DOFs from the
    restriction matrix; the converter 15-20x faster. Components (`cm`, `cmsel`) as int arrays of the model.
  - Open: nodal loads on DOF fields (point loads), boundary loads by selection (the "bdr" location: pending, the user
    wants to discuss it); ids "ID" of nodes.

- Element library format (2026-11-19, user): ``parameters`` without source prefixes (a value by region: the
  material of the region, then its real constants; an error if both give it), loads in their own sections
  ``element_loads`` (element arrays, set_load) and ``nodal_loads`` (circuit / nodal loads), one ``output_fields`` /
  ``output_kernels`` instead of ``nodal_*`` / ``element_*`` (the derived fields are coefficients, written on L2;
  their nodal and element definitions were identical). The retired C++ solver and the VTK package of this branch
  read the old format only; main keeps it.

- Library and model structure mirroring MFEM (2026-11-19, user: a new version, **no backward compatibility** - the
  parser and the model reader reject the old keys with an error naming the new ones):
  - field -> grid function: dof fields declare their MFEM space ``"space": H1 | ND | RT | L2`` (H1 by default),
    ``"out_of_plane": true`` (2D: the z component, a scalar H1) and ``"load"`` (the nodal load driving the field:
    CURR of VOLT, AMPS of V, CSG of an edge A, VLTG of T);
  - kernel <-> integrator: ``dof_kernels`` grouped by the form they assemble, ``K`` (stiffness), ``C`` (the first
    time derivative), ``M`` (the second), ``F`` (loads); the trial operands carry no ``dt()`` (the group gives it);
    `fem/integrators.py` is the registry (trial space, op, test space, op) + coefficient rank -> MFEM integrators
    (`BILINEAR`, `OUT_OF_PLANE`, `LINEAR`, with a `pa` flag for later partial assembly) instead of a chain of cases
    in system.py;
  - outputs are not kernels (no test function): ``output_fields`` map domains to a coefficient expression of the
    fields, e.g. ``"H": {"value": "nu @ curl(A) - nu_br", "NON_CONDUCTING": "nu @ curl(A)"}`` - ``"value"`` for the
    supported domains not named, ``"0"`` for none, ``@`` a tensor (matrix) coefficient, ``*`` a scalar / vector one,
    sums and signs (parsed by `ast` into Terms of group ``output:<field>``, the rank of ``@`` checked);
  - model data ``element_types`` with named keys ``domain`` / ``order`` / ``axisymmetric`` (the converter's
    `convert.model_data` translates the old option1 / 2 / 3 of the VTU workflow).
  - Checked: all 9 element types parse to the same fields and the same terms per domain as the previous library
    (old ``C`` group with the dt in the group == new ``C`` with it in the operand); the suite 14/14 with identical
    values.
  - Pitfall (parallel, Python GC): MFEM objects created per call and freed by the garbage collector at different
    times on the ranks stall the collectives of hypre (the 4-rank circuit check > 300 s): coefficients are cached
    (`Coefficients.build`, keyed by name, sign, attributes, transform, factor, radius power) - 4.9 s.

- Speed study (2026-11-19), the old C++ / libMesh solver vs this one, the simple benchmark cases on 1 rank (whole
  process, imports included; the old solver: tree gauge, periodic DOF collapse, MUMPS direct):

  | case | old C++ (whole run) | new: model + solve, before -> after | new whole run after | DOFs old / new |
  |---|---|---|---|---|
  | coil_3D_avoltemf_edge (4000 hex, Q2 geometry, ND1) | 2.5 s | 18.0 s -> 5.1 s | 9.7 s | 8152 / 16381 (no gauge) |
  | coil_3D_avoltemf (nodal, vector H1 cylindrical) | 3.6 s | 42.0 s -> 15.9 s | 18.4 s | 11280 / 16564 |
  | coil_2D_avoltemf (800 quad8) | 2.6 s | 0.16 s | 2.5 s | 2283 / 3321 |

  (the whole runs include ~2.3 s of imports - PyMFEM, numba - and the benchmark helpers: VTU / reference reading,
  field matching.)

  Where the time was (and the fixes):
  - element means of derived fields (outputs): an order-8 rule (125 points per hex), one integral per component +
    the volume, coefficients rebuilt per call (and kept: a leak): 11.8 s of 18 -> **QuadratureSpace** of order
    p + 2 m (exact for the operands times piecewise constants), the coefficient evaluated by MFEM at all the points
    (`Coefficient::Project`), summed with numpy (`np.add.reduceat` with the physical weights); coefficients and
    operands cached per field: 0.9 s. `QuadratureSpace::GetWeights` segfaults in GeometricFactors on the L2 nodes of
    periodic meshes: the weights from the extension (`quadrature_weights`, one element loop in C++).
  - numba: `mfem.jit` compiles at every call (~0.6 s), 63 calls in the nodal case (31 s): **`fem/jit.py`** keeps the
    compiled callback per (function or key, kind, shape, dependency layout) and makes the next coefficients with
    PyMFEM's own constructors (11 compiles left: ~7 s fixed, independent of the mesh). Laws keyed by their generated
    text and constants. The frame coefficient of the AMS interpolations (rotational periodicity) was a Python
    callback (142 000 calls, 2.2 s): one numba matrix Q(x) times constant columns.
  - `intArray` <-> Python lists (`ToList`, `intArray(list)`: 74 ms per 2e5 entries, also inside the PCG): zero-copy
    views (`_np`, `_ia`); the unit masses assembled once per field.
  - MFEM's assembly is fast: 0.10 s for all the operators of the edge case (the old solver 1.09 s); element fields
    are MFEM per-point evaluations (~1 us per point), the old solver's element fields 0.014 s per step.
  - Remaining (edge case, 3.7 s in the steps): the iterative solve structure - AMS + CG per field solve, the
    circuit bordering (one solve per scalar column), the kernel compatibility projections (44 H1 CG solves,
    0.95 s), the AMS regularizations per new constraint set; MUMPS on the regularized monolithic system: 0.7 s per
    factorization (16381 DOFs without gauge vs 8152 with the old tree gauge: 0.1 s). On large 3D models the
    iterative path is the one that scales; on small ones a direct solve or fewer projections would win.
  - Large case (`examples_mfem/two_wires_3D_nodal.py`: the two-wires case of suites/krylov_mor, AVA3D_nodal_timint,
    HEX8, dt -10 % per step: the old solver refactorizes MUMPS Cholesky every step), 16 ranks, 10 steps, vs the old
    solver's stored fields (workspace/krylov_mor/runs/scaling/<size>/np16/fom_variable):

    | mesh | elements | DOFs new (old unconstrained) | old: step 1 / later steps / 10 steps | new: step 1 / later / 10 steps | fields vs old |
    |---|---:|---:|---|---|---|
    | 1M | 348 480 | 1 454 436 (1 013 646) | 52.7 / 44.0 / 449 s | 11.2 / 6.4-8.0 / 75.8 s (5.9x) | A, B, Jt <= 2.2e-12 |
    | 2M | 774 400 | 3 200 084 (2 271 150) | 204 / 184 / 1864 s | 29.5 / 13.9-17.9 / 174 s (10.7x) | <= 1.7e-12 |

    CG + BoomerAMG (35-53 iterations, growing as dt shrinks), conversion of the VTU 3.0 / 6.7 s once, read and
    distribution 1.4 / 3.0 s, element means and nodal fields 0.26 / 0.56 s per step. Fixed for this case:
    `Model._add_element_loads` made the 3D `me.Js` (declared rank 0) a scalar array: in 3D a load of a vector test
    operand has 3 components (as the old arrays).
  - The same case with the same direct solver (solver="mumps", 1M, 16 ranks): MUMPS 5.8.2 and OpenBLAS are the same
    libraries of the env for both. The eliminated MFEM matrix keeps the constrained rows (identity rows of
    EliminateRowsCols: Dirichlet A and the inactive V outside the passive bar, 1 454 436 rows); the new
    `ReducedMUMPS` (extension) factorizes P^T A P on the free DOFs only - N = 1 013 646, the old solver's exact size -
    with MUMPS LDL^T (SYM 2), MUMPS's default (automatic) ordering - METIS here, as for the old solver - the symbolic
    analysis kept while the free set is unchanged (the old solver's numeric refactorizations). Fields vs the old solver 5.7e-14 (machine precision: the identical discrete problem).

    | | old (libMesh + PETSc) | new (MFEM + ReducedMUMPS) |
    |---|---|---|
    | graph edges / factor entries / flops | 78.9 M / 2.282e9 / 2.02e13 | 75.0 M / 2.247e9 / 1.99e13 |
    | analysis (METIS) | 6.5 s (5.8) | 20.4 s (19.5; also with 1 OpenMP thread) |
    | factorization per step | 42.7 s | 42.1 s (38.5 s with OMP_NUM_THREADS=1) |
    | step 1 / later steps / 10 steps | 52.7 / 44.0 / 449 s | 69.0 / 43.2 / 458 s |
    | MUMPS memory used (total) | 35.5 GB (ICNTL(14) 30) | 40.6 GB (ICNTL(14) 20) |

    No speed-up on the identical problem: 97 % of a step is the MUMPS factorization; the rest (assembly, right-hand
    side, solve, fields) is ~1 s per step in both. METIS is 3x slower on the new ordering (probably the byNODES
    numbering of vector H1 - all A_x, then A_y, A_z, V - against libMesh's node-interleaved one; a one-time cost).
    Checked, not the cause: OpenMP threads (19.4 s with 1 thread), the numbering (the free DOFs node-interleaved:
    17.4 s), forcing METIS vs MUMPS's automatic choice (17.6 s), machine load (the old solver rerun on the same cores
    just before: 5.9 s), METIS vertex compression (no two DOFs share a sparsity pattern in either matrix). Open: the
    graphs differ (old 78.9 M edges, new 75.0 M); ~12 s once per analysis (constant free set: once per run).
    The 6-11x of the iterative runs is the algorithm (CG + AMG instead of a refactorization per step), not MFEM vs
    libMesh: PETSc offers hypre BoomerAMG / GAMG too (not tried with the old solver).
  - Nonlinear (2026-11-19): the two-wires case with B-H iron around the bars (MATERIAL 1 SOFT_MAGNETIC with the
    bh_curve of the simple suite: workspace/pymfem_compare/model_data_iron.json), backward Euler, Js +10 % per step.
    - Laws on vector H1 fields (new): each block coefficient of the term is a linear map of the law's tensor / scalar
      (out = L vec(C)); first as numba coefficients chained on the law (vector_h1.law_block), then vectorised:
    - the law evaluated once per iterate at all the points of a QuadratureSpace: its input B = s curl A from the
      gradients of A by MFEM's QuadratureInterpolator (GradientGridFunctionCoefficient::Project, one geometry; else
      Coefficient::Project), the law in one compiled loop over the points (laws.evaluate, numba), D = P_v^T C P_t
      per point (numpy matmul - the einsum was 10x slower);
    - the law terms of a vector H1 field assembled in one element pass by the extension's tensor integrator
      (w^T D w, D from a QuadratureFunction, the rule of its space: also for mixed geometries; per component pair
      G M G^T with G = [shape | dshape]) on a kept form: its finalized CSR reused (values zeroed, no new sparsity);
      zeros kept (skip_zeros 0) so the sparsity is the same at every iterate;
    - ReducedMUMPS checks the sparsity (hash) before reusing the symbolic analysis (it crashed in the refactorization
      when MFEM dropped zero entries that later became nonzero).
    - Quadrature of the law terms: 2 p + 1 (Gauss 2 x 2 x 2 on linear hexahedra), MFEM's standard rule; the fields
      then match the old solver to 2e-5 (step 1, Newton tolerances) and 1e-9 (steps 2-3); with 3 x 3 x 3 they
      differ by 1e-2 (the law at other points: a different discrete nonlinear problem, not an error).
    - Small mesh, 4 ranks, steady state per Newton iteration: law assembly ~0.19 s (2 assemblies: the Jacobian and
      the secant - law values + D 26 ms, element assembly 44 ms, ParallelAssemble 24 ms each) vs the old solver's
      ~0.13 s (Jacobian + residual); MUMPS the same. Step 1 carries ~10 s of numba compilation (fixed).
    - Done next (2026-11-19, user: "if there is a more mfem-oriented way of doing something, do it"):
      - the secant only through S u_k: a residual vector (the extension's linear form integrator of q . w(v),
        q = D_S w(u_k) at the points, w(u) from MFEM's vectorised QuadratureInterpolator) instead of a matrix;
      - the law forms kept (finalized CSR reused, values zeroed); D by matmul;
      - all the vector H1 terms (linear too) in one element pass: the tensor integrator, mixed form for a scalar
        side (A-V couplings), the coefficient projected on the points (Coefficient::Project, order 2 p + 2 m) - no
        blocks of scalar integrators, no HypreParMatrixFromBlocks (the cylindrical frame keeps the block path);
      - MFEM's NewtonSolver in residual form (R = A u + L(u) - b, zero on the essential DOFs; GetGradient assembles
        the law Jacobians; the step's solver - MUMPS or Krylov, scaling, consistency - as its linear solver):
        systems without circuit scalars and without block substitution (PHI3D converged to a wrong solution in
        residual form: open); the own iteration otherwise. Two-wires small: 12 / 4 / 4 iterations (own: 13 / 5 / 5,
        old solver with Brent line search: 11 / 4 / 3);
      - the laws on QuadratureFunctions on every path (edge / scalar fields too: scalar / vector / matrix QF
        coefficients, the integrators on the rule of the space; meshes of one geometry, else per point).
    - Large nonlinear run (1M, 16 ranks, MUMPS; the step 1 timing clean, steps 2-3 disturbed by another user's
      job): old 537 / 201 / 193 s (11 / 4 / 4 Newton), C++ MFEM branch 550 / 196 / 197 s, new (own Newton)
      645 s (13 Newton) - MUMPS 46 s per iteration in all three (97 %); assembly per iteration old ~1.6 s, new
      ~2.5 s (ParallelAssemble 0.8 s of it). Fields vs old: 4e-6 (A), 5e-5 (B) at step 1, 2e-9 at steps 2-3.
    - Threads / GSLIB (done): MFEM 4.10 with OpenMP + GSLIB in .deps/mfem-4.10-omp, PyMFEM against it; the law
      terms in one threaded pass of the extension (LawAssembler: Jacobian + residual, shape tables and geometry in
      the kernel, precomputed CSR positions; 3.9x on 4 threads); GSLIB find_points / probe; AMR (refine, off by
      default).
    - Newton iteration counts vs the old solver: libMesh's relative residual is relative to the LARGEST residual
      seen (kept across the steps): a looser test (step 1 of the iron case stopped at ||R|| / ||R_0|| = 7e-6). With
      newton_residual_reference = "max" (option of the extension's controller) the new solver takes exactly the old
      iterations (11 / 4 / 3 small, 11 / 4 / 4 1M) and the fields agree to 1e-13. Default: MFEM's ||R_0|| reference
      (stricter: one more iteration in step 1). A Brent / golden-section line search (line_search_newton) is
      available but off: the old solver's never engages (require_residual_reduction False), and on the iron case it
      costs iterations.
    - Final comparison (quiet machine, same criterion, same MUMPS, iterations and solutions identical):
      small, 4 ranks: steps 2 / 3 old 1.48 / 1.13 s, new 1.32 / 0.98 s (1 thread), 0.95 / 0.71 s (4 threads);
      step 1 new +6 s of numba compilation (fixed: law kernels; a disk cache of the generated laws would remove it).
      1M, 16 ranks: old 522 / 188 / 188 s (898 s), new 513 / 211 / 175 s (899 s) on 1 thread - MUMPS 95 % of each
      step, its factorization time varies 41-50 s between runs -, new on 2 threads 300 / 96 / 96 s (491 s, 1.83x:
      MUMPS's OpenMP threads mostly; the old solver would gain from them too). Assembly per iteration: new 1.0-1.3 s
      (ParallelAssemble 0.8 s of it: next, a fixed-pattern parallel assembly), old 1.6 s.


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
  - The 2D cases of the simple suite: `examples_mfem/simple_2D.py <case>` (coil_2D_js / avolt / avoltemf, their
    _timint and _ferr variants, two_wires_2D, sphere_coil_2D): all 9 within the manifest tolerances on 1-3 ranks.
    Worst errors: A_z 1e-4 - 4e-4 (iron 3.5e-3 - 4.1e-3), B 3e-4 - 4.7e-3 (iron 1.3e-2 - 1.8e-2), Jt <= 7.5e-3,
    terminals <= 1.1e-2. Quadratic cells: MFEM's Q2 (9 nodes) vs MAPDL's serendipity QUAD8, the C++ solver (libMesh
    QUAD8) was closer (A_z 6e-5 - 3e-4); orders 3 and 4 stay ~3.5e-3 from MAPDL in the iron case (the QUAD8
    solution's own error; MFEM's H1Ser_FECollection would reproduce it if needed). Linear cells (sphere_coil_2D):
    3.7e-4 (C++ 3.6e-4).
    Added for them: 2D derived fields with out-of-plane kernels (Js z component, -sigma grad V / L), laws on the
    axisymmetric curl-curl cross terms (`_axi_q1`, `_axi_q2` in laws.TRANSFORMS; straight-line law == linear iron
    exactly), a 2D orientation fix in `convert.from_grid`, `select.find_points` (FindPoints + fallback).
  - Pitfalls: Mesh::FindPoints tries only the element of the closest centre and its vertex neighbours (misses
    vertices on a coarse curved boundary), and its projecting Newton rejects points just outside (MAPDL coordinates
    rounded to 8 digits) whatever the tolerance; PyMFEM `GetElementTransformation(e)` returns a new object (keep it
    alive while an InverseElementTransformation uses it); the IntegrationPoint list of FindPoints points into an
    array freed with it (copy the points).
