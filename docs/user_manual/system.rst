The system
==========

A system is a formulation on a model: :class:`~pytec3d.LinearSystem` uses the materials' properties,
:class:`~pytec3d.NonlinearSystem` also their nonlinear laws (Newton's method: :doc:`nonlinear`).

.. code-block:: python

   system = LinearSystem(model, AV(dim=3, order=1), lz=1.0, circuit=None)

Building it distributes the model (MFEM's partitioning; ``comm=``: another communicator), solves the current direction
of the 3D stranded coils, and builds the MFEM spaces (``system.spaces``), the coefficients and the forms
(``system.forms``). A material whose domain is not one of the formulation's, or a property a coefficient needs and the
material lacks, raises a :class:`~pytec3d.errors.ModelError`. ``lz``: in 2D the out-of-plane length (axisymmetric:
the fraction of the revolution). ``threads``: the OpenMP threads of each rank in hypre's preconditioners (default 1,
one per rank: the right choice with several ranks). They help only with a hypre built with OpenMP (on coil_core, 493k
unknowns: 32 threads on one rank 1.4 times faster, 32 ranks 12 times).

Formulations
------------

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Formulation
     - Unknowns
   * - ``AV(dim=3)``, ``AV(dim=3, time_integrated=True)``, ``AV(dim=3, t0=True)``
     - edge A; V of the solid conductors (H1); ICOIL of the stranded coils (time-integrated: V and ICOIL integrated
       in time; ``t0``: the coils' direction and the loads Js replaced by curl T0 of them)
   * - ``AStar()``, ``AStar(t0=True)``
     - A*-A: edge A everywhere, no V (E = -dA/dt in the solid conductors: no terminals, no AMPS / J_in); ICOIL of
       the stranded coils
   * - ``AV(dim=2)``, ``AV(dim=2, axisymmetric=True)``
     - the out-of-plane A_z (H1; axisymmetric: z = -phi); V of the circuit-coupled conductors, ICOIL (one per
       material)
   * - ``TPhi(dim=3)``, ``TPhi(dim=2)``, ``TPhi(dim=2, axisymmetric=True)``
     - edge T in the conductors, nodal PHI everywhere, ICUT of the cut layers; 3D: ICOIL of the stranded coils and
       the loads Js of the stranded conductors, carried by T through their source field T0
   * - ``ReducedPhi()``, ``ReducedPhi(t0=True)``
     - 3D magnetostatics: nodal reduced PHI, edge source field Hs of the stranded conductors (``t0``: Hs = T0 of
       the loads)

The source field T0 of a current density J (``t0``): curl T0 = J, an edge field on the whole mesh, with n x T0 = 0
on the walls where the formulation's ``t0_walls`` field (PHI) has boundary conditions (H x n = 0 there) and free
elsewhere - computed at the first step, again when those walls change and, for a load depending on time, at every
step.

Every formulation takes ``order=`` (any order: MFEM's collections). Their fields, properties, loads and outputs:
:doc:`element_library`; a formulation of your own: :doc:`weak_forms`.

Steps
-----

``system.step(to, static=False, theta=1.0, beta=0.25, gamma=0.5)`` solves from ``system.time`` to ``to``: time order 1
by the theta method (1: backward Euler, 1/2: Crank-Nicolson), time order 2 by Newmark's, or static (the rates zero; a
formulation of time order 0: always). The loads and conditions take their values at ``to``. It updates
``system.solution``, ``system.rate``, ``system.acceleration`` (per DOF field a grid function, per scalar field one value
per instance, ``"CIRCUIT"`` the circuit's unknowns), ``system.time`` and ``system.outputs``.

.. code-block:: python

   system.step(0.0, static=True)                # the initial state (a magnet, a trapped field)
   for k in range(1, 31):
       system.step(k * 1e-3)
       system.write("ring")

A transient step whose solve fails is halved up to ``max_bisections`` times in a row (default 0: the failure is
raised, :class:`~pytec3d.errors.SolveError`).

Time-harmonic analysis
----------------------

``system.harmonic(frequency, phase=0.0)`` solves the sinusoidal steady state u(t) = Re(U e^(j omega t)): the phasors U
of (K - omega^2 M + j omega C) U = F. A load, condition or circuit source of constant value is a phasor at phase 0; one
given as a function of time is read as its waveform, a constant plus a sinusoid at the frequency (its phasor from its
values at t, t + T/4, t + T/2, t = ``system.time``): ``lambda t: np.cos(2 * np.pi * f * t + a)`` has the phase a, so
every load can have its own phase. A body load carried through T0 (TPhi, ``t0=True``) has no phase: drive the coil from a
circuit source. The state is
then set at one phase angle (``solution``, ``rate``, ``outputs``); another phase at the same frequency reuses the
phasors, so a value linear in the state has the phasor q(0) - j q(pi/2). It is solved in real form by FGMRES with the
system's preconditioner on each part. A NonlinearSystem: a linear solve with its forms at their present state.

Adaptive refinement
-------------------

``system.adapt(fraction=0.5, tolerance=0.0, field=Field.B, coarsen=0.0)`` estimates the error of an output field
(Zienkiewicz-Zhu: the distance of the field from its smoothed H1 projection) and, above ``tolerance``, refines the
elements whose indicator exceeds ``fraction`` of the largest, coarsens those below ``coarsen`` of it (a non-conforming
mesh), rebalances the ranks and builds the system again on the new mesh with its loads, boundary conditions, time and
state (the mesh fields interpolated by MFEM). It returns the relative estimate. A static loop and a transient:

.. code-block:: python

   system.boundary_condition(Field.A, "box", [0.0, 0.0, 0.0])
   system.body_load(Field.JS, "coil", [0.0, 0.0, 1e6])
   for level in range(8):
       system.step(1.0, static=True)
       if system.adapt(0.3, tolerance=0.01) <= 0.01:
           break

   for k in range(1, 101):
       system.step(k * dt)
       system.adapt(0.5, tolerance=0.01, coarsen=0.05)

Hexahedra and quadrilaterals refine locally, once a system is made, only on a non-conforming mesh
(``Model.read(path, nonconforming=True)``).

Settings
--------

Class attributes, changed on the instance:

.. list-table::
   :widths: 35 65

   * - ``rel_tol`` (1e-8), ``max_iter`` (2000)
     - the linear solves: CG with AMS (edge fields) or BoomerAMG (H1) for one field; FGMRES with the block lower-triangular
       preconditioner by field otherwise (the diagonal blocks as for one field, the couplings to the earlier fields
       through the matrix) (the dense block of the scalars and the circuit inverted exactly)
   * - ``max_bisections`` (0)
     - transient steps halved on a failed solve
   * - ``newton_rel_tol`` (1e-10), ``newton_abs_tol`` (0), ``newton_max_iter`` (20), ``line_search`` (0)
     - Newton's method (NonlinearSystem only, :doc:`nonlinear`)

The discrete system
-------------------

The system is also the discrete system, for further MFEM work: ``spaces`` (ParFiniteElementSpace per field),
``inactive`` (the true DOFs off a field's domains), ``instances``, ``forms`` (MFEM forms by (form, test, trial)),
``assemble()`` and ``operators`` (HypreParMatrix, HypreParVector), ``solution`` / ``rate`` (grid functions).
