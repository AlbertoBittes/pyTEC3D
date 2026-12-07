The system
==========

A system is an analysis: the formulation, the loaded model, the steps and the results.
:class:`~pytec3d.system.LinearSystem` solves the linear formulations, :class:`~pytec3d.system.NonlinearSystem`
Newton's method on the nonlinear laws of the model data; both are a :class:`~pytec3d.system.System`.

.. code-block:: python

   system = LinearSystem(AV(dim=3), order=1, rel_tol=1e-10)
   system.load_model(model)            # or a path to the model files
   ...
   system.close()                      # the run summary (also at exit; or: with LinearSystem(...) as system:)

Formulation and order
---------------------

The formulation is a named one of :mod:`pytec3d.formulations` - a small value object naming the physics - or an
element type of the element library (:doc:`element_library`), which each name stands for:

.. list-table::
   :header-rows: 1
   :widths: 45 15 40

   * - Formulation
     - Element type
     - Unknowns
   * - ``AV(dim=3)``, ``AV(dim=3, time_integrated=True)``
     - Elem8, Elem11
     - edge A; V of the conductors with terminals, ICOIL of the coils (time-integrated: their integrals)
   * - ``AV(dim=2)``, ``AV(dim=2, time_integrated=True)``
     - Elem0, Elem2
     - out-of-plane nodal A_z; V, ICOIL
   * - ``AV(dim=2, axisymmetric=True)``, ``..., time_integrated=True)``
     - Elem1, Elem3
     - the hoop A_z of the meridian plane; V, ICOIL
   * - ``TPhi(dim=3)``, ``TPhi(dim=2)``, ``TPhi(dim=2, axisymmetric=True)``
     - Elem12, Elem4, Elem5
     - edge T in the conductors, nodal PHI
   * - ``ReducedPhi()``
     - Elem13
     - 3D magnetostatics: nodal reduced PHI, edge source field Hs

.. code-block:: python

   from pytec3d.formulations import AV, Formulation
   system = LinearSystem(AV(dim=2, axisymmetric=True), order=2)
   system.formulation                  # AV(dim=2, axisymmetric=True, time_integrated=False)
   system.element_type.name            # 'Elem1'
   Formulation.of("Elem12")            # TPhi(dim=3, axisymmetric=False)

``order`` is the order of the finite elements; ``out_of_plane_length`` the length of a planar
2D model, or the fraction of the revolution of an axisymmetric one (1: the whole ring).

Steps
-----

A step goes from the present time to an end time, with a time scheme of :mod:`pytec3d.transient`:

.. list-table::
   :widths: 30 70

   * - ``Static()``
     - no time derivative: a static solve at the end time
   * - ``Theta(theta)``, ``BackwardEuler()``, ``CrankNicolson()``
     - the theta method of the first-order formulations (theta 1: backward Euler, 1/2: Crank-Nicolson)
   * - ``Newmark(beta, gamma)``
     - the second-order formulations

``system.step(to, scheme)`` solves one step; ``system.march(times, scheme)`` is a generator: it solves the steps to the
given end times and yields each one, so the loop body reads the results, writes the output and changes the analysis
data between the steps:

.. code-block:: python

   from pytec3d.transient import BackwardEuler, Ramp, Sine, Static

   system.step(0.0, Static())                          # the initial state
   for t in system.march(0.01 * np.arange(1, 31), BackwardEuler()):
       system.write_output("ring")
       print(t, system.average("ICUT", on=LAYER))

Time histories
~~~~~~~~~~~~~~

The analysis data may be functions of time: ``fix``, ``load``, ``flux`` and ``point_load`` of the system, and the
sources of a circuit (``set_current``, ``set_voltage``, ``set_source``), take a history of :mod:`pytec3d.transient`
where they take a value. The system evaluates it at the end time of every step (the time of the unknowns of the
implicit schemes); a later plain value given to the same command and target replaces it.

.. list-table::
   :widths: 30 70

   * - ``Ramp(start, end)``, ``Step(at)``
     - 0 to 1 linearly between two times; 0 then 1
   * - ``Table(times, values)``
     - piecewise linear through points (numbers or arrays)
   * - ``Sine(amplitude, frequency, phase, offset)``
     - a sinusoid
   * - ``TimeFunction(f)``
     - any ``f(t)``

A history times a value scales it - a vector, or a function of the coordinates; histories add and multiply:

.. code-block:: python

   system.load("Js", Ramp(0.0, 1e-3) * [0.0, 0.0, 1e6], on="coil")
   system.fix("PHI", TimeFunction(current) * (lambda p: -angle(p) / (2 * np.pi)), on=BOX)
   circuit.set_voltage("supply", Sine(amplitude=325.0, frequency=50.0))

``system.time_step`` is the record behind them (``time``, ``transient_effects``, ``theta``, ``beta``, ``gamma``):
``step`` sets it and calls ``solve()``, which solves the step it describes.

A transient step starts from the previous solution, extrapolated by its rates when ``extrapolate=True``. The
time-integrated unknowns (``AV(..., time_integrated=True)``) have no stiffness row: a static step fixes them to zero.

Time-harmonic analysis
----------------------

``LinearSystem.solve_harmonic(frequency)`` solves the sinusoidal steady state at one frequency directly, without time
steps: the phasors U of (K + j omega C) U = F, u(t) = Re(U e^(j omega t)). The analysis data set now are the
amplitudes at phase 0 (a cosine): loads, fixed values (their imaginary part zero), the circuit's sources; time
histories are not evaluated. Afterwards the state is the real part, and every result works on it:

.. list-table::
   :widths: 30 70

   * - ``system.harmonic``
     - the phasors of the unknowns (``frequency``, ``real``, ``imag``, ``iterations``); cleared by a step
   * - ``system.set_phase(angle)``
     - the state at ``omega t = angle`` (and its rates: a coil's EMF): values, probes, integrals, output files
   * - ``system.phasor(quantity)``
     - the complex phasor of a result linear in the state: ``quantity()`` read at the phases 0 and -90 degrees

.. code-block:: python

   for f in (1.0, 10.0, 100.0):
       system.solve_harmonic(f)
       current = system.phasor(lambda: system.coil(COIL).current)
       print(f, U / current)               # the coil's impedance

It is solved in real form, ``[[K, -wC], [wC, K]]``, by FGMRES with the system's own preconditioner of ``K + wC`` on
each part (AMS, AMG, the field split); a nonlinear system has no time-harmonic solve (the laws are not linear in the
amplitude). See the example coil_2D_harmonic.

Adaptive refinement
-------------------

``system.error_estimate(quantity="B")`` gives an error indicator per element (Zienkiewicz-Zhu: the distance of the
field from its smoothed version, its L2 projection on the continuous H1 space); ``system.adapt(fraction)`` refines the
elements whose indicator exceeds that fraction of the largest and returns a new system of the same formulation and
options on the refined model, the model's analysis data carried over (boundary conditions, loads; the state starts
from zero):

.. code-block:: python

   system.step(1.0, Static())
   for _ in range(4):
       system = system.adapt(fraction=0.3)
       system.step(1.0, Static())

Hexahedra and quadrilaterals refine locally on a non-conforming mesh only (``Model.read(..., nonconforming=True)``).

Options
-------

Given to the system:

.. list-table::
   :widths: 30 70

   * - ``rel_tol``, ``max_iter``, ``print_level``
     - the linear solves (Krylov solvers with hypre's AMG / AMS preconditioners, by field blocks)
   * - ``quadrature_order``
     - the order of the quadrature rules (default: from the order and the geometry)
   * - ``extrapolate``
     - start a transient step from the extrapolated state
   * - ``newton_rel_tol``, ``newton_abs_tol``, ``newton_max_iter``
     - Newton's method (``NonlinearSystem`` only): relative to the largest residual, absolute, iterations
   * - ``newton_line_search``
     - the most halvings of a Newton step (a backtracking line search: the step halved until the residual decreases);
       0: full steps (``NonlinearSystem`` only)
   * - ``log_file``, ``root_only_output``
     - the log file of the run (True: ``<name>.log``; a path; False: none), the prints of rank 0 only

Nonlinear analyses
------------------

``NonlinearSystem`` solves each step by Newton's method on the nonlinear laws of the model data (:doc:`model`). For
steep laws (superconductor power laws, n = 30 - 100) an absolute residual tolerance scaled to the problem, with the
relative one off (``newton_rel_tol=1e-30``), and the line search (``newton_line_search=16``) keep Newton converging;
ending a power-law table with a normal-state segment bounds the tangents of overshooting iterates.

Expert use
----------

The system is also the discrete system: its block layout, forms and matrices (``system.forms.matrix("K")``), state
(``x``, ``v``, ``a``, ``time``) and the information of the last solves (``system.info``, ``system.newton_info``).
