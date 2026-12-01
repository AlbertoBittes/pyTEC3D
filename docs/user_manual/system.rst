The system
==========

A system is an analysis: the formulation, the loaded model, the steps and the results.
:class:`~pytec3d.system.LinearSystem` solves the linear formulations, :class:`~pytec3d.system.NonlinearSystem`
Newton's method on the nonlinear laws of the model data; both are a :class:`~pytec3d.system.System`.

.. code-block:: python

   system = LinearSystem("Elem8", order=1, rel_tol=1e-10)
   system.load_model(model)            # or a path to the model files
   ...
   system.close()                      # the run summary (also at exit; or: with LinearSystem(...) as system:)

Formulation and order
---------------------

The formulation is an element type of the element library (:doc:`element_library`): ``Elem0`` ... ``Elem13`` - 2D
planar and axisymmetric A-V, their time-integrated variants, 2D and 3D T-phi, 3D A-V with nodal or edge A, 3D
magnetostatics with a scalar potential. ``order`` is the order of the finite elements; ``out_of_plane_length`` the
length of a planar 2D model, or the fraction of the revolution of an axisymmetric one (1: the whole ring); ``axis``
the axis of a 3D axisymmetric formulation (a cylindrical coordinate system).

Steps
-----

``system.time_step`` holds the step solved by the next ``solve()``:

.. list-table::
   :widths: 25 75

   * - ``time``
     - the end time of the step
   * - ``transient_effects``
     - False: a static step (no time derivative); True: a transient step from the previous one
   * - ``theta``
     - the theta method of first-order formulations (1: backward Euler, 0.5: Crank-Nicolson)
   * - ``beta``, ``gamma``
     - Newmark, second-order formulations

.. code-block:: python

   system.time_step.update(theta=1.0, transient_effects=True)
   for n in range(1, 31):
       system.time_step["time"] = 0.01 * n
       system.solve()

A transient step starts from the previous solution, extrapolated by its rates when ``extrapolate=True``. The
time-integrated unknowns (Elem2, Elem3, Elem9 - Elem11) have no stiffness row: a static step fixes them to zero.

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
