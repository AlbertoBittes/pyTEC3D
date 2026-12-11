Nonlinear Materials
===================

Nonlinear laws
--------------

A nonlinear law replaces coefficients of the element types by values computed, at each quadrature point, from fields
of the solution and from the data of the law. The laws are defined in
``element_library/pytec3d_element_library/data/nonlinear_laws.json`` and compiled into the solver. A law is generic,
not tied to a physics: it has

* **inputs**: fields of the element type computed at the quadrature points by their kernels (``B``, ``H``, ``E``,
  ``Jt``), the first one the field of the Jacobian, and parameters of the element type (material properties such as
  ``M``, constants such as ``mu0``);
* **variables**: vector expressions of the inputs, the arguments of the curve (default: the inputs themselves), e.g.
  ``B - mu0 * M``;
* a **curve** :math:`y(x, a_1, \dots)` of the magnitudes of the variables, :math:`x=|v_0|`, :math:`a_k=|v_k|`, whose
  data the model gives (points, a table or an analytic law, below);
* the **coefficients** it replaces: by the secant :math:`c_s=y/x` (:math:`c_s\mathbf{I}` for a tensor) in the
  residual and by the tangent :math:`c_s\mathbf{I}+(\partial y/\partial x-c_s)\,\hat{\mathbf{v}}_0\otimes\hat{\mathbf{v}}_0`
  in the Jacobian, the same for every law. The expressions of the element type built on a replaced coefficient follow
  the law with its secant (``nu_br = nu * b_r``, the load of a magnet).

The tangent is that along the first variable: the other variables (Bt of ``power_law_jb``) are at their current value,
the Jacobian has no term of their variation (more Newton iterations where the curve varies fast with them, the same
solution). The library has these laws:

.. list-table::
   :header-rows: 1
   :widths: 14 14 16 14 42

   * - Law
     - Inputs
     - Variables
     - Data (x, y, args)
     - Replaces
   * - ``bh_curve``
     - B, M
     - ``B - mu0 * M``
     - ``B``, ``H``
     - ``nu`` and ``nu_gauge`` (Coulomb gauge of the 3D nodal types) of the A, V-A and A*-A types:
       :math:`\mathbf{H}=\nu_s(|\mathbf{B}-\mu_0\mathbf{M}|)(\mathbf{B}-\mu_0\mathbf{M})`, the curve of the
       intrinsic B - mu0 M (M = 0 where the material does not give it).
   * - ``bh_curve_h``
     - H
     - H
     - ``H``, ``B``
     - ``mu`` of ``TPHI3D_edge``, ``TPHI2D_edge`` and ``PHI3D_nodal``: :math:`\mathbf{B}=\mu_s(|\mathbf{H}|)\mathbf{H}
       +\mu_0\mathbf{M}`, the same material as ``bh_curve`` with the same table. In a conducting iron the Faraday term
       is the rate of B by the time scheme (the rates of B are stored per element, :ref:`theory-nonlinear-elements`).
   * - ``power_law_e``
     - E
     - E
     - ``E``, ``J``
     - ``sigma`` of the 3D A, V-A types: :math:`\sigma_s=J(|E|)/|E|`.
   * - ``power_law``
     - Jt
     - Jt
     - ``J``, ``E``
     - ``rho`` of ``TPHI3D_edge`` and ``TPHI2D_edge``: :math:`\rho_s=E(|J|)/|J|`.
   * - ``power_law_jb``
     - Jt, H
     - ``Jt``, ``mu0 * H``
     - ``J``, ``E``, ``Bt``
     - ``rho`` of the T-phi types with a field dependence: :math:`E(|J|, B_t)`, :math:`B_t=\mu_0|H|` (a
       non-magnetic conductor), a 2D table on a grid of J and Bt or an analytic law; e.g. the Kim model
       :math:`E_0(J/s(B_t))`, :math:`s=J_c(B)/J_c(0)=1/(1+B_t/B_0)`.

A law applies to the element types that have a coefficient it replaces and its inputs, restricted to the
``element_types`` it lists (``bh_curve_h``, the power laws: the types above; ``power_law`` cannot apply to the A
types, whose J is made of sigma). Selecting a law on the cells of an element type it does not apply to is a validation
error, which names the types it applies to.

The model selects a law on an id with its data, ``solver.model.set_nonlinear_law(id, law, **data)``; nothing chooses
it for the user (there is one law of B for the vector potentials and one of H for the scalar potentials, one of E and
one of J):

.. code-block:: python

   solver.model.set_nonlinear_law(26, "bh_curve", H=bh[:, 0], B=bh[:, 1])            # A, V-A types
   solver.model.set_nonlinear_law(26, "bh_curve_h", H=bh[:, 0], B=bh[:, 1])          # T-phi, phi types
   solver.model.set_nonlinear_law(2, "power_law", J=table[:, 0], E=table[:, 1])      # T-phi types
   solver.model.set_nonlinear_law(2, "power_law_e", J=table[:, 0], E=table[:, 1])    # 3D A, V-A types
   solver.model.set_nonlinear_law(2, "power_law_jb", J=j, Bt=bt, E=e_table)          # T-phi, E(J, Bt) n x m

A superconductor's power law with a normal-state floor is ``E = rho0 * J + Ec * (J / Jc)**n``, sampled densely (the
curve is piecewise linear: with log-spaced points of relative spacing :math:`\delta` its error is about
:math:`n^2\delta^2/8`); its first segment sets the resistivity at zero current.

The **source** tells which id selects the law: ``mat`` a MATERIAL id, ``rc`` a CONSTANT id, ``me`` a TYPE id. Where a
law is selected the coefficient is its output, elsewhere the linear value. A model with at least one such cell is
solved with Newton's method at every step (:ref:`theory-newton`).

Magnets with a B-H curve: the curve is that of the intrinsic :math:`\mathbf{B}-\mu_0\mathbf{M}` (``bh_curve``) or
gives :math:`\mathbf{B}-\mu_0\mathbf{M}` of H (``bh_curve_h``), M the material's remanent magnetization: the same
monotone table for an unmagnetized and a magnetized iron. A static step first gives the magnet its initial state.

.. warning::

   On the slab of the ``formulations`` suite at real superconductor parameters (:math:`n = 10`--:math:`20`, no resistivity
   floor) only ``TPHI3D_edge`` is accurate: the A, V-A types with ``power_law_e`` fail to converge or oscillate there.

A new law is a JSON entry, ``{"source", "inputs", "variables", "curve": {"x", "y", "args"}, "coefficients",
"element_types"}``, compiled with the solver; the grammar is in ``solver/tools/generate_registries.py``.

.. _nonlinear-settings-practice:

The nonlinear solver settings in practice
-----------------------------------------

Where to start, for each kind of problem. The numbers of this section come from one small test: a slab 1 m thick, 5 time
steps that take it from zero into deep saturation and back through zero, or 4 steps for the superconductor
(``tests/test_nonlinear_formulations.py``). They show tendencies; another problem has other numbers.

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Problem
     - Settings to start from
   * - Iron, A, V-A or A*-A types (``bh_curve``)
     - The defaults.
   * - Iron, T-phi types (``bh_curve_h``)
     - ``"require_residual_reduction": True``. With the default, the full steps jumped for ever between the steep start
       and the flat end of the B(H) curve.
   * - Superconductor, T-phi types
     - ``{"absolute_residual_tolerance": tol, "relative_residual_tolerance": 1e-30, "max_iterations": 200}``, ``tol``
       from :ref:`superconductor-settings`; end the E-J table with the normal state. Try
       ``require_residual_reduction`` both ways.
   * - ``power_law_e`` (A, V-A types)
     - Only for low exponents (the test: n up to 5), ``"max_iterations": 200``.

What each setting does
~~~~~~~~~~~~~~~~~~~~~~

**The four tolerances.** The iterations stop as soon as *any one* of them is met, not all of them. So a single loose
tolerance is enough to stop too early, and to switch one off it must be made very small (``1e-30``).

.. list-table:: Iron slab: total Newton iterations of 5 steps, and the error of B at the end (largest over the cells)
   :header-rows: 1
   :widths: 40 15 15 15 15

   * - Tolerances
     - ``AVA3D_edge``
     - error
     - ``TPHI2D_edge``
     - error
   * - default (relative residual 1e-8)
     - 20
     - 5e-14
     - 34
     - 3e-14
   * - relative residual 1e-4
     - 20
     - 5e-14
     - 34
     - 3e-14
   * - relative residual 1e-2
     - 11
     - **88%**
     - 29
     - **6%**
   * - relative step 1e-2
     - 19
     - **110%**
     - 27
     - **21%**
   * - relative step 1e-4
     - 25
     - 3e-14
     - 37
     - 2e-14

* A loose tolerance saves almost nothing and can give a wrong field. Newton squares the error at each iteration near the
  solution: the last iteration takes the residual from 1e3 to 1e-10, so a tight tolerance costs one iteration at most.
* The relative residual compares with the *first* residual of the step. If the starting guess is very bad, that first
  residual is huge and the test is met too soon. Then use an absolute tolerance.
* The absolute tolerances have units (they depend on the size of the model): choose them from the residuals printed in
  the log of a good step.
* The step tolerances can stop on a step that the line search made short, not on a solution. Keep them tight.

**require_residual_reduction** (default False). False: the full Newton step is always taken. True: the step is shortened
until the residual goes down.

* True helps when the full steps run away or go round in circles: T-phi with iron (above: no convergence without it, 34
  iterations with it), a current forced through a superconductor cut.
* False is better when the residual has to grow first: a superconductor whose field changes direction. On the slab at
  n = 30 and n = 100 all the steps converged with False (40 and 31 iterations), with True the step that reverses the
  field stopped with *diverged*. With A types and iron both work (20 iterations in both).
* If a step fails with one value, solve the same step again with the other (below).

**brent_line_search** (default True) is how the short step is found. It matters only when the step is shortened. Plain
backtracking (False) halves the step: the same solution, usually more iterations (A types 26 instead of 20, T-phi 46
instead of 34). Keep True, try False when the log ends with *diverged*.

**minimum_step_length**: the shortest step accepted. When the log shows step lengths near it, the search direction is bad
and a smaller value seldom helps: use a smaller time step.

**picard** (default False). True is simpler but slower. It is no cure: T-phi with iron took 173 iterations instead of 34;
the A types with this iron curve, and the power law, did not converge in 200 to 300 iterations. It works on gentle curves and
small loads.

**max_iterations** (default 50). Iron needs 3 to 10 per step, superconductors 5 to 40. If a step needs more than 50, look
at the history before raising the limit.

**The linear solver** must be accurate: with a direct solver there is nothing to set. ``linear_tolerance_multiplier``
matters only for iterative ones.

How to read the Newton history
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``solver.steps[-1]["report"]["newton_history"]``, and the table in the log.

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - What the residuals do
     - What it means, what to do
   * - 2e4, 1e6, 2e5, 6e3, 2e-10
     - Healthy. It may grow at first; once it is close, it falls by many powers of ten in one iteration.
   * - The same value for ever, step length 1
     - Going round in circles: ``require_residual_reduction`` True, or smaller time steps.
   * - Falls slowly, by the same factor each time
     - The Jacobian is not exact: ``picard``, a law with extra inputs (Jc(B)), or a wrong derivative in an analytic law.
   * - Step lengths of 1e-5, then *diverged*
     - The line search is stuck. ``require_residual_reduction`` False, or a smaller time step. If it only happens at
       very small residuals, the tolerance asks for more than the rounding errors allow: loosen it.
   * - Falls well, then grows slowly again
     - Usually a singular system: a missing gauge (A, V-A needs the tree gauge in the conductors too, only A*-A does not),
       a missing V = 0. The first residual of each step also grows, from step to step.
   * - Stops at once, 0 or 1 iteration
     - Right if the load did not change. Otherwise a tolerance is too loose.
   * - NaN, or a factorization error
     - An iterate went too far: add the normal-state end to the E-J table; check that B(H) always increases.

Order of things to try
~~~~~~~~~~~~~~~~~~~~~~

1. Look at the data: a monotone curve, a sensible last segment, the units, the gauge.
2. Reduce the time step, or ramp the load. With 4 times more steps the iron slab (A types) went from at most 8 to at
   most 3 iterations per step, the superconductor from 13 to 6 (n = 10) and from 14 to 8 (n = 30).
3. Switch ``require_residual_reduction``.
4. ``brent_line_search`` False.
5. ``picard`` True, for a gentle curve only.

Settings can change from step to step, so a script can try again by itself:

.. code-block:: python

   from pytec3d import ConvergenceError

   base = {"max_iterations": 100}
   try:
       solver.solver_settings = {"nonlinear": base}
       solver.solve()
   except ConvergenceError:                       # the same step again, with the other line search rule
       solver.solver_settings = {"nonlinear": base | {"require_residual_reduction": True}}
       solver.solve()

To be sure that the second attempt starts from the state before the step, and not from the failed one, keep
``state = solver.get_state()`` before the step and call ``solver.set_state(state)`` before trying again (tested in
``test_retry_from_a_saved_state``).

Always check a nonlinear result: compare two time steps, and two tolerances; in a superconductor compare the largest E with
:math:`E_c`; look at the operating range in the log, which tells if the curve was extrapolated.

.. _superconductor-settings:

Superconductors: the nonlinear settings
---------------------------------------

Measured on the ``formulations`` benchmarks (``powerlaw_hts`` at n = 20 to 100, ``bean_slab``, ``norris_wire``) and
the examples ``wire_2D_tphi`` and ``bulk_2D_tphi_axisym`` (:doc:`../tutorials/tutorial_superconductors`):

* **Use an absolute residual tolerance** scaled to the problem, with the relative one off:
  ``{"absolute_residual_tolerance": tol, "relative_residual_tolerance": 1e-30}``, ``tol`` a small fraction of the
  residual of a T row at the critical state, about :math:`E_c\,|\nabla\times\mathbf{w}|\,V_\text{cell}` (in V m:
  :math:`E_c` times a face area). The relative tolerance is relative to the first residual of the step, which is huge
  when the starting guess has J above Jc anywhere (:math:`E\propto(J/J_c)^n`): at n = 100 a relative 1e-8 stopped on
  states with :math:`E\approx10^{20}E_c`. A loose absolute tolerance stops at once and gives a wrong loss (``bean_slab``:
  1e-6 against a T-row scale of 4e-10 gave 2500 times the loss; 1e-12 to 1e-16 all give the same result).
  Check the result: :math:`\max|E|` against :math:`E_c` (the ``E`` output) tells a wrong state at once.
* **Require the residual to decrease** (``"require_residual_reduction": True``) when the loads change a lot in one
  step at a few cells, e.g. a transport current through a cut: the first iterate has J far above Jc next to the cut, and
  a full Newton step without that check reaches states where the factorization fails (``norris_wire``; the example
  ``wire_2D_tphi`` without it, or with the default settings, stops at its third step on the iteration limit).
  **But not** when a step starts from a current-free conductor in a changing field (the first transient step after a
  field-cooled static step, example ``bulk_2D_tphi_axisym``): the tangent at J = 0 is the floor :math:`\rho_0`, the
  first full step overshoots (the residual grows 1e4-1e5 times) and a line search that must reduce the residual stalls
  on it ("Unrecoverable failure to converge"); the full steps converge (15-18 iterations). Try the default (False)
  first; switch it on when the factorization fails or the iterations run away.
* **End the E-J table with the normal state**, a last segment of the normal resistivity above some :math:`E_\text{max}`
  (current sharing with the stabilizer; ``power_law_table(..., e_max=, rho_n=)`` of the benchmarks): the curve is
  extended along its last segment, so a pure power law extrapolated far above :math:`J_c` gives tangents of
  :math:`10^{30}` and more where an iterate overshoots.
* **Keep the floor negligible**: its own diffusion time :math:`\mu_0 L^2/\rho_0` must be much longer than the
  simulated time, else the field soaks in through it (``bean_slab`` with :math:`\rho_0=10^{-14}` over a 2e5 s cycle:
  a resistor, not a superconductor). In T-phi :math:`\rho_0` can be a numerical zero (1e-18): the mass term keeps the
  system regular.
* Newton with the Brent line search (default) and plain backtracking give the same results; Picard (``"picard":
  True``) does not converge on the power law (100 iterations). Iterations per step grow with n: at most 8 (n = 20)
  to 36 (n = 100) on ``powerlaw_hts``; halving the time step lowers the maximum (36 to 21 at n = 100).
* The power law tends to Bean's critical state as n grows: the AC loss is 1.22 times the critical-state value at
  n = 30 on the slab and on the wire alike, 1.09 (slab) and 1.11 (wire) at n = 100, the same with half the time step:
  compare with the critical state at the n of the material.

Selecting a B-H curve
---------------------

.. code-block:: python

   # B strictly increasing; bh_curve_h for the scalar potential types
   solver.model.set_nonlinear_law(26, "bh_curve", B=[0.0, 0.37, 1.76, 2.43], H=[0.0, 100.0, 1113.8, 20396.8])

In ``model_data.json``:

.. code-block:: json

   "nonlinear_laws": {"26": {"type": "bh_curve", "B": [0.0, 0.37, 1.76, 2.43], "H": [0.0, 100.0, 1113.8, 20396.8]}}

An id may have a list of entries for different laws (``[{"type": ...}, {"type": ...}]``); the same law twice on an id
is an error.

The curve
~~~~~~~~~

* ``B`` and ``H`` have the same length (at least 2), finite values, ``B`` strictly increasing; start at (0, 0).
* The curve is **piecewise linear** between the points and is extended beyond the last point along its last segment
  (and below the first along the first). Give the table up to deep saturation, and make the last segment have the
  slope you want there (close to :math:`\mu_0` in B per H, i.e. :math:`dH/dB\approx1/\mu_0`): adding a far point such
  as ``[2.34e6, 5.0]`` does that.
* The initial reluctivity (:math:`B\to0`) is the slope of the first segment.
* Use a monotone table (H increasing with B): a decreasing segment makes the tangent indefinite and Newton may fail.
* The ``mur`` of the material is still required by validation but is not used where the law applies.
* In a magnet the curve is that of B - mu0 M (``bh_curve``): the table of the unmagnetized material.

Curves: points, tables, analytic laws
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Every curve of a law can be given in one of three forms (the keys are the names of its x and y, e.g. ``B`` and ``H``):

* **points**: ``"B": [...]``, ``"H": [...]`` as above, piecewise linear;
* **table**: a curve with arguments (``"args"`` of the curve in ``nonlinear_laws.json``, e.g. ``Bt`` of
  ``power_law_jb``) gives the axis x and an axis per argument, each strictly increasing, and y as nested arrays
  ``[x][arg]``: multilinear on the grid, extended linearly outside it as the points are;
* **analytic law**: ``"H": "<expression>"`` with ``"dH": "<expression>"`` its derivative in x, of the variables x and
  the arguments: numbers, ``+ - * / ^``, comparisons and ``c ? a : b``, the functions ``sin cos tan asin acos atan
  atan2 sinh cosh tanh exp log log10 sqrt abs sign floor ceil pow min max hypot``, the constants ``pi``, ``e``,
  ``mu0``. The solver parses them when the model is loaded (an error names the character). The derivative is the
  user's: it is the tangent of the Newton Jacobian, so a wrong one slows Newton down but does not change the solution.

.. code-block:: python

   # B(H) of a saturating iron for the scalar potentials (bh_curve_h), and its derivative
   solver.model.set_nonlinear_law(2, "bh_curve_h", B="mu0 * H + 1.8 * H / (H + 300)",
                                  dB="mu0 + 1.8 * 300 / (H + 300)^2")
   # a Kim-model power law as a 2D table E(J, Bt)  (J: n values, Bt: m values, E: n x m)
   solver.model.set_nonlinear_law(2, "power_law_jb", J=j, Bt=bt, E=e_table)
   # or analytically
   solver.model.set_nonlinear_law(2, "power_law_jb", E="1e-9 * J + 1e-4 * (J * (1 + Bt / 0.2) / 1e8)^20",
                                  dE="1e-9 + 1e-4 * 20 * (1 + Bt / 0.2) / 1e8 * (J * (1 + Bt / 0.2) / 1e8)^19")

An analytic law has no last point: the operating range table does not flag extrapolation. Unbounded laws (a power law
:math:`J^n`) make the first residual of a step huge at a poor starting guess, so a relative residual tolerance may
stop Newton early: give an absolute one (the ``kim_slab_forms`` benchmark uses tight absolute tolerances). Benchmarks:
``bh_analytic`` (the analytic B-H law against its exact solution and against its points) and ``kim_slab_forms``
(the ``power_law_jb`` table and analytic law against each other and the 1D reference).

The law is isotropic (it depends on :math:`|B|` only) and stateless (no hysteresis). A nonlinear material can be in any
domain: soft iron (``SOFT_MAGNETIC``), a magnet, a conducting steel (``SOLID_CONDUCTOR``, eddy currents and
saturation together), even a coil.

Newton iterations
-----------------

Each step iterates from the solution of the previous step. The settings are in ``solver_settings["nonlinear"]``
(:doc:`solver_settings`): residual and step tolerances, maximum iterations, line search. The log shows, for each step:

* the Newton history: residual norm, its reduction, the step norm, the relative step and the line-search step length;
* the **operating range** of each law: the largest element mean of :math:`|B|` in each nonlinear material, with a
  warning when it is beyond the last point of the curve (the curve is then extrapolated);
* the outcome (converged, or the reason it stopped).

``solver.steps[-1]["report"]`` holds the same data in Python, and the steps CSV the iteration counts.

What to set, and what to do when a step does not converge: :ref:`nonlinear-settings-practice`.

* a step that does not converge (``max_iterations`` reached, line search failed) raises
  :class:`~pytec3d.errors.ConvergenceError` from ``solve()``; the last iterate is in the mesh arrays and the step in
  the steps table. Catch the error to go on anyway (or to retry the step with other settings, e.g. a shorter step or
  ``require_residual_reduction`` switched).
