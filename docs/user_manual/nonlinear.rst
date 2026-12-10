Nonlinear laws
==============

A :class:`~pytec3d.NonlinearLaw` replaces a coefficient of the formulation, at the quadrature points, by a curve of
fields and properties. It knows nothing of the physics:

.. code-block:: python

   NonlinearLaw(coefficient, inputs, curve, variables=None)

* ``coefficient``: the name of the coefficient it replaces (``"nu"``, ``"mu"``, ``"rho"``, ``"sigma"``: the
  formulations' coefficients, :doc:`element_library`);
* ``inputs``: what it reads at the points - output fields of the formulation (``Field.B``: 3 components) and
  properties of the material by name (``"M"``);
* ``variables``: a NumPy function of the inputs, in their order, giving the list of the curve's variables (vectors,
  shape (n, 3)); None: the inputs themselves;
* ``curve``: a :class:`~pytec3d.Curve`, y of the variables' magnitudes.

With v the first variable and x = \|v\|, the coefficient becomes the secant ``y / x I`` and its tangent (Newton's
Jacobian) ``y / x I + (dy/dx - y / x) / x^2 v v^T``; dy/dx is a finite difference of the curve. The other variables are
parameters of the curve (no derivative along them). Every coefficient computed from the replaced one follows it (the
magnet load ``nu mu0 M`` of A: with the secant nu).

Curves
------

A :class:`~pytec3d.Curve` is analytical or by points:

* ``Curve(function)``: a NumPy-vectorized function of the variables' magnitudes;
* ``Curve(axes=(x1, x2, ...), values=y)``: one increasing array per variable and the values on their grid (shape: the
  axes' lengths), interpolated multilinearly and extrapolated linearly.

.. code-block:: python

   Curve(axes=(b,), values=h)                                    # |H|(|B|), a table
   Curve(lambda j, b: ec * (j / (jc0 / (1 + b / b0))) ** n)      # |E|(|J|, |B|), analytical (Kim)
   Curve(axes=(j, b), values=e)                                  # |E|(|J|, |B|), a 2D table

Common laws
-----------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Law
     - Formulation, meaning
   * - ``NonlinearLaw("nu", [Field.B], Curve(axes=(b,), values=h))``
     - A-V: a B-H curve, H = nu(\|B\|) B
   * - ``NonlinearLaw("nu", [Field.B, "M"], curve, lambda B, M: [B - MU0 * M])``
     - A-V: a magnet with a nonlinear reversible curve, H = nu(\|B - mu0 M\|) (B - mu0 M)
   * - ``NonlinearLaw("mu", [Field.H], Curve(axes=(h,), values=b))``
     - T-phi, reduced phi: B = mu(\|H\|) H + mu0 M
   * - ``NonlinearLaw("rho", [Field.JT], Curve(axes=(j,), values=e))``
     - T-phi: a superconductor's power law E(J)
   * - ``NonlinearLaw("rho", [Field.JT, Field.B], Curve(f))``
     - T-phi: E(\|J\|, \|B\|), a field-dependent critical current
   * - ``NonlinearLaw("sigma", [Field.E], Curve(axes=(e,), values=j))``
     - 3D A-V: J(E)

A law applies to any formulation that has its coefficient and the tangent ``<coefficient>_t``; otherwise building the
system raises a :class:`~pytec3d.errors.ModelError`.

Newton's method
---------------

A :class:`~pytec3d.NonlinearSystem` solves each step by Newton's method (a :class:`~pytec3d.LinearSystem` ignores the
laws). Its settings are attributes: ``newton_rel_tol`` (relative to the largest residual of the analysis so far,
default 1e-10), ``newton_abs_tol`` (default 0), ``newton_max_iter`` (20), ``line_search`` (the most halvings of a
Newton step; 0: full steps). For steep laws (superconductor power laws, n = 30 - 100) an absolute tolerance scaled to
the problem, the relative one off (``newton_rel_tol = 1e-30``) and the line search (``line_search = 16``) keep Newton
converging; ending a power-law table with a normal-state segment bounds the tangents of overshooting iterates.

The initial state of a transient analysis with laws (a magnet, a trapped field) is a static step:
``system.step(0.0, static=True)``.
