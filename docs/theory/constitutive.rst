.. _theory-constitutive:

Materials
---------

The material of an element (its attribute: attribute = material) gives the reluctivity, the conductivity and the
magnetization (its ``properties``); a nonlinear law can replace any of the coefficients (a B-H curve, a power law). The properties are
tensors and vectors in global components, uniform on the material or functions of the points.

Magnetic law
~~~~~~~~~~~~

pyTEC3D uses the law of a linear magnetic material with a magnetization,

.. math::

   \mathbf{B} = \mu_0\,\mu_r\,\mathbf{H} + \mu_0\,\mathbf{M}
   \qquad\Longleftrightarrow\qquad
   \mathbf{H} = \nu\,(\mathbf{B} - \mu_0\mathbf{M}),
   \qquad \nu = (\mu_0\,\mu_r)^{-1},

with :math:`\mu_r` the relative permeability tensor (the property ``mur``, 3x3) and :math:`\mathbf{M}` the remanent
magnetization [A/m] (``M``): :math:`\mathbf{B}_r=\mu_0\mathbf{M}` is the remanence, independent of :math:`\mu_r`. In
the weak form the magnetization is a source, :math:`\int\nabla\times\mathbf{w}\cdot\nu\mu_0\mathbf{M}` in A,
:math:`\int\nabla w\cdot\mu_0\mathbf{M}` in the scalar potentials (a magnetized region is equivalent to the
magnetization currents of :math:`\nu\mu_0\mathbf{M}` in its volume and on its surface).

* **No default.** Every property a formulation reads on a domain must be given by its material (``mur`` on every
  attribute, air included; a ModelError names the missing one when the system is built).
* **Where.** ``HARD_MAGNETIC`` (permanent magnets, ``M`` required) and the conductors of every formulation
  (stranded, solid, circuit-coupled conductors and coils: ``M`` optional, 0 when absent), so that a magnetized region
  can also carry currents. ``NON_CONDUCTING`` and ``SOFT_MAGNETIC`` do not read it.
* **Permanent magnets.** A magnet of remanence :math:`B_r` and recoil permeability :math:`\mu_\text{rec}` along its easy
  axis :math:`\mathbf{e}`: :math:`\mu_r=\mu_\text{rec}`, :math:`\mathbf{M}=B_r/\mu_0\,\mathbf{e}`. From a coercive field
  :math:`H_c` (APDL's MGXX): :math:`\mathbf{M}=\mu_\text{rec}H_c\,\mathbf{e}`. A varying easy axis is a property given
  as a function of the points.
* **Initial state.** The magnetization is a constant source: a transient that starts from a zero state switches it on
  in the first step, and the jump of B induces eddy currents in the conductors. An analysis starts from a proper
  initial state: a static step (magnetostatics, no eddy currents), then the transient.
* **Output.** ``H`` is :math:`\nu(\mathbf{B}-\mu_0\mathbf{M})`, the physical field also in a magnet.

Conductivity
~~~~~~~~~~~~

In the massive conductors (``SOLID_CONDUCTOR``, ``CIRCUIT_COUPLED_CONDUCTOR``) :math:`\mathbf{J}=\sigma\mathbf{E}` with
:math:`\sigma=\rho^{-1}`, :math:`\rho` the resistivity tensor (``rho``, 3x3, Ohm m). An anisotropic resistivity
models laminated or layered conductors (e.g. a much larger resistivity across the laminations). The other domains do
not read ``rho``.

Nonlinear laws
~~~~~~~~~~~~~~

A nonlinear law (``NonlinearLaw(coefficient, inputs, curve, variables)`` in the ``laws`` of a material,
:doc:`../user_manual/model`) is agnostic of the physics, in two parts:

* its **inputs**: what it reads at the quadrature points - output fields of the formulation (``Field.B``) and
  properties of the material by name (``"M"``);
* its **variables**: a function of the inputs giving the curve's independent variables (vectors); without it, the inputs
  themselves.

Its curve :math:`y(x_1, x_2, \dots)` takes the magnitudes of the variables, by points (one axis per variable,
multilinear) or analytical (a function). The law replaces the coefficient it names by the secant
:math:`y/x_1` and the coefficient's tangent (``coefficient + "_t"``) by the tangent along the first variable
:math:`\mathbf{v}_1` (taken as varying like the coefficient's field: the field plus a constant). The formulation has
no list of law types: a law whose coefficient (and tangent) or input fields the formulation lacks is a ModelError.

.. list-table:: Laws of the shipped formulations
   :header-rows: 1
   :widths: 42 22 36

   * - Law
     - Formulation
     - Curve
   * - ``("nu", [Field.B])``
     - A, V-A (2D, 3D)
     - :math:`|H|(|B|)`
   * - ``("nu", [Field.B, "M"], curve, lambda B, M: [B - MU0 * M])``
     - A, V-A: a magnet
     - :math:`|H|(|B-\mu_0M|)`, the reversible curve
   * - ``("mu", [Field.H])``
     - T-phi, reduced phi
     - :math:`|B|(|H|)` (B = :math:`\mu(H)H+\mu_0M`)
   * - ``("rho", [Field.JT])``, ``("rho", [Field.JT, Field.B])``
     - T-phi
     - :math:`|E|(|J|)`, :math:`|E|(|J|, |B|)`
   * - ``("sigma", [Field.E])``
     - V-A (3D)
     - :math:`|J|(|E|)`

**Magnetized materials.** The magnetization terms stay with a law. In A, :math:`\mathbf{H}=\nu(\mathbf{B}-\mu_0
\mathbf{M})`: a magnet's law reads B and M and its variable is :math:`\mathbf{B}-\mu_0\mathbf{M}`, so the curve is
the reversible one through (0, 0). A curve of the total :math:`|\mathbf{B}|` "including" the magnetization,
:math:`h(b)=b\,\nu_\text{rev}(|B_r-b|)`, is not monotone where :math:`\nu_\text{rev}` grows with saturation: its
tangent is indefinite and the linear solve breaks down. In T-phi and reduced phi,
:math:`\mathbf{B}=\mu(|\mathbf{H}|)\mathbf{H}+\mu_0\mathbf{M}`: the law of :math:`\mu` reads H, the curve is the
reversible one. A law in the magnitudes keeps H parallel to its variable.

**B-H curves.** The law ``("nu", [Field.B])`` replaces the isotropic reluctivity by a function of
:math:`B=|\mathbf{B}|`:

.. math::

   \mathbf{H} = h(B)\,\hat{\mathbf{b}} = \nu_s(B)\,\mathbf{B},
   \qquad
   \nu_s(B) = \frac{h(B)}{B},
   \qquad
   \hat{\mathbf{b}} = \frac{\mathbf{B}}{B},

with :math:`h` the curve :math:`H(B)` of the material. The derivative of :math:`\mathbf{H}` with respect to
:math:`\mathbf{B}`, needed by Newton's method, is the **differential reluctivity**

.. math::

   \nu_t(\mathbf{B}) = \frac{\partial\mathbf{H}}{\partial\mathbf{B}}
   = \nu_s(B)\,\big(\mathbf{I}-\hat{\mathbf{b}}\otimes\hat{\mathbf{b}}\big) + h'(B)\,\hat{\mathbf{b}}\otimes\hat{\mathbf{b}},

symmetric and transversely isotropic about the field: the secant :math:`\nu_s` governs a rotation of :math:`\mathbf{B}`
at constant magnitude, the slope :math:`h'` a change of magnitude. In saturation :math:`h'\to\nu_0` while
:math:`\nu_s` is still small, so :math:`\nu_t` is strongly anisotropic, which slows Newton's method down
(:doc:`nonlinear`).

**What the law does with the curve.** A curve by points (``Curve(axes=(B,), values=H)``, :math:`B` increasing) is
the piecewise-linear interpolant of the points (multilinear with more inputs), extended beyond the first and the last point along the first and the
last segment; an analytical curve (``Curve(function)``) is used as given. :math:`h'(B)` is a forward difference
(step :math:`10^{-6}B`), :math:`\nu_s=h(B)/B` for :math:`B>0` and :math:`h'(0)` at :math:`B=0`. Two consequences:

* the behaviour in deep saturation is the slope of the last segment: end the table with a point far in saturation on
  the slope wanted there (close to :math:`\mu_0`, i.e. :math:`h'\approx1/\mu_0`);
* a monotone curve (:math:`H` increasing with :math:`B`) keeps :math:`\nu_t` positive definite and the Newton
  iteration well posed.

.. _theory-element-cs:

Properties varying in space
~~~~~~~~~~~~~~~~~~~~~~~~~~~

A property may be a function of the points, :math:`f(\mathbf{x})` (NumPy-vectorized: an array of points in, an array of
values out): ``mur``, ``rho``, ``M``, a constant coil direction ``T``. It is evaluated once at the quadrature points of
its material, and the coefficients made from it vary by point. An anisotropic material whose axes turn (a
lamination following a curved core, a magnet magnetized radially) gives its tensor or vector in global components as
such a function, e.g. :math:`P(\mathbf{x}) = \mathsf{R}(\mathbf{x})\,P_\text{loc}\,\mathsf{R}(\mathbf{x})^T` with
:math:`\mathsf{R}` the rotation from the local to the global axes. The shape functions are not affected. The load
``Js`` is in global components too: a function :math:`\mathbf{J}_s(\mathbf{x}, t)` for a varying direction.
