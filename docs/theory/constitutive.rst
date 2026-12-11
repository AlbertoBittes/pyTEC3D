.. _theory-constitutive:

Materials
---------

The material of a cell (its ``MATERIAL`` row) gives the reluctivity, the conductivity and the magnetization; a
nonlinear law can replace the reluctivity by a B-H curve. The parameters are tensors and vectors in the element
coordinate system of the cell.

Magnetic law
~~~~~~~~~~~~

pyTEC3D uses the law of a linear magnetic material with a magnetization,

.. math::

   \mathbf{B} = \mu_0\,\mu_r\,\mathbf{H}+\mu_0\mathbf{M}
   \qquad\Longleftrightarrow\qquad
   \mathbf{H} = \nu\,(\mathbf{B} - \mu_0\mathbf{M}),
   \qquad \nu = (\mu_0\,\mu_r)^{-1},

with :math:`\mu_r` the relative permeability tensor (``mat.mur``, 3x3) and :math:`\mathbf{M}` the magnetization
[A/m] (``mat.M``, default 0): the remanent magnetization, :math:`\mu_0\mathbf{M}` the remanence
:math:`\mathbf{B}_r` (the flux density at H = 0), whatever :math:`\mu_r`. In the weak form it is a source,
:math:`\int\nabla\times\mathbf{w}\cdot\nu\mu_0\mathbf{M}` (A) or :math:`\int\nabla q\cdot\mu_0\mathbf{M}` (the scalar
potentials).

* **Where.** ``HARD_MAGNETIC`` (permanent magnets) and the conducting domains of each formulation, so that a
  magnetized region can also carry currents: A, V-A all of them; T-phi ``SOLID_CONDUCTOR``; ``PHI3D_nodal``
  ``STRANDED_CONDUCTOR``. In ``NON_CONDUCTING`` and ``SOFT_MAGNETIC`` cells it is not read. A magnetized conductor
  needs a static step first, which gives it its initial state (else the first transient step sees M switched on).
* **Permanent magnets.** For a magnet with remanence :math:`B_r` and recoil permeability :math:`\mu_\text{rec}` along
  its easy axis :math:`\mathbf{e}`, :math:`\mu_r=\mu_\text{rec}` and :math:`\mathbf{M}=B_r/\mu_0\,\mathbf{e}`
  (from the coercive field, :math:`\mathbf{M}=\mu_\text{rec}H_c\,\mathbf{e}`). The easy axis is conveniently given in
  an element coordinate system.
* **Output.** The field ``H`` of the output is :math:`\nu(\mathbf{B}-\mu_0\mathbf{M})`, the physical field also in a
  magnet.
* **Magnets with a B-H curve.** The curve is that of the intrinsic :math:`\mathbf{B}-\mu_0\mathbf{M}` in both
  formulations, the same law: A, V-A (``bh_curve``, variable :math:`\mathbf{B}-\mu_0\mathbf{M}`)
  :math:`\mathbf{H}=\mathbf{H}_\text{curve}(\mathbf{B}-\mu_0\mathbf{M})`; T-phi (``bh_curve_h``)
  :math:`\mathbf{B}=\mathbf{B}_\text{curve}(\mathbf{H})+\mu_0\mathbf{M}`. The remanence is a constant, so it has no
  rate in Faraday's law [Kuczmann2009]_; the table is that of the unmagnetized material (monotone). Benchmark:
  ``magnet_bh`` (within 3 % of the exact field of a ball).

Conductivity
~~~~~~~~~~~~

In the massive conductors (``SOLID_CONDUCTOR``, ``CIRCUIT_COUPLED_CONDUCTOR``) :math:`\mathbf{J}=\sigma\mathbf{E}` with
:math:`\sigma=\rho^{-1}`, :math:`\rho` the resistivity tensor (``mat.rho``, 3x3, Ohm m). An anisotropic resistivity
models laminated or layered conductors (e.g. a much larger resistivity across the laminations). The other domains do
not read ``rho``.

B-H curves
~~~~~~~~~~

A saturating material is described by the law ``bh_curve`` (``nonlinear_laws.json``), selected for a MATERIAL id in
the section ``nonlinear_laws`` of the model data (:doc:`../user_manual/nonlinear`). It replaces the isotropic
reluctivity by a function of :math:`B=|\mathbf{B}|`, evaluated at every quadrature point:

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

**What the law does with the table.** The table of the model data (rows :math:`[H, B]`, :math:`B` strictly
increasing) is used as given: :math:`h(B)` is the piecewise-linear interpolant of the points, extended beyond the
first and the last point along the first and the last segment; :math:`h'(B)` is the slope of the segment;
:math:`\nu_s=h(B)/B` for :math:`B>10^{-14}` T and :math:`h'(0)` at :math:`B=0`. Two consequences:

* the behaviour in deep saturation is the slope of the last segment: end the table with a point far in saturation on
  the slope wanted there (close to :math:`\mu_0`, i.e. :math:`h'\approx1/\mu_0`);
* a monotone table (:math:`H` increasing with :math:`B`) keeps :math:`\nu_t` positive definite and the Newton
  iteration well posed.

The solver reports at every step the largest :math:`|B|` reached in each nonlinear material, with a warning when it is
beyond the last point of the table.

.. _theory-element-cs:

Element coordinate systems
~~~~~~~~~~~~~~~~~~~~~~~~~~

The vector and tensor parameters of a cell (``mur``, ``rho``, ``M``, the coil direction ``T``, the load ``Js``) are
given in its element coordinate system, the entry of ``coordinate_systems`` named by its ``COORDINATE_SYSTEM`` cell
value (0: the global axes). With :math:`\mathsf{R}` the rotation from the local to the global axes at the centre of
the cell, the element type uses

.. math::

   \mathbf{p}_\text{glob} = \mathsf{R}\,\mathbf{p}_\text{loc},
   \qquad
   P_\text{glob} = \mathsf{R}\,P_\text{loc}\,\mathsf{R}^T,

once per cell: the shape functions stay global and only the coefficients are rotated. A cylindrical system makes a
radial or toroidal direction constant in the local components (e.g. ``T = (0, 1, 0)`` is the toroidal direction of
every cell of a 3D coil, :doc:`../user_manual/coordinate_systems`). The rotations are computed when the model is
loaded into a solver session.
