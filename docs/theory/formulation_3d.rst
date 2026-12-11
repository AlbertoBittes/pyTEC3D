.. _theory-3d:

3D formulations: ``AV(dim=3)`` and ``AV(dim=3, time_integrated=True)``
----------------------------------------------------------------------

The 3D A-V formulations solve the A, V-A formulation of :doc:`maxwell` on volume meshes, the vector potential in
Nedelec edge elements: ``AV(dim=3)``, and ``AV(dim=3, time_integrated=True)`` with the time-integrated electric unknowns (:ref:`theory-timint`;
:doc:`../user_manual/element_library`). The scalar potential is a Lagrange field, the coil unknowns one scalar per
coil.

Unknowns and currents
~~~~~~~~~~~~~~~~~~~~~

* :math:`\mathbf{A}` on the whole model;
* :math:`V` in the solid conductors (``SOLID_CONDUCTOR``), point load ``AMPS`` at vertices, boundary flux ``J_in``;
* the current ``ICOIL`` of each stranded coil, the point load ``U`` (its terminal voltage) (:ref:`theory-stranded-coil`).

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Domain
     - :math:`\mathbf{J}` (output ``Jt``)
   * - ``NON_CONDUCTING``, ``SOFT_MAGNETIC``, ``HARD_MAGNETIC``
     - :math:`\mathbf{0}`
   * - ``STRANDED_CONDUCTOR``
     - :math:`\mathbf{J}_s`
   * - ``SOLID_CONDUCTOR``
     - :math:`-\sigma\,(\partial_t\mathbf{A}+\nabla V)`
   * - ``STRANDED_COIL``
     - :math:`(N/S)\,i\,\mathbf{T}`

In ``AV(dim=3)`` a massive conductor has the potential :math:`V`: charge conservation is part of the problem, and a
conductor with terminals is a solid conductor where currents are injected (``AMPS``, ``J_in``) or potentials fixed.
``AStar()`` is the A*-A formulation: the same without :math:`V`, :math:`\mathbf{E} = -\partial_t\mathbf{A}^*` and
:math:`\mathbf{J} = -\sigma\,\partial_t\mathbf{A}^*` in the conductors, with :math:`\mathbf{A}^* = \mathbf{A} +
\nabla\int V\,dt`. The gradient of an H1 function of the order is in the edge space of the order, so on the same mesh
both give the same :math:`\mathbf{B}`, :math:`\mathbf{E}` and :math:`\mathbf{J}`; A* has fewer unknowns, but no
terminals (no ``AMPS``, ``J_in``) and no potential to ground. The divergence of :math:`\sigma\mathbf{E}` is zero
only weakly, through the gradients in the edge space of the conductor (the test functions :math:`\nabla v`).
``CIRCUIT_COUPLED_CONDUCTOR``, which in 2D adds the terminal voltage, is therefore not a domain of the 3D formulations
(:doc:`domains`).

Weak form
~~~~~~~~~

Find :math:`(\mathbf{A},V)` such that, for every test pair :math:`(\mathbf{w},q)`,

.. math::

   \int_\Omega\nabla\times\mathbf{w}\cdot\nu\,\nabla\times\mathbf{A}
   + \int_{\Omega_c}\mathbf{w}\cdot\sigma\,(\partial_t\mathbf{A}+\nabla V)
   + \text{(coil terms)}
   = \int_{\Omega_s}\mathbf{w}\cdot\mathbf{J}_s + \int_\Omega\nabla\times\mathbf{w}\cdot\mathbf{M},

.. math::

   \int_{\Omega_c}\nabla q\cdot\sigma\,(\partial_t\mathbf{A}+\nabla V) = \sum_k I_k\,q(\mathbf{x}_k),

with :math:`I_k` the loads ``AMPS``. The second equation is the
weak form of :math:`\nabla\cdot\mathbf{J}=0` in the conductors with the currents :math:`I_k` entering at the nodes.

Discretization
~~~~~~~~~~~~~~

:math:`\mathbf{A}_h=\sum_kW_k\,a_k` with MFEM's Nedelec shape functions of the first kind of
the model order [Nedelec1980]_: at order 1 one DOF per edge, the circulation
:math:`a_k=\int_{\text{edge }k}\mathbf{A}\cdot d\mathbf{l}`; from order 2 also edge moments and face and interior
DOFs.
Only the tangential component is continuous across faces, which is what the physics requires at material interfaces
[Biro1999]_. (Lagrange components of :math:`\mathbf{A}` with a penalty Coulomb gauge [BiroPreis1989]_ force the normal
component to be continuous too, and converge to a wrong field at the re-entrant corners and edges of iron; pyTEC3D
has no such type.) There is no gauge term and no tree: the solver handles the gradient part of :math:`\mathbf{A}`
(:ref:`theory-gauge`). Any mesh MFEM reads will do (tetrahedra, hexahedra, wedges, pyramids, of any geometric order),
:math:`V` at the model order, ICOIL one scalar per coil.

The shape functions on a cell are those of the reference cell mapped by the geometric Jacobian :math:`J_e` (the
covariant map :math:`\mathbf{W}=J_e^{-T}\hat{\mathbf{W}}` for edge functions, with
:math:`\nabla\times\mathbf{W}=J_e\hat\nabla\times\hat{\mathbf{W}}/\det J_e`); this geometric mapping is independent of
the coefficients, which may vary by point (:ref:`theory-element-cs`).

Element matrices
~~~~~~~~~~~~~~~~

With :math:`\boldsymbol\phi_i=\mathbf{W}_i` the edge shape functions of :math:`\mathbf{A}` and :math:`N_l` those of :math:`V`:

.. list-table::
   :header-rows: 1
   :widths: 20 10 70

   * - Domain
     - Matrix
     - Term
   * - all
     - K
     - :math:`(K_{AA})_{ij}=\int\nabla\times\boldsymbol\phi_i\cdot\nu\nabla\times\boldsymbol\phi_j`
   * - STRANDED_CONDUCTOR
     - F
     - :math:`\int\boldsymbol\phi_i\cdot\mathbf{J}_s`
   * - all but NON_CONDUCTING, SOFT_MAGNETIC
     - F
     - :math:`\int\nabla\times\boldsymbol\phi_i\cdot\mathbf{M}`
   * - SOLID
     - C
     - :math:`(C_{AA})_{ij}=\int\boldsymbol\phi_i\cdot\sigma\boldsymbol\phi_j`,
       :math:`(C_{VA})_{lj}=\int\nabla N_l\cdot\sigma\boldsymbol\phi_j`
   * - SOLID
     - K
     - :math:`(K_{AV})_{il}=\int\boldsymbol\phi_i\cdot\sigma\nabla N_l`,
       :math:`(K_{VV})_{lm}=\int\nabla N_l\cdot\sigma\nabla N_m`
   * - STRANDED_COIL
     - K, C
     - the coil blocks of :ref:`theory-stranded-coil`

and the element system of a solid conductor

.. math::

   \begin{bmatrix} C_{AA} & 0 \\ C_{VA} & 0 \end{bmatrix}
   \begin{bmatrix} \dot{\mathbf{a}} \\ \dot{\mathbf{V}} \end{bmatrix}
   +
   \begin{bmatrix} K_{AA} & K_{AV} \\ 0 & K_{VV} \end{bmatrix}
   \begin{bmatrix} \mathbf{a} \\ \mathbf{V} \end{bmatrix}
   =
   \begin{bmatrix} \mathbf{F}_A \\ \mathbf{I} \end{bmatrix},
   \qquad C_{VA}=K_{AV}^T.

The pair (K, C) is not symmetric: the coupling of :math:`\mathbf{A}` with :math:`V` is in K in the A rows and in C in
the V rows. The time-integrated types make it symmetric (:ref:`theory-timint`).

Notes
~~~~~

* On a **static** step (no C) the V rows reduce to :math:`K_{VV}\mathbf{V}=\mathbf{I}` (a conduction problem with
  the injected currents) and the A rows to magnetostatics with the conduction current :math:`-\sigma\nabla V`.
* Each conductor needs :math:`V` fixed somewhere (a DOF value at a vertex), or a symmetry plane with :math:`V=0`;
  otherwise the V block is singular.
* Cyclic symmetry makes the mesh periodic: A and V continuous through the cut - the edge circulations are scalars,
  identified as they are under the rotation, and nothing is fixed on the axis
  (:doc:`../user_manual/frames_and_periodicity`).
* ``Js`` is a load of the cell, given in global components (a vector or a function :math:`f(\mathbf{x}, t)`); the
  output ``Jt`` evaluates it at every output, so it follows the current loads.
