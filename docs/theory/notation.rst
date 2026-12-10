Notation
--------

The symbols of the theory, with the names they have in the code: the DOF fields and output fields (pytec3d.field.Field),
the material properties and the element loads.

Regions
~~~~~~~

* :math:`\Omega` the model (a 3D region, or the 2D cross-section of a planar or axisymmetric body), :math:`\Omega_e` a
  cell, :math:`\partial\Omega` the external boundary.
* :math:`\Omega_0` the regions without current (``NON_CONDUCTING``, ``SOFT_MAGNETIC``, ``HARD_MAGNETIC``),
  :math:`\Omega_s` the regions with an imposed current density (``STRANDED_CONDUCTOR``), :math:`\Omega_c` the massive
  conductors (``SOLID_CONDUCTOR``, ``CIRCUIT_COUPLED_CONDUCTOR``), :math:`\Omega_\text{coil}` a stranded coil
  (``STRANDED_COIL``). See :doc:`domains`.

Fields
~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 18 18 14 50

   * - Symbol
     - Code
     - Unit
     - Meaning
   * - :math:`\mathbf{A}`
     - ``A``
     - Wb/m
     - Magnetic vector potential, :math:`\mathbf{B}=\nabla\times\mathbf{A}`. In 2D only its out-of-plane component
       :math:`A_z` (or :math:`A_\theta`), stored as component 2.
   * - :math:`V`
     - ``V``
     - V
     - Electric scalar potential of a 3D solid conductor; in 2D, the terminal voltage of a circuit-coupled conductor
       across its out-of-plane length.
   * - :math:`v=\int_0^tV\,dt`
     - ``V`` (time-integrated types)
     - V s
     - Time-integrated potential of the time-integrated formulations (``time_integrated=True``).
   * - :math:`i`
     - ``ICOIL``
     - A (A s in the time-integrated types)
     - Current of a stranded coil, the unknown of its material; its EMF and flux linkage are outputs
       (``emf_density``, ``psi_density``: ``system.integrate`` over the coil).
   * - :math:`\mathbf{B}`, :math:`\mathbf{H}`
     - ``B``, ``H``
     - T, A/m
     - Flux density and magnetic field (output fields, L2 element by element).
   * - :math:`\mathbf{J}`
     - ``Jt``
     - A/m\ :sup:`2`
     - Total current density (output, element field).
   * - :math:`\mathbf{J}_s`
     - ``Js``
     - A/m\ :sup:`2`
     - Imposed current density of a stranded conductor (cell load).
   * - :math:`I_k`
     - ``AMPS``
     - A
     - Current injected at vertex :math:`k` into the equation of :math:`V` (point load); in 2D the current of a
       circuit-coupled conductor (a point load of its instance).
   * - :math:`U`
     - ``U``
     - V
     - Terminal voltage of a stranded coil, load of its voltage equation :math:`R\,i+\mathrm{EMF}=U` (a point load
       of its instance).

Dirichlet values are set on boundary elements (``system.boundary_condition``, also a scalar unknown at the materials of
a selection), at vertices (``vertex_constraint``) or on elements (``element_constraint``); removed from the system's
lists (``boundary_conditions``, ...), they are free again.

Material and element data
~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 22 22 56

   * - Symbol
     - Code
     - Meaning
   * - :math:`\mu_r`, :math:`\nu=(\mu_0\mu_r)^{-1}`
     - ``mur``
     - Relative permeability (3x3 tensor) and reluctivity tensor; :math:`\mu_0=4\pi\cdot10^{-7}` H/m.
   * - :math:`\rho`, :math:`\sigma=\rho^{-1}`
     - ``rho``
     - Resistivity [Ohm m] (3x3 tensor) and conductivity tensor.
   * - :math:`\mathbf{M}`
     - ``M``
     - Magnetization [A/m]: :math:`\mathbf{B}=\mu_0\mu_r(\mathbf{H}+\mathbf{M})`.
   * - :math:`t`
     - ``lz``
     - Out-of-plane length of a planar 2D model, or the fraction of the revolution of an axisymmetric one (default 1;
       ``LinearSystem(..., lz=)``).
   * - :math:`L`
     - (derived)
     - Out-of-plane length of a 2D element (``dl`` in the element library): :math:`L=t` (planar), :math:`L=2\pi r\,t` (axisymmetric).
   * - :math:`N, S, R, \mathbf{T}, s`
     - ``turns``, ``cross_section``, ``resistance``, ``T``, ``symmetry`` (material properties)
     - Turns, cross-section, resistance and winding direction of a coil; :math:`s` the ratio between the whole coil and
       the modelled part.
   * - :math:`V_c`
     - ``volume`` (3D), :math:`2\pi\,\mathrm{radius}\,S\,t` (2D)
     - Volume of the whole coil.
   * - :math:`\mathsf{R}`
     - (a property given as a function of the points)
     - Rotation from local to global axes of an anisotropic material whose axes turn (:ref:`theory-element-cs`).

Discretization
~~~~~~~~~~~~~~

* :math:`N_i` scalar Lagrange shape functions, :math:`\mathbf{W}_k` Nedelec (edge) shape functions; :math:`\mathbf{w}`
  the test function of :math:`\mathbf{A}`, :math:`q` that of a scalar field.
* :math:`\mathbf{a}`, :math:`\mathbf{V}` (or :math:`\mathbf{v}`), ... the vectors of DOFs; :math:`\mathbf{u}` all the
  DOFs of the model.
* :math:`\mathbf{K}`, :math:`\mathbf{C}`, :math:`\mathbf{M}` the stiffness, damping and mass matrices, :math:`\mathbf{F}`
  the right-hand side; :math:`K_{AA}`, :math:`C_{AV}`, ... their blocks between the fields.
* :math:`t^n`, :math:`\Delta t`, :math:`\theta` time levels, time step and parameter of the theta method; :math:`k` the
  Newton iteration, :math:`\mathbf{R}` the residual, :math:`\mathbf{J}` the Jacobian (from the context, not the
  current density).
