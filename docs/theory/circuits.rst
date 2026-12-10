Circuits and Conductors
=======================

The domains that carry a net current through terminals: stranded coils with their circuit equation, conductors with a
terminal in 2D, currents injected into 3D conductors, and the time-integrated variants of their unknowns. The treatment
of stranded and massive conductors follows the standard potential formulations of the literature [Meunier2008]_.

.. _theory-stranded-coil:

Stranded coils
--------------

A **stranded coil** (``STRANDED_COIL``) is a winding of :math:`N` thin insulated turns of total cross-section
:math:`S`, wound along the unit direction :math:`\mathbf{T}` and fed through its two terminals. No eddy currents flow
inside the winding and the current density is uniform over its cross-section,

.. math::

   \mathbf{J} = \frac{N}{S}\, i\, \mathbf{T},

with :math:`i` the current of one turn. The current follows from the **circuit equation** of the coil,

.. math::

   U = R\, i + \mathrm{EMF},
   \qquad
   \mathrm{EMF} = \frac{d\Psi}{dt},
   \qquad
   \Psi = s\,\frac{N}{S}\int_{\Omega_\text{coil}} \mathbf{T}\cdot\mathbf{A}\; d\Omega,

where :math:`U` is the terminal voltage, :math:`R` the resistance and :math:`\Psi` the flux linked with the winding
(the circulation of :math:`\mathbf{A}` along each turn, averaged over the cross-section, times the number of turns; the
integral over the modelled part, times the symmetry :math:`s`).

Unknown and weak form
~~~~~~~~~~~~~~~~~~~~~

The coil has **one** unknown, its current ``ICOIL`` (:math:`i`), a scalar unknown of the coil's material
(:doc:`../user_manual/circuits_and_cuts`): its test function :math:`q` is 1 on the coil. With the coefficients of the
formulations

.. math::

   n = \frac{N}{S},
   \qquad
   r = \frac{s\,R}{V_c},
   \qquad
   s = \text{symmetry},

where :math:`V_c` is the volume of the **whole** coil (``volume`` in 3D, :math:`2\pi\,\text{radius}\,S\,t` in 2D
axisymmetry, :math:`S\,t` planar) and :math:`s` the ratio between the whole coil and the modelled part (e.g. 12 for a
30 degree sector), the weak form of the coil is (the A-VOLT-EMF formulation of [MAPDLTheory2024]_ with VOLT and EMF
eliminated: one unknown, the current)

.. math::

   \int_\Omega \nabla\times\mathbf{w}\cdot\nu\nabla\times\mathbf{A}
   - \int_{\Omega_\text{coil}} n\,\mathbf{w}\cdot\mathbf{T}\;i = \dots
   \qquad\text{(A)}

.. math::

   -\int_{\Omega_\text{coil}} q\,\big(s\,n\,\mathbf{T}\cdot\partial_t\mathbf{A} + r\,i\big) = -U
   \qquad\text{(ICOIL)}

with the point load ``U`` of the coil (sign -1) on the right-hand side of its row. With :math:`q=1` on the coil and
the modelled volume :math:`V_c/s`, the ICOIL row is :math:`\mathrm{EMF} + R\,i = U`, the circuit equation of the whole
coil, and the coupling term of the A row is the source current density :math:`(N/S)\,i\,\mathbf{T}`.

The coil is driven by its **current** (``ICOIL`` fixed: ``system.boundary_condition(Field.ICOIL, model.select(attribute=coil), i)``, the row
eliminated), by its **terminal voltage** (the point load ``U``), or it is a branch of a circuit
(:ref:`theory-circuits-mna`) - a switchable source on its terminals drives either; the excitation can change from one
step to the next. The flux linkage and the EMF are outputs: the element fields ``psi_density`` :math:`=s\,n\,
\mathbf{T}\cdot\mathbf{A}` and ``emf_density`` :math:`=s\,n\,\mathbf{T}\cdot\partial_t\mathbf{A}`, whose integrals
over the coil are :math:`\Psi` and EMF (``system.integrate(Field.EMF_DENSITY, coil)``; in a circuit, ``circuit.values``).

Block form
~~~~~~~~~~

With the coil unknowns :math:`(\mathbf{a}, i)`:

.. math::

   \begin{bmatrix} K_{AA} & K_{AI} \\ 0 & -R \end{bmatrix}
   \begin{bmatrix} \mathbf{a} \\ i \end{bmatrix}
   +
   \begin{bmatrix} C_{AA} & 0 \\ s\,K_{AI}^T & 0 \end{bmatrix}
   \begin{bmatrix} \dot{\mathbf{a}} \\ \dot{i} \end{bmatrix}
   =
   \begin{bmatrix} \mathbf{F}_A \\ -U \end{bmatrix},
   \qquad
   (K_{AI})_{j} = -\int n\,\boldsymbol\phi_j\cdot\mathbf{T}.

The coupling is in K in the A rows and in C in the coil row: the system is not symmetric. In the time-integrated
formulations the unknown is the time integral of the current (the charge through the coil), every coupling term
multiplies a time derivative, the whole coil block moves to C and becomes symmetric for :math:`s = 1`
(:ref:`theory-timint`).

.. _theory-solid-2d:

Conductors with a terminal in 2D
--------------------------------

In 2D the current of a massive conductor flows out of plane. A ``SOLID_CONDUCTOR`` has no applied voltage along that
direction: :math:`J_z=-\sigma\,\partial_tA_z`, the current induced in a closed ring. A
``CIRCUIT_COUPLED_CONDUCTOR`` adds a **terminal**: the voltage :math:`V` across its out-of-plane length, with
:math:`J_z=\sigma(V/L-\partial_tA_z)` (:ref:`theory-2d`). Coupled over the cross-section (one :math:`V` per
conductor), its equation is

.. math::

   \int_S J_z\, dS = \mathrm{AMPS}:

the total current through the cross-section equals the point load of the conductor. Three ways of driving it:

* **current driven**: ``AMPS``, :math:`V` free; :math:`V` is the voltage the source must supply;
* **voltage driven**: :math:`V` fixed, ``AMPS`` removed; the current is computed;
* **shorted**: :math:`V = 0`; only induced currents flow, as in a solid conductor.

Conductors and coils in series or in parallel, with sources and lumped elements, are the branches of a circuit
(:ref:`theory-circuits-mna`).

.. _theory-circuits-mna:

Circuits
--------

A :class:`~pytec3d.circuit.Circuit` connects the instances (coils, 2D conductors) with resistors, inductors,
capacitors and sources by modified nodal analysis: its unknowns, the node potentials :math:`\phi_a` (node 0 the
ground) and the currents :math:`i_k` of the branches that need one (2D conductors, sources, inductors), join the
system as one block. Its equations, with the rows of the instances:

* a coil (its unknown, ``ICOIL``, a current) is a branch whose current is its own unknown: it enters Kirchhoff's
  current law (in the form of its own diagonal kernel, C for the time-integrated types), and its row (its voltage
  equation) gets :math:`-(\phi_a-\phi_b)` for the terminal voltage;
* a 2D conductor (its unknown, ``V``, a voltage) gets a branch current :math:`i_k`: its row (its current equals its
  point load) gets :math:`-s_k\,i_k`;
* Kirchhoff's current law at every node but the ground: the currents leaving it (branch currents, resistors
  :math:`G(\phi_a-\phi_b)`, capacitors :math:`C\,d(\phi_a-\phi_b)/dt`) equal the current sources entering;
* Kirchhoff's voltage law of every branch with a current unknown: :math:`\phi_a-\phi_b-V_k=0` (2D conductor; in
  the form of its own diagonal kernel), :math:`=U` (source in voltage mode), :math:`-L\,di/dt=0` (inductor);
* a **source** switches between the steps: in voltage mode its row is the KVL above, in current mode its current is
  fixed (an essential unknown, the row eliminated). Its current is the one it delivers: out of node a into the
  circuit.

The circuit's stamps go into K and C, its sources into the right-hand side; the scalar unknowns and the circuit are
one dense block of the field split of the linear system.

.. _theory-circuit-conductor:

Injected currents in 3D conductors
----------------------------------

In 3D every ``SOLID_CONDUCTOR`` has the potential :math:`V` and carries :math:`\mathbf{J}=-\sigma(\partial_t\mathbf{A}+
\nabla V)` with :math:`\nabla\cdot\mathbf{J}=0` (:ref:`theory-3d`). Its weak form, with the point currents :math:`I_k`
of the point load ``AMPS`` (at the selected vertices),

.. math::

   \int_{\Omega_c}\nabla q\cdot\sigma\,(\partial_t\mathbf{A}+\nabla V)\,d\Omega = \sum_k I_k\, q(\mathbf{x}_k),

makes ``AMPS`` a current source at the vertex: :math:`I_k>0` enters the conductor there. A net current through a
conductor is better imposed on its terminal faces: the boundary flux ``J_in`` (a current density: a total current divided by the terminal's
area) on one terminal and :math:`V` fixed on the other (a boundary
condition: an equipotential electrode). The potential of a conductor without fixed :math:`V` is defined up to a
constant: fix it at one vertex.

.. _theory-timint:

Time-integrated electric unknowns
---------------------------------

The time-integrated formulations replace every electric unknown :math:`U` (the potential :math:`V` of the conductors, the
current ICOIL of the coils) by its time integral :math:`u=\int_0^tU\,dt`, so that :math:`U=\partial_tu`. Every term
that couples :math:`\mathbf{A}` with an electric unknown, and every term of the electric rows, then multiplies a time
derivative and moves to C:

.. math::

   \begin{bmatrix} C_{AA} & C_{Au} \\ C_{Au}^T & C_{uu} \end{bmatrix}
   \begin{bmatrix} \dot{\mathbf{a}} \\ \dot{\mathbf{u}} \end{bmatrix}
   + \begin{bmatrix} K_{AA} & 0 \\ 0 & 0 \end{bmatrix}
   \begin{bmatrix} \mathbf{a} \\ \mathbf{u} \end{bmatrix} = \mathbf{F}.

The pair (K, C) is symmetric (for the coils when :math:`s=1`), and so is the matrix :math:`K + C/(\theta\Delta t)` of
every step. For the user:

* Dirichlet values of the electric unknowns are time integrals ([V s], or [A s] for the ICOIL of a coil); the point
  loads ``AMPS`` (a current) and ``U`` (a voltage) and the circuit's sources keep their units;
* on a **static** step (no C) the electric unknowns have no equation and are fixed to zero: no conduction or coil
  current flows on a static step;
* the solution is the same as with the base type for :math:`\theta=1` (backward Euler); for :math:`\theta<1` the two
  discretizations of the electric terms differ slightly.

Time-integrated domains: ``CIRCUIT_COUPLED_CONDUCTOR`` and ``STRANDED_COIL`` in ``AV(dim=2, time_integrated=True)`` / ``AV(dim=2, axisymmetric=True, time_integrated=True)``,
``SOLID_CONDUCTOR`` and ``STRANDED_COIL`` in ``AV(dim=3, time_integrated=True)`` (:doc:`../user_manual/element_library`).
