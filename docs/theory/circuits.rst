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

   \mathrm{VOLT} = R\, i + \mathrm{EMF},
   \qquad
   \mathrm{EMF} = \frac{d\Psi}{dt},
   \qquad
   \Psi = \frac{N}{S}\int_{\Omega_\text{coil}} \mathbf{T}\cdot\mathbf{A}\; d\Omega,

where VOLT is the terminal voltage, :math:`R` the resistance and :math:`\Psi` the flux linked with the winding (the
circulation of :math:`\mathbf{A}` along each turn, averaged over the cross-section, times the number of turns).

Unknowns and weak form
~~~~~~~~~~~~~~~~~~~~~~

The circuit unknowns ``VOLT`` and ``EMF`` are scalar unknowns of the coil's material, one value each per coil
(:doc:`../user_manual/circuits_and_cuts`): their test function is 1 on the coil. With the coefficients of the element
types

.. math::

   n = \frac{N}{S\,R},
   \qquad
   k = \frac{1}{R\, V_c},
   \qquad
   s = \text{symmetry},

where :math:`V_c` is the volume of the **whole** coil (``volume`` in 3D, :math:`2\pi\,\text{radius}\,S\,t` in 2D
axisymmetry, :math:`S\,t` planar) and :math:`s` the ratio between the whole coil and the modelled part (e.g. 12 for a
30 degree sector), the weak form of the coil is (the A-VOLT-EMF formulation of [MAPDLTheory2024]_)

.. math::

   \int_\Omega \nabla\times\mathbf{w}\cdot\nu\nabla\times\mathbf{A}
   - \int_{\Omega_\text{coil}} n\,\mathbf{w}\cdot\mathbf{T}\,(\mathrm{VOLT}-\mathrm{EMF}) = \dots
   \qquad\text{(A)}

.. math::

   \int_{\Omega_\text{coil}} q\, s\,\big(k\,\mathrm{VOLT} - n\,\mathbf{T}\cdot\partial_t\mathbf{A}\big)
   = q_m\,\mathrm{CURR}
   \qquad\text{(VOLT)}

.. math::

   \int_{\Omega_\text{coil}} q\,\big(n\,\mathbf{T}\cdot\partial_t\mathbf{A} - k\,\mathrm{EMF}\big) = 0
   \qquad\text{(EMF)}

with the point load ``CURR`` of the coil on the right-hand side of its VOLT row. With :math:`q=1` on the coil and the
modelled volume :math:`V_c/s`:

* the EMF row gives :math:`\mathrm{EMF} = s\,\frac{N}{S}\int\mathbf{T}\cdot\partial_t\mathbf{A} = d\Psi/dt` of the
  whole coil;
* the VOLT row gives :math:`(\mathrm{VOLT}-\mathrm{EMF})/R = \mathrm{CURR}`: the point load is the coil current
  :math:`i`, and the circuit equation holds;
* in the A row the coupling term is the source current density :math:`n(\mathrm{VOLT}-\mathrm{EMF})\,\mathbf{T} =
  (N/S)\,i\,\mathbf{T}`.

The coil is driven by its **current** (``CURR``, VOLT free) or by its **terminal voltage** (VOLT fixed by
``set_dof_value``, ``CURR`` removed), or it is a branch of a circuit (:ref:`theory-circuits-mna`); the excitation can
change from one step to the next.

Block form
~~~~~~~~~~

With the coil unknowns :math:`(\mathbf{a}, \mathrm{VOLT}, \mathrm{EMF})`:

.. math::

   \begin{bmatrix} K_{AA} & K_{AU} & -K_{AU} \\ 0 & s\,K_{UU} & 0 \\ 0 & 0 & -K_{UU} \end{bmatrix}
   \begin{bmatrix} \mathbf{a} \\ \mathrm{VOLT} \\ \mathrm{EMF} \end{bmatrix}
   +
   \begin{bmatrix} 0 & 0 & 0 \\ s\,K_{AU}^T & 0 & 0 \\ -K_{AU}^T & 0 & 0 \end{bmatrix}
   \begin{bmatrix} \dot{\mathbf{a}} \\ \dot{\mathrm{VOLT}} \\ \dot{\mathrm{EMF}} \end{bmatrix}
   =
   \begin{bmatrix} \mathbf{F}_A \\ \mathrm{CURR} \\ 0 \end{bmatrix},
   \qquad
   (K_{AU})_{i} = -\int n\,\boldsymbol\phi_i\cdot\mathbf{T}\,q,
   \quad
   K_{UU} = \int k\, q\, q.

The coupling is in K in the A rows and in C in the circuit rows: the system is not symmetric. With the time-integrated
unknowns of the time-integrated element types every coupling term multiplies a time derivative, the whole coil block moves
to C and becomes symmetric for :math:`s = 1` (:ref:`theory-timint`).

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
ground) and the currents :math:`i_k` of the branches that need one (coils, voltage sources, inductors), join the
system as one block. Its equations, with the rows of the instances:

* an instance's row (its current equals its point load) gets :math:`-s_k\,i_k`: the instance's current is its branch
  current;
* Kirchhoff's current law at every node but the ground: the currents leaving it (branch currents, resistors
  :math:`G(\phi_a-\phi_b)`, capacitors :math:`C\,d(\phi_a-\phi_b)/dt`) equal the current sources entering;
* Kirchhoff's voltage law of every branch with a current unknown: :math:`\phi_a-\phi_b-\mathrm{VOLT}_k=0` (coil;
  in the form of its own diagonal kernel, C for the time-integrated types), :math:`=U` (voltage source),
  :math:`-L\,di/dt=0` (inductor).

The circuit's stamps go into K and C, its sources into the right-hand side; the scalar unknowns and the circuit are
one dense block of the field split of the linear solver.

.. _theory-circuit-conductor:

Injected currents in 3D conductors
----------------------------------

In 3D every ``SOLID_CONDUCTOR`` has the potential :math:`V` and carries :math:`\mathbf{J}=-\sigma(\partial_t\mathbf{A}+
\nabla V)` with :math:`\nabla\cdot\mathbf{J}=0` (:ref:`theory-3d`). Its weak form, with the point currents :math:`I_k`
of the point load ``AMPS`` (at the selected vertices),

.. math::

   \int_{\Omega_c}\nabla q\cdot\sigma\,(\partial_t\mathbf{A}+\nabla V)\,d\Omega = \sum_k I_k\, q(\mathbf{x}_k),

makes ``AMPS`` a current source at the vertex: :math:`I_k>0` enters the conductor there. A net current through a
conductor is better imposed on its terminal faces: the boundary flux ``J_in`` (a current density, or a total current
spread uniformly: ``set_boundary_flux(..., total=True)``) on one terminal and :math:`V` fixed on the other (a boundary
condition: an equipotential electrode). The potential of a conductor without fixed :math:`V` is defined up to a
constant: fix it at one vertex.

.. _theory-timint:

Time-integrated electric unknowns
---------------------------------

The time-integrated element types replace every electric unknown :math:`U` (the potential :math:`V` of the conductors, the
VOLT and EMF of the coils) by its time integral :math:`u=\int_0^tU\,dt`, so that :math:`U=\partial_tu`. Every term
that couples :math:`\mathbf{A}` with an electric unknown, and every term of the electric rows, then multiplies a time
derivative and moves to C:

.. math::

   \begin{bmatrix} C_{AA} & C_{Au} \\ C_{Au}^T & C_{uu} \end{bmatrix}
   \begin{bmatrix} \dot{\mathbf{a}} \\ \dot{\mathbf{u}} \end{bmatrix}
   + \begin{bmatrix} K_{AA} & 0 \\ 0 & 0 \end{bmatrix}
   \begin{bmatrix} \mathbf{a} \\ \mathbf{u} \end{bmatrix} = \mathbf{F}.

The pair (K, C) is symmetric (for the coils when :math:`s=1`), and so is the matrix :math:`K + C/(\theta\Delta t)` of
every step. For the user:

* Dirichlet values of the electric unknowns are time integrals ([V s], or [Wb] for the EMF of a coil); the point loads
  ``AMPS`` and ``CURR`` are still currents;
* on a **static** step (no C) the electric unknowns have no equation and are fixed to zero: no conduction or coil
  current flows on a static step;
* the solution is the same as with the base type for :math:`\theta=1` (backward Euler); for :math:`\theta<1` the two
  discretizations of the electric terms differ slightly.

Time-integrated domains: ``CIRCUIT_COUPLED_CONDUCTOR`` and ``STRANDED_COIL`` in ``Elem2 / Elem3``,
``SOLID_CONDUCTOR`` and ``STRANDED_COIL`` in ``Elem9 / Elem10`` and ``Elem11`` (:doc:`../user_manual/element_library`).
