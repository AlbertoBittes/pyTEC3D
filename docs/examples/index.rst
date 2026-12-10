Examples
========

Complete analyses in ``examples/``, one folder each: the mesh (an MFEM ``.mesh``: the material of each element as its
attribute, the boundary elements and attribute sets) and ``macro.py``, the analysis, commented step by step. Run one on a copy, so that
the repository stays unchanged:

.. code-block:: bash

   cp -r examples/coil_2D_avolt ~/run && cd ~/run
   python macro.py                      # or: mpiexec -n 4 python macro.py
   ls output                            # the ParaView collection of the steps

The meshes were converted from the VTU models of pyTEC3D 0.5.

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Example
     - What it shows
   * - :doc:`coil_2D_avolt`
     - 2D axisymmetric A-V: a massive conductor with a terminal (CIRCUIT_COUPLED_CONDUCTOR, its voltage V one unknown) driven by its current then by its voltage, a passive ring; boundary conditions on attribute sets, backward Euler.
   * - :doc:`coil_2D_avolt_timint`
     - The same with the time-integrated terminal voltage (``AV(..., time_integrated=True)``).
   * - :doc:`coil_2D_avoltemf`
     - A stranded coil in a circuit: a supply driving its current then its voltage; its EMF from ``integrate``, ``circuit.values``.
   * - :doc:`coil_2D_harmonic`
     - The same coil at a sinusoidal steady state: ``system.harmonic`` over a frequency sweep, phasors, its impedance.
   * - :doc:`coil_2D_avoltemf_ferr`
     - With a saturating iron frame: a material given to a selection (``set_attribute``), a B-H law (``NonlinearLaw`` with a ``Curve``), ``NonlinearSystem``.
   * - :doc:`coil_3D_avoltemf`
     - 3D on a 30 degree cyclic sector, edge A (``AV(dim=3)``): ``make_periodic`` (rotation), the coil's cut and its current direction solved from its shape, tangential conditions without gauge, a grounded floating potential.
   * - :doc:`coil_3D_avoltemf_timint`
     - The same with time-integrated electric unknowns.
   * - :doc:`coil_3D_avoltemf_ferr`
     - With a toroidal iron frame and Newton's method.
   * - :doc:`ring_3D_tphi`
     - T-phi: a ring in a field switched on, its cut layer (``CutLayer``, ICUT), the T-phi gauges, a function of the point and time on the boundary.
   * - :doc:`rings_3D_tphi`
     - Two rings with cut layers in series and in parallel, driven by a loop voltage (``VLTG``); the DC energy balance.
   * - :doc:`wire_2D_tphi`
     - 2D T-phi: the AC loss of a superconducting wire with a transport current (a cut strip, ICUT and the box potential as functions of time, a power law) against Norris.
   * - :doc:`bulk_2D_tphi_axisym`
     - 2D axisymmetric T-phi: field cooling of a superconducting bulk (a field-dependent power law E(J, B)), a static step, flux creep.
   * - :doc:`coil_core_3D_tphi`
     - T-phi: a solenoid as T fixed on its edges (``element_constraint`` with a function), eddy currents in a core.
   * - :doc:`core_3D_phi`
     - Magnetostatics with the reduced scalar potential and the source field in the system (``ReducedPhi``): a coil (Js on an attribute set) on a closed saturating iron frame.

.. toctree::
   :hidden:

   coil_2D_avolt
   coil_2D_avolt_timint
   coil_2D_avoltemf
   coil_2D_harmonic
   coil_2D_avoltemf_ferr
   coil_3D_avoltemf
   coil_3D_avoltemf_timint
   coil_3D_avoltemf_ferr
   ring_3D_tphi
   rings_3D_tphi
   wire_2D_tphi
   bulk_2D_tphi_axisym
   coil_core_3D_tphi
   core_3D_phi
