Examples
========

Complete analyses in ``examples/``, one folder each: the model files (an MFEM data collection: the mesh, the material
of each element as its attribute) and ``macro.py``, the analysis, commented step by step. Run one on a copy, so that
the repository stays unchanged:

.. code-block:: bash

   cp -r examples/coil_2D_avolt ~/run && cd ~/run
   python macro.py                      # or: mpiexec -n 4 python macro.py
   ls output                            # the ParaView collection of the steps

The model files were converted from the VTU models of pyTEC3D 0.5 (``tools/convert_examples.py``).

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Example
     - What it shows
   * - :doc:`coil_2D_avolt`
     - 2D axisymmetric A-V: a massive conductor with a terminal driven by its current then by its voltage, a passive ring; boundary conditions on a boundary attribute, the scalar unknown of a material, the theta method.
   * - :doc:`coil_2D_avolt_timint`
     - The same with the time-integrated terminal voltage (``AV(..., time_integrated=True)``).
   * - :doc:`coil_2D_avoltemf`
     - A stranded coil in a circuit: a supply driving its current then its voltage, System.coil (I, U = R I + EMF).
   * - :doc:`coil_2D_harmonic`
     - The same coil at a sinusoidal steady state: time-harmonic solves over a frequency sweep, phasors, its impedance.
   * - :doc:`coil_2D_avoltemf_ferr`
     - With a saturating iron frame: a material given to a selection, a B-H curve, Newton's method.
   * - :doc:`coil_3D_avoltemf`
     - 3D on a 30 degree cyclic sector, edge (Nedelec) A (``AV(dim=3)``): a rotationally periodic mesh, element frames, tangential conditions without gauge, grounding.
   * - :doc:`coil_3D_avoltemf_timint`
     - The same with time-integrated electric unknowns.
   * - :doc:`coil_3D_avoltemf_ferr`
     - With a toroidal iron frame and Newton's method.
   * - :doc:`ring_3D_tphi`
     - T-phi: a ring in a field switched on, its cut (set_cut, ICUT), the T-phi gauges, a function on the boundary.
   * - :doc:`rings_3D_tphi`
     - Two rings with cuts in series and in parallel, driven by a voltage (VLTG); the DC energy balance.
   * - :doc:`wire_2D_tphi`
     - 2D T-phi: the AC loss of a superconducting wire with a transport current (ICUT and the box potential as time histories, march, power law) against Norris.
   * - :doc:`bulk_2D_tphi_axisym`
     - 2D axisymmetric T-phi: field cooling of a superconducting bulk (power_law_b), a static step, a probe, flux creep.
   * - :doc:`coil_core_3D_tphi`
     - T-phi: a solenoid as T fixed on its edges (DOF values from a function), eddy currents in a core.
   * - :doc:`core_3D_phi`
     - Magnetostatics with a scalar potential and the source field in the system: a coil on a closed saturating iron frame.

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
