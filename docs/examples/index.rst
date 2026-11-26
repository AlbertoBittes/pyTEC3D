Examples
========

Complete analyses in ``examples/``, one folder each: the model files (an MFEM data collection: the mesh, the material
of each element as its attribute) and ``macro.py``, the analysis, commented step by step. Run one on a copy, so that
the repository stays unchanged:

.. code-block:: bash

   cp -r examples/coil_2D_avolt ~/run && cd ~/run
   python macro.py                      # or: mpiexec -n 4 python macro.py
   ls output                            # the ParaView collection of the steps

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Example
     - What it shows
   * - :doc:`coil_2D_avolt`
     - 2D axisymmetric A-V: a massive conductor with a terminal driven by its current then by its voltage, a passive
       ring; boundary conditions on a boundary attribute, the scalar unknown of a material, the theta method.

.. toctree::
   :hidden:

   coil_2D_avolt
