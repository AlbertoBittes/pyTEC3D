pyTEC3D Documentation
=====================

pyTEC3D (python Tokamak Eddy-currents Code 3D) is a finite-element code for low-frequency (eddy-current)
electromagnetic analyses, written for the simulation of plasma equilibria, plasma evolutions and disruptions and of
their effects on the conducting structures of a tokamak. It is a Python package on `MFEM <https://mfem.org>`_ through
PyMFEM: the model, the formulations, the analysis and the post-processing are Python; the finite elements and the
parallel linear algebra (hypre, MUMPS, MPI) are MFEM's.

* Install the code with :doc:`installation` (conda packages on Linux; Windows through WSL2).
* The :doc:`user_manual/index` describes the steps of an analysis: the model, selections and attributes, boundary
  conditions and loads, circuits, the solver and its outputs, the model in ParaView.
* The equations behind the formulations are in :doc:`theory/index`; complete annotated analyses are in
  :doc:`examples/index`; the Python reference is in :doc:`python_api`.

.. toctree::
   :maxdepth: 2
   :caption: Contents

   installation
   user_manual/index
   theory/index
   examples/index
   python_api
