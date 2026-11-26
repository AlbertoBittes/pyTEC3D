Theory
======

The equations pyTEC3D solves, from Maxwell's equations to the discrete system. Every term of an element type in
:doc:`../user_manual/element_library` (``src/pytec3d/element_library/element_types.json``) is derived here.

**Foundations.**

* :doc:`domains`: the domains (``NON_CONDUCTING`` ... ``CUT_LAYER``), their electric and magnetic character and the
  unknowns each one has in 2D and 3D.
* :doc:`notation`: the symbols, with the names of the fields, properties and loads of the code.
* :doc:`maxwell`: the magneto-quasi-static (eddy-current) approximation, the A, V-A potentials, the gauge and the
  boundary conditions.
* :doc:`constitutive`: reluctivity, conductivity, magnetization and the B-H law, in the element frames.

**Formulations.**

* :doc:`formulation_2d`: Elem0 / Elem1, planar and axisymmetric A-V.
* :doc:`formulation_3d`: Elem6 / Elem7 (nodal A with a Coulomb gauge term) and Elem8 (edge A).
* :doc:`circuits`: stranded coils, 2D conductors with a terminal, injected currents, circuits, and the time-integrated
  variants.
* :doc:`nonlinear`: saturating materials and power laws: residual, tangent, Newton's method.
* :doc:`formulations_potentials`: the scalar potential (Elem13) and T-phi (Elem12, Elem4 / Elem5): cuts, coils as
  fixed T.

**The code.** :doc:`implementation`: kernels, coefficients, spaces and blocks, constraints, time scheme, solvers.

:doc:`references`.

.. toctree::
   :hidden:

   domains
   notation
   maxwell
   constitutive
   formulation_2d
   formulation_3d
   circuits
   nonlinear
   formulations_potentials
   implementation
   references
