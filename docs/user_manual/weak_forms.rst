Formulations of your own
========================

A formulation is data (:class:`~pytec3d.Formulation`, ``src/pytec3d/formulation.py``): its DOF fields, the MFEM
integrators of its forms, their coefficients and its outputs. :class:`~pytec3d.AV`, :class:`~pytec3d.TPhi` and
:class:`~pytec3d.ReducedPhi` set them in their constructors; a formulation of your own derives
:class:`~pytec3d.Formulation`, sets them in ``__init__`` and is given to a system like the shipped ones:

.. code-block:: python

   import mfem.par as mfem
   import numpy as np
   from pytec3d import Domain, DofField, Field, Formulation, Integrator, LinearSystem, Term


   class Electrostatics(Formulation):
       """3D electrostatics: the potential V (H1), -div(eps grad V) = 0."""

       def __init__(self, order: int = 1) -> None:
           super().__init__(order)
           self.time_order, self.geometry, self.axisymmetric = 0, 3, False
           self.domains = [Domain.NON_CONDUCTING]
           self.constants["eps0"] = 8.854e-12
           self.dof_fields = {Field.V: DofField(mfem.H1_FECollection)}
           self.coefficients["eps"] = lambda p: p["eps0"] * np.asarray(p["eps_r"])
           self.integrators = [Integrator("K", mfem.DiffusionIntegrator, Field.V, Field.V, "eps")]
           self.outputs[Field.E] = {None: [Term(-1.0, "grad", Field.V)]}


   model.materials = {1: Material(Domain.NON_CONDUCTING, {"eps_r": 2.0 * np.eye(3)})}
   system = LinearSystem(model, Electrostatics(order=2))
   system.boundary_condition(Field.V, "bottom", 0.0)
   system.boundary_condition(Field.V, "top", 1.0)
   system.step(1.0, static=True)

The attributes
--------------

.. list-table::
   :widths: 25 75

   * - ``order``, ``time_order``
     - the finite element order; 0 static, 1 (the form ``C``), 2 (``M`` and ``C``)
   * - ``geometry``, ``axisymmetric``
     - 2 or 3; 2D axisymmetric: x = r, y the axis, z = -phi
   * - ``domains``
     - the domains it supports (a material of another domain: ModelError)
   * - ``constants``
     - by name (``mu0`` is there)
   * - ``dof_fields``
     - by field, a :class:`~pytec3d.DofField`: the MFEM collection class (None: a scalar, one unknown per material),
       the active components (an H1 field of a vector quantity: ``["z"]``), the domains where it is active, a scalar's
       ``carrier`` (ICUT on T)
   * - ``coefficients``
     - by name, functions of ``p``: the constants, the material's properties, the coil direction ``T``, the points
       ``x``, ``lz`` and the coefficients before it (evaluated in order); constant per material, or with a leading
       axis of points when they read the points or a property given as a function of them
   * - ``integrators``
     - :class:`~pytec3d.Integrator`: the form (``K``, ``C``, ``M``, ``F``), the MFEM integrator class, the test and
       trial fields, the coefficient and its tangent (Newton), the domains, ``transpose``. With a scalar field: a
       linear form integrator (its row or column)
   * - ``body_loads``, ``boundary_fluxes``, ``vertex_loads``
     - by the load's field: the DOF field it loads, and its integrator (body loads) or sign
   * - ``optional``
     - by domain, the properties a material there may omit and their value then
   * - ``outputs``
     - by field, by domain (None: the others), a sum of :class:`~pytec3d.Term`: ``coefficient @ operator(field)``
       (``"value"``, ``"grad"``, ``"curl"``; ``dt=True``: of its rate)

The fields and domains may be the members of :class:`~pytec3d.Field` and :class:`~pytec3d.Domain` or of enums of your
own. A nonlinear law replaces a coefficient ``c`` and its tangent ``c_t`` (:doc:`nonlinear`): give a coefficient a
tangent for it to accept laws. A shipped formulation can be changed in place before the system is built (an
integrator added to ``AV(dim=3).integrators``, a coefficient replaced).
