Formulations in Python
======================

The formulations of pyTEC3D (:doc:`element_library`) are written with :class:`pytec3d.weakform.WeakForm`, the weak
form builder (``src/pytec3d/formulations/_av.py``, ``_tphi.py``, ``_reduced_phi.py``); the same builder writes a
formulation of one's own - a new one, or a shipped one changed - and the systems take it like a shipped one. A weak
form declares constants, material parameters, element loads, expressions, DOF fields, kernels by form, output fields,
fluxes, point loads and the nonlinear laws it accepts; :meth:`~pytec3d.weakform.WeakForm.element_type` builds and
checks it (unknown symbols, ranks, operands that do not fit the field's space, the laws' coefficients).

A kernel is ``int test . coeff . trial`` (``int test . coeff`` for the right-hand side ``F``) of operands: a field, or
:func:`~pytec3d.weakform.grad`, :func:`~pytec3d.weakform.curl`, :func:`~pytec3d.weakform.div` of one. The forms are
``K`` (stiffness), ``C`` (the first time derivative), ``M`` (the second), ``F`` and the tangents ``K_t``, ``C_t``,
``M_t`` of Newton's method (by default the secant form). Coefficients are NumPy expressions of the symbols.

.. code-block:: python

   from pytec3d.domains import Domain
   from pytec3d.weakform import WeakForm, grad

   es = WeakForm("Electrostatics", geometry="3D", time_order=0, domains=[Domain.NON_CONDUCTING])
   es.constant("eps0", "8.854e-12").parameter("eps_r", default=1.0).expression("eps", "eps0 * eps_r")
   V = es.field("V", "H1")
   es.add("K", test=grad(V), trial=grad(V), coeff="eps")     # int eps grad V . grad v
   es.output("E", "-grad(V)")

   system = LinearSystem(es, order=2)
   system.load_model(model)
   system.fix("V", 1.0, on=5)
   system.fix("V", 0.0, on=3)
   system.step(1.0, Static())

A shipped formulation as a starting point (``weak_form()`` gives a new copy):

.. code-block:: python

   wf = AV(dim=3).weak_form().copy("AVWithAirMass")
   wf.add("K", test="A", trial="A", coeff="1e-9", domains=[Domain.NON_CONDUCTING])
   system = LinearSystem(wf, order=1)

The DOF fields, element loads and output fields are physical fields (:class:`pytec3d.domains.Field`; ``rank=`` for a
field of one's own), the domains those of :class:`pytec3d.domains.Domain`. A copy keeps the laws of the formulation;
``wf.law(BH_CURVE)`` adds one (:mod:`pytec3d.formulations.laws`: a law replaces its coefficients - ``nu`` and the
tangent ``nu_t`` of ``BH_CURVE`` - and reads output fields). Redefining an expression replaces it;
``wf.remove("K_t")`` drops the kernels of a form. Output fields are written as text, ``coefficient @ operand`` sums
(``dt(A)``: a time derivative).
