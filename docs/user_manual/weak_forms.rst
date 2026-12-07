Formulations in Python
======================

The formulations of the library are JSON definitions (:doc:`element_library`). :class:`pytec3d.weakform.WeakForm`
writes one in Python instead - a new formulation, or a library type changed - and the systems take the result like a
library type. The definition is the same as the JSON one (constants, parameters, element loads, expressions, DOF
fields, kernels by form, output fields, fluxes, point loads), checked the same way when it is parsed.

A kernel is ``int test . coeff . trial`` (``int test . coeff`` for the right-hand side ``F``) of operands: a field, or
:func:`~pytec3d.weakform.grad`, :func:`~pytec3d.weakform.curl`, :func:`~pytec3d.weakform.div` of one. The forms are
``K`` (stiffness), ``C`` (the first time derivative), ``M`` (the second), ``F`` and the tangents ``K_t``, ``C_t``,
``M_t`` of Newton's method (by default the secant form). Coefficients are NumPy expressions of the symbols.

.. code-block:: python

   from pytec3d.weakform import WeakForm, grad

   es = WeakForm("Electrostatics", geometry="3D", time_order=0, domains=["NON_CONDUCTING"])
   es.constant("eps0", "8.854e-12").parameter("eps_r", default=1.0).expression("eps", "eps0 * eps_r")
   V = es.field("V", "H1")
   es.add("K", test=grad(V), trial=grad(V), coeff="eps")     # int eps grad V . grad v
   es.output("E", "-grad(V)")

   system = LinearSystem(es.element_type(), order=2)
   system.load_model(model)
   system.fix("V", 1.0, on=5)
   system.fix("V", 0.0, on=3)
   system.step(1.0, Static())

A library type as a starting point:

.. code-block:: python

   wf = WeakForm.from_library("Elem8", name="AVWithAirMass")
   wf.add("K", test="A", trial="A", coeff="1e-9", domains=["NON_CONDUCTING"])
   system = LinearSystem(wf.element_type(), order=1)

``wf.definition()`` is the JSON entry, to add the formulation to the library once it has settled. The DOF fields and
output fields are physical fields of ``fields.json``; the nonlinear laws bound by name to library types do not attach
to a new formulation (the laws without an ``element_types`` list do).
