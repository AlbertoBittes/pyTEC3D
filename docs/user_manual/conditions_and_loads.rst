Boundary conditions, fluxes, loads and DOF values
=================================================

The analysis data, set on the loaded model (or its system). It may change between the steps, and is not saved with the
model. Later settings replace earlier ones; ``None`` removes a setting.

Boundary conditions
-------------------

``set_boundary_condition(m, field, value, boundary, component)`` fixes a field on boundary attributes (a set name, an
attribute, or a list), with MFEM's essential DOFs at any order:

* an H1 field takes its value (a scalar field, or a component: ``component=``, or ``"A_z"``);
* an edge (ND) field its tangential trace (``A x n``, ``n x T``), an RT field its normal trace;
* the value is a number, or a vectorized function of the coordinates ``(n, dim) -> values``.

.. code-block:: python

   sel.set_boundary_condition(system, "A", 0.0, boundary="box")
   sel.set_boundary_condition(system, "PHI", lambda p: -h0 * p[:, 2], boundary=[1, 2])

Natural boundary fluxes
-----------------------

``set_boundary_flux(m, flux, value, boundary, total=False)`` loads the right-hand side with a flux of the formulation
(:doc:`element_library`, *boundary fluxes*): ``J_in``, a current density entering a conductor (``total=True``: a total
current spread over the attributes); ``B_in``, a flux density entering through PHI; ``K_s``, a surface current density.
It holds on interior boundary elements too.

Element loads
-------------

``set_load(m, name, value, component)`` sets an element load of the formulation (``Js``) or an element array on the
selected elements: one value, or one per selected element in increasing order. Loads are given in the element frames.

.. code-block:: python

   sel.select_attribute(system, 3)
   sel.set_load(system, "Js", ni * j_unit)        # one vector per element of the coil

Point loads
-----------

``set_point_load(m, name, value, material)`` puts a load on DOFs (the element library's *point loads*):

* at an instance of scalar DOFs (``material=``): ``CURR``, the current of a stranded coil; ``AMPS``, the current of a 2D
  circuit-coupled conductor; ``VLTG``, the voltage around a cut;
* at the selected vertices of an H1 field (``AMPS`` into ``V`` of a 3D conductor).

DOF values
----------

``set_dof_value(m, field, value, material, location, component)`` fixes DOFs by value; they win over the boundary
conditions:

* ``location=None`` with ``material=``: a scalar DOF of an instance - a coil's ``VOLT``, a cut's ``ICUT``;
* ``location="vertex"``: the vertex DOFs of the selected vertices of an H1 field - a gauge (``V = 0`` at one vertex,
  ``PHI = 0`` inside a conductor), one value or one per selected vertex;
* ``location="elem"``: every DOF of the selected elements (their edges and faces too) of any field - a number, a
  function of the coordinates projected on the field's space, or a grid function of that space. ``T = 0`` in the
  conductors of a static step, freed (``None``) for the transient ones; a coil as T fixed on its edges.

.. code-block:: python

   sel.set_point_load(system, "CURR", 100.0, material=23)      # current driven
   sel.set_dof_value(system, "VOLT", None, material=23)
   ...
   sel.set_point_load(system, "CURR", None, material=23)       # voltage driven
   sel.set_dof_value(system, "VOLT", 1e4, material=23)

Prefer boundary conditions on attributes to DOF values: they hold at any order.
