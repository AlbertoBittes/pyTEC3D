Selections, attributes and sets
===============================

:mod:`pytec3d.selection` selects mesh entities in the style of the APDL selection commands. A selection is a mask per
*location*, kept on the model (working state, not saved):

* ``"elem"``: the elements - each has an attribute, its material;
* ``"boundary"``: the boundary elements - faces in 3D, edges in 2D, on the exterior or on interior faces - each has a
  boundary attribute;
* ``"vertex"``: the vertices, for geometric logic and for DOF values at vertices.

Selecting
---------

Every selecting function takes a ``mode``: ``"s"`` replace (default), ``"a"`` add, ``"r"`` reselect within the
selection, ``"u"`` remove from it. Values are one value, an inclusive range ``(low, high)``, or a list of values.

.. list-table::
   :widths: 40 60

   * - ``select_attribute(m, value, mode, location)``
     - by material / boundary attribute
   * - ``select_attribute_set(m, name, mode, location)``
     - by a named attribute set
   * - ``select_position(m, axis, value, mode, coordinate_system, location)``
     - by position (centroids of elements and boundary elements, vertex positions), in any coordinate system
   * - ``select_where(m, predicate, mode, location)``
     - by a vectorized predicate of the positions, ``(n, dim) -> bool``
   * - ``select_mask(m, mask, mode, location)``
     - by a boolean mask of the local entities
   * - ``select_all``, ``unselect_all``, ``invert``
     -
   * - ``nsle``, ``nslb``
     - the vertices of the selected elements / boundary elements
   * - ``esln``, ``bsln``
     - the elements / boundary elements whose vertices are all (or any) selected
   * - ``selected``, ``selection_mask``, ``positions``
     - the selected local indices, the mask, the positions

The functions take the model or its solver, and work on the serial and on the loaded model (each rank selects among its
own entities; collective).

Attributes, boundary elements and sets
--------------------------------------

The persistent results of a setup, saved with the mesh, made on the serial model before it is loaded:

* ``set_attribute(m, value, location)``: the selected elements get a material, the selected boundary elements a
  boundary attribute;
* ``generate_boundary(m, attribute, other)``: boundary elements on the faces around the selected elements - all of them,
  ``"exterior"``, ``"interior"``, or those facing elements of the given attributes (``other=1``: the faces on the air).
  Interior boundary elements are allowed: interfaces, the surface of a conductor inside the air;
* ``generate_boundary(m, attribute, location="vertex", outward_from=...)``: boundary elements on the faces whose
  vertices are all selected, oriented away from the elements of ``outward_from`` - a surface picked by its vertices;
* ``set_attribute_set(m, name, attributes, location)``: a named set of attributes (default: those of the selection);
  ``attribute_sets``, ``delete_attribute_set``.

.. code-block:: python

   sel.select_attribute(model, 2)                          # the coil
   sel.generate_boundary(model, 10, other=1)               # its faces on the air
   sel.set_attribute_set(model, "coil surface", location="boundary")
   sel.select_all(model)
   sel.generate_boundary(model, 1, other="exterior")       # the box
   sel.select_position(model, 2, (-1e-9, 1e-9), mode="r", location="boundary")
   sel.set_attribute(model, 2, location="boundary")        # its face z = 0: attribute 2

Boundary conditions and fluxes hold on boundary attributes (:doc:`conditions_and_loads`): the setup gives every surface
of the analysis its attribute.
