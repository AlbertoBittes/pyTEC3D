Selections, attributes and sets
===============================

Selections
----------

A :class:`~pytec3d.Selection` is a set of the model's local entities of one kind - ``"elements"``, ``"boundary"``
(boundary elements: faces in 3D, edges in 2D) or ``"vertices"`` - made by ``model.select``. It is a rule on the model:
its mask is evaluated again after the entities of its kind changed (the model distributed, refined, made periodic,
boundary elements generated), so a selection made on the serial model still holds on the distributed one. Nothing is
"current": any number of selections, given to the commands that need them.

.. list-table::
   :widths: 45 55

   * - ``model.select(attribute=a, kind=...)``
     - by attribute: one value, an inclusive range ``(low, high)``, a list or array, or the name of an attribute set
   * - ``model.select(where=predicate, kind=...)``
     - by a vectorized predicate of the positions ``(n, dim) -> bool``: vertex positions, element and boundary
       element vertex averages
   * - ``model.select(nearest=point)``
     - the one vertex (or ``kind``) nearest a point, over all the ranks
   * - ``model.select(kind=...)``
     - all the entities of a kind (default kind: elements; vertices for ``nearest``)
   * - ``a | b``, ``a & b``, ``a - b``, ``~a``
     - union, intersection, difference, complement
   * - ``s.vertices()``
     - the vertices of elements or boundary elements
   * - ``s.elements(all_vertices=True)``, ``s.boundary(...)``
     - the elements / boundary elements whose vertices are all (or any) among the selection's vertices
   * - ``s.mask``, ``s.indices``, ``s.positions``, ``s.attributes``, ``len(s)``, ``s.count()``
     - this rank's mask, indices, positions, attributes and size; the size over the ranks

.. code-block:: python

   coil = model.select(attribute=COIL)
   far = model.select(where=lambda p: np.isclose(np.hypot(p[:, 0], p[:, 2]), 1.0), kind="vertices")
   ground = model.select(nearest=(0.4, 0.4, 0.0))
   interior = model.select(attribute=RING).vertices() - surface.vertices()

Attributes, boundary elements and attribute sets
------------------------------------------------

The setup of the serial model, saved with the mesh (``model.write``):

* ``model.set_attribute(selection, value)``: elements get a material, boundary elements a boundary attribute (one value,
  or one per entity);
* ``model.generate_boundary(attribute, elements, other=None)``: boundary elements on the faces of exactly one of the
  selected elements, oriented outward - all of them, ``other="exterior"``, ``"interior"``, or the faces facing elements
  of the given attributes. Interior boundary elements are allowed (interfaces, the surface of a conductor in the air);
  returns the boundary elements of the attribute;
* ``model.generate_boundary(attribute, vertices, outward_from=elements)``: boundary elements on the faces whose vertices
  are all selected, oriented outward from the given elements - a surface picked by its vertices (a coil's cut);
* ``model.add_set(name, on, boundary=False)``: a named attribute set (``boundary=True``: of boundary attributes) - of
  the attributes of a selection's entities, or of a list of attributes; ``model.sets(boundary)`` lists them.

.. code-block:: python

   surface = model.generate_boundary(40, model.select(attribute=RING), other=AIR)   # the ring's faces on the air
   model.add_set("surface", [40], boundary=True)
   model.set_attribute(far.boundary(), FAR)        # the boundary elements whose vertices are all far
   model.add_set("far", [FAR], boundary=True)
   model.add_set("conductors", [RING, PLATE])

Boundary conditions, fluxes and body loads act on whole attributes, by the name of an attribute set
(:doc:`conditions_and_loads`): the setup gives every surface and region of the analysis its attribute and its set.
Generating boundary elements needs the serial, conforming mesh: do it before the system is built.
