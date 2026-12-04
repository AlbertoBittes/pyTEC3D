Sets of entities, attributes and sets
=====================================

:mod:`pytec3d.entities`: a set of mesh entities is a value, an :class:`~pytec3d.entities.Entities`, made by queries,
combined with operators and passed to the commands that act on it (``on=``). Nothing is "current": a command acts on
the set it is given, so the order of the lines of a script does not matter beyond the data they produce.

Three kinds of entities:

* ``model.elements``: the elements - each has an attribute, its material;
* ``model.boundary``: the boundary elements - faces in 3D, edges in 2D, on the exterior or on interior faces - each has
  a boundary attribute;
* ``model.vertices``: the vertices, for geometric logic, grounding and periodicity.

The system gives the same sets of its loaded model (``system.elements``, ...).

Queries, operators, conversions
-------------------------------

.. list-table::
   :widths: 40 60

   * - ``s.attribute(value)``
     - the entities with an attribute: one value, an inclusive range ``(low, high)``, or a list
   * - ``s.in_set(name)``
     - the entities whose attribute is in a named attribute set
   * - ``s.where(predicate)``
     - by a vectorized predicate of the positions, ``(n, dim) -> bool``: element and boundary element centroids, vertex
       positions
   * - ``s.nearest(point)``, ``s.lowest()``
     - one entity over all the ranks: the nearest a point; the lowest position (x, then y, then z) - the same on any
       number of ranks (grounding)
   * - ``a | b``, ``a & b``, ``a - b``, ``a ^ b``, ``~a``
     - union, intersection, difference, symmetric difference, complement (sets of one kind and one mesh)
   * - ``s.vertices()``
     - the vertices of elements or boundary elements
   * - ``v.elements(all_vertices=True)``, ``v.boundary(...)``
     - the elements / boundary elements whose vertices are all (or any) in a vertex set
   * - ``len(s)``, ``s.count()``, ``s.indices``, ``s.mask``, ``s.positions``, ``s.attributes``
     - this rank's size, the size over the ranks, the local indices, the (read-only) mask, the positions, the
       attributes

Positions are plain NumPy arrays; :mod:`pytec3d.geometry` has the helpers for predicates and functions of position:
``radius``, ``angle`` (radians), ``axial``, ``radial``, ``azimuthal``, ``distance``, ``rotation``, and the axes ``X``,
``Y``, ``Z``.

.. code-block:: python

   import numpy as np
   from pytec3d.geometry import Y, angle, radius

   coil = model.elements.attribute(23)
   cut = model.vertices.where(lambda p: np.isclose(angle(p, axis=Y), 0.0, atol=1e-5))
   far = model.vertices.where(lambda p: np.isclose(radius(p, axis=Y), 1.0, atol=1e-5)
                              | np.isclose(np.abs(p[:, 1]), 1.0, atol=1e-5))
   ground = model.elements.attribute(24).vertices().lowest()

A set belongs to the mesh it was made on: once the model is made periodic or loaded (distributed: each rank holds its
own entities), make it again from the model or the system. Conversions, ``count``, ``nearest`` and ``lowest`` are
collective on a loaded model.

Attributes, boundary elements and sets
--------------------------------------

The persistent results of a setup, saved with the mesh, made on the serial model before it is loaded:

* ``model.set_attribute(value, on=s)``: elements get a material, boundary elements a boundary attribute (one value, or
  one per entity);
* ``model.generate_boundary(attribute, around=elements, other=None)``: boundary elements on the faces around a set of
  elements - all of them, ``"exterior"``, ``"interior"``, or those facing elements of the given attributes
  (``other=1``: the faces on the air). Interior boundary elements are allowed: interfaces, the surface of a conductor
  inside the air. Returns the boundary elements generated (an Entities);
* ``model.generate_boundary(attribute, on=vertices, outward_from=...)``: boundary elements on the faces whose vertices
  are all in a vertex set, oriented away from the elements of ``outward_from`` - a surface picked by its vertices;
* ``model.add_set(name, on=s)`` a named attribute set (or boundary attribute set) of the attributes of a set, or of a
  list of materials; ``model.add_boundary_set(name, attributes)``, ``model.sets(boundary=False)``,
  ``model.remove_set(name)``.

.. code-block:: python

   surface = model.generate_boundary(10, around=model.elements.attribute(2), other=1)   # the coil's faces on the air
   model.add_set("coil surface", on=surface)
   box = model.generate_boundary(1, around=model.elements, other="exterior")
   model.set_attribute(2, on=box.where(lambda p: np.isclose(p[:, 2], 0.0)))           # its face z = 0: attribute 2

Boundary conditions and fluxes hold on whole boundary attributes (:doc:`conditions_and_loads`): the setup gives every
surface of the analysis its attribute.

The functions of pytec3d.selection
----------------------------------

:mod:`pytec3d.selection` keeps the earlier select-then-act functions (``select_attribute``, ``nsle``, ``bsln``, ...,
``set_boundary_condition(m, ...)`` on the current selection with the modes ``"s"``, ``"a"``, ``"r"``, ``"u"``): the
methods above are built on them, and the benchmark macros still use them. New scripts use the sets.
