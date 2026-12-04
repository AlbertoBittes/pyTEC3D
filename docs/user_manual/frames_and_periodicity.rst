Element frames and periodicity
==============================

Element frames
--------------

``model.set_coordinate_system(cs, on=elements)`` gives elements a frame, before the model is loaded: the vector and
tensor properties of their materials (``mur``, ``rho``, ``M``, the direction ``T`` of a coil) and their element loads
(``Js``) are given in it; a curvilinear frame is evaluated at each element centre. The frames are analysis data, set
again after reading a model (not in the model files). The systems are those of :mod:`pytec3d.coordinate_system`
(Cartesian, cylindrical about z or the x / y axis, spherical); they are to be replaced by orientations of the materials
and a computed coil direction (``docs/roadmap.md``, steps 5 and 6).

.. code-block:: python

   from pytec3d.coordinate_system import YAxisCylindricalCoordinateSystem

   model.set_coordinate_system(YAxisCylindricalCoordinateSystem(), on=model.elements.attribute(23))
   # the coil's T = (0, 1, 0): toroidal everywhere

Selections by position need no coordinate system: predicates with the helpers of :mod:`pytec3d.geometry`
(:doc:`selection`).

Periodic boundaries
-------------------

``model.make_periodic(transform, on=vertices, tolerance=1e-6)`` makes a serial model periodic: each vertex of the set
(the masters, on one side) is identified with the vertex at its image by a :class:`~pytec3d.periodic.Periodic`
transform - ``Periodic.translation(vector)``, or ``Periodic.rotation(angle, axis, origin)`` (radians, right-handed
about the axis). The fields are continuous through the cut (H1 scalar fields; edge fields by their circulations,
scalars that a rotation leaves as they are: a cyclic sector of a 3D A-V model needs no frame and no condition on the
axis). It returns the number of vertices identified.

.. code-block:: python

   import numpy as np
   from pytec3d.geometry import Y, angle
   from pytec3d.periodic import Periodic

   cut = model.vertices.where(lambda p: np.isclose(angle(p, axis=Y), 0.0, atol=1e-5))   # theta = 0
   model.make_periodic(Periodic.rotation(np.deg2rad(30.0), axis=Y), on=cut, tolerance=1e-5)

Before loading, once per model; the sets made before belong to the old mesh. A sector mesh needs at least two elements
around the rotation axis (or none on it); a translation at least three elements across the period. (The earlier
``PeriodicBoundary(model, dx, dy, dz, coordinate_system)`` takes the selected vertices and a shift in a coordinate
system.)
