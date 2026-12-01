Coordinate systems and periodicity
==================================

Coordinate systems
------------------

:mod:`pytec3d.coordinate_system`: Cartesian, cylindrical (about z, or the x / y axis:
``YAxisCylindricalCoordinateSystem``) and spherical systems, placed anywhere (an origin, a rotation by APDL angles,
two points or a matrix); angles in degrees. They serve two purposes:

* **selections by position**: ``select_position(m, axis, value, coordinate_system=cyl)`` - axis 0, 1, 2 the local
  coordinates (r, theta, z of a cylindrical system);
* **element frames**: ``set_coordinate_system(model, cs)`` gives the selected elements a frame, before the model is
  loaded. The vector and tensor properties of their materials (``mur``, ``rho``, ``M``, the direction ``T`` of a
  coil) and their element loads (``Js``) are given in it; a curvilinear frame is evaluated at each element centre. The
  frames are analysis data, set again after reading a model (not in the model files).

.. code-block:: python

   from pytec3d.coordinate_system import YAxisCylindricalCoordinateSystem

   cyl = YAxisCylindricalCoordinateSystem()
   sel.select_attribute(model, 23)
   sel.set_coordinate_system(model, cyl)        # the coil's T = (0, 1, 0): toroidal everywhere

Periodic boundaries
-------------------

``PeriodicBoundary(model, dx, dy, dz, coordinate_system, tolerance)`` (:mod:`pytec3d.periodic`) makes a serial model
periodic: the selected vertices are identified with their images, shifted by (dx, dy, dz) in the coordinate system - a
translation, or a rotation with a cylindrical system (dy in degrees). The fields are continuous through the cut (H1
fields; edge fields by their circulations; H1 vector fields under a rotation need an axisymmetric formulation, their
components cylindrical: ``LinearSystem("Elem7", axis=cyl)``).

.. code-block:: python

   sel.select_position(model, 1, (-1e-5, 1e-5), coordinate_system=cyl, location="vertex")   # theta = 0
   PeriodicBoundary(model, dy=30.0, coordinate_system=cyl, tolerance=1e-5)

Before loading, once per model. A sector mesh needs at least two elements around the rotation axis (or none on it); a
translation at least three elements across the period.
