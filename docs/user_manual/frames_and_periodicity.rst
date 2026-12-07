Orientations and periodicity
============================

Orientations
------------

A material's ``orientation`` (:mod:`pytec3d.materials`) is the frame of its vector and tensor properties (``mu_r``,
``rho``, ``magnetization``, a coil's direction) and of its elements' loads (``Js``): ``None`` (global),
``Rotation(matrix)`` / ``Rotation.about(angle, axis)`` (one Cartesian frame) or ``Cylindrical(axis, origin)`` (the
frame (r, theta, axis) of each element at its centre). It is part of the material: saved in the model files.

.. code-block:: python

   from pytec3d.geometry import Z
   from pytec3d.materials import Conductor, Cylindrical

   model.assign({RING: Conductor(rho=[1e-8, 5e-8, 1e-8], orientation=Cylindrical(axis=Z))})   # rho_theta = 5e-8

Coil directions
~~~~~~~~~~~~~~~

The current direction of a ``Coil`` is a vector (in its orientation), ``Azimuthal(axis, origin)`` (around an axis:
the coil's frame is cylindrical) or ``ComputedDirection``: computed when the model is loaded by an electrokinetic solve
on the coil (unit conductivity, insulated surface; H1 of order 1), divergence free by construction, for a coil of any
shape:

* ``ComputedDirection(entry=a, exit=b)``: an open coil between two electrode faces (boundary attributes);
* ``ComputedDirection(cut=c)``: a closed coil (or a sector closed by periodicity): ``c`` is a boundary attribute of
  interior faces spanning the coil's cross-section, generated before loading; the current crosses them along their
  normals (``generate_boundary(c, on=vertices, outward_from=...)`` orients them).

.. code-block:: python

   cut = model.vertices.where(lambda p: np.isclose(angle(p, axis=Y), np.deg2rad(15.0), atol=1e-5)
                              & (radius(p, axis=Y) < 0.65))
   model.generate_boundary(40, on=cut, outward_from=[BELOW])   # (BELOW: the coil's elements on the cut's back side)
   model.assign({COIL: Coil(turns=2000, cross_section=0.04, resistance=20.0, volume=0.126, symmetry=12,
                            direction=ComputedDirection(cut=40))})

Every coil's direction in a 3D model - a vector, ``Azimuthal`` or computed - is made discretely divergence free when
the model is loaded, and replaces the coil's ``T`` at the quadrature points: the edge formulations have no gauge, and
a source with a gradient part, even of 1e-5 (an azimuthal direction taken at the element centres of an irregular
mesh), makes the system inconsistent. ``T - grad psi``, with psi the H1 solution (of the model order) on the coil of
``int grad psi . grad v = int T . grad v``: insulated where the coil meets other materials or runs along the
boundary, psi = 0 on the electrodes and on the boundary faces the direction crosses (a sector cut by symmetry planes:
its current keeps crossing them). On a regular mesh an ``Azimuthal`` coil is solenoidal already and unchanged.

The legacy selection API keeps frames of element selections (``selection.set_coordinate_system`` with the systems of
:mod:`pytec3d.coordinate_system`; analysis data, not in the model files); a material with an orientation refuses them.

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
