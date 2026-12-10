Local frames and periodicity
============================

Local frames
------------

Material properties are in global coordinates. A material in a local frame (laminations along the azimuth, a radially
magnetized magnet, an anisotropic tape wound on a cylinder) has its properties given as functions of the points
(:doc:`model`): the tensor or vector rotated by NumPy at each point.

.. code-block:: python

   def laminations(x):                         # mur 1000 in the plane (r, phi), 10 along y: rotated about y
       phi = np.arctan2(-x[:, 2], x[:, 0])
       c, s = np.cos(phi), np.sin(phi)
       e_r = np.stack([c, np.zeros_like(c), -s], axis=1)
       e_phi = np.stack([-s, np.zeros_like(c), -c], axis=1)
       e_y = np.tile([0.0, 1.0, 0.0], (len(x), 1))
       return (1000.0 * (np.einsum("ni,nj->nij", e_r, e_r) + np.einsum("ni,nj->nij", e_phi, e_phi))
               + 10.0 * np.einsum("ni,nj->nij", e_y, e_y))

   iron = Material(Domain.SOFT_MAGNETIC, {"mur": laminations})

Loads and boundary values in a local frame are functions of the point too (:doc:`conditions_and_loads`).

Periodic boundaries
-------------------

``model.make_periodic(boundary, on, tolerance=1e-6)`` makes the serial model periodic: each vertex of the selection
``on`` (the masters, on one side) is identified with the vertex at its image by a :class:`~pytec3d.PeriodicBoundary`:

* ``PeriodicBoundary("translation", vector)``;
* ``PeriodicBoundary("rotation", axis, angle, origin=(0, 0, 0))`` (radians, right-handed about the axis).

MFEM's topological periodicity then joins the elements of both sides: H1 fields are continuous through the cut, edge
fields have the same circulation on the matched edges (a cyclic sector of a 3D A-V or T-phi model needs no frame and no
condition on the axis). It returns the number of vertices identified.

.. code-block:: python

   cut_face = model.select(where=lambda p: np.abs(np.arctan2(-p[:, 2], p[:, 0])) < 1e-5, kind="vertices")
   model.make_periodic(PeriodicBoundary("rotation", (0.0, 1.0, 0.0), np.deg2rad(30.0)), cut_face, 1e-5)

On the serial model, before the system, once per model. A sector mesh needs at least two elements around the rotation
axis (or none on it); a translation at least three elements across the period.
