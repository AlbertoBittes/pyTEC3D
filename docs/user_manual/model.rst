The model
=========

A :class:`~pytec3d.Model` is an MFEM mesh and its materials. It is plain data: ``model.mesh`` (an ``mfem.Mesh``, a
``ParMesh`` once a system distributed it) and ``model.materials`` (a dict, the material of each attribute).

Model files
-----------

``Model.read(path)`` reads any mesh MFEM reads (``.mesh``, VTU, Gmsh ``.msh``, ...); every element's attribute is its
material (the VTU cell data ``material``, the Gmsh physical group). ``model.write(path)`` saves the mesh in MFEM's
format with its attributes, boundary elements and named attribute sets; the materials are not saved: the script gives
them. ``Model(mesh)`` wraps an MFEM mesh made in a script.

Other formats are converted with ``pytec3d-convert`` (or ``python -m pytec3d.convert``): an ANSYS ``.cdb`` to VTU (the
material ids as the cell data ``material``, the components as cell and point data), a VTU or Gmsh mesh to an MFEM
``.mesh``. Only the mesh and the materials are converted: the analysis gives the rest.

``Model.read(path, nonconforming=True)`` makes the mesh non-conforming, for the local refinement of hexahedra and
quadrilaterals (``model.refine``, ``system.adapt``: :doc:`system`).

Materials
---------

Every element has one attribute (an integer >= 1): its material. ``model.materials`` gives the material of each
attribute; an attribute without one is ``NON_CONDUCTING`` with no properties.

.. code-block:: python

   import numpy as np
   from pytec3d import Curve, CutLayer, Domain, Field, Material, NonlinearLaw, StrandedCoil

   air = Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)})
   copper = Material(Domain.SOLID_CONDUCTOR, {"mur": np.eye(3), "rho": 1.7e-8 * np.eye(3)})
   magnet = Material(Domain.HARD_MAGNETIC, {"mur": 1.05 * np.eye(3), "M": [0.0, 0.0, 9e5]})
   iron = Material(Domain.SOFT_MAGNETIC, {"mur": np.eye(3)},
                   [NonlinearLaw("nu", [Field.B], Curve(axes=(b,), values=h))])
   model.materials = {AIR: air, RING: copper, MAGNET: magnet, IRON: iron}
   model.materials[RING].properties["rho"] = 2e-8 * np.eye(3)    # (plain data: change it before the system)

* ``domain``: a :class:`~pytec3d.Domain` - air (``NON_CONDUCTING``), iron (``SOFT_MAGNETIC``), magnets
  (``HARD_MAGNETIC``), windings (``STRANDED_CONDUCTOR`` with an imposed Js, ``STRANDED_COIL`` with a current unknown),
  massive conductors (``SOLID_CONDUCTOR``, 2D ``CIRCUIT_COUPLED_CONDUCTOR``), the cut layers of T-phi (``CUT_LAYER``).
* ``properties``: by the names the formulation reads (:doc:`element_library`): ``mur``, ``rho`` (3 x 3 tensors),
  ``M`` (a 3-vector), ``turns``, ... There are no defaults: a property a coefficient of the formulation reads on the
  material's domain must be given, or building the system raises a :class:`~pytec3d.errors.ModelError` - except the
  formulation's optional ones (the magnetization ``M`` of the conductors: 0).
* ``laws``: the nonlinear laws (:doc:`nonlinear`), used by a :class:`~pytec3d.NonlinearSystem`.

Constitutive law: B = mu0 mur H + mu0 M; ``M`` is the remanent magnetization (A/m), in ``HARD_MAGNETIC`` (required)
and in the conductors of each formulation (optional).

Properties as functions of the points
-------------------------------------

A property may be a function of the points ``f(x)``, x of shape (n, 3), giving one value per point - (n,), (n, 3) or
(n, 3, 3). It is evaluated once at the quadrature points of the material. This is how a material is given in a local
frame (laminations along the azimuth, a radially magnetized magnet), in a few lines of NumPy:

.. code-block:: python

   def radial_magnetization(x):
       r = np.hypot(x[:, 0], x[:, 1])
       return 9e5 * np.stack([x[:, 0] / r, x[:, 1] / r, np.zeros(len(x))], axis=1)

   magnet = Material(Domain.HARD_MAGNETIC, {"mur": np.eye(3), "M": radial_magnetization})

Stranded coils
--------------

A :class:`~pytec3d.StrandedCoil` is a material of domain ``STRANDED_COIL``: a winding whose current ``ICOIL`` is an
unknown. Properties: ``turns``, ``cross_section`` (m2), ``resistance`` (Ohm, of the whole coil), ``symmetry`` (the
whole coil / the modelled part), ``volume`` (3D) or ``radius`` (2D axisymmetric); in 2D ``T``, its direction (``(0, 0,
1)``: out of plane; axisymmetric: z is -phi).

In 3D the system computes the current direction from the coil's shape when it is built: an electrokinetic solve on the
coil between two electrodes (``entry``, ``exit``: an open coil) or through a ``cut`` (a closed coil). They are the
names of boundary attribute sets, generated and named by the script:

.. code-block:: python

   below = model.select(attribute=COIL) & model.select(where=lambda p: np.arctan2(-p[:, 2], p[:, 0]) < CUT_ANGLE)
   across = model.select(where=lambda p: np.abs(np.arctan2(-p[:, 2], p[:, 0]) - CUT_ANGLE) < 1e-5, kind="vertices")
   model.generate_boundary(40, across, outward_from=below)    # the cut faces, oriented outward from 'below'
   model.add_set("cut", [40], boundary=True)
   coil = StrandedCoil(cut="cut")

Cut layers
----------

A :class:`~pytec3d.CutLayer` (T-phi) is a layer of elements spanning the hole of a multiply connected conductor; its
loop current ``ICUT`` is an unknown. ``side`` names the boundary attribute set on one face of the layer
(:doc:`circuits_and_cuts`).

Refinement
----------

``model.refine(elements=None)`` refines the mesh (all, or a selection of elements; attributes inherited). Build the
system again afterwards (``system.adapt`` does it: :doc:`system`).
