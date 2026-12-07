The model
=========

A :class:`~pytec3d.model.Model` is an MFEM mesh, the material of each element, named element arrays and its materials (stored as the
model data).

Model files
-----------

The model files are one MFEM data collection (``<name>_000000.mfem_root`` and a folder): the mesh with its attributes,
boundary elements and attribute sets, the element arrays and the model data. ``Model.read(path)`` reads them,
``model.write(stem)`` writes them; VisIt and GLVis open them.

Other formats are converted (``python -m pytec3d.convert`` or ``pytec3d-convert``): an ANSYS ``.cdb`` to VTU, a VTU or
Gmsh mesh to the model files - the mesh, the material of each element (the VTU cell data ``material``, the Gmsh
physical group) and the element components as element arrays. A model can also be made in a script from an MFEM mesh:
``Model(mesh, data, materials=...)``.

Materials
---------

Every element has one material, its MFEM attribute (an integer >= 1). The materials are typed objects
(:mod:`pytec3d.materials`), given to the material ids before the model is loaded:

.. code-block:: python

   from pytec3d.geometry import Y
   from pytec3d.materials import Azimuthal, BHCurve, Coil, Conductor, MagneticMaterial, Material

   model.assign({
       AIR: Material(),
       IRON: MagneticMaterial(mu_r=1000.0, bh=BHCurve(h, b)),
       PASSIVE: Conductor(rho=2e-8),
       COIL: Coil(turns=2000, cross_section=0.04, resistance=20.0, volume=0.126, symmetry=12,
                  direction=Azimuthal(axis=Y)),
   })
   model.material(PASSIVE)            # -> Conductor(mu_r=1.0, orientation=None, rho=2e-08, law=None)

They are validated when built (a conductor needs ``rho``, a coil positive turns, ...). One class per domain:

.. list-table::
   :widths: 25 30 45

   * - ``Material``
     - ``NON_CONDUCTING``
     - air, insulators: no current
   * - ``MagneticMaterial``
     - ``SOFT_MAGNETIC``
     - iron: ``mu_r``, a B-H curve ``bh`` (``BHCurve(h, b)``: the formulation picks its law, of nu or of mu)
   * - ``Magnet``
     - ``HARD_MAGNETIC``
     - a permanent magnet: ``magnetization`` (A/m)
   * - ``Winding``
     - ``STRANDED_CONDUCTOR``
     - a winding with an imposed current density: the element load ``Js``
   * - ``Conductor``
     - ``SOLID_CONDUCTOR``
     - a massive conductor: eddy currents (``rho``; ``law``: e.g. ``Law("power_law", {"J": j, "E": e})``)
   * - ``TerminalConductor``
     - ``CIRCUIT_COUPLED_CONDUCTOR``
     - 2D: a massive conductor with a terminal, the scalar unknown ``V`` of its material
   * - ``Coil``
     - ``STRANDED_COIL``
     - a winding fed through its terminals: the scalar unknown ``ICOIL`` (its current) of its material
   * - ``CutLayer``
     - ``CUT_LAYER``
     - T-phi: the cut of a multiply connected conductor (:doc:`circuits_and_cuts`)

Every material has ``mu_r`` (a number, a diagonal of three, or a 3x3 tensor) and an ``orientation``: the frame of its
vector and tensor properties and of its elements' loads (:doc:`frames_and_periodicity`). A nonlinear law needs a
``NonlinearSystem``.

The model data
~~~~~~~~~~~~~~

The materials are stored, and saved in the model files, as the model data: ``materials`` (per id, a dict of
properties: ``domain``, ``mur``, ``rho``, ``M``, ``turns``, ``T``, ``orientation``, ...) and ``nonlinear_laws`` (per
id, the entries of its law: ``{"type": "bh_curve", "H": [...], "B": [...]}``). ``model.assign`` writes it,
``model.material(id)`` reads it back; it can be given directly too (``model.data = Model.check_data({...})``, as
read from JSON).

Element arrays
--------------

Named arrays of one value or vector per element (``model.add_array(name, values, ncomp)``, ``model.array(name)``: a
NumPy view), saved with the model: element components, element data. The element loads of a formulation (``Js``) are
element arrays too, set on sets of elements (:doc:`conditions_and_loads`).

Refinement
----------

``model.refine(elements)`` refines the mesh in place (all or the given elements, non-conforming by default), carrying
the element arrays (MFEM's transfer operators), the attributes and the boundary elements; the selection is cleared, and
a system is made again.
