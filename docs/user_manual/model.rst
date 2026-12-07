The model
=========

A :class:`~pytec3d.model.Model` is an MFEM mesh, the material of each element, named element arrays and the model data.

Model files
-----------

The model files are one MFEM data collection (``<name>_000000.mfem_root`` and a folder): the mesh with its attributes,
boundary elements and attribute sets, the element arrays and the model data. ``Model.read(path)`` reads them,
``model.write(stem)`` writes them; VisIt and GLVis open them.

Other formats are converted (``python -m pytec3d.convert`` or ``pytec3d-convert``): an ANSYS ``.cdb`` to VTU, a VTU or
Gmsh mesh to the model files - the mesh, the material of each element (the VTU cell data ``material``, the Gmsh
physical group) and the element components as element arrays. A model can also be made in a script from an MFEM mesh:
``Model(mesh, data, materials=...)``.

Materials and model data
------------------------

Every element has one material, its MFEM attribute (an integer >= 1). The model data has two sections:

* ``materials``: per material id, its ``domain`` (``NON_CONDUCTING`` by default) and its properties - every parameter
  of the formulations: ``mur``, ``rho``, ``M``, and those of a stranded coil (``turns``, ``cross_section``,
  ``resistance``, ``symmetry``, ``T``, ``volume`` or ``radius``). Scalars, vectors or 3x3 tensors, given in the
  element frames (:doc:`frames_and_periodicity`);
* ``nonlinear_laws``: per material id, a law of the element library and its curves, e.g. a B-H curve
  ``{"type": "bh_curve", "H": [...], "B": [...]}`` or a power law ``{"type": "power_law", "J": [...], "E": [...]}``
  (:doc:`element_library`); they need a ``NonlinearSystem``.

.. code-block:: python

   model.data = Model.check_data({
       "materials": {"1": {"domain": "NON_CONDUCTING", "mur": 1.0},
                     "2": {"domain": "SOLID_CONDUCTOR", "mur": 1.0, "rho": 2e-8},
                     "3": {"domain": "SOFT_MAGNETIC", "mur": 1000.0}},
       "nonlinear_laws": {"3": {"type": "bh_curve", "H": h.tolist(), "B": b.tolist()}}})

``Model.check_data`` checks the sections and the domains. The domains:

.. list-table::
   :widths: 30 70

   * - ``NON_CONDUCTING``
     - air, insulators: no current
   * - ``SOFT_MAGNETIC``, ``HARD_MAGNETIC``
     - iron (``mur``, a B-H law), permanent magnets (``M``)
   * - ``STRANDED_CONDUCTOR``
     - a winding with an imposed current density: the element load ``Js``
   * - ``STRANDED_COIL``
     - a winding fed through its terminals: the scalar unknown ``ICOIL`` (its current) of its material
   * - ``SOLID_CONDUCTOR``
     - a massive conductor: eddy currents (``rho``)
   * - ``CIRCUIT_COUPLED_CONDUCTOR``
     - 2D: a massive conductor with a terminal, the scalar unknown ``V`` of its material
   * - ``CUT_LAYER``
     - T-phi: the cut of a multiply connected conductor (:doc:`circuits_and_cuts`)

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
