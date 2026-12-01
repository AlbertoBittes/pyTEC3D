The model in ParaView
=====================

`ParaView <https://www.paraview.org/>`_ is the graphical front end of pyTEC3D: :mod:`pytec3d.gui` shows the model in
ParaView and edits it from ParaView's Python shell, with the whole pyTEC3D API. The model's MFEM mesh is the only mesh:
ParaView shows views of it, made again at each :func:`~pytec3d.gui.update`.

Setup
-----

ParaView runs pyTEC3D in its own Python, so it must be the ParaView of the pyTEC3D environment (conda-forge, 6.2 or
later), not a ParaView installer: those bring their own Python libraries, MPI and C++ runtime, incompatible with
MFEM's.

.. code-block:: bash

   conda activate pytec3d
   conda install -c conda-forge paraview        # once
   paraview &

On Windows, the same in the conda environment (or in WSL2, where the window opens on the Windows desktop:
:doc:`../installation`). Then open the Python shell: *View > Python Shell*.

Working in the Python shell
---------------------------

.. code-block:: python

   from pytec3d.gui import *              # show, update, pick + Model, the systems, sel (pytec3d.selection), np
   model = Model.read("coil_000000.mfem_root")
   show(model)                            # the sources "Mesh" (the elements) and "Boundary" (hidden at first)
   sel.select_attribute(model, 2)
   update()                               # the cell data "selected" shows the selection

The sources:

* **Mesh**: the elements, with the cell data ``material``, ``selected`` (the element selection), ``set <name>`` (1 on
  the elements of each attribute set) and the element arrays of the model;
* **Boundary**: the boundary elements, with ``attribute``, ``selected`` and ``set <name>`` of the boundary attribute
  sets;
* on both, the point data ``selected``: the vertex selection.

ParaView's cell and point ids are the model's element, boundary element and vertex indices.

Selecting with the mouse
------------------------

Select cells or points in the view (the selection tools of the toolbar, or *Find Data*), on "Mesh" or "Boundary",
then

.. code-block:: python

   pick()          # cells of "Mesh" -> elements, of "Boundary" -> boundary elements, points -> vertices
   pick("a")       # added to the model's selection ("r" reselect, "u" unselect)

and continue with the selection functions, e.g. give the picked boundary elements an attribute and a name:

.. code-block:: python

   sel.set_attribute(model, 7, location="boundary")
   sel.set_attribute_set(model, "inlet", location="boundary")
   update()

The model files are written with ``model.write("coil_prepared")``. Shown is the local part of the mesh, as a serial
ParaView sees it; curved meshes are shown by their corners.
