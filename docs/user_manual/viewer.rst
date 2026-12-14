The viewer
==========

The viewer shows the model as it is in memory: the MFEM mesh and its grid functions, with a Python console on the same
objects. It is optional (:doc:`../installation`) and serial.

.. code-block:: bash

   pytec3d-gui                  # an empty window
   pytec3d-gui coil.mesh        # a mesh (MFEM, Gmsh)
   pytec3d-gui macro.py         # a script, run in the console

Every button, menu, click and form writes one line in the console and runs it. The console is therefore a script of
what was done: *Save script* saves the lines that ran (they run without the window too), and what has no button is
typed. The lines of the last session are kept in ``~/.cache/pytec3d/session.py``: an error inside MFEM ends the
program.

The view
--------

``view`` is a :class:`pytec3d.gui.View`: plain attributes say what is shown, ``view.replot()`` draws the mesh and the
fields as they are now. The window replots after each line (*auto*); in a loop, call it after each step:

.. code-block:: python

   for t in np.linspace(0.01, 0.1, 10):
       system.step(t)
       view.replot()

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Line
     - What is shown
   * - ``view.field = Field.B``
     - A field of the system, or any grid function on the mesh; ``None``: the attributes
   * - ``view.component = 2``
     - A component (``None``: the magnitude)
   * - ``view.range = (0, 1.5)``, ``view.contours = 10``
     - The limits of the colors (``None``: what is shown); bands (0: continuous)
   * - ``view.isosurfaces = [0.5, 1.0]``
     - Surfaces of constant value
   * - ``view.vectors = 500``
     - Arrows
   * - ``view.plane = ((0, 0, 0.1), (0, 0, 1))``
     - A cut (point, normal); ``view.cut``: ``"clip"``, ``"slice"``, ``"elements"``
   * - ``view.hidden = model.select(attribute=1)``
     - Elements not drawn (in the window: the check boxes of the attributes)
   * - ``view.selection = model.select(...)``
     - A selection, marked
   * - ``view.fit("iso")``, ``view.snapshot("b.png")``
     - The direction; a picture

The colors are the field's own: each pixel is colored by the polynomial of its element, of any order, not by values
interpolated between vertices. Curved elements are drawn by flat parts (``view.refinement``, the parts of an edge).

Selecting with the mouse
------------------------

A click picks an entity of the kind chosen in *Pick* (elements, boundary elements, vertices, attributes) and tells its
index, attribute, position and field value. Ctrl + click adds; Shift + drag selects by a box, at any depth. The result
is ``view.selection``, an ordinary selection (:doc:`selection`) of the real mesh:

.. code-block:: python

   model.set_attribute(view.selection, 5)
   model.refine(view.selection)
   view.selection = view.selection.boundary()

Drag rotates, right drag pans, the wheel zooms.

The whole API by forms
----------------------

* *New*: the classes of :mod:`pytec3d` (materials, formulations, systems, circuits, ...).
* *Model*, *Selection*, *System*, *Circuit*: the methods of the objects shown.
* *Objects* (the tab beside *Model*): the variables of the console and their public attributes. A double click on a
  value changes it (``system.rel_tol``, a material's property); the right button has the methods and *Delete* (a load
  of ``system.boundary_conditions``).

A form has one Python expression per argument, with suggestions (the sets of the model, the fields of the formulation,
the objects of the console), the documentation, and the line it runs. It stays open beside the view, so that a
selection can be made for it.

Circuits
--------

The *Circuit* panel draws the circuit: a horizontal line per node, the ground (0) at the bottom, a column per branch; a
crossing without a dot is no connection. Choose an element, then draw a line from a node to another - from a to b, the
dashed line being a new node - and its form opens. A click on a coil selects its elements in the view; a double click
changes a value. After a step the potentials and the currents are beside the nodes and the branches.

The sources may change between the steps. A change of the network (an element added, a resistance) needs a new system:
the panel tells it.

Without the window
------------------

.. code-block:: python

   from pytec3d.gui import View

   view = View()
   view.system = system
   view.field = Field.B
   view.snapshot("b.png")
