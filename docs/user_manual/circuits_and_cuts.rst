Terminals, circuits and cuts
============================

Scalar unknowns per material
----------------------------

Some unknowns are one value per material (an *instance*), not a field over the mesh: the terminal voltage ``V`` of a 2D
circuit-coupled conductor, the ``VOLT`` and ``EMF`` of a stranded coil, the current ``ICUT`` of a cut. They are created
when the model is loaded, one per material of the domain that has them; they are driven by a point load at the instance
(``AMPS``, ``CURR``, ``VLTG``) or fixed by a DOF value (``set_dof_value(..., material=)``), and written and read as
output fields: one value per element, the instance's value on its elements
(``sel.get_selection_values(system, "VOLT")``).

Circuits
--------

A :class:`~pytec3d.circuit.Circuit` connects the instances with lumped elements, by modified nodal analysis; its
unknowns join the system (one block). Nodes are integers, node 0 the ground; a branch ``(a, b)`` carries its current
from a to b:

.. code-block:: python

   from pytec3d.circuit import Circuit

   circuit = (Circuit()
              .voltage_source((1, 0), 10.0, name="U")
              .resistor((1, 2), 3.0)
              .coil(2, (2, 0)))                 # material 2: a stranded coil or a 2D conductor
   circuit.attach(model)                        # before loading
   ...
   system.solve()
   values = circuit.values(system)              # {"potentials": {node: phi}, "currents": {name: I}}
   circuit.set_source("U", 20.0)                # a later step

Branches: ``coil``, ``resistor``, ``inductor``, ``capacitor``, ``voltage_source``, ``current_source``. Coils in series
or in parallel are branches of the same circuit.

Cuts (T-phi)
------------

In the T-phi formulations H = T - grad(PHI) outside the conductors has no circulation: a loop around a multiply
connected conductor (a ring) could not see its current. A *cut* carries it: a layer of ``CUT_LAYER`` elements spanning
the hole, where T = ICUT grad(zeta), zeta from 0 to 1 across the layer, ICUT the net current of the loop - a scalar
unknown of the layer's material. ``set_cut(model, material, side)`` gives the layer its side, a boundary attribute set
(or attributes) where zeta = 1: the current is positive across the layer towards it.

.. code-block:: python

   sel.select_attribute(model, 3)                        # the layer
   sel.generate_boundary(model, 30, other=1)             # its faces on the air
   sel.select_position(model, 2, (0.25 - 1e-6, 0.25 + 1e-6), mode="r", location="boundary")
   sel.set_attribute(model, 31, location="boundary")     # its top face
   sel.set_attribute_set(model, "cut side", location="boundary")
   sel.set_cut(model, 3, "cut side")

Its current is induced (free), imposed (``set_dof_value(system, "ICUT", I, material=3)``) or driven by a voltage around
the loop (``set_point_load(system, "VLTG", V, material=3)``). Two layers of one material are one cut current: conductors
in series. One free cut per hole; cuts do not cross. In 2D a conductor with a net current has a cut strip from its
surface to the boundary (:doc:`../examples/wire_2D_tphi`).

The gauges of T-phi in a conductor: ``n x T = 0`` on its surface toward the air (a boundary condition on boundary
elements generated around it; not on a symmetry axis), ``PHI = 0`` at its interior vertices
(``nsle`` then ``nslb(mode="u")``, ``set_dof_value(..., location="vertex")``).
