Terminals, circuits and cuts
============================

Scalar unknowns per material
----------------------------

Some unknowns are one value per material (an *instance*), not a field over the mesh: the terminal voltage ``V`` of a 2D
circuit-coupled conductor, the current ``ICOIL`` of a stranded coil, the current ``ICUT`` of a cut. They are created
when the model is loaded, one per material of the domain that has them; they are driven by a point load at the
instance (``AMPS``, ``U``, ``VLTG``) or fixed (``system.fix(name, value, instance=material)``), and written and read as
output fields: one value per element, the instance's value on its elements (``system.average("ICOIL", on=material)``).

Stranded coils
--------------

A stranded coil has one unknown, its current ``ICOIL`` (in the time-integrated types its time integral, the charge).
Its row is its voltage equation ``R ICOIL + EMF = U``: it is driven by its current (``system.fix("ICOIL", I,
instance=material)``), by its terminal voltage (``system.point_load("U", U, instance=material)``), or by a circuit.
The values are those of the whole coil (its ``symmetry`` included). ``system.coil(material)`` (collective) gives its
state: ``current``, ``linkage`` (the flux linkage, the integral of the output field ``psi_density``), ``emf`` (its
rate, the integral of ``emf_density``), ``resistance`` and ``voltage`` (``R I + EMF``).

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

Branches: ``coil``, ``resistor``, ``inductor``, ``capacitor``, ``voltage_source``, ``current_source`` and ``source``.
Coils in series or in parallel are branches of the same circuit.

A ``source`` switches between the steps: a voltage source (``set_voltage``) or a current source (``set_current``, its
current fixed: the coil's current when it is in series with one coil). Its current is the one it delivers, out of
node a into the circuit:

.. code-block:: python

   circuit = Circuit().source((1, 0), current=0.0, name="supply").coil(23, (1, 0))
   circuit.attach(model)
   ...
   circuit.set_current("supply", 100.0)         # step 1: current driven
   system.solve()
   circuit.set_voltage("supply", 1e4)           # step 2: voltage driven
   system.solve()
   coil = system.coil(23)                       # coil.current, coil.voltage, coil.emf

Cuts (T-phi)
------------

In the T-phi formulations H = T - grad(PHI) outside the conductors has no circulation: a loop around a multiply
connected conductor (a ring) could not see its current. A *cut* carries it: a layer of ``CUT_LAYER`` elements spanning
the hole, where T = ICUT grad(zeta), zeta from 0 to 1 across the layer, ICUT the net current of the loop - a scalar
unknown of the layer's material. ``model.add_cut(material, side)`` gives the layer its side, boundary elements (whole
attributes), a boundary attribute set or attributes where zeta = 1: the current is positive across the layer towards
it.

.. code-block:: python

   faces = model.generate_boundary(30, around=model.elements.attribute(3), other=1)   # the layer's faces on the air
   side = faces.where(lambda p: np.isclose(p[:, 2], 0.25, atol=1e-6))                  # its top face
   model.set_attribute(31, on=side)
   model.add_cut(3, side)

Its current is induced (free), imposed (``system.fix("ICUT", I, instance=3)``) or driven by a voltage around the loop
(``system.point_load("VLTG", V, instance=3)``). Two layers of one material are one cut current: conductors
in series. One free cut per hole; cuts do not cross. In 2D a conductor with a net current has a cut strip from its
surface to the boundary (:doc:`../examples/wire_2D_tphi`).

The gauges of T-phi in a conductor: ``n x T = 0`` on its surface toward the air (a boundary condition on boundary
elements generated around it; not on a symmetry axis), ``PHI = 0`` at its interior vertices
(``system.fix("PHI", 0.0, on=conductor.vertices() - surface.vertices())``).
