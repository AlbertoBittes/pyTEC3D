Coils, circuits and cuts
========================

Scalar unknowns per material
----------------------------

Some unknowns are one value per material (an *instance*), not a field over the mesh: the current ``ICOIL`` of a
stranded coil, the terminal voltage ``V`` of a 2D circuit-coupled conductor, the loop current ``ICUT`` of a cut layer.
The system makes one per material of the domain that has them (``system.instances``). They are fixed with
``boundary_condition(field, set, value)`` on an attribute set of those materials, loaded with ``vertex_load`` (``U``,
``AMPS``, ``VLTG``) on a selection of their elements, or connected by a circuit. Their values:
``system.solution[Field.ICOIL]`` (one per instance).

Stranded coils
--------------

A stranded coil (:class:`~pytec3d.StrandedCoil`, :doc:`model`) has one unknown, its current ``ICOIL`` (time-integrated
formulations: its time integral). Its row is its voltage equation ``R ICOIL + EMF = U``, the values those of the whole
coil (its ``symmetry`` included). It is driven by its current, by its terminal voltage, or by a circuit:

.. code-block:: python

   model.add_set("coil", [COIL])
   system.boundary_condition(Field.ICOIL, "coil", 100.0)                     # current driven
   system.vertex_load(Field.U, model.select(attribute=COIL), 1e4)            # or voltage driven (no condition)

Its flux linkage and EMF are the integrals of the output fields ``psi_density`` and ``emf_density`` over the coil
(:doc:`outputs`): ``system.integrate(Field.EMF_DENSITY, model.select(attribute=COIL))``.

Circuits
--------

A :class:`~pytec3d.circuit.Circuit` connects the instances with lumped elements, by modified nodal analysis; its
unknowns join the system (one dense block). Nodes are integers, node 0 the ground; a branch ``(a, b)`` carries its
current from a to b. It is given to the system:

.. code-block:: python

   from pytec3d.circuit import Circuit

   circuit = Circuit()
   circuit.source((1, 0), current=0.0, name="supply")   # a supply: current or voltage driven
   circuit.coil(COIL, (1, 0), name="coil")              # a stranded coil (or a 2D conductor) between nodes 1 and 0
   system = LinearSystem(model, AV(dim=3), circuit=circuit)

   circuit.set_current("supply", 15.0)                  # step 1: current driven
   system.step(1e-3)
   circuit.set_voltage("supply", lambda t: 1e4)         # step 2: voltage driven (a number or g(t))
   system.step(2e-3)
   values = circuit.values(system)                      # {"potentials": {node: phi}, "currents": {name: I}}

Branches: ``coil``, ``resistor``, ``inductor``, ``capacitor``, ``voltage_source``, ``current_source`` (fixed kinds,
values changed with ``set_source``) and ``source`` (switches between the steps: ``set_voltage``, ``set_current``).
Coils in series or in parallel are branches of the same circuit.

Cuts (T-phi)
------------

In T-phi, H = T - grad PHI outside the conductors has no circulation: a loop around a multiply connected conductor (a
ring) could not see its current. A *cut layer* carries it: a layer of elements spanning the hole, of a
:class:`~pytec3d.CutLayer` material, where T = ICUT grad zeta (zeta 1 on its ``side``, 0 elsewhere), ICUT the net
current of the loop. ``side`` names a boundary attribute set on one face of the layer: the current is positive across
the layer towards it.

.. code-block:: python

   faces = model.generate_boundary(30, model.select(attribute=LAYER), other=AIR)    # the layer's faces on the air
   model.set_attribute(faces & model.select(where=lambda p: p[:, 2] > 0.25 - 1e-6, kind="boundary"), 31)
   model.add_set("cut side", [31], boundary=True)
   model.materials[LAYER] = CutLayer(properties={"mur": np.eye(3)}, side="cut side")

Its current is induced (free), imposed (``boundary_condition(Field.ICUT, "layer", I)`` on an attribute set of the
layer) or driven by the voltage around the loop (``vertex_load(Field.VLTG, layer_elements, U)``). Layers of one
material are one current (conductors in series); one free cut per hole. In 2D a conductor with a net current has a
cut strip from its surface to the boundary (the example wire_2D_tphi).
