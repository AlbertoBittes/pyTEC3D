Outputs
=======

Output fields
-------------

``system.outputs`` holds, per output field of the formulation (``Field.B``, ``H``, ``E``, ``JT``, ``PSI_DENSITY``,
``EMF_DENSITY``, ...), an MFEM ``ParGridFunction`` on discontinuous L2 of the formulation's order, set after every step:
the field's terms at the quadrature points, L2-projected element by element (zero where the formulation does not
define it). The DOF fields are ``system.solution[field]`` (grid functions in their own spaces), their rates
``system.rate[field]``.

Files
-----

``system.write(name, directory="output")`` adds the output fields at ``system.time`` as the next cycle of a ParaView
data collection (``output/name.pvd``; high-order Lagrange cells of the order, linear refined cells on a mesh with
pyramids). Nothing else is written: any other grid function can be saved with MFEM's own collections.

Integrals
---------

``system.integrate(field, on=None, dl=True)`` integrates an output field over a selection of elements (None: all): a
number, or a vector of 3. Collective (a global value). In 2D it is a volume integral, times ``dl`` (lz; axisymmetric 2 pi
r lz); ``dl=False`` integrates over the mesh only (a current through a cross-section).

.. code-block:: python

   emf = system.integrate(Field.EMF_DENSITY, model.select(attribute=COIL))     # a coil's EMF (symmetry included)
   current = system.integrate(Field.JT, model.select(attribute=WIRE), dl=False)[2]

Any other quantity is a few lines of MFEM on the grid functions (a linear form, a ``GridFunctionCoefficient``, GSLIB
for point values): the losses of a step, the force, the energy. The benchmark macros show them.

Circuits
--------

``circuit.values(system)``: the node potentials and the branch currents (:doc:`circuits_and_cuts`).
