Outputs and readings
====================

Output files
------------

``system.write_output(name, directory="output", format="paraview", fields=None, precision="single", compression=1)``
writes the current state as the next cycle of a data collection: ``paraview`` (``output/<name>/<name>.pvd``, high-order
VTU cells, binary, zlib) or ``visit`` (MFEM meshes and grid functions; VisIt, GLVis). Written are the DOF fields in
their own spaces (``A``, ``T``, ``PHI``, ...), the scalar unknowns per material (``V``, ``ICOIL``, ``ICUT``: one
value per element) and the output fields of the formulation (``B``, ``H``, ``E``, ``Jt``, ...: L2-projected element by
element, discontinuous, no averaging).

Readings
--------

Collective methods of the system; ``on`` is a set of elements, an attribute set name or material(s) (default: the whole
model):

.. list-table::
   :widths: 40 60

   * - ``system.values(name, on, component)``
     - the element means of a field or output field (or an element array, ``MATERIAL``) on this rank's elements;
       ``component``: an index or ``"magnitude"``
   * - ``system.probe(name, points, component)``
     - a field or output field at physical points (GSLIB: any rank may ask for any point; NaN outside the mesh)
   * - ``system.integrate(quantity, on, fields, component, measure)``
     - the integral of a field, or of a function of fields at the quadrature points (``"x"``: their coordinates),
       e.g. ``lambda v: (v["E"] * v["Jt"]).sum(axis=1)``; ``measure="area"``: over a 2D cross-section alone
   * - ``system.average(quantity, on, fields, component)``
     - the volume average (``component="magnitude"``: of the magnitude)

``values`` returns this rank's elements: sum over the ranks for a global value
(``system.model.comm.allreduce(values.sum())``). ``integrate`` and ``average`` integrate over the volume: in 2D planar
times the out-of-plane length, in 2D axisymmetric times 2 pi r.

Functionals
~~~~~~~~~~~

The physical quantities, as methods (collective, global values):

.. list-table::
   :widths: 40 60

   * - ``system.coil(material)``
     - a stranded coil: ``current``, ``linkage`` (flux), ``emf``, ``resistance``, ``voltage`` (R I + EMF)
   * - ``system.current(on)``
     - 2D: the net out-of-plane current through a cross-section (axisymmetric: the hoop current, along -phi)
   * - ``system.joule_loss(on)``
     - the dissipated power, int E . J dV
   * - ``system.magnetic_energy(on)``
     - 1/2 int B . H dV (linear materials)
   * - ``system.lorentz_force(on)``
     - int J x B dV, the force on the currents of the elements (a 3-vector; not on magnetized iron)
   * - ``system.torque(on, axis, origin)``
     - its moment about an axis

Fields
~~~~~~

``system.field(name)`` gives a field as an MFEM grid function in its natural space, for further MFEM work or
plotting: a DOF field in its own space, ``B`` of a 3D edge A exactly as curl A in the Raviart-Thomas space, the other
output fields L2-projected on the discontinuous space of the model order.

.. code-block:: python

   coil = system.coil(23)                                     # its current, EMF, terminal voltage
   print(coil.current, coil.emf, coil.voltage, coil.linkage)
   b = system.probe("B", np.array([[0.0, 6e-3]]))
   loss = system.joule_loss(on="conductors")
   force = system.lorentz_force(on=24)                        # (N; axisymmetric: y is the net, axial force)
   B = system.field("B")                                      # an mfem.ParGridFunction (RT for edge A)

The run log
-----------

``<name>.log`` (rank 0): the provenance, the loaded model, a table per step (iterations, residuals, timings), the run
summary; ``<name>_steps.csv`` the steps. The circuits: ``Circuit.values(system)`` (:doc:`circuits_and_cuts`).
