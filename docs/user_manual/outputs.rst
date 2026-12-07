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
   * - ``system.integrate(quantity, on, fields, component)``
     - the integral of a field, or of a function of fields at the quadrature points, e.g. the loss density
       ``lambda v: (v["E"] * v["Jt"]).sum(axis=1)``
   * - ``system.average(quantity, on, fields, component)``
     - the volume average (``component="magnitude"``: of the magnitude)

``values`` returns this rank's elements: sum over the ranks for a global value
(``system.model.comm.allreduce(values.sum())``). ``integrate`` and ``average`` integrate over the volume: in 2D planar
times the out-of-plane length, in 2D axisymmetric times 2 pi r.

.. code-block:: python

   coil = system.coil(23)                                     # its current, EMF, terminal voltage
   print(coil.current, coil.emf, coil.voltage, coil.linkage)
   b = system.probe("B", np.array([[0.0, 6e-3]]))
   loss = system.integrate(lambda v: np.einsum("ij,ij->i", v["E"], v["Jt"]), fields=("E", "Jt"))

The run log
-----------

``<name>.log`` (rank 0): the provenance, the loaded model, a table per step (iterations, residuals, timings), the run
summary; ``<name>_steps.csv`` the steps. The circuits: ``Circuit.values(system)`` (:doc:`circuits_and_cuts`).
