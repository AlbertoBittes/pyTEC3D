Outputs and readings
====================

Output files
------------

``solver.write_output(name, directory="output", format="paraview", fields=None, precision="single", compression=1)``
writes the current state as the next cycle of a data collection: ``paraview`` (``output/<name>/<name>.pvd``, high-order
VTU cells, binary, zlib) or ``visit`` (MFEM meshes and grid functions; VisIt, GLVis). Written are the DOF fields in
their own spaces (``A``, ``T``, ``PHI``, ...), the scalar unknowns per material (``V``, ``VOLT``, ``EMF``, ``ICUT``: one
value per element) and the output fields of the formulation (``B``, ``H``, ``E``, ``Jt``, ...: L2-projected element by
element, discontinuous, no averaging).

Readings
--------

Collective functions of :mod:`pytec3d.selection` on the solver:

.. list-table::
   :widths: 40 60

   * - ``get_selection_values(s, name, component)``
     - the element means of a field or output field (or an element array, ``MATERIAL``) on the selected elements of
       this rank; ``component``: an index or ``"magnitude"``
   * - ``get_values_at(s, name, points, component)``
     - a field or output field at physical points (GSLIB: any rank may ask for any point)
   * - ``integrate(s, quantity, fields, component)``
     - the integral over the selected elements of a field, or of a function of fields at the quadrature points, e.g.
       the loss density ``lambda v: (v["E"] * v["Jt"]).sum(axis=1)``

``get_selection_values`` returns this rank's elements: sum over the ranks for a global value
(``solver.model.comm.allreduce(values.sum())``). ``integrate`` integrates over the volume: in 2D planar times the
out-of-plane length, in 2D axisymmetric times 2 pi r.

.. code-block:: python

   sel.select_attribute(solver, 23)
   volt = sel.get_selection_values(solver, "VOLT")           # the coil's terminal voltage, on its elements
   b = sel.get_values_at(solver, "B", np.array([[0.0, 6e-3]]))
   sel.select_all(solver)
   loss = sel.integrate(solver, lambda v: np.einsum("ij,ij->i", v["E"], v["Jt"]), ("E", "Jt"))

The run log
-----------

``<name>.log`` (rank 0): the provenance, the loaded model, a table per step (iterations, residuals, timings), the run
summary; ``<name>_steps.csv`` the steps. The circuits: ``Circuit.values(solver)`` (:doc:`circuits_and_cuts`).
