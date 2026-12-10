Boundary conditions, loads and constraints
==========================================

The analysis data, applied to the system once it is built; it may change between the steps and is not saved with the
model. Each command returns a plain record (:mod:`pytec3d.loads_boundary_conditions`) and keeps it in a list of the
system (``system.boundary_conditions``, ...). The later commands win on the DOFs they share.

.. list-table::
   :header-rows: 1
   :widths: 35 20 45

   * - Command
     - Target
     - What it does
   * - ``boundary_condition(field, set, value)``
     - boundary attribute set (a scalar unknown: an attribute set)
     - fixes a DOF field (Dirichlet): an H1 field its value, an edge field its tangential trace (``A x n``, ``n x T``);
       a scalar unknown (``ICOIL``, ``ICUT``, 2D ``V``) at the materials of the set
   * - ``boundary_flux(field, set, value)``
     - boundary attribute set
     - a natural flux: ``K_s`` (A), ``J_in`` (3D V), ``B_in`` (PHI)
   * - ``body_load(field, set, value)``
     - attribute set
     - a load per unit volume: ``Js``
   * - ``vertex_constraint(field, selection, value)``
     - vertices
     - fixes an H1 field at vertices: a gauge, the ground of a floating potential
   * - ``element_constraint(field, selection, value)``
     - elements
     - fixes every DOF of the elements (their closure) to a value projected on the space: ``T = 0`` in the conductors
       of a static T-phi step, a coil as T fixed on its edges
   * - ``vertex_load(field, selection, value)``
     - vertices (a scalar unknown: elements)
     - a point load: ``AMPS`` into V (3D), the 2D conductor current ``AMPS``, the coil voltage ``U``, the loop voltage
       ``VLTG``

Values
------

* a number or a vector (constant);
* a Python function ``f(x)`` or ``f(x, t)`` of a point ``x`` and the time ``t``: compiled by PyMFEM's ``mfem.jit`` into
  an MFEM coefficient (NumPy operations on the point; the globals it reads are frozen when it is compiled);
* an MFEM coefficient (its time set by the steps);
* on scalar unknowns, vertex constraints and vertex loads: a number or a function of time ``g(t)``.

The values are taken at the end of each step. In 2D the value of ``A`` and ``Js`` is the out-of-plane component.

.. code-block:: python

   system.boundary_condition(Field.A, "far", [0.0, 0.0, 0.0])
   system.boundary_condition(Field.PHI, "box", lambda x, t: -h0 * np.sin(w * t) * x[2])
   system.boundary_condition(Field.ICUT, "strip", lambda t: i0 * np.sin(w * t))
   system.body_load(Field.JS, "coil", [0.0, 0.0, 1e6])
   system.vertex_constraint(Field.V, model.select(nearest=(0.4, 0.4, 0.0)), 0.0)
   system.vertex_constraint(Field.PHI, model.select(attribute=RING).vertices() - surface.vertices(), 0.0)
   system.element_constraint(Field.T, model.select(attribute=RING), [0.0, 0.0, 0.0])

Gauges and floating potentials
------------------------------

The edge fields need no gauge: the system projects the right-hand side off the discrete gradients. A floating
potential (V of a 3D conductor without a circuit) is grounded at one vertex (``vertex_constraint``). The T-phi gauges in
a conductor: ``n x T = 0`` on its surface toward the air (a boundary condition on boundary elements generated around
it), ``PHI = 0`` at its interior vertices.
