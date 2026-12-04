Results and Outputs
===================

The solution in the mesh arrays
-------------------------------

After each ``solve()`` the solution is written back into the arrays of ``solver.model.mesh``, so it can be read in
Python right away:

.. list-table::
   :header-rows: 1
   :widths: 14 12 74

   * - Array
     - Where
     - Content
   * - ``A``
     - nodes
     - Vector potential [Wb/m], global components (2D: component 2). With edge elements: the edge field evaluated at
       the nodes (3 components at corner and midside nodes).
   * - ``V``
     - nodes
     - Electric potential of the 3D conductors [V] (time integral [V s] where time-integrated).
   * - ``VOLT``, ``EMF``
     - nodes
     - Terminal and induced voltage of the conductors and coils (time integrals in the ``_timint`` types).
   * - ``PHI``
     - nodes
     - Scalar potential [A] of the scalar-potential types (total or reduced: H = T - grad PHI, Hs - grad PHI).
   * - ``T``, ``Hs``
     - nodes
     - Current vector potential [A/m] (T-phi, conductors and cut layers) and source field [A/m] (``PHI3D_nodal``):
       edge fields evaluated at the nodes, as A of the edge types. The edge DOF values themselves are not output:
       the net current of a cut is the sum of ``Jt`` over a section of the conductor.
   * - ``B``, ``H``
     - nodes
     - Flux density [T] and field [A/m], :math:`L^2`-projected per cell and averaged at the nodes.
   * - ``B``, ``H``
     - cells
     - The same, mean over the quadrature points of the cell.
   * - ``Jt``
     - cells
     - Total current density [A/m^2]: imposed (``Js``), eddy / conduction (:math:`-\sigma(\partial_t\mathbf{A}+\nabla
       V)`) and coil current density, depending on the domain (:doc:`element_library`). T-phi:
       :math:`\nabla\times\mathbf{T}` (conductors, fixed-T coils; 2D: component 2, azimuthal when axisymmetric);
       ``PHI3D_nodal``: :math:`\nabla\times\mathbf{H}_s`, the current the source field carries.
   * - ``E``
     - cells
     - Electric field [V/m] of the conductors: :math:`-\partial_t\mathbf{A}-\nabla V` (A, V-A: the 3D types and
       ``AVA2D_nodal*`` in SOLID_CONDUCTOR and CIRCUIT_COUPLED_CONDUCTOR), :math:`\rho\nabla\times\mathbf{T}` (T-phi
       in SOLID_CONDUCTOR, with a power law :math:`E(J)`). With ``Jt`` it gives the dissipated power density
       :math:`\mathbf{E}\cdot\mathbf{J}` (AC loss: its sum times the cell sizes and the time steps), the critical
       state (:math:`|E|` against :math:`E_c`), the voltage along a conductor. Not in the static scalar potential
       type (``PHI3D_nodal``).

.. figure:: ../_static/setup/outputs_ring.png
   :width: 100%
   :align: center

   Output arrays after a step of ``examples/ring_3D_tphi`` (t = 10 ms after a 1 T field step): ``Jt`` in the ring and B_z on a plane. Element arrays (``B``, ``H``, ``Jt``, ``E``) are cell means; nodal arrays are projected.

How these fields are computed (projection, quadrature mean, time derivatives of the time scheme) is explained in
:ref:`theory-postprocessing`.

.. warning::

   Two limits of the derived fields, to keep in mind when post-processing:

   * **Element means.** The element values are the means over the cell (quadrature values weighted by
     :math:`JxW`): the sum of ``Jt`` times the cell area over a cross-section is the current through it. In a
     conductor whose current flows in a skin layer thinner than the cells (short time steps, coarse mesh) the mean
     still hides the distribution inside the cell: refine the mesh where the local values matter.
   * **Time derivatives.** The time derivatives in the derived fields (:math:`\partial_t\mathbf{A}` in the eddy
     current density) are the velocity of the time scheme at the end of the step, the one of the equations: ``Jt``
     satisfies the same balances as the solution (the sum of ``Jt`` times the area of a conductor is its terminal
     current, for any theta). With theta < 1, after a sudden change of a load or of a constraint, the current
     densities may oscillate from step to step (Crank-Nicolson: alternating in sign): the solution itself oscillates.
     Use theta = 1 after sudden changes (:ref:`choosing-theta`).

   The part of a field that does not depend on the solution (``Jt = Js`` in a ``STRANDED_CONDUCTOR``) is evaluated
   at every output from the current loads: ``Jt`` follows the changes of ``Js`` between steps.

Reading results in Python:

.. code-block:: python

   from pytec3d import mesh as meshes, selection

   grid = solver.model.mesh
   b = meshes.array_values(grid, "B", "node")                      # (points, 3)
   jt = meshes.array_values(grid, "Jt", "elem")                    # (cells, 3)
   area = meshes.array_values(grid, "cell_volume", "elem")         # cell areas (2D) / volumes (3D)

   # Net current through the cross-section of a 2D conductor (approximate: mean J times the cell area)
   selection.select(grid, "MATERIAL", 24, location="elem")
   ids = selection.selected_ids(grid, "elem")
   current = float((jt[ids, 2] * area[ids]).sum())

Files
-----

``write_output()``
   Saves ``output/<name>_out_<n>.vtu`` (rank 0): the whole model (mesh, every array, the model data). ``n``
   numbers the outputs of the run: the latest output of the model in ``output`` (the last completed step) plus one, so
   that the steps are ``_1, _2, ...`` whatever the number of solves per step (the plasma algorithm solves once per
   Picard iteration); writing again with no solve in between overwrites the file, a write before the first solve is
   ``_0``. On the first call of a run, the outputs of a previous run of the same model (``<name>_out_*.vtu``,
   ``<name>_steps.csv``) in ``output`` are deleted, so the series only holds the current run.

``<name>.log``
   The job log (``Solver(log_file=...)``), started when the model is read and overwritten by a new run. It holds every
   Python and C++ message and the report tables:

   * **Run**: date, command line, working directory, host, platform, Python / numpy / pytec3d versions, and the
     SHA-256 of the input files (mesh, model data, script);
   * **Solver banner**: version, build mode and stamp, git commit (``-dirty`` with uncommitted changes), compiler,
     libMesh and PETSc versions, MPI ranks, threads;
   * **Mesh** and **Mesh quality** (per cell shape: largest edge ratio, smallest and largest angle, smallest scaled
     Jacobian with the worst cell, distorted and degenerate cells, cells reoriented on import);
   * **Model**: the analysis (2D planar, 2D axisymmetric, 3D), units, the element types of each TYPE id (domain, order,
     out-of-plane length, cells, laws), materials, real constants, nonlinear laws, DOF couplings;
   * **Solver configuration** and **Systems** (variables, FE families and orders, DOFs per rank);
   * for each step: **Time Step** (scheme and coefficients), **Constraints** (static-step, Dirichlet and coupling
     constraints by variable) and the **step report**: kind, DOFs, whether the element matrices and the system matrix
     were computed or reused, linear iterations and residuals, the true residual, the MUMPS statistics (status,
     memory, entries, fill-in, operations, delayed and null pivots), the Newton iterations and the operating range of
     the nonlinear laws, the wall time of each phase;
   * **Run summary** at ``close()``: one row per step and the totals (wall and CPU time, warnings, errors).

   The raw output of PETSc and libMesh (``-ksp_monitor``, ``-log_view``, MUMPS, the Newton lines) goes to the standard
   output only.

``output/<name>_steps.csv``
   One row per step: index, time, nonlinear, Newton and linear iterations, convergence, true residual, largest law
   input, wall time, output file.

Post-processing in ParaView
---------------------------

Open the ``output/<name>_out_*.vtu`` series in ParaView (it is recognised as a :paraview:`time series
<UsersGuide/dataIngestion.html#handling-temporal-file-series>`). Useful :paraview:`filters
<UsersGuide/filteringData.html>`: *Cell
Data to Point Data*, *Glyph* (B, Jt as arrows), *Stream Tracer* (field lines), *Slice*, *Threshold* on ``TYPE`` or
``MATERIAL`` (show a region), *Plot Over Line*, *Integrate Variables* (integrals of ``Jt`` over a slice give
currents). In 2D axisymmetric models remember that the integration measure is :math:`2\pi r\,dr\,dz`. The pyTEC3D
plugin (:doc:`paraview`) adds the selection filters.

Derived quantities in Python
----------------------------

:mod:`pytec3d.model_edit` provides a few helpers on the mesh: ``element_solution`` (point array averaged on the cells,
as ``<name>e``), ``poloidal_flux`` (the flux function :math:`\psi = rA_\theta` of an axisymmetric field),
``add_component`` (one component of an array as a new array), ``to_local_coordinates`` and
``map_vector_field_to_local_components`` (e.g. B in cylindrical components).

.. _a-sparks:

Sparks in A with edge elements
------------------------------

With edge elements A can show a line of very large values ("sparks") on a few edges, where B is zero or smooth. In the
static step of ``ITER_3D_evol_coils_edge`` A_Z reaches 6.7 T m on such a line, as much as the toroidal component. B, the
poloidal flux and the currents are right: **the sparks are only a property of the gauge.**

**Why.** The tree gauge sets A = 0 on the tree edges. Take an edge that is not in the tree: together with the tree
it closes a loop. The sum of A along a loop is the magnetic flux through the loop. All the other edges of the loop are
zero, so this single edge must hold the *whole* flux. If the two branches of the tree meet behind a region with flux, the
edge where they meet holds all of it, even far from that region. Nodal elements spread the same flux smoothly, because
their gauge makes A smooth.

**In ITER** the flux is the toroidal one made by the poloidal part of the plasma current, J_p = F' B_p. Checked on the
frozen static state, solved again with other sources:

.. list-table::
   :header-rows: 1
   :widths: 46 18 18 18

   * - Source
     - largest A_Z
     - largest B_phi
     - poloidal B
   * - as it is
     - 6.71
     - 0.118 T
     -
   * - without the poloidal current
     - 0.0005
     - 0.001 T
     - the same
   * - poloidal current made exactly divergence-free
     - 6.58
     - 0.118 T
     - the same
   * - only the part that is not divergence-free
     - 0.84
     - 0.0004 T
     - the same

The flux of B_phi through the section of the model is 0.7585 Wb. The largest edge value (A times the
length of the edge) is 0.7585 Wb too: the loop of that edge goes around the whole plasma. Loops that go around a part
of it have edges with a part of the flux. After a gradient is taken away from A, the largest A in the plane falls from 5.7 to 0.08 T m, and B does not
change.

**The divergence of the source** is a second, small effect. J_p is constant in each cell, so its flow does not balance at the
nodes: up to 39 A at a node, 7e3 A summed over all the nodes (the toroidal part balances to 1e-10 A). Such a source cannot be
the curl of any H. The solver drops the equations of the tree edges, so the missing current flows along the tree. Here it
changes B_phi by at most 0.001 T (1% of its largest value) and adds a few percent to the sparks. Poloidal B does not change,
because a poloidal current in an axisymmetric model makes only B_phi.

**What to do.** Look at B, the flux and the currents, not at A: A in a tree gauge is not a smooth field. A comparison of A
with a nodal model is meaningless, unless it is done on closed loops. Changing the tree only moves the sparks.
The test ``tests/test_gauge_sparks.py`` shows the same in a small model whose source is exactly divergence-free.
