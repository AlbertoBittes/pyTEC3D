Workflow
========

An analysis is a Python script (a *macro*), run in serial or on MPI ranks (``mpiexec -n 4 python macro.py``):

.. code-block:: python

   from pytec3d import selection as sel
   from pytec3d.model import Model
   from pytec3d.solver import Solver

   # 1. the model: the mesh (each element's material is its attribute) and the model data (materials, laws)
   model = Model.read("coil_000000.mfem_root")
   model.data = Model.check_data({"materials": {"1": {"domain": "NON_CONDUCTING", "mur": 1.0},
                                                "2": {"domain": "STRANDED_CONDUCTOR", "mur": 1.0}}})

   # 2. the setup of the serial model: attributes, boundary elements, sets, frames, periodicity, cuts
   sel.select_all(model)
   sel.generate_boundary(model, 1, other="exterior")
   sel.set_attribute_set(model, "box", location="boundary")

   # 3. the solver: the formulation, the order; loading distributes the model and fixes its materials
   solver = Solver("Elem8", order=1)
   solver.load_model(model)

   # 4. the analysis data: boundary conditions, loads, DOF values - they may change between the steps
   sel.set_boundary_condition(solver, "A", 0.0, boundary="box")
   sel.select_attribute(solver, 2)
   sel.set_load(solver, "Js", [0.0, 0.0, 1e6])

   # 5. the steps and the results
   solver.time_step.update(time=1.0, transient_effects=False)
   solver.solve()
   solver.write_output("coil")
   solver.close()

**Serial, then distributed.** A model is serial until it is loaded: every rank holds all of it, and the setup
(attributes, boundary elements, attribute sets, element frames, periodic boundaries, cuts) works on the whole mesh.
``Solver.load_model`` distributes it with MFEM's partitioning, fixes its materials and clears the selection. From then
on only the analysis data changes: boundary conditions, fluxes, loads, DOF values, the time step.

**Collective calls.** On MPI ranks every rank runs the same script; the selection functions, the solves and the
readings are collective (every rank calls them). A value computed from a rank's own elements (e.g.
``get_selection_values``) is summed over the ranks with ``solver.model.comm.allreduce``. Only rank 0 prints by default
(``Solver(root_only_output=True)``).

**The log.** Each run writes ``<name>.log`` (the model, the formulation, a table per step, the run summary) and
``<name>_steps.csv``; the package log level: ``PYTEC3D_LOG_LEVEL``.
