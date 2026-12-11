Workflow
========

An analysis is a Python script (a *macro*), run in serial or on MPI ranks (``mpiexec -n 4 python macro.py``). It is a
flat sequence of API calls on a few plain objects:

.. code-block:: python

   import numpy as np
   from pytec3d import AV, Domain, Field, LinearSystem, Material, Model, StrandedCoil

   # 1. the model: the mesh (each element's attribute is its material) and the materials by attribute
   model = Model.read("coil.mesh")
   coil = StrandedCoil(cut="cut")
   coil.properties = {"mur": np.eye(3), "turns": 2000, "cross_section": 0.04, "resistance": 20.0,
                      "volume": 0.126, "symmetry": 12}
   model.materials = {1: Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)}), 2: coil}

   # 2. the setup of the serial model: attributes, boundary elements, named attribute sets, periodicity
   model.generate_boundary(10, model.select(), other="exterior")   # the exterior faces: boundary attribute 10
   model.add_set("box", [10], boundary=True)
   model.add_set("coil", [2])

   # 3. the system: the formulation (with its order) on the model; building it distributes the model
   system = LinearSystem(model, AV(dim=3, order=1))

   # 4. the analysis data: boundary conditions, loads, constraints (they may change between the steps)
   system.boundary_condition(Field.A, "box", [0.0, 0.0, 0.0])
   system.boundary_condition(Field.ICOIL, "coil", lambda t: 100.0 * min(t / 1e-3, 1.0))

   # 5. the steps and the results
   for k in range(1, 11):
       system.step(k * 1e-4)                    # backward Euler (theta=1); static=True: a static step
       system.write("coil")                     # output/coil.pvd: the output fields (B, H, E, Jt, ...)

The objects
-----------

* :class:`~pytec3d.Model` (:doc:`model`): the MFEM mesh and ``materials``, a dict by attribute. Attribute, material and
  domain are one to one.
* :class:`~pytec3d.Material`, :class:`~pytec3d.StrandedCoil`, :class:`~pytec3d.CutLayer` (:doc:`model`): a domain,
  properties by name (numbers, vectors, tensors or functions of the points) and nonlinear laws
  (:class:`~pytec3d.NonlinearLaw` with a :class:`~pytec3d.Curve`: :doc:`nonlinear`).
* :class:`~pytec3d.Selection` (:doc:`selection`): sets of elements, boundary elements or vertices made by
  ``model.select``, combined with ``| & - ~``.
* the formulations :class:`~pytec3d.AV`, :class:`~pytec3d.AStar`, :class:`~pytec3d.TPhi`, :class:`~pytec3d.ReducedPhi`
  (:doc:`element_library`), or one of your own derived from :class:`~pytec3d.Formulation` (:doc:`weak_forms`).
* :class:`~pytec3d.LinearSystem`, :class:`~pytec3d.NonlinearSystem` (:doc:`system`): the formulation on the model,
  its loads and conditions (:doc:`conditions_and_loads`), the steps, the outputs (:doc:`outputs`).
* :class:`~pytec3d.circuit.Circuit` (:doc:`circuits_and_cuts`): coils and conductors with lumped elements.
* :class:`~pytec3d.Field`, :class:`~pytec3d.Domain`: the enumerations of the physical fields and of the domains.

They are plain data with public attributes: nothing is checked when they are made or changed. The system checks what
it needs when it is built (a property a formulation reads, missing: :class:`~pytec3d.errors.ModelError`).

Serial, then distributed
------------------------

A model is serial until a system is built on it: every rank holds all of it, and the setup (attributes, boundary
elements, attribute sets, periodicity) works on the whole mesh. ``LinearSystem(model, ...)`` distributes it with
MFEM's partitioning: ``model.mesh`` becomes a ``ParMesh``. Selections follow the model (their rules are evaluated again
on the distributed mesh); the attribute sets are carried by MFEM. From then on only the analysis data changes.

Collective calls
----------------

On MPI ranks every rank runs the same script; the system's commands, the steps and ``integrate`` are collective. A
selection's ``mask`` and ``indices`` are this rank's entities; ``count()`` sums over the ranks. Print on rank 0
(``if model.comm.rank == 0``).

The log
-------

The package logs (rank 0) the model, the system (fields, DOFs, set-up time) and one line per step (linear and Newton
iterations, time). The level: ``pytec3d.set_log_level("DEBUG")`` or the environment variable ``PYTEC3D_LOG_LEVEL``.
``pytec3d.set_log_file("run.log")`` also writes it to a file (rank 0), with the run's wall time and warning and error
counts at the end.
