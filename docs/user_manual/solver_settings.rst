Solver Settings
===============

``solver.solver_settings`` has three groups. Keys left out keep their default
(:data:`pytec3d.solver.DEFAULT_SOLVER_SETTINGS`); unknown keys are errors, so a misspelled setting is never ignored
silently. The settings are read at every ``solve()``, so they can change between two steps: a change of the
``linear`` group or of the PETSc options rebuilds and refactorizes the system matrix at the next solve, and a PETSc
option removed (set to ``None``) is cleared.

The linear systems are solved with `PETSc <https://petsc.org/>`_ [PETScManual]_: the ``linear`` group configures a
KSP (Krylov solver) and its PC (preconditioner), described in the `KSP chapter
<https://petsc.org/release/manual/ksp/>`_ of the PETSc manual; the ``nonlinear`` group configures the Newton solver of
libMesh (:libmesh:`NewtonSolver`) [Kirk2006]_.

.. code-block:: python

   solver.solver_settings = {
       "linear": {                       # PETSc KSP, alone or inside each Newton iteration
           "ksp_type": "preonly",        # a supported PETSc KSP name
           "pc_type": "auto",            # cholesky if the matrix is symmetric, else lu; or a PETSc PC name
           "relative_tolerance": 1e-6,   # finite, > 0
           "absolute_tolerance": 1e-10,  # finite, > 0, <= relative_tolerance
           "divergence_tolerance": None, # None (PETSc default) or > 0
           "max_iterations": 100,        # integer >= 1
           "initial_guess_nonzero": False,
           "factor_solver_type": "mumps",  # package of auto / lu / cholesky; None for the PETSc default
           "block_low_rank": False,      # MUMPS compresses the factors; see "Large models"
       },
       "nonlinear": {                    # libMesh Newton solver (models with nonlinear laws)
           "max_iterations": 50,
           "absolute_residual_tolerance": 1e-35,
           "relative_residual_tolerance": 1e-8,
           "absolute_step_tolerance": 1e-8,
           "relative_step_tolerance": 1e-8,
           "require_residual_reduction": False,
           "require_finite_residual": True,
           "brent_line_search": True,    # False: plain backtracking
           "picard": False,              # True: the Jacobian of the laws is their secant
           "minimum_step_length": 1e-5,  # in (0, 1]
           "linear_tolerance_multiplier": 1e-3,
           "continue_after_max_iterations": True,
           "continue_after_backtrack_failure": False,
           "verbose": True,
       },
       "petsc_options": {                # set before each linear solve; "" for a flag, None removes a default
           "-ksp_monitor": "", "-ksp_view": "", "-ksp_converged_reason": "", "-log_view": "",
           "-ksp_monitor_true_residual": "", "-ksp_monitor_solution": "", "-mat_mumps_icntl_4": "2",
       },
   }

Changing one setting only:

.. code-block:: python

   solver.solver_settings["nonlinear"] = {"max_iterations": 20}            # the other nonlinear keys keep their default
   solver.solver_settings["petsc_options"] = {"-ksp_view": None, "-log_view": None}   # remove two defaults

``solver.effective_solver_settings()`` returns the merged settings; the log prints the *Solver configuration* table
and lists the settings that differ from the defaults.

Linear solver
-------------

The default is a **direct** solve: ``preonly`` + ``auto`` (:petsc:`KSPPREONLY <KSP/KSPPREONLY>`) with **MUMPS** (`MUMPS <https://mumps-solver.org/>`_, the parallel multifrontal solver [Amestoy2001]_,
through :petsc:`MATSOLVERMUMPS <Mat/MATSOLVERMUMPS>`), robust for the indefinite and ill-conditioned systems of
eddy-current problems (curl-curl operators, coupled electric unknowns, edge elements), in serial and in parallel. Its
memory grows quickly with the size of 3D models.

``auto`` looks at the matrix: it is compared with its transpose each time it changes. A symmetric matrix is factorized as
LDL\ :sup:`T` (:petsc:`PCCHOLESKY <PC/PCCHOLESKY>`; MUMPS pivots, so the matrix need not be positive definite), which stores
about half of the factors and takes about half of the operations; any other matrix as LU (:petsc:`PCLU <PC/PCLU>`). The
step report says which one was used. Symmetric: static fields without circuit unknowns, plasma equilibria, A\*-A, the
time-integrated 2D coil types. Not symmetric: the coils with circuit unknowns, the transient T-phi steps and the PHI types
with Hs (one field drives the other, not the reverse), the transient A-V types in 3D. Set
``lu`` or ``cholesky`` to choose; ``cholesky`` reads only one half of the matrix, whatever the other half is.

Iterative solvers (``ksp_type`` ``gmres`` [SaadSchultz1986]_, ``fgmres``, ``bcgs``... with ``pc_type`` ``ilu``,
``asm``, ``bjacobi``, ``hypre``, ``gamg``...) use less memory but need a preconditioner suited to the problem; generic
preconditioners converge poorly on curl-curl operators, which need auxiliary-space preconditioners such as the AMS of
`hypre <https://hypre.readthedocs.io/>`_ [HiptmairXu2007]_ (:petsc:`PCHYPRE <PC/PCHYPRE>`). Check
``linear_iterations`` and the true residual of each step; the tolerances are those of :petsc:`KSPSetTolerances
<KSP/KSPSetTolerances>`. pyTEC3D does not give AMS what it needs (the edge-to-node map, no tree gauge, a separate
circuit block), so for large models stay with MUMPS and see :ref:`large-models-mumps`.

Accepted ``ksp_type`` (:petsc:`KSPType <KSP/KSPType>`): ``preonly gmres fgmres bcgs bcgsl cgs cg minres symmlq lgmres
ibcgs gcr tfqmr tcqmr cr lsqr bicg richardson chebyshev``. Accepted ``pc_type`` (:petsc:`PCType <PC/PCType>`): ``auto lu
cholesky ilu icc asm gasm bjacobi jacobi sor eisenstat hypre ml gamg mg ksp none``.

A linear solve that does not converge, or whose factorization fails, stops the run: ``solve()`` raises
:class:`~pytec3d.errors.ConvergenceError`.

After every linear solve the solver computes the **true residual** :math:`\|b-Ax\|/\|b\|` of the reduced system and
warns above :math:`10^{-6}`.

Useful PETSc / MUMPS options
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Every ``-mat_mumps_icntl_<n>`` option of PETSc is listed in :petsc:`MATSOLVERMUMPS <Mat/MATSOLVERMUMPS>`, the meaning
of each ICNTL parameter in the `MUMPS user guide <https://mumps-solver.org/index.php?page=doc>`_. The monitors are
described in :petsc:`KSPMonitor <KSP/KSPMonitor>`, :petsc:`KSPView <KSP/KSPView>` and the `profiling chapter
<https://petsc.org/release/manual/profiling/>`_ (``-log_view``).

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Option
     - Effect
   * - ``"-mat_mumps_icntl_4": "2"``
     - MUMPS verbosity (default 2; ``"0"`` for silence).
   * - ``"-mat_mumps_icntl_24": "1"``
     - Null pivot detection: the step report then gives the number of null pivots; non-zero means a singular matrix
       (a missing boundary condition, a floating potential).
   * - ``"-mat_mumps_icntl_14": "50"``
     - Extra workspace (percent) when MUMPS stops with a memory error (INFOG(1) = -9).
   * - ``"-mat_mumps_icntl_7": "5"``
     - Ordering (5 = METIS [KarypisKumar1998]_).
   * - ``"-ksp_monitor": None``, ``"-ksp_view": None``, ``"-log_view": None``
     - Remove the default monitors (they print to the standard output only, not to the log).

.. _large-models-mumps:

Large models: time and memory of MUMPS
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

MUMPS solves in two phases. The **analysis** orders the unknowns; it runs once, when the pattern of the matrix
changes (the first step, new constraints). The **factorization** runs each time the values change (a Newton iteration,
a new time step size); with the same matrix the old factors are reused. Three options help on large 3D models. None of
them is on by default, because they change the results slightly or are slower on small models.

Measured on a cube of 80 x 80 x 80 HEX20 cells (``AVA3D_edge``, a conductor and a coil with its circuit, 1.6 million
unknowns), 8 MPI processes, one static and one transient step:

.. list-table::
   :header-rows: 1
   :widths: 40 14 16 14 16

   * - Options
     - Analysis [s]
     - Factorization [s]
     - Memory [GB]
     - Change of B
   * - default
     - 11.7
     - 19.5
     - 16.7
     - (reference)
   * - ``block_low_rank`` (``preonly``)
     - 11.8
     - 11.9
     - 14.3
     - 2e-7
   * - ``block_low_rank`` + ``gmres`` (2-3 iterations)
     - 11.8
     - 13.2
     - 14.1
     - 1e-12
   * - parallel ordering, ParMETIS
     - 4.0
     - 27.3
     - 18.8
     - 1e-12
   * - parallel ordering, PT-Scotch
     - 2.5
     - 43.9
     - 25.4
     - 1e-12
   * - out of core
     - (not measured at this size; on a 40^3 cube 0.36 GB instead of 1.0 GB, about the same time)
     -
     -
     -

**Block low-rank (BLR).** ``"block_low_rank": True`` makes MUMPS compress the blocks of the factors that carry
little information, to a precision of 1e-10. This saves time and memory, but the solution is no longer exact to
rounding: B changed by 2e-7 in the test above (at precision 1e-8, set with ``"-mat_mumps_cntl_7": "1e-8"``, by 6e-5).

Getting the exact result back is your job: choose GMRES as the KSP. GMRES then uses the compressed factors as a
preconditioner and corrects the solution in 2-3 iterations, at little cost. With the default ``preonly`` nothing
corrects it:

.. code-block:: python

    solver.solver_settings = {
        "linear": {
            "block_low_rank": True,
            "ksp_type": "gmres",           # your choice: corrects the compressed factors
            "relative_tolerance": 1e-12,
            "absolute_tolerance": 1e-30,
        },
    }

The iterative refinement of MUMPS itself (``-mat_mumps_icntl_10``) did not improve the result in this test.

**Parallel ordering.** The analysis normally runs on one process. ``"-mat_mumps_icntl_28": "2"`` runs it on all
processes, with ParMETIS (``"-mat_mumps_icntl_29": "2"``) or PT-Scotch (``"1"``). The analysis gets 3 to 5 times
faster, but the ordering is worse, so every factorization is slower and needs more memory. With 8 processes this was
a loss. It may pay off with many processes, where the serial analysis becomes the slowest part, or when the analysis
does not fit in the memory of one process.

**Out of core.** ``"-mat_mumps_icntl_22": "1"`` keeps the factors on disk instead of in memory. pyTEC3D also does this
by itself: when MUMPS reports that it cannot get the memory for the factorization (INFOG(1) = -13, an allocation
failed, or -19, more than the cap below), the factorization is done again out of core, with a warning, and so are the
next ones until the solver settings change. The files go to the folder of ``-mat_mumps_ooc_tmpdir``, else of the
``MUMPS_OOC_TMPDIR`` environment variable, else the working folder (MUMPS alone would use ``/tmp``); MUMPS deletes
them at the end.

To be sure the fallback works, give MUMPS a memory budget: ``"-mat_mumps_icntl_23": "<MB per process>"``. Without it,
the operating system or the job scheduler may simply kill a process that asks for too much memory, and no error ever
reaches MUMPS. Note that with a budget MUMPS uses more of it than it needs (in a test, 3 GB of a 5 GB budget for a
factorization of 1 GB), so set it to the memory you can really give.

Nonlinear solver
----------------

Used when at least one cell has a nonlinear law (:doc:`nonlinear`, :ref:`theory-newton`). The defaults suit B-H
curves; superconductor power laws need other settings (absolute tolerance, ``require_residual_reduction`` depending on
the problem, Picard does not converge): :ref:`superconductor-settings`. Advice for each setting,
with numbers: :ref:`nonlinear-settings-practice`.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Setting
     - Meaning
   * - ``max_iterations``
     - Maximum Newton iterations per step.
   * - ``absolute_residual_tolerance`` / ``relative_residual_tolerance``
     - Converged when the residual norm, or its ratio to the initial one, is below (any one of the four tolerances stops
       the iterations).
   * - ``absolute_step_tolerance`` / ``relative_step_tolerance``
     - Converged when the update norm, or its ratio to the solution norm, is below.
   * - ``require_residual_reduction``
     - Reject iterates that do not reduce the residual (with the line search).
   * - ``require_finite_residual``
     - Stop on NaN / Inf residuals.
   * - ``brent_line_search``
     - Line search by Brent's method [Brent1973]_ (True) or plain backtracking (False).
   * - ``picard``
     - Picard iteration (True): the Jacobian of each law is its secant, the tangent part dropped, so that a full step
       is :math:`u_{k+1}=K_s(u_k)^{-1}f`; the residual, tolerances and line search are those of Newton. It converges
       linearly, but it can be more robust far from the solution (steep laws).
   * - ``minimum_step_length``
     - Smallest step of the line search, in (0, 1].
   * - ``linear_tolerance_multiplier``
     - Tolerance of each linear solve, relative to the current residual (iterative solvers).
   * - ``continue_after_max_iterations``
     - libMesh: return the last iterate when ``max_iterations`` is reached (True) or fail inside the solver. Either
       way ``solve()`` raises :class:`~pytec3d.errors.ConvergenceError` for a step that did not converge.
   * - ``continue_after_backtrack_failure``
     - Accept the iterate when the line search fails.
   * - ``verbose``
     - Print the Newton iterations (standard output).

Threads and MPI
---------------

``Solver(num_threads=n)`` sets the threads per MPI process of the C++ solver (the first session of a process sets it
for the process). Parallel runs use ``mpirun -np <n> python script.py``; the memory used by the direct solver is reported
in the step report of every factorization (total and on the largest rank).
