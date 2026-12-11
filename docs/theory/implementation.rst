.. _theory-implementation:

Implementation
--------------

How a formulation becomes the discrete system that MFEM [Anderson2021]_ assembles and solves (``pytec3d.system``).

Formulations, integrators and forms
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A formulation (``pytec3d.formulation``: :class:`~pytec3d.AV`, :class:`~pytec3d.AStar`, :class:`~pytec3d.TPhi`,
:class:`~pytec3d.ReducedPhi`, ... or the user's own) is plain data: its DOF fields (an MFEM collection, the domains where each is active), its
coefficients (functions of the material's properties, the points, the coil direction) and its integrators - an MFEM
integrator class on a form (K stiffness, C first time derivative, M second, F right-hand side), between a test and a
trial field, with a coefficient, on some domains:

.. math::

   \int_\Omega \mathcal{T}(\mathbf{w})\cdot P\,\mathcal{L}(\mathbf{u}),

:math:`\mathcal{T}`, :math:`\mathcal{L}` the value, gradient, curl or divergence of a field (by the integrator: a
mass, diffusion, curl-curl, mixed gradient or vector FE mass integrator) and :math:`P` the coefficient. The 2D
operators (:math:`\nabla\times(u\,\mathbf{e}_z) = \mathsf{R}\nabla u`, the axisymmetric terms) are written as these
integrators times the out-of-plane measure :math:`L`. The system adds every integrator to a ``ParBilinearForm`` (one
space), a ``ParMixedBilinearForm`` (two) or a ``ParLinearForm``, restricted to the attributes of its domains; with a
scalar unknown (ICOIL, V of a 2D conductor, ICUT) a linear form per instance (its row or column), with two the
integral of the coefficient. A NonlinearSystem also builds the tangent forms (K_t, C_t, M_t), their coefficients the
laws' tangents.

Coefficients
~~~~~~~~~~~~

A coefficient that depends on the material only is MFEM's piecewise-constant coefficient (scalar, vector or matrix,
one value per attribute: attribute = material). A coefficient that varies by point - a law's secant or tangent, a
property given as a function of the points :math:`f(\mathbf{x})`, the coordinates, the coil direction - is a
``QuadratureFunction`` coefficient, its values set by NumPy at the quadrature points (a property :math:`f(\mathbf{x})`
once, the laws at every assembly from the fields there). Every element is integrated with the rule of its own geometry
(a native wrapper of the integrators: MFEM takes one rule per integrator), so meshes may mix tetrahedra, hexahedra,
wedges and pyramids. The loads given as Python functions :math:`f(\mathbf{x}, t)` are compiled by numba (PyMFEM's
``mfem.jit``) and take the time of the end of the step.

Spaces and unknowns
~~~~~~~~~~~~~~~~~~~

The fields use MFEM's exact sequence at the formulation's order :math:`p`: H1 :math:`_p` (scalar potentials, the 2D
out-of-plane potential), ND :math:`_p` (edge fields: A, T, Hs), RT :math:`_{p-1}`, L2 :math:`_{p-1}`; one parallel
space per field. The unknowns are the true DOFs of the fields, one block each, then a dense block on the first rank:
the scalar unknowns (one per instance, a material of their domain) and the circuit's node potentials and branch
currents. A field exists on the attributes whose domain has it: the true DOFs no element of these attributes touches
are inactive, fixed to zero (the space is kept whole: hypre's AMS and ADS build their auxiliary spaces from it).

* **Cuts** (T-phi): ICUT is carried by T, :math:`\mathbf{T} = \mathbf{T}' + \mathsf{P}_\text{cut}\,I` with
  :math:`\mathsf{P}_\text{cut} = \mathsf{G}\zeta` (MFEM's discrete gradient of :math:`\zeta`, 1 on the vertices of
  the layer's side) restricted to the DOFs of the layer's elements; after assembly the rows and columns of T are folded
  onto ICUT (:math:`\mathsf{P}^T\mathsf{A}`, :math:`\mathsf{A}\mathsf{P}`, :math:`\mathsf{P}^T\mathsf{A}\mathsf{P}`)
  and the solution stores :math:`\mathbf{T}' + \mathsf{P}I` (:doc:`formulations_potentials`).
* **Circuits**: the circuit's stamps in K and C of the dense block (:doc:`circuits`).

Constraints
~~~~~~~~~~~

The essential DOFs are those of the boundary conditions (``GetEssentialTrueDofs`` of the boundary attributes; values
by MFEM's ``ProjectBdrCoefficient`` and its tangential and normal variants), of the vertex constraints, of the element
constraints (the DOFs of the elements' closure), of the circuit's current sources and the inactive DOFs; a later
condition on a DOF wins. They are eliminated from the step matrix (rows and columns, the diagonal kept), their values
moved to the right-hand side. Periodicity is topological (MFEM's periodic mesh): the identified DOFs are one DOF, no
constraint.

Time scheme
~~~~~~~~~~~

First-order formulations use the theta method (backward Euler at :math:`\theta = 1`, Crank-Nicolson
[CrankNicolson1947]_ at 0.5): :math:`\dot{\mathbf{u}}^{n+1} = c_v\mathbf{u}^{n+1} + \mathbf{h}_v`,
:math:`c_v = 1/(\theta\Delta t)`, and each step solves :math:`(\mathbf{K} + c_v\mathbf{C})\,\mathbf{u}^{n+1} =
\mathbf{F} - \mathbf{C}\mathbf{h}_v`; second-order ones Newmark [Newmark1959]_ (:math:`\beta`, :math:`\gamma`)
[Hughes2000]_. A static step drops C and M. The loads, conditions and circuit sources take their values at the end of
the step. A LinearSystem keeps its step matrix and preconditioner while the scheme's weights and the essential DOFs do
not change; a transient step starts from the extrapolated state. A step whose solve fails may be halved
(``max_bisections``). The time-harmonic solve (``harmonic``) solves :math:`(\mathbf{K}-\omega^2\mathbf{M}+j\omega
\mathbf{C})\,\mathbf{U}=\mathbf{F}` in its real form :math:`\begin{bmatrix}\mathbf{K}' & -\omega\mathbf{C}\\
\omega\mathbf{C} & \mathbf{K}'\end{bmatrix}` (:math:`\mathbf{K}' = \mathbf{K}-\omega^2\mathbf{M}`; MFEM's
``ComplexHypreParMatrix``) by FGMRES with the block-diagonal preconditioner :math:`\mathrm{diag}(\mathbf{P},
\mathbf{P})`, :math:`\mathbf{P}` the system's preconditioner of :math:`\mathbf{K}'+\omega\mathbf{C}`. A value of
time q is taken as a constant plus a sinusoid at the frequency, :math:`F = q(t) - j\,(q(t+T/4) - (q(t)+q(t+T/2))/2)`:
the right-hand side and the essential values are made at the three times and combined, the essential values of both
parts eliminated through the real form.

Linear solvers
~~~~~~~~~~~~~~

The step matrix is one ``HypreParMatrix`` of the blocks (MFEM's ``HypreParMatrixFromBlocks``). A single field is
solved by CG with hypre's [Falgout2002]_ preconditioner of its space: BoomerAMG (H1; the systems options for a vector
H1 field), AMS (ND: the auxiliary-space AMG of the curl-curl operator and its gradient kernel) [HiptmairXu2007]_
[KolevVassilevski2009]_, ADS (RT in 3D; AMS in 2D). Several fields, or a dense block, are solved by FGMRES
[SaadSchultz1986]_ with MFEM's block lower-triangular preconditioner of those (the fields in order, the couplings to
the earlier fields through the matrix), the dense block inverted exactly. A singular edge
system (a curl-curl in non-conducting regions, no gauge) has its right-hand side made orthogonal to the discrete
gradients of its kernel, and its solution is defined up to them: the fields (B, E, J) are not.

Newton's method
~~~~~~~~~~~~~~~

A NonlinearSystem solves each step by its own Newton's method (:doc:`nonlinear`): the residual from the forms at the
iterate (the laws evaluated at its fields), the tangent from the tangent forms, each linear step by the solvers above
down to a tenth of Newton's target at the latest (inexact Newton), the backtracking line search (``line_search``: the
most halvings of a step, halved until the residual norm decreases, the last halving kept). A step starts from the
extrapolated state if its residual is below that of the previous solution.

Outputs
~~~~~~~

The output fields of a formulation (B, H, E, Jt, ...) are sums of terms - a coefficient times the value, gradient or
curl of a field - at the quadrature points, L2-projected element by element on a discontinuous space of the
formulation's order (no averaging); in the stranded conductors of A-V, Jt is the source current density Js.
``write`` adds them to MFEM's ParaView [Ahrens2005]_ data collection, a cycle per call.

Adaptivity
~~~~~~~~~~

``adapt`` estimates the error of an output field by Zienkiewicz-Zhu (per element, the distance of the field from its
L2 projection on continuous H1), refines the elements whose estimate exceeds a fraction of the largest (MFEM's
refinement; hexahedra and quadrilaterals on a non-conforming mesh), coarsens those below another fraction (MFEM's
``DerefineByError``, the indicator carried to the children as an order-0 L2 grid function), rebalances the ranks and
makes the system again on the new model. The state's grid functions are carried by MFEM's space updates (interpolation
on refinement, local projection on coarsening), then put on the new spaces through their true DOFs, the inactive DOFs
zero; the dense values, the time and the load records are kept (the selections follow the mesh).

Parallelism
~~~~~~~~~~~

A serial model is distributed when its system is made (MFEM's METIS partitioning [KarypisKumar1998]_ of the mesh):
every rank holds its elements, the blocks their true DOFs, the scalar unknowns and the circuit the first rank. The
selections follow the model (their rules evaluated again on the distributed mesh). Every function of the API that
assembles, solves or reads the solution over the ranks is collective.
