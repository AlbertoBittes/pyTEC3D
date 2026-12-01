.. _theory-implementation:

Implementation
--------------

How the element types of the library become the discrete system that MFEM [Anderson2021]_ assembles and solves.

Kernels and forms
~~~~~~~~~~~~~~~~~

An element type writes each form - K (stiffness), C (first time derivative), M (second), F (right-hand side) and the
tangents K_t, C_t, M_t of a nonlinear analysis - as a sum of kernels

.. math::

   \int_\Omega \mathcal{T}(\mathbf{w})\cdot P\,\mathcal{L}(\mathbf{u}),

a test quantity :math:`\mathcal{T}` and a trial quantity :math:`\mathcal{L}` (the value, gradient, curl or
divergence of a field, or a scalar unknown) and a coefficient :math:`P` (an expression of material properties,
element loads, coordinates). The library's parser expands the axisymmetric and cylindrical operators into these terms.
``_forms.py`` lowers each kernel to an MFEM integrator by its pair of quantities - a mass, a diffusion, a curl-curl, a
mixed gradient or dot-product integrator - on a ``ParBilinearForm`` (one space) or a ``ParMixedBilinearForm`` (two)
per pair of blocks, restricted to the attributes of its domains. The kernels whose coefficients change (the laws) form
the dynamic part, assembled again at every update; the others are assembled once.

Coefficients
~~~~~~~~~~~~

``_coefficients.py`` evaluates the expressions of the element types on the regions (one per material): a value per
region when it is uniform there (MFEM's piecewise-constant coefficients), else a value per quadrature point
(``QuadratureFunction`` coefficients) computed by numba-compiled code - coordinates, rotated tensors of curvilinear
frames, element loads, and the secants and tangents of the nonlinear laws (point overrides, re-evaluated at each
Newton iterate). Every element is integrated with the rule of its own geometry (a native wrapper of the integrators:
MFEM takes one rule per integrator), so meshes may mix tetrahedra, hexahedra, wedges and pyramids.

Spaces and blocks
~~~~~~~~~~~~~~~~~

The fields use MFEM's exact sequence at the model order :math:`p`: H1 :math:`_p` (scalar potentials, nodal vector
potentials), ND :math:`_p` (edge fields: A, T, Hs), RT :math:`_{p-1}`, L2 :math:`_{p-1}`; one parallel space per
collection, shared by the fields on it. ``_blocks.py`` lays out the unknowns: one block per field (per component of an
H1 vector field), sized by its unknowns on each rank. A field exists on the regions whose domain has it; the DOFs no
element of these regions touches are inactive.

* **Fields on some regions** (V on the conductors): an H1 or L2 field keeps its active DOFs only as unknowns, its
  space's true DOFs :math:`x = \mathsf{P}\,y` with :math:`\mathsf{P}` the 0 / 1 prolongation of the active ones (the
  blocks :math:`\mathsf{P}^T A\,\mathsf{P}`, the right-hand side :math:`\mathsf{P}^T b`; loads and essential DOFs
  given on the space are restricted to the unknowns). The system then carries no unknown outside the field's regions
  (V of the 3D A-V formulations: a few percent of its space). An ND or RT field keeps its whole space - hypre's AMS and
  ADS build their auxiliary spaces from it - with its inactive DOFs fixed to zero.

* **Scalar unknowns** (VOLT, EMF, a 2D conductor's V, a cut's ICUT): one unknown per instance, a material. Their
  kernels are assembled on the L2 space of order 0 (one value per element) and reduced by the prolongation
  :math:`\mathsf{P}` (element -> its material's unknown): the blocks :math:`\mathsf{P}^T A\,\mathsf{P}`, the
  right-hand side :math:`\mathsf{P}^T b`. The unknowns live on the first rank.
* **Cuts** (T-phi): ICUT is carried by T, :math:`\mathbf{T} = \mathbf{T}' + \mathsf{P}_\text{cut}\,I` with
  :math:`\mathsf{P}_\text{cut} = \mathsf{G}\zeta` (MFEM's discrete gradient of :math:`\zeta`, 1 on the cut's side)
  restricted to the layer's closure; the forms move T's contributions to ICUT (:math:`\mathsf{P}^T A\,\mathsf{P}`) and
  the outputs read :math:`\mathbf{T}' + \mathsf{P}I` back (:doc:`formulations_potentials`). An equivalent formulation
  with explicit cut terms in the element library was tried and kept aside (``docs/design_pymfem_api.md``).
* **Circuits**: one more block, the node potentials and branch currents, on the first rank, with the circuit's stamps
  in K and C (:doc:`circuits`).

Constraints
~~~~~~~~~~~

The essential DOFs are those of the boundary conditions (``GetEssentialTrueDofs`` of the attributes; values projected
on the boundary by MFEM's ``ProjectBdrCoefficient`` / tangential / normal projections), the DOF values (vertices,
element closures, instances) and the inactive DOFs of the ND / RT fields. They are eliminated from the step matrix (rows and columns, the
diagonal kept), their values moved to the right-hand side. Periodicity is topological (MFEM's periodic mesh): the
identified DOFs are one DOF, no constraint.

Time scheme
~~~~~~~~~~~

First-order formulations use the theta method (backward Euler at :math:`\theta = 1`, Crank-Nicolson
[CrankNicolson1947]_ at 0.5): :math:`\dot{\mathbf{u}}^{n+1} = c_v\mathbf{u}^{n+1} + \mathbf{h}_v`,
:math:`c_v = 1/(\theta\Delta t)`, and each step solves :math:`(\mathbf{K} + c_v\mathbf{C})\,\mathbf{u}^{n+1} =
\mathbf{F} - \mathbf{C}\mathbf{h}_v` (+ the theta-weighted terms of the previous step); second-order ones Newmark [Newmark1959]_ (:math:`\beta`,
:math:`\gamma`) [Hughes2000]_. A static step drops C and M. The step matrix is reused while the time step, the
essential DOFs and the forms do not change. A transient step may start from the extrapolated state.

Linear solvers
~~~~~~~~~~~~~~

The step matrix is a block system. A single field is solved by CG or GMRES [SaadSchultz1986]_ with hypre's [Falgout2002]_ preconditioner
of its space: BoomerAMG (H1), AMS (ND: the auxiliary-space AMG of the curl-curl operator and its gradient kernel)
[HiptmairXu2007]_ [KolevVassilevski2009]_, ADS (RT); several fields by FGMRES with a block preconditioner (the field split), the scalar
unknowns and the circuit one dense block. A singular edge system (a curl-curl in non-conducting regions, no gauge) has
its right-hand side made orthogonal to the discrete gradients of its kernel, and its solution is defined up to them:
the fields (B, E, J) are not.

Newton's method
~~~~~~~~~~~~~~~

A nonlinear analysis solves each step with MFEM's ``NewtonSolver``: the residual from the forms at the iterate (the
laws evaluated at its fields), the tangent from the tangent forms, its linear steps by the solvers above. A native
subclass adds the backtracking line search (``newton_line_search``: the step halved until the residual norm decreases)
through MFEM's ``ComputeScalingFactor`` hook.

Outputs
~~~~~~~

The output fields of an element type (B, H, E, Jt, ...) are expressions of the fields and coefficients at the
quadrature points; they are written L2-projected element by element on a discontinuous space of the model order
(no averaging), with the DOF fields in their own spaces and the scalar unknowns as one value per element, in MFEM's
ParaView [Ahrens2005]_ or VisIt data collections.

Parallelism
~~~~~~~~~~~

A serial model is distributed when it is loaded (MFEM's METIS partitioning [KarypisKumar1998]_ of the mesh): every
rank holds its elements, the blocks their true DOFs, the scalar unknowns and the circuit the first rank. Every
function of the API that assembles, solves or reads the solution is collective.
