"""The source field T0 of a current density given at the quadrature points: an edge field with curl T0 = J (its
solenoidal part), on the whole mesh, in the edge space of the formulation's order. Internal.

The weak problem: (curl T0, curl w) = (J, curl w) for every edge function w; n x T0 = 0 on the walls where H x n = 0
(the formulation's fixed potential), free elsewhere: on a wall with B.n = 0 forcing it would contradict Ampere when
loops on the wall link the current (a sector model with the axis cut out), and the current may cross only there. The
solution orthogonal to the discrete gradients (CG with hypre's AMS on the singular curl-curl matrix: the right-hand
side is orthogonal to them, (J, curl grad v) = 0). curl T0 is the L2 projection of J on the discrete solenoidal
fields: J where J is (discretely) solenoidal; T0 is the coil's field in vacuum (H = I T0 - grad phi in the scalar
potential formulations: T0 and grad phi in the same discrete spaces, no cancellation in iron). Where J is not in the
discrete curl space (a direction field with kinks inside the cells), the projection's error spreads over the mesh: in
the regions given as ``curl_free`` (the conductors, where the carrier has unknowns of its own: a curl of T0 there would
be a current they cannot remove) the curl-curl form is weighted by 1e4: the error there 1e4 times smaller (AMS stalls
at 1e6). Collective.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .errors import SolveError


def source_field(fes: Any, qs: Any, j: np.ndarray, rule: Any, fixed: list[int] | None = None,
                 curl_free: list[int] = (), rel_tol: float = 1e-12, max_iter: int = 2000) -> np.ndarray:
    """T0 of a current density J on an edge space (true DOFs).

    Args:
        fes: The edge space (ParFiniteElementSpace of ND_FECollection, the whole mesh).
        qs: The QuadratureSpace of J's points.
        j: Shape (points, 3): J at the points (zero outside the conductors).
        rule: f(integrator) -> the integrator on the points' rules (the system's Native.geometry_rule).
        fixed: The boundary attributes where n x T0 = 0 (H x n = 0 there); free elsewhere.
        curl_free: The attributes where curl T0 = 0 (J zero there; weighted by 1e4).
        rel_tol, max_iter: CG's.

    Returns:
        T0 on the space's true DOFs.

    Raises:
        SolveError: If CG does not converge.
    """
    from ._blocks import _Blocks
    from ._mfem import MPI, mfem
    from ._native import Native
    mesh = fes.GetParMesh()
    comm = mesh.GetComm()
    qf = mfem.QuadratureFunction(qs, 3)
    qf.Assign(mfem.Vector(np.ascontiguousarray(j, dtype=float).ravel()))
    coefficient = Native.checked(qf)
    b = mfem.ParLinearForm(fes)
    b.AddDomainIntegrator(rule(mfem.VectorFEDomainLFCurlIntegrator(coefficient)))
    b.Assemble()
    weights = np.ones(max(int(mesh.attributes.Max()), 1))
    weights[np.asarray(curl_free, dtype=int) - 1] = 1e4
    weight = mfem.PWConstCoefficient(mfem.Vector(weights))
    a = mfem.ParBilinearForm(fes)
    a.AddDomainIntegrator(mfem.CurlCurlIntegrator(weight))
    a.Assemble()
    n = int(mesh.bdr_attributes.Max()) if mesh.bdr_attributes.Size() else 0
    n = comm.allreduce(n, op=MPI.MAX)
    ess = mfem.intArray()
    if n and fixed:
        fes.GetEssentialTrueDofs(mfem.intArray([1 if (k + 1) in fixed else 0 for k in range(n)]), ess)
    x = mfem.ParGridFunction(fes)
    x.Assign(0.0)
    A, X, B = mfem.HypreParMatrix(), mfem.Vector(), mfem.Vector()
    a.FormLinearSystem(ess, x, b, A, X, B)
    ams = mfem.HypreAMS(A, fes)
    ams.SetSingularProblem()
    ams.SetPrintLevel(0)
    cg = mfem.CGSolver(comm)
    cg.SetRelTol(rel_tol)
    cg.SetMaxIter(max_iter)
    cg.SetPrintLevel(-1)
    cg.SetPreconditioner(ams)
    cg.SetOperator(A)
    cg.Mult(B, X)
    if not cg.GetConverged():   # (hypre's AMS failed on the singular problem: first order tetrahedra without fixed
        P = _Blocks._regularized(A, fes, np.asarray(ess.ToList(), dtype=np.int64))   # walls) - again, AMS on A + eps M
        ams = mfem.HypreAMS(P, fes)
        ams.SetPrintLevel(0)
        cg.SetPreconditioner(ams)   # (the operator set: AMS keeps P)
        X.Assign(0.0)
        cg.Mult(B, X)
    if not cg.GetConverged():
        raise SolveError(f"the source field T0: CG did not converge ({cg.GetNumIterations()} iterations, "
                         f"residual {cg.GetFinalNorm():.3e})")
    return np.asarray(X.GetDataArray()).copy()
