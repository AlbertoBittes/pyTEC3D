"""Discretely solenoidal sources: a vector field t on some regions made orthogonal to the discrete gradients,
``T = t - grad psi``. Internal to pyTEC3D.

The gauge-free edge A formulations need the source terms - a stranded coil's coupling column ``int T . w`` and its
current density - orthogonal to the gradients of the H1 space of the model order (the edge space's kernel): ``int T .
grad v = 0``, else the system is inconsistent and its Krylov solve stalls (a direction 1e-5 off is enough). psi is the
H1 solution, on the regions only (unit conductivity there), of

    int grad psi . grad v = int t . grad v      for the H1 functions v of the regions,

integrated with the rules of the forms at the same quadrature points (the projection is exact for them):

* natural condition on the regions' surface inside the mesh: no current leaves through it;
* psi = 0 on the regions' faces on the boundary of the mesh that t crosses (|t . n| > |t| / 2: a symmetry plane - a
  sector of a coil cut by its symmetry planes; where t runs along the boundary, natural) and on electrodes (boundary
  attributes: a coil fed through its faces);
* nothing fixed (a closed coil, a sector closed by periodicity): psi fixed at one DOF.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from ._mfem import MPI, MfemHelpers, mfem
from .errors import ModelError


def solenoidal(model: Any, quadrature: Any, values: np.ndarray, attributes: Iterable[int],
               electrodes: Iterable[int] = ()) -> np.ndarray:
    """A vector field at the quadrature points made discretely solenoidal on some regions. Collective.

    Args:
        model: The loaded (distributed) model.
        quadrature: The quadrature points (pytec3d._quadrature.Quadrature) of ``values``.
        values: Shape (points, 3): t, global coordinates (its values off the regions are ignored).
        attributes: The element attributes of the regions.
        electrodes: Boundary attributes where psi = 0 (the current enters or leaves there).

    Returns:
        Shape (points, 3): t - grad psi on the regions, zero elsewhere.

    Raises:
        ModelError: If the regions have no element (over the ranks) or an electrode attribute is missing.
    """
    from ._native import Native
    spaces, comm = model._spaces, model.comm
    attributes = np.fromiter(attributes, dtype=np.int64)
    fes = spaces.space("h1", int(model.order))
    region = np.isin(model._attributes, attributes)
    ltdof = spaces.ldof_to_ltdof(fes)
    inside = spaces.element_dofs(fes, region)
    free = np.zeros(fes.GetTrueVSize(), dtype=bool)
    free[ltdof[inside & (ltdof >= 0)]] = True
    if not comm.allreduce(int(free.any()), op=MPI.MAX):
        raise ModelError(f"solenoidal source: no element of the attributes {attributes.tolist()}")
    fixed = ~free
    t_elements = np.zeros((model.mesh.GetNE(), 3))   # (the mean of t in each element: which faces it crosses)
    np.add.at(t_elements, quadrature.element, values)
    counts = np.bincount(quadrature.element, minlength=model.mesh.GetNE())
    t_elements /= np.maximum(counts, 1)[:, None]
    fixed |= _crossed_exterior(model, fes, region, t_elements)
    for attribute in electrodes:
        fixed[_boundary_dofs(model, fes, int(attribute))] = True
    if not comm.allreduce(int((fixed & free).any()), op=MPI.MAX):   # psi defined up to a constant: one DOF fixed
        owner = comm.allreduce(comm.rank if free.any() else comm.size, op=MPI.MIN)
        if comm.rank == owner:
            fixed[np.nonzero(free)[0][0]] = True
    n = max(model._n_attributes, int(model.mesh.attributes.Max()) if model.mesh.attributes.Size() else 0)
    sigma_values = mfem.Vector(np.isin(np.arange(1, n + 1), attributes).astype(float))
    sigma = mfem.PWConstCoefficient(sigma_values)
    qf = mfem.QuadratureFunction(quadrature.space, 3)
    data = np.where(region[quadrature.element][:, None], values, 0.0)
    qf.GetDataArray()[:] = np.ascontiguousarray(data).reshape(-1)
    t = Native.checked(qf)
    b = mfem.ParLinearForm(fes)
    b.AddDomainIntegrator(Native.geometry_rule(mfem.DomainLFGradIntegrator(t), quadrature.order))
    b.Assemble()
    a = mfem.ParBilinearForm(fes)
    a.AddDomainIntegrator(Native.geometry_rule(mfem.DiffusionIntegrator(sigma), quadrature.order))
    a.Assemble()
    psi = _poisson(fes, a, b, fixed)
    grad = mfem.GradientGridFunctionCoefficient(psi)
    kept: list[Any] = [grad]
    if quadrature.mixed:   # (MFEM's generic projection: its fast ones take one element geometry)
        marker = MfemHelpers.int_array(np.ones(int(model.mesh.attributes.Max()), dtype=np.int32))
        kept += [marker]
        grad = mfem.VectorRestrictedCoefficient(grad, marker)
    out_qf = mfem.QuadratureFunction(quadrature.space, 3)
    grad.Project(out_qf)
    out = data - np.asarray(out_qf.GetDataArray()).reshape(quadrature.size, 3)
    out[~region[quadrature.element]] = 0.0
    del kept, sigma_values, t
    return out


def _crossed_exterior(model: Any, fes: Any, region: np.ndarray, t: np.ndarray) -> np.ndarray:
    """The true DOFs of the region's faces on the boundary of the mesh that t crosses (|t . n| > |t| / 2: a symmetry
    plane, not a face t runs along). Collective.

    Args:
        model: The loaded model.
        fes: The H1 space.
        region: Mask of the local elements of the region.
        t: t per local element, shape (elements, 3).

    Returns:
        Mask of the true DOFs.
    """
    mesh, spaces = model.mesh, model._spaces
    shared = {int(mesh.GetSharedFace(i)) for i in range(mesh.GetNSharedFaces())} if hasattr(mesh, "GetNSharedFaces") \
        else set()
    marker = spaces.gridfunction(fes)
    marker.Assign(0.0)
    data = marker.GetDataArray()
    normal = mfem.Vector(3)
    for i in range(mesh.GetNBE()):   # (a load-time topology pass over the boundary elements)
        face = int(mesh.GetBdrElementFaceIndex(i))
        if mesh.FaceIsInterior(face) or face in shared:   # (an interior boundary: a cut, an interface)
            continue
        element = int(mesh.GetBdrElementAdjacentElement(i)[0])
        if not region[element]:
            continue
        T = mesh.GetBdrElementTransformation(i)   # (the geometry, nodes included: a periodic mesh's vertices are
        T.SetIntPoint(mfem.Geometries.GetCenter(T.GetGeometryType()))   # identified, its nodes are not)
        mfem.CalcOrtho(T.Jacobian(), normal)
        n = np.asarray(normal.GetDataArray()).copy()
        te = t[element]
        if abs(n @ te) > 0.5 * np.linalg.norm(n) * np.linalg.norm(te) > 0.0:
            data[np.asarray(fes.GetBdrElementDofs(i), dtype=np.int64)] = 1.0
    true = mfem.Vector(fes.GetTrueVSize())
    marker.ParallelAssemble(true)   # (summed over the ranks sharing a DOF: its owner sees every face)
    return np.asarray(true.GetDataArray()) > 0.0


def _boundary_dofs(model: Any, fes: Any, attribute: int) -> np.ndarray:
    """The true DOFs of a boundary attribute. Collective.

    Raises:
        ModelError: If no rank has the attribute.
    """
    mesh = model.mesh
    n = mesh.bdr_attributes.Max() if mesh.bdr_attributes.Size() else 0
    n = model.comm.allreduce(int(n), op=MPI.MAX)
    if not 1 <= attribute <= n:
        raise ModelError(f"no boundary attribute {attribute}")
    ess = mfem.intArray()
    fes.GetEssentialTrueDofs(MfemHelpers.attribute_marker([attribute], n), ess)
    return np.asarray(ess.GetDataArray(), dtype=np.int64) if ess.Size() else np.zeros(0, np.int64)


def _poisson(fes: Any, a: Any, b: Any, fixed: np.ndarray) -> Any:
    """Solve an assembled diffusion problem, the fixed true DOFs at zero (PCG + BoomerAMG). Collective."""
    x = mfem.ParGridFunction(fes)
    x.Assign(0.0)
    ess = MfemHelpers.int_array(np.nonzero(fixed)[0].astype(np.int32))
    A, X, B = mfem.HypreParMatrix(), mfem.Vector(), mfem.Vector()
    a.FormLinearSystem(ess, x, b, A, X, B)
    amg = mfem.HypreBoomerAMG(A)
    amg.SetPrintLevel(0)
    pcg = mfem.HyprePCG(A)
    pcg.SetTol(1e-13)
    pcg.SetMaxIter(5000)
    pcg.SetPrintLevel(0)
    pcg.SetPreconditioner(amg)
    pcg.Mult(B, X)
    a.RecoverFEMSolution(X, b, x)
    return x
