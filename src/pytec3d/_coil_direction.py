"""The current direction of a 3D stranded coil from its shape, computed by the system when it is built (and again by a
new system after a refinement): an electrokinetic solve on the coil's elements, as Elmer's CoilSolver or GetDP compute
the source of a winding. Internal.

Unit conductivity in the coil, insulated on its surface (natural condition), H1 of order 1:

* electrodes: ``u = 1`` on the entry faces, ``u = 0`` on the exit faces; the current density ``j = -grad u``;
* a cut (a closed coil): the potential jumps by 1 across the cut faces S. With zeta (H1) = 1 on the vertices of S, 0
  elsewhere, and chi = 1 on the coil's elements touching S on the side its normals point to (0 elsewhere), the
  current density is ``j = -(grad u + chi grad zeta)`` with u the solution of ``int grad v . (grad u + chi grad zeta)
  = 0`` (u fixed at one DOF): divergence free, circulating, crossing S along its normals (the source term of a cut, as
  the T-phi cut layers).

The direction is ``j`` at the system's quadrature points, normalised: a function of the position (not one value per
element). (Not discretely solenoidal: the edge A formulations, gauge-free, project their sources off the discrete
gradients; the coil sources through T0 are orthogonal to them exactly.)
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np

from .errors import ModelError


def coil_direction(model: Any, material: int, entry: str | None, exit: str | None, cut: str | None,
                   at_points: Any, point_element: np.ndarray) -> np.ndarray:
    """The current direction of a 3D stranded coil from its shape: between two electrodes (``entry``, ``exit``) of an
    open coil, or around a closed one through a cut (``cut``) - boundary attribute sets of the mesh (boundary elements
    the user generated and named: Model.generate_boundary, add_set). Collective.

    Args:
        model: The model (distributed).
        material: The coil's attribute.
        entry: The boundary attribute set of the faces where the current enters (with ``exit``).
        exit: The boundary attribute set of the faces where it leaves.
        cut: The boundary attribute set of a cut of a closed coil's section (the current crosses it along its
            normals).
        at_points: A coefficient's values at the system's quadrature points: f(coefficient, vdim) -> (points, vdim).
        point_element: The local element of each point.

    Returns:
        Shape (points, 3): the unit direction at each quadrature point of the coil, zero elsewhere.

    Raises:
        ModelError: If neither electrodes nor a cut are given, a set or its attributes are missing, or the direction
            vanishes at a point.
    """
    from ._mfem import MPI
    if (cut is None) == (entry is None or exit is None):
        raise ModelError(f"attribute {material}: a stranded coil in 3D needs an entry and an exit, or a cut")
    sets = model.sets(boundary=True)

    def of(name: str | None) -> list[int] | None:
        if name is not None and name not in sets:
            raise ModelError(f"attribute {material}: no boundary attribute set {name!r}")
        return None if name is None else sets[name].tolist()

    mesh = model.mesh
    entry, exit, cut = of(entry), of(exit), of(cut)
    attributes = model._attributes
    n = int(attributes.max()) if attributes.size else 0
    c = SimpleNamespace(model=model, mesh=mesh, comm=mesh.GetComm(), keep=[], attributes=attributes,
                        n_attributes=mesh.GetComm().allreduce(n, op=MPI.MAX), material=int(material), entry=entry,
                        exit=exit, cut=cut, at_points=at_points, point_element=point_element)
    return _solve(c)


def zeta(model: Any, fes: Any, attributes: Any) -> Any:
    """The cut function zeta: on a space of H1 of order 1, 1 at the vertices of the boundary elements of some
    attributes (a cut's faces, a cut layer's side), 0 elsewhere - its gradient on one side of the faces is the source
    of a cut (the coil's current direction, T-phi's ICUT). Collective."""
    from ._mfem import mfem
    z = mfem.ParGridFunction(fes)
    z.Assign(0.0)
    z.GetDataArray()[model.select(attribute=attributes, kind="boundary").vertices().mask] = 1.0
    return z


def _space(c: Any, fec: Any, vdim: int = 1) -> Any:
    """A parallel space on the solve's mesh (it and its collection kept alive with the solve)."""
    from ._mfem import mfem
    c.keep += [fec, mfem.ParFiniteElementSpace(c.mesh, fec, vdim, mfem.Ordering.byVDIM)]
    return c.keep[-1]

def _gridfunction(c: Any, fes: Any) -> Any:
    """A zero grid function of a space."""
    from ._mfem import mfem
    gf = mfem.ParGridFunction(fes)
    gf.Assign(0.0)
    return gf

def _boundary_marker(c: Any, attributes: list[int]) -> Any:
    from ._mfem import MPI, attribute_marker
    mesh = c.mesh
    n = mesh.bdr_attributes.Max() if mesh.bdr_attributes.Size() else 0
    n = c.comm.allreduce(int(n), op=MPI.MAX)
    present = np.isin(np.asarray(attributes), np.arange(1, n + 1))
    if not present.all():
        raise ModelError(f"MATERIAL {c.material}: computed direction: no boundary attribute "
                         f"{np.asarray(attributes)[~present].tolist()}")
    return attribute_marker(attributes, n)

def _essential(c: Any, fes: Any, attributes: list[int]) -> np.ndarray:
    """The true DOFs of some boundary attributes. Collective."""
    from ._mfem import mfem
    ess = mfem.intArray()
    fes.GetEssentialTrueDofs(_boundary_marker(c, attributes), ess)
    return np.asarray(ess.GetDataArray(), dtype=np.int64) if ess.Size() else np.zeros(0, np.int64)

def _fix_one(c: Any, fixed: np.ndarray) -> None:
    """Fix the first coil true DOF of the lowest rank holding one (a pure Neumann problem). Collective."""
    from ._mfem import MPI
    comm = c.comm
    free = np.nonzero(~fixed)[0]
    owner = comm.allreduce(comm.rank if len(free) else comm.size, op=MPI.MIN)
    if owner == comm.size:
        raise ModelError(f"MATERIAL {c.material}: no coil elements")
    if comm.rank == owner:
        fixed[free[0]] = True

def _indicator(c: Any) -> tuple[Any, list[Any]]:
    """The unit conductivity of the coil (0 elsewhere), and the objects to keep alive."""
    from ._mfem import mfem
    mesh = c.mesh
    n = max(c.n_attributes, mesh.attributes.Max() if mesh.attributes.Size() else 0)
    values = np.zeros(n)
    values[c.material - 1] = 1.0
    vector = mfem.Vector(values)
    return mfem.PWConstCoefficient(vector), [vector]

def _solve_poisson(c: Any, fes: Any, a: Any, b: Any, fixed: np.ndarray, values: np.ndarray) -> Any:
    """Solve a assembled diffusion problem, the fixed true DOFs at their values (PCG + BoomerAMG). Collective."""
    from ._mfem import mfem
    x = mfem.ParGridFunction(fes)
    x.Distribute(mfem.Vector(np.ascontiguousarray(values, dtype=float)))
    ess = mfem.intArray(np.flatnonzero(fixed).tolist())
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

def _solve(c: Any) -> np.ndarray:
    """The unit direction at each quadrature point (the electrokinetic solve)."""
    from ._mfem import MPI, mfem, true_dofs
    mesh, comm = c.mesh, c.comm
    if mesh.Dimension() != 3:
        raise ModelError(f"MATERIAL {c.material}: a computed coil direction is 3D only")
    fes = _space(c, mfem.H1_FECollection(1, 3))
    coil = c.attributes == c.material
    fixed = ~true_dofs(fes, coil)                                  # (outside the coil: no equation, u = 0)
    u_true = np.zeros(fes.GetTrueVSize())
    sigma, keep = _indicator(c)
    b = mfem.ParLinearForm(fes)
    chi_values = np.zeros(mesh.GetNE())
    zeta = None
    if c.cut is None:
        for attributes, value in ((c.entry, 1.0), (c.exit, 0.0)):
            idx = _essential(c, fes, attributes)
            fixed[idx] = True
            u_true[idx] = value
    else:
        zeta, chi_values = _cut_source(c, fes, coil)
        chi = _gridfunction(c, _space(c, mfem.L2_FECollection(0, 3)))
        chi.GetDataArray()[:] = chi_values
        q = mfem.ScalarVectorProductCoefficient(mfem.GridFunctionCoefficient(chi),
                                                mfem.GradientGridFunctionCoefficient(zeta))
        keep += [chi, q]
        b.AddDomainIntegrator(mfem.DomainLFGradIntegrator(q))
        _fix_one(c, fixed)
    b.Assemble()
    if c.cut is not None:
        b.GetDataArray()[:] *= -1.0
    a = mfem.ParBilinearForm(fes)
    a.AddDomainIntegrator(mfem.DiffusionIntegrator(sigma))
    a.Assemble()
    x = _solve_poisson(c, fes, a, b, fixed, u_true)
    # j = -(grad u + chi grad zeta) at the quadrature points
    values = -c.at_points(mfem.GradientGridFunctionCoefficient(x), 3)
    if zeta is not None:
        values -= chi_values[c.point_element, None] * c.at_points(mfem.GradientGridFunctionCoefficient(zeta), 3)
    del keep
    inside = coil[c.point_element]
    values[~inside] = 0.0
    norm = np.linalg.norm(values, axis=1)
    scale = comm.allreduce(float(norm[inside].max()) if inside.any() else 0.0, op=MPI.MAX)
    weak = inside & (norm <= 1e-8 * scale)
    if comm.allreduce(int(weak.sum())) or scale == 0.0:
        raise ModelError(f"MATERIAL {c.material}: the computed current direction vanishes at some points "
                         f"(electrodes or cut not spanning the coil?)")
    values[inside] /= norm[inside, None]
    return values

def _cut_source(c: Any, fes: Any, coil: np.ndarray) -> tuple[Any, np.ndarray]:
    """zeta (1 on the cut's vertices) and chi (1 on the coil's elements touching the cut on its normals' side)."""
    from ._mfem import mfem
    from .selection import _positions
    mesh, comm = c.mesh, c.comm
    _boundary_marker(c, c.cut)   # (the attributes exist)
    z_cut = zeta(c.model, fes, c.cut)
    # the cut's faces (centres, normals; MFEM's orientation of the boundary elements), on every rank
    battr = np.asarray(mesh.GetBdrAttributeArray(), dtype=np.int64).reshape(-1)
    centres, normals = [], []
    normal, centre = mfem.Vector(3), mfem.Vector(3)
    for i in np.nonzero(np.isin(battr, c.cut))[0]:       # (the cut's faces only: a surface)
        T = mesh.GetBdrElementTransformation(int(i))      # (the geometry with its nodes: a periodic mesh's
        ip = mfem.Geometries.GetCenter(T.GetGeometryType())   # vertices are identified, its nodes are not)
        T.SetIntPoint(ip)
        mfem.CalcOrtho(T.Jacobian(), normal)
        T.Transform(ip, centre)
        n = np.asarray(normal.GetDataArray()).copy()
        centres.append(np.asarray(centre.GetDataArray()).copy())
        normals.append(n / np.linalg.norm(n))
    parts = comm.allgather((np.asarray(centres).reshape(-1, 3), np.asarray(normals).reshape(-1, 3)))
    face_c = np.concatenate([c for c, _ in parts])
    face_n = np.concatenate([n for _, n in parts])
    if len(face_c) == 0:
        raise ModelError(f"MATERIAL {c.material}: computed direction: the cut attributes {c.cut} have no "
                         f"faces")
    # the coil's elements touching the cut: zeta > 0 at their centre
    z = _gridfunction(c, _space(c, mfem.L2_FECollection(0, 3)))
    z.ProjectCoefficient(mfem.GridFunctionCoefficient(z_cut))
    touching = coil & (np.asarray(z.GetDataArray()) > 1e-12)
    centres_e = _positions(mesh, "elements")[touching]   # (vertex averages)
    nearest = np.argmin(((centres_e[:, None, :] - face_c[None, :, :]) ** 2).sum(axis=2), axis=1)
    side = np.einsum("ni,ni->n", centres_e - face_c[nearest], face_n[nearest]) > 0.0
    chi = np.zeros(mesh.GetNE())
    chi[np.nonzero(touching)[0][side]] = 1.0
    return z_cut, chi
