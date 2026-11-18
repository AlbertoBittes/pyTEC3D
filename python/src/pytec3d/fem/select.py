"""Selections: sets of mesh entities chosen in Python (coordinates, ids), turned into what MFEM uses.

* boundary faces -> a boundary attribute (``boundary(mesh, predicate)``): the essential conditions and boundary loads
  of the DofSystem take attributes;
* elements -> masks over the local elements (``elements(model, ...)``) for loads and ids;
* points -> the true DOFs of an H1 field at the vertices (``vertex_tdofs``), e.g. to fix a floating potential.

Predicates are functions of coordinates (n, sdim) -> bool; ``cylindrical()`` builds one in cylindrical coordinates.
They work on serial and parallel meshes (each rank its own entities; attributes are made global by SetAttributes()).
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from ._mfem import mfem

Predicate = Callable[[np.ndarray], np.ndarray]


def _element_points(mesh, kind: str, i: int) -> np.ndarray:
    """The physical corners of a boundary element / element, through its transformation: the vertex array of a mesh
    is not its geometry on curved and periodic meshes (with discontinuous nodes a vertex shared through a periodic
    cut has the coordinates of one of its copies)."""
    if kind == "bdr":
        T = mesh.GetBdrElementTransformation(i)
        geom = mesh.GetBdrElementGeometry(i)
    else:
        T = mesh.GetElementTransformation(i)
        geom = mesh.GetElementGeometry(i)
    ref = mfem.Geometries.GetVertices(geom)
    sdim = mesh.SpaceDimension()
    out = np.zeros((ref.GetNPoints(), sdim))
    for k in range(ref.GetNPoints()):
        ip = ref.IntPoint(k)
        T.SetIntPoint(ip)
        out[k] = np.asarray(T.Transform(ip))[:sdim]   # PyMFEM returns the point (the output argument is not filled)
    return out


def boundary(mesh, predicate: Predicate, attribute: int | None = None, all_vertices: bool = True) -> int:
    """Gives the boundary elements whose vertices (all, or their centre when @p all_vertices is False) satisfy
    @p predicate the boundary attribute @p attribute (a new one by default); returns it. Collective on a ParMesh."""
    nbe = mesh.GetNBE()
    current = mesh.bdr_attributes.Max() if mesh.bdr_attributes.Size() else 0
    if hasattr(mesh, "GetComm"):
        comm = mesh.GetComm()
        current = comm.allreduce(current, op=_max()) if hasattr(comm, "allreduce") else current
    attribute = current + 1 if attribute is None else int(attribute)
    for b in range(nbe):
        x = _element_points(mesh, "bdr", b)
        ok = np.asarray(predicate(x), dtype=bool)
        if (ok.all() if all_vertices else bool(np.asarray(predicate(x.mean(axis=0)[None, :])).reshape(-1)[0])):
            mesh.SetBdrAttribute(b, attribute)
    mesh.SetAttributes()
    return attribute


def _max():
    from ._mfem import MPI
    return MPI.MAX


def elements(model, predicate: Predicate | None = None, **ids: int | list[int]) -> np.ndarray:
    """A mask of the local elements: by ids (TYPE=..., MATERIAL=[...]) and / or by their vertices' coordinates."""
    mask = np.ones(model.mesh.GetNE(), dtype=bool)
    for name, values in ids.items():
        mask &= np.isin(model.ids[name], np.atleast_1d(values))
    if predicate is not None:
        mesh = model.mesh
        mask &= np.array([bool(np.asarray(predicate(_element_points(mesh, "el", e))).all()) for e in range(mesh.GetNE())])
    return mask


def vertices(mesh, predicate: Predicate) -> np.ndarray:
    """The local vertices satisfying @p predicate (by the vertex array: not for periodic meshes, whose vertex
    coordinates are those of one copy)."""
    sdim = mesh.SpaceDimension()
    x = np.array([mesh.GetVertexArray(v)[:sdim] for v in range(mesh.GetNV())])
    return np.nonzero(np.asarray(predicate(x), dtype=bool))[0]


def vertex_tdofs(fes, mesh, predicate: Predicate, first_only: bool = False) -> np.ndarray:
    """The local true DOFs of an H1 field at the vertices satisfying @p predicate (owned by this rank). With
    @p first_only, only the vertex of lowest global true DOF over all ranks (one point: a floating potential)."""
    out = []
    for v in vertices(mesh, predicate):
        dofs = mfem.intArray()
        fes.GetVertexDofs(int(v), dofs)
        for d in dofs.ToList():
            t = fes.GetLocalTDofNumber(d)
            if t >= 0:
                out.append(t)
    out = np.unique(np.array(out, dtype=np.int32))
    if first_only:
        comm = mesh.GetComm() if hasattr(mesh, "GetComm") else None
        offset = fes.GetMyTDofOffset() if hasattr(fes, "GetMyTDofOffset") else 0
        mine = int(out.min() + offset) if out.size else np.iinfo(np.int64).max
        best = comm.allreduce(mine, op=_min()) if comm is not None and hasattr(comm, "allreduce") else mine
        out = out[out + offset == best] if out.size else out
    return out


def _min():
    from ._mfem import MPI
    return MPI.MIN


def cylindrical(axis: str = "y", origin=(0.0, 0.0, 0.0), r: tuple | None = None, theta: tuple | None = None,
                h: tuple | None = None, tol: float = 1e-6) -> Predicate:
    """A predicate in cylindrical coordinates about the x, y or z axis through @p origin: r, theta (degrees, about the
    axis from the next axis: y-axis -> theta from z towards x), height h along the axis, each a (low, high) range."""
    a = "xyz".index(axis)
    i, j = (a + 1) % 3, (a + 2) % 3
    o = np.asarray(origin, dtype=float)

    def pred(x: np.ndarray) -> np.ndarray:
        p = x - o[: x.shape[1]]
        pi_, pj = p[:, i], p[:, j]
        rr = np.hypot(pi_, pj)
        th = np.degrees(np.arctan2(pi_, pj))
        ok = np.ones(len(p), dtype=bool)
        for val, rng in ((rr, r), (th, theta), (p[:, a], h)):
            if rng is not None:
                ok &= (val >= rng[0] - tol) & (val <= rng[1] + tol)
        return ok

    return pred
