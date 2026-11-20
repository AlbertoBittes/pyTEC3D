"""Periodic meshes: MFEM's topological periodicity (``Mesh::MakePeriodic``) with vertex maps of translations and
rotations.

A periodic condition identifies the vertices of a *slave* cut (boundary attributes) with their images on a *master*
cut: v2v[slave vertex] = master vertex. ``Mesh.MakePeriodic`` then builds a mesh whose elements on both sides share
the identified vertices, edges and faces: H1 fields are continuous through the cut, Nedelec fields have the same
circulation on matched edges. For a rotation this is exact at any order for scalars and for edge fields (an edge
circulation is invariant under the rotation of the field with the geometry); no node rotation is needed.

The maps are built on the serial mesh, before partitioning (``mfem.ParMesh(comm, periodic_mesh)``). Several maps
(two translations, a rotation and a translation along its axis) are composed: a vertex is mapped to its final master.

Topological periodicity cannot identify an element with itself: an element with faces on both cuts (a 90 degree
quadrant meshed with one element around the rotation axis) is invalid. Sector meshes need at least two elements
around the axis, or no element on it (a hole). Translations need at least three elements across the period: with
two, the identified edges of a column join the same two vertices as an interior one (MFEM aborts: invalid topology).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np

from ._mfem import mfem
from .model import ModelError


def vertices(mesh) -> np.ndarray:
    """The vertex coordinates of a serial mesh, (nv, sdim)."""
    return np.asarray(mesh.GetVertexArray(), dtype=float).reshape(mesh.GetNV(), -1)[:, : mesh.SpaceDimension()].copy()


def _boundary_vertex_table(mesh):
    """(boundary element -> vertices CSR, boundary attributes): from the order 1 H1 space (its DOFs are the
    vertices)."""
    from .entities import CSR
    fec = mfem.H1_FECollection(1, mesh.Dimension())
    fes = mfem.FiniteElementSpace(mesh, fec)
    t = CSR.of_table(fes.GetBdrElementToDofTable())
    return t, np.asarray(mesh.GetBdrAttributeArray(), dtype=np.int64).reshape(-1)


def boundary_vertices(mesh, cut) -> np.ndarray:
    """The vertices of a cut: of the boundary elements of the given attributes, or, @p cut a function of the
    coordinates (nv, sdim) -> bool, the boundary vertices where it is true (a part of a boundary attribute)."""
    table, attrs = _boundary_vertex_table(mesh)
    if callable(cut):
        idx = np.unique(table.J)
        return idx[np.asarray(cut(vertices(mesh)[idx]), dtype=bool)]
    wanted = np.isin(attrs, np.asarray(list(cut), dtype=np.int64))
    return np.unique(table.entries(wanted))


def translation(offset: Iterable[float]) -> Callable[[np.ndarray], np.ndarray]:
    """x -> x + offset (master -> slave)."""
    d = np.asarray(list(offset), dtype=float)
    return lambda x: x + d[: x.shape[1]]


def rotation(axis: Iterable[float], angle: float, center: Iterable[float] = (0.0, 0.0, 0.0)) -> Callable[[np.ndarray], np.ndarray]:
    """x -> the rotation of x by @p angle (radians, right-handed) about the axis through @p center (master -> slave).
    2D meshes: the axis is z."""
    k = np.asarray(list(axis), dtype=float)
    k = k / np.linalg.norm(k)
    c0 = np.asarray(list(center), dtype=float)
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    R = np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * K @ K   # Rodrigues

    def apply(x: np.ndarray) -> np.ndarray:
        d = x.shape[1]
        x3 = np.zeros((len(x), 3))
        x3[:, :d] = x
        return ((x3 - c0) @ R.T + c0)[:, :d]

    return apply


def vertex_map(mesh, master, slave, transform: Callable[[np.ndarray], np.ndarray],
               tolerance: float = 1e-8, v2v: list[int] | None = None) -> list[int]:
    """The vertex map of one periodic condition: each vertex of the @p slave cut is the image by @p transform of a
    vertex of the @p master cut (cuts: boundary attributes or coordinate predicates, boundary_vertices()). Vertices on both cuts mapped to themselves (on a rotation axis)
    stay. Composed with an existing map @p v2v (several conditions)."""
    x = vertices(mesh)
    nv = len(x)
    v2v = list(range(nv)) if v2v is None else list(v2v)
    m = boundary_vertices(mesh, master)
    s = boundary_vertices(mesh, slave)
    if not len(m) or not len(s):
        raise ModelError("a periodic cut has no boundary vertex (check its attributes)")
    images = transform(x[m])
    scale = max(float(np.ptp(x, axis=0).max()), 1e-300)
    # match the images of the master vertices with the slave vertices: integer keys on a grid of 10 tolerances,
    # the neighbouring cells searched in the sorted slave keys, then the exact distances
    tol = tolerance * scale
    d = x.shape[1]
    cell = lambda p: np.round(p / (10 * tol)).astype(np.int64)
    as_key = lambda k: np.ascontiguousarray(k).view(np.dtype((np.void, 8 * d))).reshape(-1)
    ks = as_key(cell(x[s]))
    order = np.argsort(ks)
    sorted_keys = ks[order]
    q = cell(images)
    best = np.full(len(m), -1, dtype=np.int64)
    dist = np.full(len(m), np.inf)
    for dq in np.ndindex(*(3,) * d):
        kq = as_key(q + np.asarray(dq, dtype=np.int64) - 1)
        pos = np.clip(np.searchsorted(sorted_keys, kq), 0, len(sorted_keys) - 1)
        hit = sorted_keys[pos] == kq
        cand = s[order[pos]]
        dd = np.where(hit, np.linalg.norm(x[cand] - images, axis=1), np.inf)
        better = dd < dist
        best[better], dist[better] = cand[better], dd[better]
    ok = dist <= tol
    unmatched = len(s) - int(ok.sum())
    if unmatched > 0:
        raise ModelError(f"periodic condition: {unmatched} slave vertices have no master image (tolerance {tolerance})")
    v2v = np.asarray(v2v, dtype=np.int64)
    moved = ok & (best != m)
    v2v[best[moved]] = m[moved]
    # compose: every vertex points to its final master
    for _ in range(8):
        v2v = v2v[v2v]
    return v2v


def make_periodic(mesh, v2v: np.ndarray):
    """The periodic mesh of a serial mesh and a vertex map (``Mesh::MakePeriodic``; mfem.vector_int takes a list)."""
    return mfem.Mesh.MakePeriodic(mesh, mfem.vector_int(np.asarray(v2v, dtype=np.int64).tolist()))
