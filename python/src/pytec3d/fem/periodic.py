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
around the axis, or no element on it (a hole). Translations need at least two elements across the period.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np

from ._mfem import mfem
from .model import ModelError


def vertices(mesh) -> np.ndarray:
    """The vertex coordinates of a serial mesh, (nv, sdim)."""
    nv, sdim = mesh.GetNV(), mesh.SpaceDimension()
    return np.array([mesh.GetVertexArray(i)[:sdim] for i in range(nv)], dtype=float)


def boundary_vertices(mesh, cut) -> np.ndarray:
    """The vertices of a cut: of the boundary elements of the given attributes, or, @p cut a function of the
    coordinates (nv, sdim) -> bool, the boundary vertices where it is true (a part of a boundary attribute)."""
    out: set[int] = set()
    if callable(cut):
        for b in range(mesh.GetNBE()):
            out.update(int(v) for v in mesh.GetBdrElementVertices(b))
        idx = np.array(sorted(out), dtype=np.int64)
        return idx[np.asarray(cut(vertices(mesh)[idx]), dtype=bool)]
    wanted = set(int(a) for a in cut)
    for b in range(mesh.GetNBE()):
        if mesh.GetBdrAttribute(b) in wanted:
            out.update(int(v) for v in mesh.GetBdrElementVertices(b))
    return np.array(sorted(out), dtype=np.int64)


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
    # match the images of the master vertices with the slave vertices: sorted keys, then exact distances
    tol = tolerance * scale
    key = lambda p: np.round(p / (10 * tol)).astype(np.int64)
    table: dict[tuple, list[int]] = {}
    for j, p in zip(s, key(x[s])):
        table.setdefault(tuple(p), []).append(int(j))
    matched = 0
    for i, p, q in zip(m, images, key(images)):
        best, dist = None, np.inf
        for dq in np.ndindex(*(3,) * len(q)):   # the neighbouring cells of the key grid
            for j in table.get(tuple(q + np.array(dq) - 1), ()):
                d = float(np.linalg.norm(x[j] - p))
                if d < dist:
                    best, dist = j, d
        if best is None or dist > tol:
            continue
        matched += 1
        if best != i:
            v2v[best] = int(i)
    unmatched = len(s) - matched
    if unmatched > 0:
        raise ModelError(f"periodic condition: {unmatched} slave vertices have no master image (tolerance {tolerance})")
    # compose: every vertex points to its final master
    for v in range(nv):
        w = v
        for _ in range(8):
            if v2v[w] == w:
                break
            w = v2v[w]
        v2v[v] = w
    return v2v


def make_periodic(mesh, v2v: list[int]):
    """The periodic mesh of a serial mesh and a vertex map (``Mesh::MakePeriodic``)."""
    vec = mfem.vector_int()
    for v in v2v:
        vec.append(int(v))
    return mfem.Mesh.MakePeriodic(mesh, vec)
