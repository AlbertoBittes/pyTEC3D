"""Periodic boundaries: a serial model made periodic by a transform of its master vertices.

``model.make_periodic(PeriodicBoundary("rotation", (0, 1, 0), np.pi / 6), on=cut)`` identifies each master vertex (the
selection ``cut``, on one side) with the vertex at its image - a translation by ``vector``, or a rotation by ``angle``
(radians, right-handed) about the axis ``vector`` through ``origin`` - within a tolerance.

Each master vertex is identified with the vertex at its image (a position match within the tolerance). MFEM's
topological periodicity (``Mesh::MakePeriodic``) then joins the elements of both sides: H1 fields are continuous through
the cut, Nedelec fields have the same circulation on the matched edges (exact at any order for scalars and edge fields
- the circulations are left as they are by a rotation; H1 vector fields would need their components rotated: none of
the formulations has one in 3D). On the serial model, before a system distributes it; once per model (the vertices of
one boundary). The attributes, the boundary elements and the attribute sets are carried onto the periodic mesh (MFEM's
copy); the boundary elements of the two periodic sides stay, on the faces that the identification makes interior (two
on each: conditions there are the user's choice); the selections follow the new mesh.

Topological periodicity cannot identify an element with itself: an element with faces on both cuts (a 90 degree
quadrant meshed with one element around the rotation axis) is invalid. Sector meshes need at least two elements
around the axis, or no element on it (a hole). Translations need at least three elements across the period: with
two, the identified edges of a column join the same two vertices as an interior one (MFEM aborts: invalid topology).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ._logging import Log
from ._mfem import mfem
from .errors import ModelError
from .model import Model
from .selection import _positions, _vertices

#: The log of the periodic boundaries.
LOGGER = Log.get("pytec3d.periodic")


@dataclass(frozen=True)
class PeriodicBoundary:
    """A periodicity transform of the master vertices, applied by ``Model.make_periodic``."""

    #: "translation" or "rotation".
    kind: str
    #: The translation vector, or the rotation axis.
    vector: Any
    #: The rotation angle (radians, right-handed about the axis); unused by a translation.
    angle: float = 0.0
    #: A point of the rotation axis.
    origin: Any = (0.0, 0.0, 0.0)

    def _images(self, points: np.ndarray) -> np.ndarray:
        """The images of points, shape (n, 3)."""
        v = np.zeros(3)
        q = np.asarray(self.vector, dtype=float).reshape(-1)
        v[: q.size] = q
        if self.kind == "translation":
            return points + v
        if self.kind != "rotation":
            raise ModelError(f"periodic boundary: kind {self.kind!r} (translation or rotation)")
        a, o = v / np.linalg.norm(v), np.asarray(self.origin, dtype=float)
        k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
        r = np.eye(3) + np.sin(self.angle) * k + (1.0 - np.cos(self.angle)) * (k @ k)   # (Rodrigues)
        return (points - o) @ r.T + o


def _identify(model: Model, masters: np.ndarray, boundary: PeriodicBoundary, tolerance: float) -> int:
    """Identify the master vertices of a serial model (a mask) with the vertices at their images (MakePeriodic).

    Returns:
        The number of vertices identified with another.

    Raises:
        ModelError: If the model is loaded or distributed, the tolerance is not positive, no master is given, or a
            master has no vertex at its image.
    """
    if model.distributed:
        raise ModelError("periodic boundaries are set on the serial model, before a system distributes it")
    if tolerance <= 0:
        raise ModelError(f"the tolerance must be positive, got {tolerance}")
    mesh = model.mesh
    x = np.zeros((mesh.GetNV(), 3))   # the vertex positions (as the selections see them)
    x[:, : mesh.SpaceDimension()] = _positions(mesh, "vertices")
    masters = np.flatnonzero(masters)
    if not masters.size:
        raise ModelError("periodic boundary: no master vertex")
    slaves = _match(x, boundary._images(x[masters]), tolerance)
    if (slaves < 0).any():
        raise ModelError(f"periodic boundary: {int((slaves < 0).sum())} master vertices have no vertex at their image "
                         f"(tolerance {tolerance})")
    v2v = np.arange(len(x), dtype=np.int64)
    moved = slaves != masters              # (a vertex mapped to itself: on a rotation axis)
    v2v[slaves[moved]] = masters[moved]
    for _ in range(8):                     # a slave that is a master too: to the final master
        v2v = v2v[v2v]
    pairs = int(moved.sum())
    rows = _vertices(mesh, "elements")   # (an element with two of its vertices identified: degenerate)
    key = rows.rows.astype(np.int64) * len(x) + v2v[rows.indices]
    twice = np.unique(rows.rows[np.setdiff1d(np.arange(len(key)), np.unique(key, return_index=True)[1])])
    if twice.size:
        raise ModelError(f"periodic boundary: {twice.size} element(s) touch both sides (e.g. element {int(twice[0])}): "
                         "MFEM's periodicity needs one element at least between them - a finer mesh there, or "
                         "elements on a rotation's axis not spanning the sector")
    periodic = mfem.Mesh.MakePeriodic(mesh, mfem.vector_int(v2v.tolist()))
    model.mesh = periodic
    LOGGER.info("Periodic boundary: %s master vertices, %s identified with their images (%s, tolerance %g).",
                f"{masters.size:,}", f"{pairs:,}", boundary, tolerance)
    return pairs


def _match(points: np.ndarray, targets: np.ndarray, tolerance: float) -> np.ndarray:
    """The point within a tolerance of each target.

    Integer keys on a grid of 10 tolerances, the neighbouring cells searched in the sorted keys, then the exact
    distances.

    Args:
        points: Shape (n, 3).
        targets: Shape (m, 3).
        tolerance: The distance.

    Returns:
        Shape (m,): the index of the matching point, -1 if none.
    """
    def cell(p: np.ndarray) -> np.ndarray:
        return np.round(p / (10 * tolerance)).astype(np.int64)

    def key(k: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(k).view(np.dtype((np.void, 8 * 3))).reshape(-1)

    keys = key(cell(points))
    order = np.argsort(keys)
    sorted_keys = keys[order]
    q = cell(targets)
    best = np.full(len(targets), -1, dtype=np.int64)
    dist = np.full(len(targets), np.inf)
    for dq in np.ndindex(3, 3, 3):
        kq = key(q + np.asarray(dq, dtype=np.int64) - 1)
        pos = np.clip(np.searchsorted(sorted_keys, kq), 0, len(sorted_keys) - 1)
        cand = order[pos]
        dd = np.where(sorted_keys[pos] == kq, np.linalg.norm(points[cand] - targets, axis=1), np.inf)
        better = dd < dist
        best[better], dist[better] = cand[better], dd[better]
    best[dist > tolerance] = -1
    return best


__all__ = ["PeriodicBoundary"]
