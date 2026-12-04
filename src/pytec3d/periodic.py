"""Periodic boundaries: a serial model made periodic by a transform of its master vertices.

``model.make_periodic(Periodic.rotation(np.pi / 6, axis=Y), on=cut)`` identifies each master vertex (the set ``cut``,
on one side) with the vertex at its image - a translation ``Periodic.translation(vector)`` or a rotation
``Periodic.rotation(angle, axis, origin)`` (radians) - within a tolerance. The legacy ``PeriodicBoundary(model, dx,
dy, dz, coordinate_system)`` takes the current vertex selection as the masters and a shift in a coordinate system.

Each master vertex is identified with the vertex at its image (a position match within the tolerance). MFEM's
topological periodicity (``Mesh::MakePeriodic``) then joins the elements of both sides: H1 fields are continuous through
the cut, Nedelec fields have the same circulation on the matched edges (exact at any order for scalars and edge fields
- the circulations are left as they are by a rotation; H1 vector fields would need their components rotated: none of
the formulations has one in 3D). On the serial model, before it is loaded (System.load_model); once per model (the
vertices of one boundary). The element arrays and frames, the attributes, the boundary elements and the attribute sets
are carried onto the periodic mesh (MFEM's copy); the boundary elements of the two periodic sides stay, on the faces
that the identification makes interior (two on each: conditions there are the user's choice); the selection is cleared.

Topological periodicity cannot identify an element with itself: an element with faces on both cuts (a 90 degree
quadrant meshed with one element around the rotation axis) is invalid. Sector meshes need at least two elements
around the axis, or no element on it (a hole). Translations need at least three elements across the period: with
two, the identified edges of a column join the same two vertices as an interior one (MFEM aborts: invalid topology).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._logging import Log
from ._mfem import mfem
from .coordinate_system import CoordinateSystem
from .errors import ModelError
from .model import Model

#: The log of the periodic boundaries.
LOGGER = Log.get("pytec3d.periodic")


class PeriodicBoundary:
    """A periodic boundary of a serial model: its selected vertices identified with their images."""

    def __init__(self, model: Model, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0,
                 coordinate_system: CoordinateSystem | dict | None = None, tolerance: float = 1e-6) -> None:
        """Make a serial model periodic, before it is loaded.

        Args:
            model: The serial model; its selected vertices (``location="vertex"``) are the masters.
            dx: The shift of the masters along the first local coordinate.
            dy: Along the second one (a cylindrical system: an angle in degrees).
            dz: Along the third one.
            coordinate_system: The coordinate system of the shift (an object of pytec3d.coordinate_system, or its
                model data dict); default: the global Cartesian system.
            tolerance: The distance within which an image matches a vertex.

        Raises:
            ModelError: If the model is loaded or distributed, the tolerance is not positive, no vertex is selected,
                or a selected vertex has no vertex at its image.
        """
        shift = np.array([dx, dy, dz], dtype=float)
        cs = (coordinate_system if coordinate_system is None or isinstance(coordinate_system, CoordinateSystem)
              else CoordinateSystem.from_dict(coordinate_system))
        from .selection import Selection

        def images(x: np.ndarray) -> np.ndarray:
            return x + shift if cs is None else cs.to_global(cs.to_local(x) + shift)

        description = f"shift {shift.tolist()}" + ("" if cs is None else f" in {type(cs).__name__}")
        #: The number of vertices identified with another.
        self.pairs = identify(model, Selection.of(model).masks["vertex"], images, tolerance, description)



def identify(model: Model, masters: np.ndarray, images: Callable[[np.ndarray], np.ndarray], tolerance: float,
             description: str) -> int:
    """Identify the master vertices of a serial model (a mask) with the vertices at their images (MakePeriodic).

    Returns:
        The number of vertices identified with another.

    Raises:
        ModelError: If the model is loaded or distributed, the tolerance is not positive, no master is given, or a
            master has no vertex at its image.
    """
    if model.loaded is not None or model.distributed:
        raise ModelError("periodic boundaries are set on the serial model, before it is loaded into a system")
    if tolerance <= 0:
        raise ModelError(f"the tolerance must be positive, got {tolerance}")
    mesh = model.mesh
    from .selection import Selection
    selection = Selection.of(model)
    x = np.zeros((mesh.GetNV(), 3))   # the vertex positions (as the selection sees them)
    x[:, : mesh.SpaceDimension()] = selection.positions("vertex")
    masters = np.flatnonzero(masters)
    if not masters.size:
        raise ModelError("periodic boundary: no master vertex (the legacy PeriodicBoundary: none selected)")
    slaves = match(x, images(x[masters]), tolerance)
    if (slaves < 0).any():
        raise ModelError(f"periodic boundary: {int((slaves < 0).sum())} master vertices have no vertex at their image "
                         f"(tolerance {tolerance})")
    v2v = np.arange(len(x), dtype=np.int64)
    moved = slaves != masters              # (a vertex mapped to itself: on a rotation axis)
    v2v[slaves[moved]] = masters[moved]
    for _ in range(8):                     # a slave that is a master too: to the final master
        v2v = v2v[v2v]
    pairs = int(moved.sum())
    periodic = mfem.Mesh.MakePeriodic(mesh, mfem.vector_int(v2v.tolist()))
    arrays = {name: model.array(name).copy() for name in model._arrays}   # (the same elements, in order)
    model._setup(periodic, model.materials, model._frames)
    for name, values in arrays.items():
        model.add_array(name, values)
    LOGGER.info("Periodic boundary: %s master vertices, %s identified with their images (%s, tolerance %g).",
                f"{masters.size:,}", f"{pairs:,}", description, tolerance)
    return pairs


@dataclass(frozen=True)
class Periodic:
    """A periodicity transform: the image of the master vertices (``Periodic.translation``, ``Periodic.rotation``);
    applied by ``Model.make_periodic``."""

    #: The kind: "translation" or "rotation".
    kind: str
    #: The translation vector, or the rotation axis (unit).
    vector: tuple[float, float, float]
    #: The rotation angle (radians); 0 for a translation.
    angle: float = 0.0
    #: The origin of the rotation axis.
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @classmethod
    def translation(cls, vector: Any) -> Periodic:
        """The masters translated by a vector."""
        v = np.zeros(3)
        q = np.asarray(vector, dtype=float).reshape(-1)
        v[: q.size] = q
        return cls("translation", tuple(v.tolist()))

    @classmethod
    def rotation(cls, angle: float, axis: Any = (0.0, 0.0, 1.0), origin: Any = (0.0, 0.0, 0.0)) -> Periodic:
        """The masters rotated by an angle (radians, right-handed about the axis) about an axis through an origin."""
        from .geometry import unit
        return cls("rotation", tuple(unit(axis).tolist()), float(angle), tuple(np.asarray(origin, float).tolist()))

    def __call__(self, points: np.ndarray) -> np.ndarray:
        """The images of points, shape (n, 3)."""
        if self.kind == "translation":
            return points + np.asarray(self.vector)
        from .geometry import rotation
        o = np.asarray(self.origin)
        return (points - o) @ rotation(self.angle, np.asarray(self.vector)).T + o

    def apply(self, model: Model, on: Any, tolerance: float = 1e-6) -> int:
        """Make a serial model periodic: the vertices of ``on`` (the masters) identified with their images.

        Returns:
            The number of vertices identified with another.
        """
        if on.kind != "vertices":
            raise ValueError(f"the masters of a periodic boundary are vertices, not {on.kind} (.vertices())")
        what = (f"translation {list(self.vector)}" if self.kind == "translation" else
                f"rotation {np.rad2deg(self.angle):g} degrees about {list(self.vector)} through {list(self.origin)}")
        return identify(model, on.mask, self, tolerance, what)


def match(points: np.ndarray, targets: np.ndarray, tolerance: float) -> np.ndarray:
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


__all__ = ["Periodic", "PeriodicBoundary", "identify", "match"]
