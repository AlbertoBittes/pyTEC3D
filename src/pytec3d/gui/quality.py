"""The quality of a mesh's elements before an analysis: the scaled Jacobian (:func:`quality`) and the edge lengths."""

from __future__ import annotations

from typing import Any

import numpy as np

from .triangles import _VERTICES, G, Tessellation

#: Per geometry, each corner and its neighbours along the element's edges (MFEM's vertex order); a pyramid's apex,
#: with four, is left out.
_CORNERS = {
    G.TRIANGLE: [(0, 1, 2), (1, 2, 0), (2, 0, 1)],
    G.SQUARE: [(0, 1, 3), (1, 2, 0), (2, 3, 1), (3, 0, 2)],
    G.TETRAHEDRON: [(0, 1, 2, 3), (1, 2, 0, 3), (2, 0, 1, 3), (3, 0, 2, 1)],
    G.CUBE: [(0, 1, 3, 4), (1, 2, 0, 5), (2, 3, 1, 6), (3, 0, 2, 7), (4, 7, 5, 0), (5, 4, 6, 1), (6, 5, 7, 2),
             (7, 6, 4, 3)],
    G.PRISM: [(0, 1, 2, 3), (1, 2, 0, 4), (2, 0, 1, 5), (3, 5, 4, 0), (4, 3, 5, 1), (5, 4, 3, 2)],
    G.PYRAMID: [(0, 1, 3, 4), (1, 2, 0, 4), (2, 3, 1, 4), (3, 0, 2, 4)]}
#: The scaled Jacobian of the ideal element, 1 after scaling: equilateral triangles, regular tetrahedra and pyramids.
_IDEAL = {G.TRIANGLE: np.sqrt(3) / 2, G.SQUARE: 1.0, G.TETRAHEDRON: np.sqrt(2) / 2, G.CUBE: 1.0,
          G.PRISM: np.sqrt(3) / 2, G.PYRAMID: np.sqrt(2) / 2}
#: The names of the geometries.
NAMES = {G.TRIANGLE: "triangles", G.SQUARE: "quadrilaterals", G.TETRAHEDRON: "tetrahedra", G.CUBE: "hexahedra",
         G.PRISM: "prisms", G.PYRAMID: "pyramids"}


def _edges(t: Tessellation, g: int) -> tuple[np.ndarray, np.ndarray]:
    """The edge vectors (element, corner, neighbour, 3) at the corners of the elements of a geometry, and the sign
    making each corner's frame right-handed on the reference element."""
    corners = np.array(_CORNERS[g])
    x = t.points[g]
    edges = x[:, corners[:, 1:]] - x[:, corners[:, :1]]
    reference = np.array(_VERTICES[g], dtype=float)
    frames = reference[corners[:, 1:]] - reference[corners[:, :1]]
    sign = np.sign(np.linalg.det(frames)) if t.dim == 3 else np.sign(np.cross(frames[:, 0], frames[:, 1])[:, 2])
    return edges, sign


def quality(mesh: Any, tessellation: Tessellation | None = None) -> np.ndarray:
    """The scaled Jacobian of each element: the smallest over its corners of the determinant of the unit edge vectors
    there, scaled so that the ideal element (cube, square, regular tetrahedron, ...) has 1, within [-1, 1]. Below 0:
    inverted (by MFEM's vertex order); near 0: degenerate; 0.2 and less is usually too distorted. The element's
    vertices only: a curved element is measured as straight. A 2D mesh in 3D (a surface) has no sign::

        view.selection = model.select(indices=np.flatnonzero(quality(model.mesh) < 0.2))
    """
    t = tessellation if tessellation is not None and tessellation.mesh is mesh else Tessellation(mesh)
    out = np.full(mesh.GetNE(), np.nan)
    for g, elements in t.elements.items():
        edges, sign = _edges(t, g)
        lengths = np.linalg.norm(edges, axis=-1)
        if t.dim == 3:
            volume = np.linalg.det(edges)
        else:
            normal = np.cross(edges[..., 0, :], edges[..., 1, :])
            volume = normal[..., 2] if t.sdim == 2 else np.linalg.norm(normal, axis=-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            scaled = np.where(lengths.prod(axis=-1) > 0, sign * volume / lengths.prod(axis=-1), 0.0)
        out[elements] = np.clip(scaled.min(axis=1) / _IDEAL[g], -1.0, 1.0)
    return out


def summary(mesh: Any, tessellation: Tessellation | None = None) -> dict[str, Any]:
    """The mesh at a glance: the number of elements of each geometry, the extent (low, high), the shortest and longest
    edges, the scaled Jacobians (:func:`quality`)."""
    t = tessellation if tessellation is not None and tessellation.mesh is mesh else Tessellation(mesh)
    points = [x.reshape(-1, 3) for x in t.points.values() if x.size]
    x = np.concatenate(points) if points else np.zeros((0, 3))
    lengths = np.concatenate([np.linalg.norm(_edges(t, g)[0], axis=-1).ravel() for g in t.elements] or [np.zeros(0)])
    return {"geometries": {NAMES[g]: len(e) for g, e in t.elements.items()},
            "low": x.min(axis=0)[:t.sdim] if len(x) else None, "high": x.max(axis=0)[:t.sdim] if len(x) else None,
            "edges": (float(lengths.min()), float(lengths.max())) if len(lengths) else None,
            "quality": quality(mesh, t)}

