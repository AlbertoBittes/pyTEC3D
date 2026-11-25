"""Periodic boundaries: ``PeriodicBoundary(model, dx, dy, dz, coordinate_system)`` makes a (serial) model periodic.

The master vertices are those of the current node selection (pytec3d.selection); each is shifted by (dx, dy, dz) in
the local coordinates of the coordinate system (default: the global Cartesian system - a translation; a cylindrical
system with dy in degrees: a rotation) and identified with the vertex at its image (a position match within the
tolerance). MFEM's topological periodicity (``Mesh::MakePeriodic``) then joins the elements of both sides: H1 fields
are continuous through the cut, Nedelec fields have the same circulation on the matched edges (exact at any order for
scalars and edge fields; H1 vector fields under a rotation: an axisymmetric formulation, their components
cylindrical). On the serial model, before it is loaded (Solver.load_model); once per model (the vertices of one
boundary). The arrays (components, element loads) are carried onto the periodic mesh; the selection is cleared.

Topological periodicity cannot identify an element with itself: an element with faces on both cuts (a 90 degree
quadrant meshed with one element around the rotation axis) is invalid. Sector meshes need at least two elements
around the axis, or no element on it (a hole). Translations need at least three elements across the period: with
two, the identified edges of a column join the same two vertices as an interior one (MFEM aborts: invalid topology).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._entities import CSR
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
            model: The serial model; its selected vertices (the node selection) are the masters.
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
        if model.loaded is not None or model.distributed:
            raise ModelError("periodic boundaries are set on the serial model, before it is loaded into a solver")
        if tolerance <= 0:
            raise ModelError(f"the tolerance must be positive, got {tolerance}")
        shift = np.array([dx, dy, dz], dtype=float)
        cs = (coordinate_system if coordinate_system is None or isinstance(coordinate_system, CoordinateSystem)
              else CoordinateSystem.from_dict(coordinate_system))
        mesh = model.mesh
        x = np.zeros((mesh.GetNV(), 3))   # the vertex coordinates
        x[:, : mesh.SpaceDimension()] = np.asarray(mesh.GetVertexArray(), dtype=float).reshape(mesh.GetNV(), -1)[
            :, : mesh.SpaceDimension()]
        from .selection import selection_mask
        masters = np.nonzero(selection_mask(model, "node")[model._topology.vertex_nodes()])[0]
        if not masters.size:
            raise ModelError("PeriodicBoundary: no vertex selected (the masters are the selected vertices)")
        images = x[masters] + shift if cs is None else cs.to_global(cs.to_local(x[masters]) + shift)
        slaves = self._match(x, images, tolerance)
        if (slaves < 0).any():
            raise ModelError(f"PeriodicBoundary: {int((slaves < 0).sum())} selected vertices have no vertex at their "
                             f"image (tolerance {tolerance})")
        v2v = np.arange(len(x), dtype=np.int64)
        moved = slaves != masters              # (a vertex mapped to itself: on a rotation axis)
        v2v[slaves[moved]] = masters[moved]
        for _ in range(8):                     # a slave that is a master too: to the final master
            v2v = v2v[v2v]
        #: The number of vertices identified with another.
        self.pairs = int(moved.sum())
        periodic = mfem.Mesh.MakePeriodic(mesh, mfem.vector_int(v2v.tolist()))
        arrays = {key: self._carry(mesh, periodic, key[0], gf) for key, gf in model._arrays.items()}
        model._setup(periodic, model.materials)   # (the same elements, in order)
        for (location, name), values in arrays.items():
            model.add_array(location, name, values)
        LOGGER.info("Periodic boundary: %s selected vertices, %s identified with their images (shift %s%s, "
                    "tolerance %g).", f"{masters.size:,}", f"{self.pairs:,}", shift.tolist(),
                    "" if cs is None else f" in {type(cs).__name__}", tolerance)

    @staticmethod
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

    @staticmethod
    def _carry(mesh: Any, periodic: Any, location: str, gf: Any) -> np.ndarray:
        """An array of a mesh carried onto its periodic mesh (the same elements, in order), element by element.

        Element arrays as they are, node arrays through the element DOF tables (a merged node keeps one of its
        values: equal for the arrays of a model).

        Args:
            mesh: The serial mesh.
            periodic: Its periodic mesh.
            location: The array's location: "elem" or "node".
            gf: The array's grid function.

        Returns:
            Its values, one row per entity of the periodic mesh.

        Raises:
            ModelError: If the location is another one.
        """
        vdim = gf.FESpace().GetVDim()
        values = np.asarray(gf.GetDataArray()).reshape(-1, vdim)
        if location == "elem":
            return values[:, 0].copy() if vdim == 1 else values.copy()
        if location != "node":
            raise ModelError(f"PeriodicBoundary: the {location} arrays cannot be carried (elem, node only)")
        fec = gf.FESpace().FEColl()
        old_fes, new_fes = mfem.FiniteElementSpace(mesh, fec), mfem.FiniteElementSpace(periodic, fec)
        old = CSR.of_table(old_fes.GetElementToDofTable())   # (the spaces own their tables: kept alive while read)
        new = CSR.of_table(new_fes.GetElementToDofTable())
        out = np.zeros((new_fes.GetNDofs(), vdim))
        out[new.indices] = values[old.indices]
        return out[:, 0] if vdim == 1 else out


__all__ = ["PeriodicBoundary"]
