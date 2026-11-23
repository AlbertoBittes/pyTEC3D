"""The quadrature of a loaded model: one integration rule per element geometry, its MFEM QuadratureSpace and the
points (their element, coordinates and radius).

The point values of the solver live on it: the coefficients (coefficients.py: QuadratureFunction coefficients, read by
point index - the integrators using them integrate with ``Quadrature.rule(geometry)``), the output fields and the
nonlinear laws (outputs.py, laws.py), the projections of the results.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from ._mfem import mfem
from .model import Model, ModelError


class Quadrature:
    """The quadrature of a loaded model: one rule per element geometry of one @p order (default: twice the element
    order plus the mesh order), its QuadratureSpace, and per point its element and its coordinates (3D: zero beyond
    the space dimension)."""

    def __init__(self, model: Model, order: int | None = None):
        self.model = model
        mesh = model.mesh
        self.order = int(order) if order is not None else 2 * model.order + model.topology.mesh_order
        self.space = mfem.QuadratureSpace(mesh, self.order)
        ne = mesh.GetNE()
        geometries = model.topology._geometries("elem")   # (collective: on every rank, with elements or not)
        counts = np.zeros(ne, dtype=np.int64)
        for g in np.unique(geometries):
            counts[geometries == g] = self.rule(int(g)).GetNPoints()
        self.offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        self.size = int(self.offsets[-1])
        if self.size != self.space.GetSize():
            raise ModelError(f"quadrature: {self.size} points counted, {self.space.GetSize()} in the QuadratureSpace")
        #: the local element of each point
        self.element = np.repeat(np.arange(ne), counts)
        sdim = mesh.SpaceDimension()
        qf = mfem.QuadratureFunction(self.space, sdim)
        position = mfem.PositionVectorCoefficient(sdim)
        position.Project(qf)
        self.coordinates = np.zeros((self.size, 3))
        self.coordinates[:, :sdim] = np.asarray(qf.GetDataArray()).reshape(self.size, sdim)
        #: the radius of each point (axisymmetric formulations: the distance to the axis in 3D, x in 2D) and, 3D,
        #: the cylindrical frame about the axis (Model.loaded.axis: origin, unit direction): e_r, e_phi, e_a
        c = self.coordinates
        self.frame: dict[str, np.ndarray] = {}
        if mesh.Dimension() == 3:
            origin, a = model.loaded.axis
            d = c - origin
            radial = d - np.outer(d @ a, a)
            self.radius = np.linalg.norm(radial, axis=1)
            e_r = np.divide(radial, self.radius[:, None], out=np.zeros_like(radial), where=self.radius[:, None] > 0)
            self.frame = {"e_r": e_r, "e_phi": np.cross(a, e_r), "e_a": np.broadcast_to(a, c.shape).copy()}
        else:
            self.radius = c[:, 0].copy()
        if model.element_type.axisymmetric and self.size and float(self.radius.min()) <= 0.0:
            raise ModelError(f"{model.element_type.name} is axisymmetric: a quadrature point at r = "
                             f"{float(self.radius.min()):g} (the mesh must lie at r > 0, x > 0 in 2D)")

    def symbol(self, name: str) -> np.ndarray:
        """The values of a point symbol (x, y, z, r, e_r, e_phi, e_a) at every point."""
        if name == "r":
            return self.radius
        if name in self.frame:
            return self.frame[name]
        return self.coordinates[:, "xyz".index(name)]

    def rule(self, geometry: int) -> Any:
        """The integration rule of an element geometry (the one of the QuadratureSpace)."""
        return mfem.IntRules.Get(int(geometry), self.order)

    def points(self, attributes: Iterable[int]) -> np.ndarray:
        """The points of the local elements of the given attributes."""
        elems = np.isin(self.model.attributes, np.fromiter(attributes, dtype=np.int64))
        return np.nonzero(elems[self.element])[0]
