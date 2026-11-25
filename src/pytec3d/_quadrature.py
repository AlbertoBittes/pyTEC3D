"""The quadrature of a loaded model: one integration rule per element geometry, its MFEM QuadratureSpace and the
points (their element, coordinates and radius).

The point values of the solver live on it: the coefficients (_coefficients.py: QuadratureFunction coefficients, read by
point index - the integrators using them integrate with ``Quadrature.rule(geometry)``), the output fields and the
nonlinear laws (_outputs.py, _laws.py), the projections of the results.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from ._mfem import MfemHelpers, mfem
from .errors import ModelError
from .model import Model


class Quadrature:
    """The quadrature points of a loaded model: one rule per element geometry, of one order.

    The points are numbered element by element (those of the QuadratureSpace); a point's coordinates have 3 components
    (zero beyond the space dimension).
    """

    def __init__(self, model: Model, order: int | None = None) -> None:
        """Create the quadrature of a model. Collective.

        Args:
            model: The loaded model.
            order: The order of the rules; default: twice the element order plus the mesh order.

        Raises:
            ModelError: If MFEM counts another number of points, or a point of an axisymmetric formulation is at
                r <= 0.
        """
        mesh = model.mesh
        ne = mesh.GetNE()
        #: The loaded model.
        self.model = model
        #: The order of the rules.
        self.order = int(order) if order is not None else 2 * model.order + model._topology.mesh_order
        #: MFEM's QuadratureSpace of the rules.
        self.space = mfem.QuadratureSpace(mesh, self.order)
        #: The MFEM geometry of each local element.
        self.geometry = model._topology.geometries("elem")   # (collective: on every rank, with elements or not)
        counts = np.zeros(ne, dtype=np.int64)
        for g in np.unique(self.geometry):
            counts[self.geometry == g] = self.rule(int(g)).GetNPoints()
        #: Shape (local elements + 1,): the first point of each element, then the number of points.
        self.offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        #: The number of points of this rank.
        self.size = int(self.offsets[-1])
        if self.size != self.space.GetSize():
            raise ModelError(f"quadrature: {self.size} points counted, {self.space.GetSize()} in the QuadratureSpace")
        #: The local element of each point.
        self.element = np.repeat(np.arange(ne), counts)
        pairs = (np.unique(np.stack([self.geometry, model._attributes], axis=1), axis=0) if ne
                 else np.zeros((0, 2), dtype=np.int64))
        #: The (element geometry, attribute) pairs of the whole mesh, sorted.
        self._pairs = np.unique(np.concatenate(model.comm.allgather(pairs)).reshape(-1, 2), axis=0)
        #: The element geometries of the whole mesh.
        self.geometries = [int(g) for g in np.unique(self._pairs[:, 0])]
        #: Whether the mesh has several element geometries: MFEM's quadrature interpolations of one geometry cannot
        #: be used (_outputs.py).
        self.mixed = len(self.geometries) > 1
        #: The physical weights, computed by :meth:`weights` on first use.
        self._weights: np.ndarray | None = None
        sdim = mesh.SpaceDimension()
        qf = mfem.QuadratureFunction(self.space, sdim)
        mfem.PositionVectorCoefficient(sdim).Project(qf)
        #: Shape (points, 3): the coordinates of each point.
        self.coordinates = np.zeros((self.size, 3))
        self.coordinates[:, :sdim] = np.asarray(qf.GetDataArray()).reshape(self.size, sdim)
        #: 3D: the cylindrical frame of each point about the axis of the formulation (``e_r``, ``e_phi``, ``e_a``,
        #: shape (points, 3)); 2D: empty.
        self.frame: dict[str, np.ndarray] = {}
        c = self.coordinates
        if mesh.Dimension() == 3:
            origin, a = model.loaded.axis
            d = c - origin
            radial = d - np.outer(d @ a, a)
            #: The radius of each point: its distance to the axis in 3D, x in 2D.
            self.radius = np.linalg.norm(radial, axis=1)
            e_r = np.divide(radial, self.radius[:, None], out=np.zeros_like(radial), where=self.radius[:, None] > 0)
            self.frame = {"e_r": e_r, "e_phi": np.cross(a, e_r), "e_a": np.broadcast_to(a, c.shape).copy()}
        else:
            self.radius = c[:, 0].copy()
        if model.element_type.axisymmetric and self.size and float(self.radius.min()) <= 0.0:
            raise ModelError(f"{model.element_type.name} is axisymmetric: a quadrature point at r = "
                             f"{float(self.radius.min()):g} (the mesh must lie at r > 0, x > 0 in 2D)")

    def symbol(self, name: str) -> np.ndarray:
        """The values of a point symbol at every point.

        Args:
            name: ``x``, ``y``, ``z``, ``r`` (the radius) or a vector of the frame (``e_r``, ``e_phi``, ``e_a``).

        Returns:
            Shape (points,) for a coordinate or the radius, (points, 3) for a frame vector.
        """
        if name == "r":
            return self.radius
        if name in self.frame:
            return self.frame[name]
        return self.coordinates[:, "xyz".index(name)]

    def weights(self) -> np.ndarray:
        """The physical weight of every point: its rule's weight times the Jacobian determinant. Collective.

        Computed once. MFEM computes them on meshes of one element geometry: a mesh of several, per geometry on the
        submesh of its attributes (each attribute has one geometry: the regions).

        Returns:
            Shape (points,).
        """
        if self._weights is not None:
            return self._weights
        if not self.mixed:
            self._weights = np.asarray(self.space.GetWeights().GetDataArray()).copy() if self.size else np.zeros(0)
            return self._weights
        w = np.zeros(self.size)
        for g in self.geometries:
            attributes = MfemHelpers.int_array(self._pairs[self._pairs[:, 0] == g, 1].astype(np.int32))
            sub = mfem.ParSubMesh.CreateFromDomain(self.model.mesh, attributes)
            sub.EnsureNodes()   # (collective: on every rank, with elements of the geometry or not)
            space = mfem.QuadratureSpace(sub, self.order)
            if sub.GetNE():
                parents = np.asarray(sub.GetParentElementIDMap().GetDataArray(), dtype=np.int64)
                n = self.rule(g).GetNPoints()
                idx = (self.offsets[parents][:, None] + np.arange(n)).reshape(-1)
                w[idx] = np.asarray(space.GetWeights().GetDataArray())
        self._weights = w
        return w

    def rule(self, geometry: int) -> Any:
        """The integration rule of an element geometry: the one of the QuadratureSpace.

        Args:
            geometry: The MFEM geometry.

        Returns:
            The mfem.IntegrationRule.
        """
        return mfem.IntRules.Get(int(geometry), self.order)

    def points(self, attributes: Iterable[int]) -> np.ndarray:
        """The points of the local elements of some attributes.

        Args:
            attributes: The attributes (the regions).

        Returns:
            The indices of the points, increasing.
        """
        elems = np.isin(self.model._attributes, np.fromiter(attributes, dtype=np.int64))
        return np.nonzero(elems[self.element])[0]
