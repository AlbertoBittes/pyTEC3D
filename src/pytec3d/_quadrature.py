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

from ._mfem import mfem
from ._native import Native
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
        self.order = int(order) if order is not None else 2 * model.order + model._spaces.mesh_order
        #: MFEM's QuadratureSpace of the rules.
        self.space = mfem.QuadratureSpace(mesh, self.order)
        #: The MFEM geometry of each local element.
        self.geometry = model._spaces.element_geometries()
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
        #: The element geometries of the whole mesh.
        self.geometries = sorted(set().union(*model.comm.allgather(set(np.unique(self.geometry).tolist()))))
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
        #: The radius of each point of an axisymmetric (2D) model: x.
        self.radius = self.coordinates[:, 0].copy()
        if model.element_type.axisymmetric and self.size and float(self.radius.min()) <= 0.0:
            raise ModelError(f"{model.element_type.name} is axisymmetric: a quadrature point at r = "
                             f"{float(self.radius.min()):g} (the mesh must lie at r > 0, x > 0 in 2D)")

    def symbol(self, name: str) -> np.ndarray:
        """The values of a point symbol at every point.

        Args:
            name: ``x``, ``y``, ``z`` or ``r`` (the radius).

        Returns:
            Shape (points,).
        """
        if name == "r":
            return self.radius
        return self.coordinates[:, "xyz".index(name)]

    def weights(self) -> np.ndarray:
        """The physical weight of every point: its rule's weight times the Jacobian determinant. Computed once.

        MFEM's ``QuadratureSpace::GetWeights`` takes one rule for all the elements (one geometry): the weights are
        computed by the native helpers (Native.quadrature_weights), for any geometries.

        Returns:
            Shape (points,).
        """
        if self._weights is None:
            self._weights = (np.asarray(Native.quadrature_weights(self.space).GetDataArray()).copy() if self.size
                             else np.zeros(0))
        return self._weights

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
