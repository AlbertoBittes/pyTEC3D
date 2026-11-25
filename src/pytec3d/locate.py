"""Field values at physical points (probes): GSLIB's FindPointsGSLIB (robust, parallel: any rank may give any points;
MFEM / PyMFEM built with GSLIB).

``PointLocator.probe`` evaluates any MFEM grid function, e.g. a block of a solution::

    from pytec3d.locate import PointLocator

    values = PointLocator.probe(solver.system.gridfunction("A_z"), [[0.1, 0.2, 0.0], [0.5, 0.5, 0.0]])

The fields of an analysis by name (DOF fields, blocks, output fields, in 3D components) are read at points by
``selection.get_values_at``, which uses it.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from ._logging import Log
from ._mfem import mfem

#: The log of the probes.
LOGGER = Log.get("pytec3d.locate")


class PointLocator:
    """The values of grid functions at physical points: never instantiated, its methods are class methods.

    GSLIB locates the points on the mesh nodes; its locator is set up once per mesh and cached on the mesh object.
    """

    #: The attribute of the mesh object caching its locator.
    _CACHE: str = "_pytec3d_gslib"
    #: GSLIB's code of a point found in no element (0: inside, 1: on the boundary).
    _NOT_FOUND: int = 2

    @classmethod
    def probe(cls, gf: Any, points: np.ndarray) -> np.ndarray:
        """The values of a grid function at physical points. Collective.

        Args:
            gf: The (Par)GridFunction.
            points: Shape (n, sdim) or more columns (ignored): the points of this rank; any rank may give any points.

        Returns:
            Shape (n,) for a scalar function, (n, vdim) for a vector one; NaN where a point is in no element.

        Raises:
            RuntimeError: If MFEM / PyMFEM is built without GSLIB.
        """
        mesh = gf.ParFESpace().GetParMesh() if hasattr(gf, "ParFESpace") else gf.FESpace().GetMesh()
        locator = cls._locator(mesh)
        pts = np.ascontiguousarray(np.atleast_2d(points)[:, : mesh.SpaceDimension()], dtype=float)
        n = len(pts)
        vdim = gf.FESpace().GetVDim()
        out = mfem.Vector(n * vdim)
        locator.Interpolate(mfem.Vector(np.ascontiguousarray(pts.T.reshape(-1))), gf, out, mfem.Ordering.byNODES)
        values = np.array(out.GetDataArray(), dtype=float)
        values = values.reshape(vdim, n).T if vdim > 1 else values
        codes = np.array(locator.GetCode().GetDataArray(), dtype=np.int64) if n else np.zeros(0, np.int64)
        outside = codes == cls._NOT_FOUND
        values[outside] = np.nan
        if outside.any():
            LOGGER.debug("Probe: %d of the %d point(s) of this rank in no element (NaN).", int(outside.sum()), n)
        return values

    @classmethod
    def _locator(cls, mesh: Any) -> Any:
        """The FindPointsGSLIB of a mesh, set up on its nodes once and cached on the mesh object.

        Args:
            mesh: The (Par)Mesh; given nodes if it has none.

        Returns:
            The locator.

        Raises:
            RuntimeError: If MFEM / PyMFEM is built without GSLIB.
        """
        locator = getattr(mesh, cls._CACHE, None)
        if locator is not None:
            return locator
        try:
            import mfem._par.gslib as gslib
        except ImportError:
            gslib = None
        if gslib is None or not hasattr(gslib, "FindPointsGSLIB"):
            raise RuntimeError("probes need MFEM / PyMFEM built with GSLIB")
        locator = gslib.FindPointsGSLIB(mesh.GetComm()) if hasattr(mesh, "GetComm") else gslib.FindPointsGSLIB()
        if mesh.GetNodes() is None:
            mesh.EnsureNodes()
        start = time.perf_counter()
        locator.Setup(mesh)
        setattr(mesh, cls._CACHE, locator)
        LOGGER.info("Point locator (GSLIB) set up on the mesh nodes (%.2f s).", time.perf_counter() - start)
        return locator
