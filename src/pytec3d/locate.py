"""Field values at physical points (probes): GSLIB's FindPointsGSLIB (robust, parallel: any rank may give any points;
MFEM / PyMFEM built with GSLIB).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._mfem import mfem


def _gslib() -> Any:
    try:
        import mfem._par.gslib as gslib
    except ImportError:
        return None
    return gslib if hasattr(gslib, "FindPointsGSLIB") else None


def _locator(mesh: Any) -> Any:
    """A FindPointsGSLIB set up on @p mesh (cached on the mesh object; GSLIB works on the mesh nodes)."""
    fp = getattr(mesh, "_pytec3d_gslib", None)
    if fp is None:
        gslib = _gslib()
        if gslib is None:
            raise RuntimeError("probes need MFEM / PyMFEM built with GSLIB")
        fp = gslib.FindPointsGSLIB(mesh.GetComm()) if hasattr(mesh, "GetComm") else gslib.FindPointsGSLIB()
        if mesh.GetNodes() is None:
            mesh.EnsureNodes()
        fp.Setup(mesh)
        mesh._pytec3d_gslib = fp
    return fp


def probe(gf: Any, points: np.ndarray) -> np.ndarray:
    """The values of a (Par)GridFunction at physical @p points (n, sdim; any rank, any points): (n,) or (n, vdim);
    NaN where a point is in no element. Collective."""
    mesh = gf.ParFESpace().GetParMesh() if hasattr(gf, "ParFESpace") else gf.FESpace().GetMesh()
    fp = _locator(mesh)
    pts = np.ascontiguousarray(np.atleast_2d(points)[:, : mesh.SpaceDimension()], dtype=float)
    n = len(pts)
    vdim = gf.FESpace().GetVDim()
    out = mfem.Vector(n * vdim)
    fp.Interpolate(mfem.Vector(np.ascontiguousarray(pts.T.reshape(-1))), gf, out, mfem.Ordering.byNODES)
    values = np.array(out.GetDataArray(), dtype=float)
    values = values.reshape(vdim, n).T if vdim > 1 else values
    codes = np.array(fp.GetCode().GetDataArray(), dtype=np.int64) if n else np.zeros(0, np.int64)
    values[codes == 2] = np.nan   # (GSLIB: 0 inside, 1 on the boundary, 2 not found)
    return values


__all__ = ["probe"]
