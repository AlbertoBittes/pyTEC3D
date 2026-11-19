"""Selections: sets of mesh entities chosen in Python (coordinates, ids), turned into what MFEM uses.

* boundary faces -> a boundary attribute (``boundary(mesh, predicate)``): the essential conditions and boundary loads
  of the DofSystem take attributes;
* elements -> masks over the local elements (``elements(model, ...)``) for loads and ids;
* points -> the true DOFs of an H1 field at the vertices (``vertex_tdofs``), e.g. to fix a floating potential;
  the element and reference point of physical points (``find_points``: probes, field matching).

Predicates are functions of coordinates (n, sdim) -> bool; ``cylindrical()`` builds one in cylindrical coordinates.
They work on serial and parallel meshes (each rank its own entities; attributes are made global by SetAttributes()).
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from ._mfem import mfem

Predicate = Callable[[np.ndarray], np.ndarray]


def _topology(mesh):
    from .entities import Topology
    return Topology(mesh)


def _bdr_vertices(mesh):
    """(boundary element -> vertices CSR, vertex coordinates): the order 1 H1 DOFs are the vertices; the coordinates
    from the geometry (right on curved and periodic meshes, one copy for a vertex shared through a cut)."""
    from .entities import CSR
    topo = _topology(mesh)
    table = CSR.of_table(topo.space("h1", 1).GetBdrElementToDofTable())
    return table, topo.centres("vertex")


def boundary(mesh, predicate: Predicate, attribute: int | None = None, all_vertices: bool = True) -> int:
    """Gives the boundary elements whose vertices (all, or their centre when @p all_vertices is False) satisfy
    @p predicate the boundary attribute @p attribute (a new one by default); returns it. Collective on a ParMesh."""
    from ._mfem import ext
    current = mesh.bdr_attributes.Max() if mesh.bdr_attributes.Size() else 0
    if hasattr(mesh, "GetComm"):
        comm = mesh.GetComm()
        current = comm.allreduce(current, op=_max()) if hasattr(comm, "allreduce") else current
    attribute = current + 1 if attribute is None else int(attribute)
    table, x = _bdr_vertices(mesh)
    if all_vertices:
        hit = table.all(np.asarray(predicate(x), dtype=bool))
    else:
        centre = np.zeros((table.n, x.shape[1]))
        for k in range(x.shape[1]):
            centre[:, k] = np.bincount(table.rows, weights=x[table.J, k], minlength=table.n) / np.maximum(table.sizes, 1)
        hit = np.asarray(predicate(centre), dtype=bool)
    attrs = np.asarray(mesh.GetBdrAttributeArray(), dtype=np.int32).reshape(-1).copy()
    attrs[hit] = attribute
    ext().set_bdr_attributes(mesh, attrs)
    return attribute


def _max():
    from ._mfem import MPI
    return MPI.MAX


def elements(model, predicate: Predicate | None = None, **ids: int | list[int]) -> np.ndarray:
    """A mask of the local elements: by ids (TYPE=..., MATERIAL=[...]) and / or by their vertices' coordinates."""
    mask = np.ones(model.mesh.GetNE(), dtype=bool)
    for name, values in ids.items():
        mask &= np.isin(model.ids[name], np.atleast_1d(values))
    if predicate is not None:
        topo = model.topology
        mask &= topo.sub("vertex", "elem").all(np.asarray(predicate(topo.centres("vertex")), dtype=bool))
    return mask


def vertices(mesh, predicate: Predicate) -> np.ndarray:
    """The local vertices satisfying @p predicate (coordinates from the geometry)."""
    return np.nonzero(np.asarray(predicate(_topology(mesh).centres("vertex")), dtype=bool))[0]


def vertex_tdofs(fes, mesh, predicate: Predicate, first_only: bool = False) -> np.ndarray:
    """The local true DOFs of an H1 field at the vertices satisfying @p predicate (owned by this rank). With
    @p first_only, only the vertex of lowest global true DOF over all ranks (one point: a floating potential)."""
    topo = _topology(mesh)
    I = topo.layout(fes)["vertex"]
    v = vertices(mesh, predicate)
    from .entities import _ranges
    t = topo.ldof_to_ltdof(fes)[_ranges(I[:-1][v], np.diff(I)[v])]
    out = np.unique(t[t >= 0]).astype(np.int32)
    if first_only:
        comm = mesh.GetComm() if hasattr(mesh, "GetComm") else None
        offset = fes.GetMyTDofOffset() if hasattr(fes, "GetMyTDofOffset") else 0
        mine = int(out.min() + offset) if out.size else np.iinfo(np.int64).max
        best = comm.allreduce(mine, op=_min()) if comm is not None and hasattr(comm, "allreduce") else mine
        out = out[out + offset == best] if out.size else out
    return out


def _min():
    from ._mfem import MPI
    return MPI.MIN


def cylindrical(axis: str = "y", origin=(0.0, 0.0, 0.0), r: tuple | None = None, theta: tuple | None = None,
                h: tuple | None = None, tol: float = 1e-6) -> Predicate:
    """A predicate in cylindrical coordinates about the x, y or z axis through @p origin: r, theta (degrees, about the
    axis from the next axis: y-axis -> theta from z towards x), height h along the axis, each a (low, high) range."""
    a = "xyz".index(axis)
    i, j = (a + 1) % 3, (a + 2) % 3
    o = np.asarray(origin, dtype=float)

    def pred(x: np.ndarray) -> np.ndarray:
        p = x - o[: x.shape[1]]
        pi_, pj = p[:, i], p[:, j]
        rr = np.hypot(pi_, pj)
        th = np.degrees(np.arctan2(pi_, pj))
        ok = np.ones(len(p), dtype=bool)
        for val, rng in ((rr, r), (th, theta), (p[:, a], h)):
            if rng is not None:
                ok &= (val >= rng[0] - tol) & (val <= rng[1] + tol)
        return ok

    return pred


def _gslib():
    """PyMFEM's gslib module when MFEM was built with GSLIB, else None."""
    try:
        import mfem._par.gslib as gslib
        return gslib if hasattr(gslib, "FindPointsGSLIB") else None
    except ImportError:
        return None


def _gslib_locator(mesh) -> Any:
    """A FindPointsGSLIB set up on @p mesh (cached on the mesh object)."""
    fp = getattr(mesh, "_pytec3d_gslib", None)
    if fp is None:
        gslib = _gslib()
        fp = gslib.FindPointsGSLIB(mesh.GetComm()) if hasattr(mesh, "GetComm") else gslib.FindPointsGSLIB()
        if mesh.GetNodes() is None:   # GSLIB works on the mesh nodes (order 1 for a straight mesh: no change)
            mesh.EnsureNodes()
        fp.Setup(mesh)
        mesh._pytec3d_gslib = fp
    return fp


def probe(gf, points: np.ndarray) -> np.ndarray:
    """Values of a (Par)GridFunction at physical @p points (n, sdim) by GSLIB (FindPointsGSLIB::Interpolate: robust,
    parallel - any rank may give any points); NaN where a point is in no element. (n,) or (n, vdim). Collective."""
    gslib = _gslib()
    if gslib is None:
        raise RuntimeError("probe needs MFEM / PyMFEM built with GSLIB")
    mesh = gf.ParFESpace().GetParMesh() if hasattr(gf, "ParFESpace") else gf.FESpace().GetMesh()
    fp = _gslib_locator(mesh)
    pts = np.ascontiguousarray(points, dtype=float)
    n, sdim = pts.shape
    xyz = mfem.Vector(np.ascontiguousarray(pts.T.reshape(-1)))     # byNODES: all x, then all y, ...
    vdim = gf.FESpace().GetVDim()
    out = mfem.Vector(n * vdim)
    fp.Interpolate(xyz, gf, out, mfem.Ordering.byNODES)
    vals = np.array(out.GetDataArray())
    vals = vals.reshape(-1, n).T if vdim > 1 else vals
    codes = np.array(fp.GetCode().GetDataArray(), dtype=np.int64) if n else np.zeros(0, np.int64)
    vals = vals.astype(float)
    vals[codes == 2] = np.nan
    return vals


def find_points(mesh, points: np.ndarray, tolerance: float = 1e-6) -> tuple[list[int], list]:
    """The local element and reference point of each of @p points (n, sdim): element -1 where another rank (or no
    rank) has it; each point is given to one rank. Collective on a ParMesh.

    Mesh::FindPoints tries the element of the closest centre and its vertex neighbours only: it misses points next
    to larger elements (coarse boundary layers, e.g. vertices on a curved outer boundary). The points it misses are
    searched in the elements around their 8 nearest vertices, accepting points up to
    @p tolerance outside an element in reference coordinates (rounded coordinates of points on the boundary)."""
    pts = np.ascontiguousarray(points, dtype=float)
    if _gslib() is not None and len(pts) and hasattr(mesh, "GetComm"):
        # GSLIB: every point is found (or reported missing) by its owning rank, in reference coordinates
        fp = _gslib_locator(mesh)
        n, sdim = pts.shape
        fp.FindPoints(mfem.Vector(np.ascontiguousarray(pts.T.reshape(-1))), mfem.Ordering.byNODES)
        code = np.array(fp.GetCode().GetDataArray(), dtype=np.int64)   # unsigned in GSLIB
        proc = np.array(fp.GetProc().GetDataArray(), dtype=np.int64)
        elem = np.array(fp.GetElem().GetDataArray(), dtype=np.int64)
        ref = np.array(fp.GetReferencePosition().GetDataArray()).reshape(n, -1)   # byVDIM: per point
        rank = mesh.GetMyRank()
        mine = (code < 2) & (proc == rank)
        elems = np.where(mine, elem, -1).astype(int).tolist()
        ips = []
        for i in range(n):   # IntegrationPoint objects for the API (one per point)
            ip = mfem.IntegrationPoint()
            r = ref[i]
            ip.Set(float(r[0]), float(r[1]) if r.size > 1 else 0.0, float(r[2]) if r.size > 2 else 0.0, 1.0)
            ips.append(ip)
        return elems, ips
    _, elems, found_ips = mesh.FindPoints(pts, warn=False)
    elems, ips = [int(e) for e in elems], [_copy(ip) for ip in found_ips]   # copies: the array is freed with it
    lost = np.array([e < 0 for e in elems], dtype=np.int32)
    comm = mesh.GetComm() if hasattr(mesh, "GetComm") else None
    parallel = comm is not None and hasattr(comm, "Allreduce")
    if parallel:
        from ._mfem import MPI
        comm.Allreduce(MPI.IN_PLACE, lost, op=MPI.MIN)   # found by no rank
    idx = np.nonzero(lost)[0]
    if not idx.size:
        return elems, ips
    from .entities import CSR
    topo = _topology(mesh)
    x = topo.centres("vertex")
    # the 8 nearest vertices of each lost point (in chunks: a few points against all the vertices)
    k_near = min(8, len(x))
    near = np.concatenate([np.argsort(((x[None, :, :] - pts[idx[k:k + 16]][:, None, :]) ** 2).sum(axis=2),
                                      axis=1)[:, :k_near] for k in range(0, len(idx), 16)]) \
        if len(x) else np.zeros((0, 0), dtype=np.int64)
    ev = topo.sub("vertex", "elem")
    ve = CSR.of_pairs(ev.J, ev.rows, topo.n["vertex"])     # vertex -> elements
    # the elements around those vertices, per point, vectorised: (point, element) pairs, unique, split by point
    v = near.reshape(-1)
    counts = ve.I[v + 1] - ve.I[v]
    from .entities import _ranges
    elems = ve.J[_ranges(ve.I[v], counts)]
    owner = np.repeat(np.repeat(np.arange(len(near)), near.shape[1] if near.ndim == 2 else 0), counts)
    pairs = np.unique(np.stack([owner, elems], axis=1), axis=0) if elems.size else np.zeros((0, 2), dtype=np.int64)
    around = np.split(pairs[:, 1], np.searchsorted(pairs[:, 0], np.arange(1, len(near))))
    inv = mfem.InverseElementTransformation()
    inv.SetElementTol(tolerance)
    inv.SetSolverType(mfem.InverseElementTransformation.Newton)   # unprojected: the tolerance decides (the
    # projecting solvers stop "stuck on the boundary" for points just outside)
    inside = mfem.InverseElementTransformation.Inside

    def locate(p, candidates):
        for e in candidates:
            T = mesh.GetElementTransformation(int(e))   # PyMFEM: a new object, kept alive while inv uses it
            inv.SetTransformation(T)
            ip = mfem.IntegrationPoint()
            if inv.Transform(mfem.Vector(p), ip) == inside:
                return e, ip
        return -1, None

    found = {}
    for i, cand in zip(idx, around):   # the lost points only (few)
        e, ip = locate(pts[i], cand)
        if e >= 0:
            found[int(i)] = (e, ip)
    # one owner per point: the lowest rank that found it
    if parallel:
        from ._mfem import MPI
        rank = comm.Get_rank()
        owner = np.array([rank if int(i) in found else np.iinfo(np.int32).max for i in idx], dtype=np.int32)
        comm.Allreduce(MPI.IN_PLACE, owner, op=MPI.MIN)
        found = {int(i): found[int(i)] for i, o in zip(idx, owner) if o == rank}
    for i, (e, ip) in found.items():
        elems[i], ips[i] = e, ip
    return elems, ips


def _copy(ip):
    out = mfem.IntegrationPoint()
    out.Set(ip.x, ip.y, ip.z, ip.weight)
    return out

