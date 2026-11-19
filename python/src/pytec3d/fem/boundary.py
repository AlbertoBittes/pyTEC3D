"""Boundary elements chosen in Python, turned into a boundary attribute (``boundary(mesh, predicate)``): the essential
conditions and the boundary loads of the DofSystem take boundary attributes. Provisional: the boundary treatment
(a "bdr" location of the selections, boundary attribute sets, surface conditions and loads) is still to be decided.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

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


__all__ = ["boundary"]
