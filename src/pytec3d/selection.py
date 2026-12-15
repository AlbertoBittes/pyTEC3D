"""Selections: sets of local mesh entities of one kind of a model, made by the model (Model.select), combined by
operators.

A :class:`Selection` is a rule on its model selecting local entities of one kind of the model's mesh - ``"elements"``,
``"boundary"`` (boundary elements: faces in 3D, edges in 2D) or ``"vertices"``; its :attr:`mask` follows the model:
evaluated again after the model's entities of its kind changed (distributed, refined, periodic; boundary elements
generated: the boundary selections) - not after attributes changed (the entities are the same). There can be any
number of them; nothing is "current"::

    coil = model.select(attribute=COIL)                          # elements of attribute COIL
    far = model.select(where=lambda p: np.isclose(np.hypot(p[:, 0], p[:, 2]), 1.0), kind="vertices")
    model.set_attribute(far.boundary(), FAR)                     # boundary elements with all vertices far
    ground = model.select(nearest=(0.0, 0.0, 0.0))               # one vertex

* making: Model.select (by attribute values, an inclusive range or a named attribute set; by a predicate of the
  positions; the nearest entity to a point; all);
* combining: ``|`` union, ``&`` intersection, ``-`` difference, ``~`` complement;
* converting: :meth:`vertices` (of elements or boundary elements), :meth:`elements` and :meth:`boundary` (by their
  vertices: all of them selected, or any);
* reading: :attr:`mask`, :attr:`indices`, :attr:`positions` (vertices: MFEM's vertex array; elements and boundary
  elements: their vertex averages), :attr:`attributes`, :meth:`count` (over the ranks).

Selections are given to the model's and the system's methods that need them (the model keeps none: a selection
evaluates its rule again when the model's entities of its kind changed). After a refinement a predicate selects by the
new entities' positions, a nearest selection the nearest new entity. The attributes and attribute sets are set by the
model (Model.set_attribute, add_set), loads and conditions by the system on selections. Collective where the vertices
of several ranks meet (conversions, :meth:`count`, a nearest selection).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ._mfem import CSR, mfem

__all__ = ["Selection"]


class Selection:
    """A set of local mesh entities of one kind, by a rule on its model (see the module documentation)."""

    def __init__(self, model: Any, kind: str, rule: Callable[[Any], np.ndarray],
                 kinds: frozenset = frozenset()) -> None:
        """A selection by a rule: a function of the model giving one boolean per local entity of the kind (Model.select,
        the operators and the conversions make them); ``kinds``: the other kinds of entities it reads."""
        #: The model.
        self.model = model
        #: "elements", "boundary" or "vertices".
        self.kind = kind
        self._rule = rule
        self._kinds = sorted(kinds | {kind})
        self._mask: np.ndarray | None = None
        self._version = -1

    @property
    def mask(self) -> np.ndarray:
        """One boolean per local entity of the kind, on the model's current mesh: the rule evaluated again after the
        entities of the kind changed. Collective when the rule is (a conversion, a nearest selection)."""
        version = [self.model._version[k] for k in self._kinds]
        if self._version != version:
            self._mask, self._version = np.asarray(self._rule(self.model), dtype=bool), version
        return self._mask

    # ---- combining, converting ---------------------------------------------------------------------------------------

    def __or__(self, other: Selection) -> Selection:
        return Selection(self.model, self.kind, lambda m: self.mask | other.mask, self._of(other))

    def __and__(self, other: Selection) -> Selection:
        return Selection(self.model, self.kind, lambda m: self.mask & other.mask, self._of(other))

    def __sub__(self, other: Selection) -> Selection:
        return Selection(self.model, self.kind, lambda m: self.mask & ~other.mask, self._of(other))

    def __invert__(self) -> Selection:
        return Selection(self.model, self.kind, lambda m: ~self.mask, self._of(self))

    def __len__(self) -> int:
        return int(self.mask.sum())

    def vertices(self) -> Selection:
        """The vertices of the elements or boundary elements (vertices: itself). Collective."""
        if self.kind == "vertices":
            return self

        def rule(m: Any) -> np.ndarray:
            out = np.zeros(m.mesh.GetNV(), dtype=bool)
            out[_vertices(m.mesh, self.kind).entries(self.mask)] = True
            return _any_rank(m.mesh, out)
        return Selection(self.model, "vertices", rule, self._of(self))

    def elements(self, all_vertices: bool = True) -> Selection:
        """The elements whose vertices are all (``all_vertices=False``: any) among the selection's vertices."""
        return self._by_vertices("elements", all_vertices)

    def boundary(self, all_vertices: bool = True) -> Selection:
        """The boundary elements whose vertices are all (``all_vertices=False``: any) among the selection's
        vertices."""
        return self._by_vertices("boundary", all_vertices)

    def _by_vertices(self, kind: str, all_vertices: bool) -> Selection:
        of = self.vertices()

        def rule(m: Any) -> np.ndarray:
            rows = _vertices(m.mesh, kind)
            return rows.all(of.mask) if all_vertices else rows.any(of.mask)
        return Selection(self.model, kind, rule, of._of(of))

    def _of(self, other: Selection) -> frozenset:
        """The kinds of entities two selections read."""
        return frozenset(self._kinds) | frozenset(other._kinds)

    # ---- reading -----------------------------------------------------------------------------------------------------

    @property
    def indices(self) -> np.ndarray:
        """The local indices of the entities, increasing."""
        return np.flatnonzero(self.mask)

    @property
    def positions(self) -> np.ndarray:
        """The positions of the entities, shape (n, space dimension): vertex positions, or vertex averages."""
        return _positions(self.model.mesh, self.kind)[self.mask]

    @property
    def attributes(self) -> np.ndarray:
        """The attribute of each entity (elements, boundary elements)."""
        return _attributes(self.model.mesh, self.kind)[self.mask]

    def count(self) -> int:
        """The number of entities over the ranks (vertices shared by ranks counted on each). Collective."""
        return int(self.model.comm.allreduce(len(self)))


# ---- internal: MFEM's entities as NumPy (vectorized from MFEM's tables; nothing cached) -----------------------------

def _count(mesh: Any, kind: str) -> int:
    return {"elements": mesh.GetNE, "boundary": mesh.GetNBE, "vertices": mesh.GetNV}[kind]()


def _attributes(mesh: Any, kind: str) -> np.ndarray:
    """The attribute of each local element or boundary element."""
    if not _count(mesh, kind):
        return np.zeros(0, dtype=np.int64)
    values = mesh.GetAttributeArray() if kind == "elements" else mesh.GetBdrAttributeArray()
    return np.asarray(values, dtype=np.int64).reshape(-1)


def _matches(values: np.ndarray, value: Any) -> np.ndarray:
    """The values matching one value, an inclusive range (a tuple (low, high)) or a list / array of values."""
    if isinstance(value, tuple):
        return (values >= value[0]) & (values <= value[1])
    if isinstance(value, (list, set, frozenset, np.ndarray)):
        return np.isin(values, np.asarray(list(value)))
    return values == value


def _positions(mesh: Any, kind: str) -> np.ndarray:
    """The vertex positions (a curved mesh's from its nodes - an H1 vertex DOF is the vertex's index - as MFEM keeps
    the vertex array of before a Transform; a periodic mesh's discontinuous nodes: MFEM's vertex array); elements and
    boundary elements: the averages of their vertices."""
    sdim = mesh.SpaceDimension()
    nodes = mesh.GetNodes()
    if nodes is None or nodes.FESpace().IsDGSpace():
        x = np.asarray(mesh.GetVertexArray(), dtype=float).reshape(-1, sdim)   # (a rank without vertices: (0, sdim))
    else:
        fes, v = nodes.FESpace(), np.arange(mesh.GetNV())
        x = np.asarray(nodes.GetDataArray())[v[:, None] * sdim + np.arange(sdim)
                                             if fes.GetOrdering() == mfem.Ordering.byVDIM else
                                             np.arange(sdim) * fes.GetNDofs() + v[:, None]]
    if kind == "vertices":
        return x
    rows = _vertices(mesh, kind)
    sums = np.zeros((len(rows.sizes), sdim))
    np.add.at(sums, rows.rows, x[rows.indices])
    return sums / np.maximum(rows.sizes, 1)[:, None]


def _vertices(mesh: Any, kind: str) -> CSR:
    """The vertices of each local element (MFEM's vertex-to-element table, transposed) or boundary element (those of
    its face)."""
    if kind == "elements":
        rows = CSR.of_table(mesh.GetVertexToElementTable())
        return CSR.of_pairs(rows.indices, rows.rows, mesh.GetNE())
    nbe = mesh.GetNBE()
    face_bdr = np.asarray(mesh.GetFaceToBdrElMap().ToList(), dtype=np.int64)
    faces = np.flatnonzero(face_bdr >= 0)
    of_faces = _face_vertices(mesh, faces)
    return CSR.of_pairs(face_bdr[faces][of_faces.rows], of_faces.indices, nbe)


def _any_rank(mesh: Any, vertices: np.ndarray) -> np.ndarray:
    """A vertex mask made consistent over the ranks (a vertex shared by ranks: selected on all if on one), by MFEM on
    an order-1 H1 space (one DOF per vertex). Collective on a ParMesh."""
    if not hasattr(mesh, "GetComm"):
        return vertices
    fec = mfem.H1_FECollection(1, mesh.Dimension())
    fes = mfem.ParFiniteElementSpace(mesh, fec)
    marker = mfem.intArray(vertices.astype(int).tolist())
    fes.Synchronize(marker)
    return np.array(marker.ToList(), dtype=bool)


def _face_vertices(mesh: Any, faces: np.ndarray) -> CSR:
    """The vertices of some faces (2D: the edges' two; 3D: those of the face's edges), increasing per face."""
    faces = np.asarray(faces, dtype=np.int64)
    edges = CSR.of_table(mesh.GetEdgeVertexTable()).indices.reshape(-1, 2)
    rows = np.arange(len(faces))
    if mesh.Dimension() == 2:   # the faces are the edges
        return CSR.of_pairs(np.repeat(rows, 2), np.sort(edges[faces], axis=1).reshape(-1), len(faces))
    face_edges = CSR.of_table(mesh.GetFaceEdgeTable())
    n = face_edges.sizes[faces]
    ends = edges[face_edges.indices[CSR.ranges(face_edges.indptr[faces], n)]]
    keys = np.unique(np.repeat(np.repeat(rows, n), 2) * mesh.GetNV() + ends.reshape(-1))
    return CSR.of_pairs(keys // mesh.GetNV(), keys % mesh.GetNV(), len(faces))
