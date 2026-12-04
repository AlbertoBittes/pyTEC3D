"""Selections as values: immutable sets of mesh entities, combined with operators and passed explicitly to commands.

An :class:`Entities` is a set of local entities of one kind of a model's mesh - ``"elements"``, ``"boundary"`` (boundary
elements: faces in 3D, edges in 2D) or ``"vertices"`` - held as a read-only NumPy mask. Every model gives the full sets
``model.elements``, ``model.boundary``, ``model.vertices``; queries refine them, operators combine them, conversions go
through the vertices; nothing is "current" - every command takes its target::

    from pytec3d.geometry import Y, radius, angle

    coil = model.elements.attribute(COIL)
    far = model.vertices.where(lambda p: np.isclose(radius(p, axis=Y), 1.0, atol=TOL)) \\
        | model.vertices.where(lambda p: np.isclose(np.abs(p[:, 1]), 1.0, atol=TOL))
    model.set_attribute(FAR, on=far.boundary())          # the boundary elements whose vertices are all far
    ground = model.elements.attribute(PASSIVE).vertices().lowest()

* queries: :meth:`attribute`, :meth:`in_set`, :meth:`where` (a predicate of the positions: the centroids of elements
  and boundary elements, the vertex positions), :meth:`nearest`, :meth:`lowest`;
* operators: ``|`` union, ``&`` intersection, ``-`` difference, ``~`` complement, ``^`` symmetric difference;
* conversions: :meth:`vertices` (of elements or boundary elements), :meth:`elements` and :meth:`boundary` (by their
  vertices: all of them in the set, or any);
* reading: ``len()`` (local), :meth:`count` (over the ranks), :attr:`indices`, :attr:`mask`, :attr:`positions`,
  :attr:`attributes`.

A set belongs to the mesh it was made on: after the model is made periodic or loaded (distributed: each rank holds its
own entities), make it again. Collective where the vertices of several ranks meet (conversions, :meth:`count`,
:meth:`nearest`, :meth:`lowest`).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar

import numpy as np

from .errors import ModelError

#: The kinds of entities and the locations of the selection module.
KINDS: dict[str, str] = {"elements": "elem", "boundary": "boundary", "vertices": "vertex"}


class Entities:
    """An immutable set of local mesh entities of one kind (see the module documentation)."""

    __slots__ = ("_mask", "kind", "mesh", "model")

    #: The kinds that have attributes.
    ATTRIBUTED: ClassVar[tuple[str, ...]] = ("elements", "boundary")

    def __init__(self, model: Any, kind: str, mask: Any) -> None:
        """A set of entities.

        Args:
            model: The model (or its system).
            kind: "elements", "boundary" or "vertices".
            mask: One boolean per local entity of the kind.

        Raises:
            ValueError: If the kind is unknown or the mask has the wrong size.
        """
        from .model import Model
        model = model if isinstance(model, Model) else model.model
        if kind not in KINDS:
            raise ValueError(f"unknown kind of entities {kind!r}: {', '.join(KINDS)}")
        mask = np.array(mask, dtype=bool).reshape(-1)
        n = _selection(model).count(KINDS[kind])
        if mask.size != n:
            raise ValueError(f"{kind}: a mask of {mask.size} entries for {n} local entities")
        mask.flags.writeable = False
        #: The model.
        self.model = model
        #: The kind: "elements", "boundary" or "vertices".
        self.kind = kind
        #: The mesh the set belongs to.
        self.mesh = model.mesh
        self._mask = mask

    # ---- making sets ------------------------------------------------------------------------------------------------

    @classmethod
    def all(cls, model: Any, kind: str) -> Entities:
        """Every local entity of a kind."""
        from .model import Model
        model = model if isinstance(model, Model) else model.model
        return cls(model, kind, np.ones(_selection(model).count(KINDS[kind]), dtype=bool))

    def none(self) -> Entities:
        """The empty set of this kind."""
        return self._new(np.zeros_like(self._mask))

    def attribute(self, value: Any) -> Entities:
        """The entities of the set with an attribute (material, boundary attribute): one value, an inclusive range
        (low, high), or a list / set / array of values.

        Raises:
            ModelError: If the kind has no attributes.
        """
        return self._new(self._mask & _selection(self.model).matches(self.attributes_all, value))

    def in_set(self, name: str) -> Entities:
        """The entities of the set whose attribute is in a named attribute set (boundary attribute set).

        Raises:
            ModelError: If the kind has no attributes or there is no such set.
        """
        from .selection import attribute_sets
        sets = attribute_sets(self.model, KINDS[self._attributed()])
        if name not in sets:
            raise ModelError(f"no {self.kind} attribute set {name!r}: the sets are {sorted(sets) or 'none'}")
        return self._new(self._mask & np.isin(self.attributes_all, sets[name]))

    def where(self, predicate: Callable[[np.ndarray], Any]) -> Entities:
        """The entities of the set whose position satisfies a predicate: a function of the positions, shape (n,
        space dimension) - centroids of elements and boundary elements, vertex positions - giving n booleans.
        :mod:`pytec3d.geometry` has the coordinate helpers (radius, angle, ...)."""
        x = self.positions_all
        mask = np.asarray(predicate(x.copy()), dtype=bool).reshape(-1) if len(x) else np.zeros(0, dtype=bool)
        if mask.shape != self._mask.shape:
            raise ValueError(f"where: the predicate gave {mask.size} booleans for {self._mask.size} positions")
        return self._new(self._mask & mask)

    def nearest(self, point: Any) -> Entities:
        """The one entity of the set nearest a point, over all the ranks (ties: the lowest rank, then index).
        Collective."""
        p = np.zeros(self.positions_all.shape[1])
        q = np.asarray(point, dtype=float).reshape(-1)
        p[: min(len(p), len(q))] = q[: len(p)]
        d = np.linalg.norm(self.positions_all - p, axis=1) if len(self.positions_all) else np.zeros(0)
        return self._pick(np.where(self._mask, d, np.inf))

    def lowest(self) -> Entities:
        """The one entity of the set with the lowest position (lexicographic: x, then y, then z), over all the ranks.
        Collective (the same on every rank count, for a grounding vertex)."""
        x = self.positions_all
        if not self._mask.any():
            key = None
        else:
            idx = np.flatnonzero(self._mask)
            order = np.lexsort(x[idx].T[::-1])
            key = tuple(x[idx[order[0]]].tolist())
        comm = self.model.comm
        keys = comm.allgather(key) if self.model.distributed else [key]
        found = [k for k in keys if k is not None]
        if not found:
            return self.none()
        best = min(found)
        return self._pick(np.where(self._mask, np.linalg.norm(x - np.asarray(best), axis=1), np.inf))

    # ---- operators -------------------------------------------------------------------------------------------------

    def __or__(self, other: Entities) -> Entities:
        return self._new(self._mask | self._same(other)._mask)

    def __and__(self, other: Entities) -> Entities:
        return self._new(self._mask & self._same(other)._mask)

    def __sub__(self, other: Entities) -> Entities:
        return self._new(self._mask & ~self._same(other)._mask)

    def __xor__(self, other: Entities) -> Entities:
        return self._new(self._mask ^ self._same(other)._mask)

    def __invert__(self) -> Entities:
        return self._new(~self._mask)

    def __eq__(self, other: object) -> bool:
        return (isinstance(other, Entities) and other.kind == self.kind and other.mesh is self.mesh
                and bool(np.array_equal(other._mask, self._mask)))

    def __hash__(self) -> int:
        return hash((self.kind, id(self.mesh), self._mask.tobytes()))

    def __len__(self) -> int:
        return int(self._mask.sum())

    def __bool__(self) -> bool:
        return bool(self._mask.any())

    def __repr__(self) -> str:
        return f"Entities({self.kind}: {len(self)} of {self._mask.size} local)"

    # ---- conversions -----------------------------------------------------------------------------------------------

    def vertices(self) -> Entities:
        """The vertices of the elements or boundary elements of the set (vertices: the set itself). Collective."""
        if self.kind == "vertices":
            return self
        selection = _selection(self.model)
        out = np.zeros(selection.count("vertex"), dtype=bool)
        out[selection.vertices(KINDS[self.kind]).entries(self._mask)] = True
        return Entities(self.model, "vertices", selection.any_rank(out))

    def elements(self, all_vertices: bool = True) -> Entities:
        """The elements whose vertices are all (``all_vertices=False``: any) in the vertices of the set."""
        return self._by_vertices("elements", all_vertices)

    def boundary(self, all_vertices: bool = True) -> Entities:
        """The boundary elements whose vertices are all (``all_vertices=False``: any) in the vertices of the set."""
        return self._by_vertices("boundary", all_vertices)

    # ---- reading ---------------------------------------------------------------------------------------------------

    @property
    def mask(self) -> np.ndarray:
        """One boolean per local entity of the kind (read-only)."""
        self._check()
        return self._mask

    @property
    def indices(self) -> np.ndarray:
        """The local indices of the entities, increasing."""
        return np.flatnonzero(self.mask)

    @property
    def positions(self) -> np.ndarray:
        """The positions of the entities, shape (n, space dimension): centroids, or vertex positions."""
        return self.positions_all[self.mask]

    @property
    def attributes(self) -> np.ndarray:
        """The attribute of each entity (material, boundary attribute)."""
        return self.attributes_all[self.mask]

    @property
    def positions_all(self) -> np.ndarray:
        """The positions of every local entity of the kind."""
        self._check()
        return _selection(self.model).positions(KINDS[self.kind])

    @property
    def attributes_all(self) -> np.ndarray:
        """The attribute of every local entity of the kind."""
        self._check()
        return _selection(self.model).attributes(KINDS[self._attributed()])

    def count(self) -> int:
        """The number of entities over all the ranks (vertices shared by ranks are counted on each). Collective."""
        n = len(self)
        return int(self.model.comm.allreduce(n)) if self.model.distributed else n

    def unique_attributes(self) -> np.ndarray:
        """The attributes of the entities, increasing, over all the ranks. Collective."""
        local = np.unique(self.attributes)
        if not self.model.distributed:
            return local
        return np.unique(np.concatenate(self.model.comm.allgather(local)).astype(np.int64))

    # ---- helpers ---------------------------------------------------------------------------------------------------

    def _new(self, mask: np.ndarray) -> Entities:
        self._check()
        return Entities(self.model, self.kind, mask)

    def _same(self, other: Any) -> Entities:
        if not isinstance(other, Entities):
            raise TypeError(f"cannot combine a set of {self.kind} with {type(other).__name__}")
        if other.kind != self.kind:
            raise ValueError(f"cannot combine {self.kind} with {other.kind} (convert first: .vertices(), "
                             f".elements(), .boundary())")
        self._check()
        other._check()
        if other.model is not self.model:
            raise ValueError("cannot combine sets of two models")
        return other

    def _check(self) -> None:
        if self.model.mesh is not self.mesh:
            raise ModelError(f"a set of {self.kind} made on the model's earlier mesh (before it was made periodic, "
                             f"loaded or refined): make it again")

    def _attributed(self) -> str:
        if self.kind not in self.ATTRIBUTED:
            raise ModelError(f"{self.kind} have no attributes")
        return self.kind

    def _by_vertices(self, kind: str, all_vertices: bool) -> Entities:
        vertices = self.vertices().mask
        rows = _selection(self.model).vertices(KINDS[kind])
        return Entities(self.model, kind, rows.all(vertices) if all_vertices else rows.any(vertices))

    def _pick(self, d: np.ndarray) -> Entities:
        """The one entity of the smallest d over the ranks."""
        k = int(np.argmin(d)) if d.size else -1
        local = (float(d[k]) if k >= 0 else np.inf, k)
        comm = self.model.comm
        if self.model.distributed:
            gathered = comm.allgather(local)
            rank = min(range(len(gathered)), key=lambda r: (gathered[r][0], r))
            mine = rank == comm.rank and np.isfinite(gathered[rank][0])
        else:
            mine = np.isfinite(local[0])
        out = np.zeros_like(self._mask)
        if mine:
            out[k] = True
        return self._new(out)


def _selection(model: Any) -> Any:
    from .selection import Selection
    return Selection.of(model)


def boundary_attributes(target: Any) -> Any:
    """The boundary attributes of a target of a condition: a set name, attribute(s), or a list of either as they are;
    an Entities of boundary elements: the attributes of its elements (whole attributes: every boundary element of each
    of them). Collective for an Entities.

    Raises:
        ModelError: If the Entities holds part of an attribute, or is not of boundary elements.
    """
    if not isinstance(target, Entities):
        return target
    if target.kind != "boundary":
        raise ModelError(f"a boundary condition or flux holds on boundary elements, not {target.kind} "
                         f"(.boundary() converts)")
    chosen = target.unique_attributes()
    rest = (~target).attributes
    partial = np.intersect1d(np.unique(rest), chosen)
    if target.model.distributed:
        partial = np.unique(np.concatenate(target.model.comm.allgather(partial)).astype(np.int64))
    if partial.size:
        raise ModelError(f"conditions hold on whole boundary attributes: the set holds part of the boundary elements "
                         f"of attribute(s) {partial.tolist()} (give them their own attribute first: "
                         f"model.set_attribute(..., on=...))")
    return [int(a) for a in chosen]


__all__ = ["Entities"]


class Scope:
    """The legacy current selection of a model set from sets for one command, then restored (internal: the commands
    with explicit targets reuse the select-then-act implementation of pytec3d.selection)."""

    def __init__(self, model: Any, *sets: Entities | None) -> None:
        from .model import Model
        self.model = model if isinstance(model, Model) else model.model
        self.sets = [s for s in sets if s is not None]

    def __enter__(self) -> Any:
        selection = _selection(self.model)
        self.saved = (selection, {k: m.copy() for k, m in selection.masks.items()})
        for s in self.sets:
            if s.model is not self.model:
                raise ValueError("a set of another model")
            selection.masks[KINDS[s.kind]] = s.mask.copy()
        return selection

    def __exit__(self, *exc: Any) -> None:
        selection, masks = self.saved
        if self.model._selection is selection and selection.mesh is self.model.mesh:
            for k, m in masks.items():
                if selection.masks[k].shape == m.shape:
                    selection.masks[k] = m
                else:   # (boundary elements generated: the old ones keep their state)
                    selection.masks[k][: min(m.size, selection.masks[k].size)] = m[: selection.masks[k].size]
