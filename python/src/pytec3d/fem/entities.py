"""Mesh entities (vertices, edges, faces, elements) and the nodes of the mesh, as boolean masks over the local entities
of each rank - the internal layer of the selections (selection.py) and of the constraints on entities. Array based
throughout: no Python loop over entities.

* Entity kinds: "vertex", "edge", "face" (3D only; in 2D the faces of the elements are their edges), "elem".
* Tables: MFEM's connectivity tables (element -> edge / face, edge -> vertex, face -> edge) as CSR arrays (``CSR``).
* DOF layout: the local DOFs of a (uniform order) MFEM space are numbered vertex DOFs, then edge, face and element
  interior DOFs, contiguous per entity: the DOFs of an entity are a range (``layout``); a set of entities gives its
  DOFs by range expansion, the fixed state of an entity by a cumulative sum.
* Nodes: the DOFs of the scalar H1 space of the mesh order (``node_space``): all the geometric nodes of a curved mesh,
  the vertices of a straight one. Coordinates and centres are MFEM projections of the mesh geometry (C++ loops): node
  positions, edge / face centres (H1 DOFs at the reference centres), element centres (L2 order 0).
* Shared entities: masks are made consistent across the ranks by a sum over the copies (``reduce``), through H1 spaces
  (a permutation of DOFs, no orientation signs).
"""

from __future__ import annotations

import ctypes
from typing import Any

import numpy as np

from ._mfem import mfem

KINDS = ("vertex", "edge", "face", "elem")


def _decode(dofs) -> np.ndarray:
    """Local DOF indices (MFEM encodes the orientation of a DOF as -1 - d)."""
    d = np.asarray(dofs, dtype=np.int64)
    return np.where(d >= 0, d, -1 - d)


def _ints(ptr: Any, n: int) -> np.ndarray:
    """A copy of n ints at a SWIG pointer (int *)."""
    if n <= 0:
        return np.zeros(0, dtype=np.int64)
    return np.ctypeslib.as_array((ctypes.c_int * n).from_address(int(ptr))).astype(np.int64)


def _ranges(starts: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """The concatenation of range(s, s + l) for the pairs (starts, lengths)."""
    lengths = np.asarray(lengths, dtype=np.int64)
    total = int(lengths.sum())
    if total == 0:
        return np.zeros(0, dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    return np.repeat(np.asarray(starts, dtype=np.int64) - offsets, lengths) + np.arange(total)


class CSR:
    """Rows of sub-entities (or DOFs): I (n + 1 offsets), J (entries)."""

    def __init__(self, I: np.ndarray, J: np.ndarray):
        self.I, self.J = np.asarray(I, dtype=np.int64), np.asarray(J, dtype=np.int64)
        self.n = len(self.I) - 1
        self.sizes = np.diff(self.I)
        self.rows = np.repeat(np.arange(self.n), self.sizes)

    @classmethod
    def of_table(cls, table: Any) -> "CSR":
        n = table.Size()
        I = _ints(table.GetI(), n + 1)
        return cls(I, _decode(_ints(table.GetJ(), int(I[-1]) if n else 0)))

    @classmethod
    def of_pairs(cls, rows: np.ndarray, entries: np.ndarray, n: int) -> "CSR":
        order = np.argsort(rows, kind="stable")
        counts = np.bincount(rows, minlength=n) if len(rows) else np.zeros(n, dtype=np.int64)
        return cls(np.concatenate([[0], np.cumsum(counts)]), np.asarray(entries)[order])

    def entries(self, rows_mask: np.ndarray) -> np.ndarray:
        """The entries of the selected rows (with repetitions)."""
        return self.J[np.asarray(rows_mask, dtype=bool)[self.rows]]

    def count(self, entry_mask: np.ndarray) -> np.ndarray:
        """Per row, the number of its entries that are selected."""
        w = np.asarray(entry_mask, dtype=float)[self.J]
        return np.bincount(self.rows, weights=w, minlength=self.n)

    def all(self, entry_mask: np.ndarray) -> np.ndarray:
        return (self.sizes > 0) & (self.count(entry_mask) == self.sizes)

    def any(self, entry_mask: np.ndarray) -> np.ndarray:
        return self.count(entry_mask) > 0


class Topology:
    """Entity counts, tables, DOF layouts, the node space, coordinates and the reductions of a mesh (local)."""

    def __init__(self, mesh: Any):
        self.mesh = mesh
        self.dim = mesh.Dimension()
        self.sdim = mesh.SpaceDimension()
        self.n = {"vertex": mesh.GetNV(), "edge": mesh.GetNEdges(), "face": mesh.GetNFaces() if self.dim == 3 else 0,
                  "elem": mesh.GetNE()}
        self.par = hasattr(mesh, "GetComm")
        self.comm = mesh.GetComm() if self.par else None
        self.parallel = self.par and hasattr(self.comm, "Get_size") and self.comm.Get_size() > 1
        self._sub: dict[tuple[str, str], CSR] = {}
        self._spaces: dict[tuple, Any] = {}
        self._layouts: dict[int, dict[str, np.ndarray]] = {}
        self._cache: dict[Any, Any] = {}
        self._keep: list[Any] = []

    def kinds(self) -> tuple[str, ...]:
        """The entity kinds of this mesh, by dimension."""
        return ("vertex", "edge", "face", "elem") if self.dim == 3 else ("vertex", "edge", "elem")

    # ---- spaces ----------------------------------------------------------------------------------------------------

    def space(self, family: str, order: int, vdim: int = 1) -> Any:
        """A (parallel) space on the mesh: "h1", "l2", "nd", "rt" of @p order, @p vdim components (byVDIM)."""
        key = (family, order, vdim)
        if key not in self._spaces:
            fec = {"h1": mfem.H1_FECollection, "l2": mfem.L2_FECollection, "nd": mfem.ND_FECollection,
                   "rt": mfem.RT_FECollection}[family](order, self.dim)
            make = mfem.ParFiniteElementSpace if self.par else mfem.FiniteElementSpace
            fes = make(self.mesh, fec, vdim, mfem.Ordering.byVDIM)
            self._keep.append(fec)
            self._spaces[key] = fes
        return self._spaces[key]

    def gridfunction(self, fes: Any) -> Any:
        gf = (mfem.ParGridFunction if self.par else mfem.GridFunction)(fes)
        gf.Assign(0.0)
        return gf

    @property
    def mesh_order(self) -> int:
        nodes = self.mesh.GetNodes()
        return max(int(nodes.FESpace().GetMaxElementOrder()), 1) if nodes is not None else 1

    @property
    def node_space(self) -> Any:
        """The scalar H1 space of the mesh order: one DOF per node."""
        return self.space("h1", self.mesh_order)

    @property
    def n_nodes(self) -> int:
        return self.node_space.GetNDofs()

    # ---- tables ----------------------------------------------------------------------------------------------------

    def sub(self, kind: str, of: str) -> CSR:
        """For each entity of kind @p of, its sub-entities of kind @p kind (lower dimension)."""
        key = (kind, of)
        if key in self._sub:
            return self._sub[key]
        m = self.mesh
        if (kind, of) == ("vertex", "elem"):
            t = CSR.of_table(self.space("h1", 1).GetElementToDofTable())   # H1_1 DOFs = the vertices
        elif (kind, of) == ("edge", "elem"):
            t = CSR.of_table(m.ElementToEdgeTable())
        elif (kind, of) == ("face", "elem"):
            t = CSR.of_table(m.ElementToFaceTable())
        elif (kind, of) == ("vertex", "edge"):
            t = CSR.of_table(m.GetEdgeVertexTable())
        elif (kind, of) == ("edge", "face"):
            t = CSR.of_table(m.GetFaceEdgeTable())
        elif (kind, of) == ("vertex", "face"):
            fe, ev = self.sub("edge", "face"), self.sub("vertex", "edge")
            rows = np.repeat(fe.rows, ev.sizes[fe.J])
            verts = ev.J[_ranges(ev.I[fe.J], ev.sizes[fe.J])]
            pairs = np.unique(rows * max(self.n["vertex"], 1) + verts)
            t = CSR.of_pairs(pairs // max(self.n["vertex"], 1), pairs % max(self.n["vertex"], 1), self.n["face"])
        else:
            raise ValueError(f"no {kind} in a {of}")
        self._sub[key] = t
        return t

    # ---- DOF layouts -------------------------------------------------------------------------------------------------

    def _geometries(self, kind: str) -> np.ndarray:
        """MFEM geometry of each face / element (from its number of vertices)."""
        sizes = self.sub("vertex", kind).sizes
        G = mfem.Geometry
        table = ({3: G.TRIANGLE, 4: G.SQUARE} if (kind == "face" or self.dim == 2)
                 else {4: G.TETRAHEDRON, 5: G.PYRAMID, 6: G.PRISM, 8: G.CUBE})
        out = np.full(len(sizes), -1, dtype=np.int64)
        for nv, g in table.items():
            out[sizes == nv] = g
        if (out < 0).any():
            raise ValueError(f"{kind}s of unexpected vertex counts {sorted(set(sizes[out < 0].tolist()))}")
        return out

    def layout(self, fes: Any) -> dict[str, np.ndarray]:
        """Per entity kind, the offsets (n + 1) of the interior DOFs of each entity in the scalar DOF numbering of
        @p fes (a uniform order space): entity i holds the DOFs I[i] .. I[i + 1] - 1."""
        key = id(fes)
        if key in self._layouts:
            return self._layouts[key]
        fec = fes.FEColl()
        G = mfem.Geometry
        out: dict[str, np.ndarray] = {}
        base = 0
        for kind, geoms in (("vertex", None), ("edge", None), ("face", "face"), ("elem", "elem")):
            if kind == "face" and self.dim != 3:
                continue
            n = self.n[kind]
            if geoms is None:
                counts = np.full(n, fec.DofForGeometry(G.POINT if kind == "vertex" else G.SEGMENT), dtype=np.int64)
            else:
                g = self._geometries(kind)
                counts = np.zeros(n, dtype=np.int64)
                for geom in np.unique(g):
                    counts[g == geom] = fec.DofForGeometry(int(geom))
            out[kind] = base + np.concatenate([[0], np.cumsum(counts)])
            base = int(out[kind][-1])
        if base != fes.GetNDofs():
            raise ValueError(f"DOF layout: {base} DOFs for {fes.GetNDofs()} (variable order or non-conforming space)")
        self._layouts[key] = out
        self._keep.append(fes)
        return out

    def entity_dofs(self, fes: Any, masks: dict[str, np.ndarray]) -> np.ndarray:
        """The local DOFs (scalar numbering of @p fes) of the selected entities themselves (increasing)."""
        lay = self.layout(fes)
        parts = []
        for kind, I in lay.items():
            m = masks.get(kind)
            if m is None:
                continue
            m = np.asarray(m, dtype=bool)
            parts.append(_ranges(I[:-1][m], np.diff(I)[m]))
        return np.sort(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.int64)

    def covered(self, fes: Any, dof_mask: np.ndarray) -> dict[str, np.ndarray]:
        """Per entity kind: the entities having DOFs in @p fes, all of them in @p dof_mask."""
        c = np.concatenate([[0], np.cumsum(np.asarray(dof_mask, dtype=np.int64))])
        out = {}
        for kind, I in self.layout(fes).items():
            sizes = np.diff(I)
            out[kind] = (sizes > 0) & (c[I[1:]] - c[I[:-1]] == sizes)
        return out

    def closure_dofs(self, fes: Any, kind: str) -> CSR:
        """For each entity of @p kind, the DOFs of @p fes on it and on its sub-entities."""
        key = ("closure", id(fes), kind)
        if key in self._cache:
            return self._cache[key]
        if kind == "elem":
            out = CSR.of_table(fes.GetElementToDofTable())
        else:
            lay = self.layout(fes)
            rows, dofs = [np.arange(self.n[kind])], []
            I = lay[kind]
            dofs_self = _ranges(I[:-1], np.diff(I))
            rows = [np.repeat(np.arange(self.n[kind]), np.diff(I))]
            dofs = [dofs_self]
            kinds = self.kinds()
            for lo in kinds[: kinds.index(kind)]:
                t = self.sub(lo, kind)
                Il = lay[lo]
                lens = np.diff(Il)[t.J]
                rows.append(np.repeat(t.rows, lens))
                dofs.append(_ranges(Il[t.J], lens))
            out = CSR.of_pairs(np.concatenate(rows), np.concatenate(dofs), self.n[kind])
        self._cache[key] = out
        self._keep.append(fes)
        return out

    def node_dofs(self, kind: str) -> CSR:
        """For each entity of @p kind, its nodes (closure: an edge's nodes include its end vertices)."""
        return self.closure_dofs(self.node_space, kind)

    def vertex_nodes(self) -> np.ndarray:
        """The node of each vertex."""
        return self.layout(self.node_space)["vertex"][:-1]

    # ---- coordinates ---------------------------------------------------------------------------------------------------

    def _coordinates(self) -> Any:
        """A vector grid function of the coordinates on the node space (the mesh nodes, or the vertices)."""
        if "coords" not in self._cache:
            fes = self.space("h1", self.mesh_order, self.sdim)
            gf = self.gridfunction(fes)
            nodes = self.mesh.GetNodes()
            if nodes is None:   # straight: the order 1 DOFs are the vertices
                gf.GetDataArray()[:] = np.asarray(self.mesh.GetVertexArray(), dtype=float)[:, : self.sdim].reshape(-1)
            else:
                c = mfem.VectorGridFunctionCoefficient(nodes)
                gf.ProjectCoefficient(c)
            self._cache["coords"] = gf
        return self._cache["coords"]

    def _project_coordinates(self, family: str, order: int) -> np.ndarray:
        """The coordinates projected on a space (H1: at its nodes; L2_0: the element centres), (dofs, sdim): per
        element from its own geometry (an H1 DOF shared through a periodic cut gets one copy's position)."""
        key = ("proj", family, order)
        if key not in self._cache:
            fes = self.space(family, order, self.sdim)
            gf = self.gridfunction(fes)
            # the geometry itself (the mesh nodes, discontinuous on periodic meshes: each element its own copy), not
            # the node coordinates (one copy of a node shared through a periodic cut)
            nodes = self.mesh.GetNodes()
            c = mfem.VectorGridFunctionCoefficient(nodes if nodes is not None else self._coordinates())
            gf.ProjectCoefficient(c)
            self._cache[key] = gf.GetDataArray().reshape(-1, self.sdim).copy()
        return self._cache[key]

    @property
    def node_coordinates(self) -> np.ndarray:
        """(local nodes, sdim): a view of the coordinate grid function (on a periodic mesh, a node shared by the cuts
        has the coordinates of one copy)."""
        return self._coordinates().GetDataArray().reshape(-1, self.sdim)

    def centres(self, kind: str) -> np.ndarray:
        """(entities, sdim): nodes: their position; vertices: theirs; edges / faces: the image of the reference centre
        (on the curved geometry); elements: the image of the reference centre."""
        if kind == "node":
            return self.node_coordinates
        if kind == "vertex":
            return self.node_coordinates[self.vertex_nodes()]
        if kind == "elem":
            return self._project_coordinates("l2", 0)
        # edges: the interior DOF of H1_2 (the midpoint); faces: quadrilaterals H1_2, triangles H1_3 (one interior DOF)
        x2 = self._project_coordinates("h1", 2)
        I2 = self.layout(self.space("h1", 2))[kind]
        if kind == "edge":
            return x2[I2[:-1]]
        out = np.zeros((self.n["face"], self.sdim))
        g = self._geometries("face")
        quad = g == mfem.Geometry.SQUARE
        out[quad] = x2[I2[:-1][quad]]
        if (~quad).any():
            x3 = self._project_coordinates("h1", 3)
            I3 = self.layout(self.space("h1", 3))["face"]
            out[~quad] = x3[I3[:-1][~quad]]
        return out

    # ---- true DOFs ------------------------------------------------------------------------------------------------------

    def ldof_to_ltdof(self, fes: Any) -> np.ndarray:
        """The local true DOF of each local (v)DOF of @p fes, -1 if another rank owns it."""
        key = ("ltdof", id(fes))
        if key not in self._cache:
            n = fes.GetVSize()
            R = fes.GetRestrictionMatrix() if hasattr(fes, "GetRestrictionMatrix") else None
            out = np.full(n, -1, dtype=np.int64)
            if R is None:
                out[:] = np.arange(n)
            else:
                rows = R.Height()
                I = _ints(R.GetI(), rows + 1)
                J = _ints(R.GetJ(), int(I[-1]))
                out[J] = np.repeat(np.arange(rows), np.diff(I))
            self._cache[key] = out
            self._keep.append(fes)
        return self._cache[key]

    # ---- parallel consistency ----------------------------------------------------------------------------------------

    def _reduction_space(self) -> Any:
        """An H1 space with DOFs on every vertex, edge and face (order 2 on hexahedra / quadrilaterals, 3 with
        triangular faces): the copies of a shared entity are summed through it."""
        if "reduction" not in self._cache:
            tri = self.dim == 3 and bool(np.any(self._geometries("elem") != mfem.Geometry.CUBE))
            from ._mfem import MPI
            tri = bool(self.comm.allreduce(int(tri), op=MPI.MAX))
            self._cache["reduction"] = self.space("h1", 3 if tri else 2)
        return self._cache["reduction"]

    def reduce(self, kind: str, values: np.ndarray) -> np.ndarray:
        """The sum over the ranks of a value per local entity of @p kind ("node" or an entity kind; elements are not
        shared: unchanged)."""
        values = np.asarray(values, dtype=float)
        if not self.parallel or kind == "elem":
            return values
        if kind == "node":
            gf = self.gridfunction(self.node_space)
            gf.GetDataArray()[:] = values
            gf.Distribute(gf.ParallelAssemble())
            return gf.GetDataArray().copy()
        fes = self._reduction_space()
        I = self.layout(fes)[kind]
        lens = np.diff(I)
        gf = self.gridfunction(fes)
        data = gf.GetDataArray()
        data[_ranges(I[:-1], lens)] = np.repeat(values, lens)
        gf.Distribute(gf.ParallelAssemble())
        data = gf.GetDataArray()
        out = values.copy()
        has = lens > 0
        out[has] = data[I[:-1][has]]
        return out

    def any_rank(self, kind: str, mask: np.ndarray) -> np.ndarray:
        """@p mask made consistent: True where any rank has it True."""
        return self.reduce(kind, np.asarray(mask, dtype=float)) > 0.5


def closure(topo: Topology, masks: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The entity masks with every sub-entity of a selected entity selected."""
    kinds = topo.kinds()
    out = {k: np.asarray(masks.get(k, np.zeros(topo.n[k], bool)), dtype=bool).copy() for k in kinds}
    for hi in kinds[1:]:
        for lo in kinds[: kinds.index(hi)]:
            out[lo][topo.sub(lo, hi).entries(out[hi])] = True
    return out


def filled(topo: Topology, base: str, mask: np.ndarray) -> dict[str, np.ndarray]:
    """Entity masks from a selection of @p base entities ("node" or an entity kind): the base entities, and every
    other entity all of whose base sub-entities (nodes: all of its nodes) are selected; then closed and made
    consistent across the ranks."""
    kinds = topo.kinds()
    mask = np.asarray(mask, dtype=bool)
    out = {k: np.zeros(topo.n[k], bool) for k in kinds}
    if base == "node":
        for k in kinds:
            out[k] = topo.node_dofs(k).all(mask)
    else:
        out[base] = mask.copy()
        for k in kinds[kinds.index(base) + 1:]:
            out[k] = topo.sub(base, k).all(mask)
    out = closure(topo, out)
    for k in kinds:
        out[k] = topo.any_rank(k, out[k])
    return out


def element_centres(mesh: Any) -> np.ndarray:
    """(elements, sdim): the centres of the (local) elements of a mesh (serial or parallel)."""
    return Topology(mesh).centres("elem")
