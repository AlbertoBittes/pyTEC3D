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

from ._mfem import MPI, mfem


class CSR:
    """Rows of entries (sub-entities or DOFs) in compressed sparse row format."""

    def __init__(self, indptr: np.ndarray, indices: np.ndarray) -> None:
        """Create the rows.

        Args:
            indptr: Shape (n + 1,): the first entry of each row, then the number of entries.
            indices: The entries, row after row.
        """
        #: Shape (n + 1,): the first entry of each row, then the number of entries.
        self.indptr = np.asarray(indptr, dtype=np.int64)
        #: The entries, row after row.
        self.indices = np.asarray(indices, dtype=np.int64)
        #: The number of rows.
        self.n = len(self.indptr) - 1
        #: The number of entries of each row.
        self.sizes = np.diff(self.indptr)
        #: The row of each entry.
        self.rows = np.repeat(np.arange(self.n), self.sizes)

    @classmethod
    def of_table(cls, table: Any) -> CSR:
        """The rows of an MFEM Table (a copy; MFEM's orientation encoding of the entries removed).

        Args:
            table: The mfem.Table.

        Returns:
            Its rows.
        """
        n = table.Size()
        indptr = cls._ints(table.GetI(), n + 1)
        indices = cls._ints(table.GetJ(), int(indptr[-1]) if n else 0)
        return cls(indptr, np.where(indices >= 0, indices, -1 - indices))

    @classmethod
    def of_pairs(cls, rows: np.ndarray, entries: np.ndarray, n: int) -> CSR:
        """The rows of (row, entry) pairs.

        Args:
            rows: The row of each pair.
            entries: The entry of each pair.
            n: The number of rows.

        Returns:
            The rows, their entries in the order of the pairs.
        """
        order = np.argsort(rows, kind="stable")
        counts = np.bincount(rows, minlength=n) if len(rows) else np.zeros(n, dtype=np.int64)
        return cls(np.concatenate([[0], np.cumsum(counts)]), np.asarray(entries)[order])

    @staticmethod
    def ranges(starts: np.ndarray, lengths: np.ndarray) -> np.ndarray:
        """The concatenation of the ranges range(s, s + l).

        Args:
            starts: The start of each range.
            lengths: The length of each range.

        Returns:
            The concatenated ranges (int64).
        """
        lengths = np.asarray(lengths, dtype=np.int64)
        total = int(lengths.sum())
        if total == 0:
            return np.zeros(0, dtype=np.int64)
        offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]])
        return np.repeat(np.asarray(starts, dtype=np.int64) - offsets, lengths) + np.arange(total)

    def entries(self, rows_mask: np.ndarray) -> np.ndarray:
        """The entries of the selected rows, with repetitions.

        Args:
            rows_mask: Mask of the rows.

        Returns:
            Their entries.
        """
        return self.indices[np.asarray(rows_mask, dtype=bool)[self.rows]]

    def count(self, entry_mask: np.ndarray) -> np.ndarray:
        """The number of selected entries of each row.

        Args:
            entry_mask: Mask of the entries (indexed by entry value).

        Returns:
            Shape (n,).
        """
        w = np.asarray(entry_mask, dtype=float)[self.indices]
        return np.bincount(self.rows, weights=w, minlength=self.n)

    def all(self, entry_mask: np.ndarray) -> np.ndarray:
        """The rows all of whose entries (at least one) are selected."""
        return (self.sizes > 0) & (self.count(entry_mask) == self.sizes)

    def any(self, entry_mask: np.ndarray) -> np.ndarray:
        """The rows with a selected entry."""
        return self.count(entry_mask) > 0

    @staticmethod
    def _ints(ptr: Any, n: int) -> np.ndarray:
        """A copy of n ints at a SWIG pointer (int *), as int64."""
        if n <= 0:
            return np.zeros(0, dtype=np.int64)
        return np.ctypeslib.as_array((ctypes.c_int * n).from_address(int(ptr))).astype(np.int64)


class Topology:
    """The local entities of a mesh: counts, tables, DOF layouts, the node space, coordinates and the reductions over
    the ranks."""

    def __init__(self, mesh: Any) -> None:
        """Create the topology of a mesh (tables and spaces built on first use).

        Args:
            mesh: The (Par)Mesh.
        """
        #: The mesh.
        self.mesh = mesh
        #: Its dimension.
        self.dim = mesh.Dimension()
        #: Its space dimension.
        self.sdim = mesh.SpaceDimension()
        #: The number of local entities of each kind (no faces in 2D).
        self.n = {"vertex": mesh.GetNV(), "edge": mesh.GetNEdges(), "face": mesh.GetNFaces() if self.dim == 3 else 0,
                  "elem": mesh.GetNE()}
        #: Whether the mesh is a ParMesh.
        self.par = hasattr(mesh, "GetComm")
        #: Its communicator (None for a serial mesh).
        self.comm = mesh.GetComm() if self.par else None
        #: Whether it is distributed over several ranks.
        self.parallel = self.par and hasattr(self.comm, "Get_size") and self.comm.Get_size() > 1
        #: The tables of sub-entities, by (kind, of).
        self._sub: dict[tuple[str, str], CSR] = {}
        #: The spaces made on the mesh, by (family, order, vdim): shared by the whole model.
        self._spaces: dict[tuple, Any] = {}
        #: The DOF layouts of the spaces, by id of the space.
        self._layouts: dict[int, dict[str, np.ndarray]] = {}
        #: Other cached results (closure tables, coordinates, local-to-true maps, the reduction space).
        self._cache: dict[Any, Any] = {}
        #: The MFEM objects the cached results refer to (collections, spaces), kept alive.
        self._kept: list[Any] = []

    def kinds(self) -> tuple[str, ...]:
        """The entity kinds of the mesh, by dimension: vertex, edge, (face,) elem."""
        return ("vertex", "edge", "face", "elem") if self.dim == 3 else ("vertex", "edge", "elem")

    # ---- spaces ----------------------------------------------------------------------------------------------------

    def space(self, family: str, order: int, vdim: int = 1) -> Any:
        """A space on the mesh, made once.

        Args:
            family: "h1", "l2", "nd" or "rt".
            order: Its order.
            vdim: Its number of components (ordered by VDIM).

        Returns:
            The (Par)FiniteElementSpace.
        """
        key = (family, order, vdim)
        if key not in self._spaces:
            fec = {"h1": mfem.H1_FECollection, "l2": mfem.L2_FECollection, "nd": mfem.ND_FECollection,
                   "rt": mfem.RT_FECollection}[family](order, self.dim)
            make = mfem.ParFiniteElementSpace if self.par else mfem.FiniteElementSpace
            self._kept.append(fec)
            self._spaces[key] = make(self.mesh, fec, vdim, mfem.Ordering.byVDIM)
        return self._spaces[key]

    def gridfunction(self, fes: Any) -> Any:
        """A zero (Par)GridFunction of a space of the mesh."""
        gf = (mfem.ParGridFunction if self.par else mfem.GridFunction)(fes)
        gf.Assign(0.0)
        return gf

    def update_spaces(self) -> None:
        """Update every space made on the mesh after a refinement (each with its transfer operator)."""
        for fes in self._spaces.values():
            fes.Update()

    def refined(self) -> Topology:
        """The topology of the mesh after a refinement: new tables and caches, the same (updated) spaces."""
        new = Topology(self.mesh)
        new._spaces = self._spaces
        new._kept = self._kept
        return new

    @property
    def mesh_order(self) -> int:
        """The order of the mesh geometry (1 for a straight mesh)."""
        nodes = self.mesh.GetNodes()
        return max(int(nodes.FESpace().GetMaxElementOrder()), 1) if nodes is not None else 1

    @property
    def node_space(self) -> Any:
        """The scalar H1 space of the mesh order: one DOF per geometric node."""
        return self.space("h1", self.mesh_order)

    @property
    def n_nodes(self) -> int:
        """The number of local nodes."""
        return self.node_space.GetNDofs()

    # ---- tables ----------------------------------------------------------------------------------------------------

    def sub(self, kind: str, of: str) -> CSR:
        """For each entity of a kind, its sub-entities of a lower kind.

        Args:
            kind: The kind of the sub-entities.
            of: The kind of the entities.

        Returns:
            One row per entity of kind ``of``.

        Raises:
            ValueError: If ``kind`` is not a lower kind than ``of``.
        """
        key = (kind, of)
        if key in self._sub:
            return self._sub[key]
        m = self.mesh
        if key == ("vertex", "elem"):
            t = CSR.of_table(self.space("h1", 1).GetElementToDofTable())   # H1_1 DOFs = the vertices
        elif key == ("edge", "elem"):
            t = CSR.of_table(m.ElementToEdgeTable())
        elif key == ("face", "elem"):
            t = CSR.of_table(m.ElementToFaceTable())
        elif key == ("vertex", "edge"):
            t = CSR.of_table(m.GetEdgeVertexTable())
        elif key == ("edge", "face"):
            t = CSR.of_table(m.GetFaceEdgeTable())
        elif key == ("vertex", "face"):
            fe, ev = self.sub("edge", "face"), self.sub("vertex", "edge")
            rows = np.repeat(fe.rows, ev.sizes[fe.indices])
            verts = ev.indices[CSR.ranges(ev.indptr[fe.indices], ev.sizes[fe.indices])]
            nv = max(self.n["vertex"], 1)
            pairs = np.unique(rows * nv + verts)
            t = CSR.of_pairs(pairs // nv, pairs % nv, self.n["face"])
        else:
            raise ValueError(f"no {kind} in a {of}")
        self._sub[key] = t
        return t

    def geometries(self, kind: str) -> np.ndarray:
        """The MFEM geometry of each face or element (from its number of vertices).

        Args:
            kind: "face" or "elem".

        Returns:
            Shape (entities,).

        Raises:
            ValueError: If an entity has an unexpected number of vertices.
        """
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

    # ---- entity masks ----------------------------------------------------------------------------------------------

    def closure(self, masks: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Entity masks with every sub-entity of a selected entity selected.

        Args:
            masks: Masks by kind; a missing kind is empty.

        Returns:
            The closed masks, for every kind (copies).
        """
        kinds = self.kinds()
        out = {k: np.asarray(masks.get(k, np.zeros(self.n[k], bool)), dtype=bool).copy() for k in kinds}
        for hi in kinds[1:]:
            for lo in kinds[: kinds.index(hi)]:
                out[lo][self.sub(lo, hi).entries(out[hi])] = True
        return out

    def filled(self, base: str, mask: np.ndarray) -> dict[str, np.ndarray]:
        """Entity masks from a selection of base entities. Collective.

        Args:
            base: "node" or an entity kind.
            mask: Mask of the base entities.

        Returns:
            For every kind: the base entities, and every other entity all of whose base sub-entities (nodes: all of
            its nodes) are selected; then closed and made consistent across the ranks.
        """
        kinds = self.kinds()
        mask = np.asarray(mask, dtype=bool)
        out = {k: np.zeros(self.n[k], bool) for k in kinds}
        if base == "node":
            for k in kinds:
                out[k] = self.node_dofs(k).all(mask)
        else:
            out[base] = mask.copy()
            for k in kinds[kinds.index(base) + 1:]:
                out[k] = self.sub(base, k).all(mask)
        out = self.closure(out)
        return {k: self.any_rank(k, out[k]) for k in kinds}

    # ---- DOF layouts -------------------------------------------------------------------------------------------------

    def layout(self, fes: Any) -> dict[str, np.ndarray]:
        """The interior DOFs of each entity in the scalar DOF numbering of a uniform order space.

        Args:
            fes: The space.

        Returns:
            Per entity kind, the offsets (entities + 1): entity i holds the DOFs offsets[i] .. offsets[i + 1] - 1.

        Raises:
            ValueError: If the DOFs do not follow the entities (variable order or non-conforming space).
        """
        key = id(fes)
        if key in self._layouts:
            return self._layouts[key]
        fec = fes.FEColl()
        G = mfem.Geometry
        out: dict[str, np.ndarray] = {}
        base = 0
        for kind in ("vertex", "edge", "face", "elem"):
            if kind == "face" and self.dim != 3:
                continue
            n = self.n[kind]
            if kind in ("vertex", "edge"):
                counts = np.full(n, fec.DofForGeometry(G.POINT if kind == "vertex" else G.SEGMENT), dtype=np.int64)
            else:
                g = self.geometries(kind)
                counts = np.zeros(n, dtype=np.int64)
                for geom in np.unique(g):
                    counts[g == geom] = fec.DofForGeometry(int(geom))
            out[kind] = base + np.concatenate([[0], np.cumsum(counts)])
            base = int(out[kind][-1])
        if base != fes.GetNDofs():
            raise ValueError(f"DOF layout: {base} DOFs for {fes.GetNDofs()} (variable order or non-conforming space)")
        self._layouts[key] = out
        self._kept.append(fes)
        return out

    def entity_dofs(self, fes: Any, masks: dict[str, np.ndarray]) -> np.ndarray:
        """The local DOFs of the selected entities themselves (not of their sub-entities).

        Args:
            fes: The space (scalar DOF numbering).
            masks: Masks by kind; a missing kind is empty.

        Returns:
            The DOFs, increasing.
        """
        parts = []
        for kind, ptr in self.layout(fes).items():
            m = masks.get(kind)
            if m is None:
                continue
            m = np.asarray(m, dtype=bool)
            parts.append(CSR.ranges(ptr[:-1][m], np.diff(ptr)[m]))
        return np.sort(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.int64)

    def covered(self, fes: Any, dof_mask: np.ndarray) -> dict[str, np.ndarray]:
        """The entities with DOFs in a space, all of them selected.

        Args:
            fes: The space.
            dof_mask: Mask of its local DOFs.

        Returns:
            Masks by kind.
        """
        c = np.concatenate([[0], np.cumsum(np.asarray(dof_mask, dtype=np.int64))])
        out = {}
        for kind, ptr in self.layout(fes).items():
            sizes = np.diff(ptr)
            out[kind] = (sizes > 0) & (c[ptr[1:]] - c[ptr[:-1]] == sizes)
        return out

    def closure_dofs(self, fes: Any, kind: str) -> CSR:
        """For each entity of a kind, the DOFs of a space on it and on its sub-entities; made once.

        Args:
            fes: The space.
            kind: The entity kind.

        Returns:
            One row per entity.
        """
        key = ("closure", id(fes), kind)
        if key in self._cache:
            return self._cache[key]
        if kind == "elem":
            out = CSR.of_table(fes.GetElementToDofTable())
        else:
            lay = self.layout(fes)
            ptr = lay[kind]
            rows = [np.repeat(np.arange(self.n[kind]), np.diff(ptr))]
            dofs = [CSR.ranges(ptr[:-1], np.diff(ptr))]
            kinds = self.kinds()
            for lo in kinds[: kinds.index(kind)]:
                t = self.sub(lo, kind)
                lo_ptr = lay[lo]
                lens = np.diff(lo_ptr)[t.indices]
                rows.append(np.repeat(t.rows, lens))
                dofs.append(CSR.ranges(lo_ptr[t.indices], lens))
            out = CSR.of_pairs(np.concatenate(rows), np.concatenate(dofs), self.n[kind])
        self._cache[key] = out
        self._kept.append(fes)
        return out

    def node_dofs(self, kind: str) -> CSR:
        """For each entity of a kind, its nodes (closure: an edge's nodes include its end vertices)."""
        return self.closure_dofs(self.node_space, kind)

    def vertex_nodes(self) -> np.ndarray:
        """The node of each vertex."""
        return self.layout(self.node_space)["vertex"][:-1]

    # ---- coordinates -------------------------------------------------------------------------------------------------

    @property
    def node_coordinates(self) -> np.ndarray:
        """Shape (local nodes, sdim): a view of the coordinates of the nodes (on a periodic mesh, a node shared by the
        cuts has the coordinates of one copy)."""
        if "coords" not in self._cache:
            gf = self.gridfunction(self.space("h1", self.mesh_order, self.sdim))
            nodes = self.mesh.GetNodes()
            if nodes is None:   # straight: the order 1 DOFs are the vertices
                gf.GetDataArray()[:] = np.asarray(self.mesh.GetVertexArray(), dtype=float)[:, : self.sdim].reshape(-1)
            else:
                gf.ProjectCoefficient(mfem.VectorGridFunctionCoefficient(nodes))
            self._cache["coords"] = gf
        return self._cache["coords"].GetDataArray().reshape(-1, self.sdim)

    def centres(self, kind: str) -> np.ndarray:
        """The centres of the local entities of a kind.

        Args:
            kind: "node" (their position), "vertex", "edge", "face" or "elem" (the image of the reference centre, on
                the curved geometry).

        Returns:
            Shape (entities, sdim).
        """
        if kind == "node":
            return self.node_coordinates
        if kind == "vertex":
            return self.node_coordinates[self.vertex_nodes()]
        if kind == "elem":
            return self._projected_coordinates("l2", 0)
        # edges: the interior DOF of H1_2 (the midpoint); faces: quadrilaterals H1_2, triangles H1_3 (one interior DOF)
        x2 = self._projected_coordinates("h1", 2)
        ptr2 = self.layout(self.space("h1", 2))[kind]
        if kind == "edge":
            return x2[ptr2[:-1]]
        out = np.zeros((self.n["face"], self.sdim))
        quad = self.geometries("face") == mfem.Geometry.SQUARE
        out[quad] = x2[ptr2[:-1][quad]]
        if (~quad).any():
            x3 = self._projected_coordinates("h1", 3)
            ptr3 = self.layout(self.space("h1", 3))["face"]
            out[~quad] = x3[ptr3[:-1][~quad]]
        return out

    # ---- true DOFs and parallel consistency --------------------------------------------------------------------------

    def ldof_to_ltdof(self, fes: Any) -> np.ndarray:
        """The local true DOF of each local (v)DOF of a space; made once.

        Args:
            fes: The space.

        Returns:
            Shape (local vDOFs,): the local true DOF, -1 if another rank owns it.
        """
        key = ("ltdof", id(fes))
        if key not in self._cache:
            n = fes.GetVSize()
            R = fes.GetRestrictionMatrix() if hasattr(fes, "GetRestrictionMatrix") else None
            out = np.full(n, -1, dtype=np.int64)
            if R is None:
                out[:] = np.arange(n)
            else:
                rows = R.Height()
                indptr = CSR._ints(R.GetI(), rows + 1)
                indices = CSR._ints(R.GetJ(), int(indptr[-1]))
                out[indices] = np.repeat(np.arange(rows), np.diff(indptr))
            self._cache[key] = out
            self._kept.append(fes)
        return self._cache[key]

    def reduce(self, kind: str, values: np.ndarray) -> np.ndarray:
        """The sum over the ranks of a value per local entity. Collective.

        Args:
            kind: "node" or an entity kind (elements are not shared: unchanged).
            values: One value per local entity.

        Returns:
            The sums over the copies of each entity.
        """
        values = np.asarray(values, dtype=float)
        if not self.parallel or kind == "elem":
            return values
        if kind == "node":
            gf = self.gridfunction(self.node_space)
            gf.GetDataArray()[:] = values
            gf.Distribute(gf.ParallelAssemble())
            return gf.GetDataArray().copy()
        fes = self._reduction_space()
        ptr = self.layout(fes)[kind]
        lens = np.diff(ptr)
        gf = self.gridfunction(fes)
        gf.GetDataArray()[CSR.ranges(ptr[:-1], lens)] = np.repeat(values, lens)
        gf.Distribute(gf.ParallelAssemble())
        data = gf.GetDataArray()
        out = values.copy()
        has = lens > 0
        out[has] = data[ptr[:-1][has]]
        return out

    def any_rank(self, kind: str, mask: np.ndarray) -> np.ndarray:
        """A mask made consistent over the ranks: True where any rank has it True. Collective."""
        return self.reduce(kind, np.asarray(mask, dtype=float)) > 0.5

    def _projected_coordinates(self, family: str, order: int) -> np.ndarray:
        """The coordinates projected on a space (H1: at its nodes; L2_0: the element centres), made once.

        Per element from its own geometry: the mesh nodes, discontinuous on a periodic mesh (each element its own
        copy), not the node coordinates (one copy of a node shared through a periodic cut).

        Returns:
            Shape (DOFs, sdim).
        """
        key = ("proj", family, order)
        if key not in self._cache:
            gf = self.gridfunction(self.space(family, order, self.sdim))
            nodes = self.mesh.GetNodes()
            if nodes is None:
                _ = self.node_coordinates   # (the coordinate grid function, cached)
                nodes = self._cache["coords"]
            gf.ProjectCoefficient(mfem.VectorGridFunctionCoefficient(nodes))
            self._cache[key] = gf.GetDataArray().reshape(-1, self.sdim).copy()
        return self._cache[key]

    def _reduction_space(self) -> Any:
        """An H1 space with DOFs on every vertex, edge and face: order 2 on hexahedra / quadrilaterals, 3 with
        triangular faces (over all the ranks). The copies of a shared entity are summed through it."""
        if "reduction" not in self._cache:
            tri = self.dim == 3 and bool(np.any(self.geometries("elem") != mfem.Geometry.CUBE))
            tri = bool(self.comm.allreduce(int(tri), op=MPI.MAX))
            self._cache["reduction"] = self.space("h1", 3 if tri else 2)
        return self._cache["reduction"]
