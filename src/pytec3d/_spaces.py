"""The finite element spaces shared by a model, and MFEM's tables as arrays. Array based: no Python loop over entities.

* ``CSR``: MFEM's connectivity and DOF tables (``Table``) as compressed sparse rows of NumPy arrays.
* ``Spaces``: the spaces made once on a model's mesh (by family, order, components; updated on refinement), the
  geometry and the centre of each element, the local-to-true DOF map of a space.

The DOFs of a set of elements are those of MFEM's element DOF tables (``GetElementToDofTable``: their closure, at any
order); made consistent over the ranks by ``ParFiniteElementSpace::Synchronize`` (a DOF on one rank's elements is on
every rank sharing it).
"""

from __future__ import annotations

import ctypes
from typing import Any

import numpy as np

from ._mfem import MfemHelpers, mfem


class CSR:
    """Rows of entries (vertices, DOFs) in compressed sparse row format."""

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


class Spaces:
    """The spaces made once on a model's mesh, the element geometries and centres, the true DOFs of local DOFs."""

    #: The MFEM geometry of an element by its number of vertices (2D, 3D).
    GEOMETRIES = {2: {3: mfem.Geometry.TRIANGLE, 4: mfem.Geometry.SQUARE},
                  3: {4: mfem.Geometry.TETRAHEDRON, 5: mfem.Geometry.PYRAMID, 6: mfem.Geometry.PRISM,
                      8: mfem.Geometry.CUBE}}

    def __init__(self, mesh: Any) -> None:
        """Create the spaces of a mesh (each made on first use).

        Args:
            mesh: The (Par)Mesh.
        """
        #: The mesh.
        self.mesh = mesh
        #: Whether the mesh is a ParMesh.
        self.par = hasattr(mesh, "GetComm")
        #: The spaces made on the mesh, by (family, order, vdim): shared by the whole model.
        self._spaces: dict[tuple, Any] = {}
        #: Cached results (local-to-true maps, element centres), by key.
        self._cache: dict[Any, Any] = {}
        #: The MFEM objects the spaces and the cached results refer to (collections, spaces), kept alive.
        self._kept: list[Any] = []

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
                   "rt": mfem.RT_FECollection}[family](order, self.mesh.Dimension())
            make = mfem.ParFiniteElementSpace if self.par else mfem.FiniteElementSpace
            self._kept.append(fec)
            self._spaces[key] = make(self.mesh, fec, vdim, mfem.Ordering.byVDIM)
        return self._spaces[key]

    def gridfunction(self, fes: Any) -> Any:
        """A zero (Par)GridFunction of a space of the mesh."""
        gf = (mfem.ParGridFunction if self.par else mfem.GridFunction)(fes)
        gf.Assign(0.0)
        return gf

    def update(self) -> None:
        """Update every space after a refinement (each with its transfer operator) and forget the cached results."""
        for fes in self._spaces.values():
            fes.Update()
        self._cache = {}

    @property
    def mesh_order(self) -> int:
        """The order of the mesh geometry (1 for a straight mesh)."""
        nodes = self.mesh.GetNodes()
        return max(int(nodes.FESpace().GetMaxElementOrder()), 1) if nodes is not None else 1

    def element_geometries(self) -> np.ndarray:
        """The MFEM geometry of each local element (from its number of vertices, MFEM's vertex-to-element table).

        Returns:
            Shape (elements,).

        Raises:
            ValueError: If an element has an unexpected number of vertices.
        """
        ne = self.mesh.GetNE()
        if ne == 0:
            return np.zeros(0, dtype=np.int64)
        rows = CSR.of_table(self.mesh.GetVertexToElementTable())
        sizes = np.bincount(rows.indices, minlength=ne)
        out = np.full(ne, -1, dtype=np.int64)
        for nv, g in self.GEOMETRIES[self.mesh.Dimension()].items():
            out[sizes == nv] = g
        if (out < 0).any():
            raise ValueError(f"elements of unexpected vertex counts {sorted(set(sizes[out < 0].tolist()))}")
        return out

    def element_centres(self) -> np.ndarray:
        """The centre of each local element: the image of its reference centre (the coordinates projected on L2 of
        order 0, element by element from its own geometry - the mesh nodes, discontinuous on a periodic mesh), made
        once.

        Returns:
            Shape (elements, space dimension).
        """
        if "centres" not in self._cache:
            sdim = self.mesh.SpaceDimension()
            gf = self.gridfunction(self.space("l2", 0, sdim))
            nodes = self.mesh.GetNodes()
            if nodes is None:   # the vertices as an order-1 H1 vector field (its DOFs: the vertices)
                fes = self.space("h1", 1, sdim)
                nodes = self.gridfunction(fes)
                vertices = np.asarray(self.mesh.GetVertexArray(), dtype=float).reshape(self.mesh.GetNV(), -1)
                nodes.GetDataArray()[:] = np.ascontiguousarray(vertices[:, :sdim]).reshape(-1)
                self._kept.append(nodes)
            coefficient = mfem.VectorGridFunctionCoefficient(nodes)
            gf.ProjectCoefficient(coefficient)
            self._cache["centres"] = gf.GetDataArray().reshape(-1, sdim).copy()
        return self._cache["centres"]

    def element_dofs(self, fes: Any, elements: np.ndarray) -> np.ndarray:
        """A marker of the local DOFs of some elements (their closure: MFEM's element DOF tables), made consistent
        over the ranks (Synchronize: a DOF of one rank's elements is marked on every rank sharing it). Collective on
        a ParMesh.

        Args:
            fes: The space.
            elements: Mask of the local elements.

        Returns:
            One boolean per local DOF.
        """
        marker = np.zeros(fes.GetVSize(), dtype=np.int32)
        marker[CSR.of_table(fes.GetElementToDofTable()).entries(elements)] = 1
        if hasattr(fes, "Synchronize"):
            m = MfemHelpers.int_array(marker)
            fes.Synchronize(m)
            marker = np.array(m.GetDataArray(), dtype=np.int32) if m.Size() else marker
        return marker != 0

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
