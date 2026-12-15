"""An MFEM mesh and its grid functions for drawing: the only finite-element part of the viewer.

The field is never interpolated between points: each drawn face, and each element crossed by a section or an
isosurface, gives its polynomial - MFEM's shape functions of any order, as coefficients of products of Legendre
polynomials of the reference coordinates - and the triangles only carry reference coordinates: the renderer evaluates
the polynomial at each pixel (:class:`Patches`). The triangles approximate the geometry alone: exact for straight
elements, parts of each edge for curved ones.

Hexahedra, tetrahedra, wedges, pyramids, quadrilaterals and triangles, mixed or not; a serial mesh, or the local
elements of a rank. Vectorized per element geometry.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .._mfem import CSR, mfem
from ..selection import _positions

G = mfem.Geometry
#: Number of vertices -> geometry, by dimension.
_OF_SIZE = {2: {3: G.TRIANGLE, 4: G.SQUARE}, 3: {4: G.TETRAHEDRON, 5: G.PYRAMID, 6: G.PRISM, 8: G.CUBE}}
#: Reference vertices.
_VERTICES = {
    G.TRIANGLE: [(0, 0, 0), (1, 0, 0), (0, 1, 0)],
    G.SQUARE: [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)],
    G.TETRAHEDRON: [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)],
    G.CUBE: [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)],
    G.PRISM: [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1)],
    G.PYRAMID: [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1)]}
#: Local faces, outward, in MFEM's order (2D: the element itself).
_FACES = {
    G.TRIANGLE: [(0, 1, 2)], G.SQUARE: [(0, 1, 2, 3)],
    G.TETRAHEDRON: [(1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1)],
    G.CUBE: [(3, 2, 1, 0), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)],
    G.PRISM: [(0, 2, 1), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)],
    G.PYRAMID: [(3, 2, 1, 0), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)]}
#: Each 3D geometry as tetrahedra.
_TETS = {
    G.TETRAHEDRON: [(0, 1, 2, 3)],
    G.CUBE: [(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)],
    G.PRISM: [(0, 1, 2, 5), (0, 4, 1, 5), (0, 3, 4, 5)],
    G.PYRAMID: [(0, 1, 2, 4), (0, 2, 3, 4)]}


@dataclass
class Patches:
    """Triangles and the polynomial of the field on each."""

    #: The corners (n, 3, 6): positions, then the reference coordinates in the polynomial's domain.
    corners: np.ndarray
    #: The polynomial, the element and the MFEM face (-1: none) of each triangle.
    patch: np.ndarray
    element: np.ndarray
    face: np.ndarray
    #: The polynomials (m, i, j, k, component): coefficients of P_i(2r - 1) P_j(2s - 1) P_k(2t - 1).
    coefficients: np.ndarray
    #: Pyramids: r and s divided by 1 - t (their rational shapes are polynomials of those).
    collapsed: bool = False

    def values(self, triangles: np.ndarray, reference: np.ndarray) -> np.ndarray:
        """The value (a vector's magnitude) on some triangles at reference coordinates (n, 3)."""
        return _size(_evaluate(self.coefficients, self.patch[triangles], reference, self.collapsed))

    def clipped(self, phi: np.ndarray) -> Patches:
        """The part where phi (triangle, corner) <= 0."""
        corners, origin = clip(self.corners, phi)
        return Patches(corners, self.patch[origin], self.element[origin], self.face[origin], self.coefficients,
                       self.collapsed)


class Tessellation:
    """The drawing of a mesh colored by a grid function (None: the element attributes)."""

    def __init__(self, mesh: Any, field: Any = None, component: int | None = None, refinement: int | None = None
                 ) -> None:
        """Read the topology of a mesh.

        Args:
            mesh: The MFEM mesh (2D or 3D).
            field: A grid function on it, of any space; edge and face elements: their vector values, projected on
                the polynomials of their order (exact for elements with parallel faces).
            component: The component of a vector field; None: its magnitude.
            refinement: The parts of each element edge for the geometry; None: one for straight elements, by the order
                of the mesh for curved ones.
        """
        self.mesh, self.dim, self.sdim = mesh, mesh.Dimension(), mesh.SpaceDimension()
        self.component = component
        vertices = CSR.of_table(mesh.GetVertexToElementTable())
        sizes = np.bincount(vertices.indices, minlength=mesh.GetNE())
        #: The elements of each geometry, and the vertices of each in MFEM's order.
        self.elements: dict[int, np.ndarray] = {}
        self.corners: dict[int, np.ndarray] = {}
        for n, g in _OF_SIZE[self.dim].items():
            if not (sizes == n).any():
                continue
            v, a = mfem.intArray(), mfem.intArray()
            mesh.GetElementData(g, v, a)
            self.elements[g] = np.flatnonzero(sizes == n)
            self.corners[g] = CSR._ints(v.GetData(), v.Size()).reshape(-1, n)
        self.vertices = _positions(mesh, "vertices")   # (a curved mesh: from its nodes)
        self.attributes = np.asarray(mesh.GetAttributeArray(), dtype=np.int64).reshape(-1)
        nodes = mesh.GetNodes()
        self._linear = mfem.H1_FECollection(1, self.dim)
        self._nodes = None if nodes is None else self._read(nodes)
        self._field = None if field is None else self._read(self._polynomial(field))
        #: The degrees of the geometry and of the field.
        self.order = 1 if self._nodes is None else self._nodes[0].GetMaxElementOrder()
        self.degree = 0 if self._field is None else self._field[0].GetMaxElementOrder()
        #: The positions (element, vertex, 3) of the vertices of each element: by the element's own nodes in a periodic
        #: mesh, whose identified vertices have the position of one side.
        self._periodic = self._nodes is not None and self._nodes[0].IsDGSpace()
        self.points = {g: np.pad(self.vertices[v], ((0, 0), (0, 0), (0, 3 - self.sdim))) if not self._periodic else
                       self.positions(g, np.arange(len(v)), np.array(_VERTICES[g], dtype=float))
                       for g, v in self.corners.items()}
        #: The centers of the elements.
        self.centers = np.zeros((mesh.GetNE(), 3))
        for g, e in self.elements.items():
            self.centers[e] = self.points[g].mean(axis=1)
        self._auto = refinement is None
        self.refinement = refinement or (2 * self.order if self.order > 1 else 4 if self._skewed() else 1)

    # ---- evaluation --------------------------------------------------------------------------------------------------

    def _polynomial(self, gf: Any) -> Any:
        """The grid function; edge, face and integral-type elements: projected, element by element, on the
        discontinuous space of their order."""
        fes = gf.FESpace()
        if fes.GetNE() != self.mesh.GetNE():
            raise ValueError("the field is not on this mesh (refined since?)")
        fe = fes.GetFE(0)
        if fe.GetRangeType() == mfem.FiniteElement.SCALAR and fe.GetMapType() == mfem.FiniteElement.VALUE:
            return gf
        vector = fe.GetRangeType() != mfem.FiniteElement.SCALAR
        fec = mfem.L2_FECollection(fes.GetMaxElementOrder(), self.dim)
        space = mfem.FiniteElementSpace(self.mesh, fec, self.sdim if vector else 1)
        out = mfem.GridFunction(space)
        out.ProjectCoefficient(mfem.VectorGridFunctionCoefficient(gf) if vector else mfem.GridFunctionCoefficient(gf))
        out._kept = (fec, space)
        return out

    @staticmethod
    def _read(gf: Any) -> tuple[Any, CSR, np.ndarray, Any]:
        """The space, the DOFs of each element, the values (DOF, component), the kept grid function."""
        fes = gf.FESpace()
        n, vdim = fes.GetNDofs(), fes.GetVDim()
        u = np.asarray(gf.GetDataArray())
        u = u.reshape(vdim, n).T if fes.GetOrdering() == mfem.Ordering.byNODES else u.reshape(n, vdim)
        return fes, CSR.of_table(fes.GetElementToDofTable()), u, gf

    @staticmethod
    def _shapes(fe: Any, points: np.ndarray) -> np.ndarray:
        """MFEM's shape functions at reference points: (point, DOF)."""
        shape, ip = mfem.Vector(fe.GetDof()), mfem.IntegrationPoint()
        N = np.empty((len(points), fe.GetDof()))
        for k, p in enumerate(points.tolist()):
            ip.Set3(*p)
            fe.CalcShape(ip, shape)
            N[k] = shape.GetDataArray()
        return N

    def _apply(self, data: tuple, g: int, rows: np.ndarray, points: np.ndarray, matrix: Any = None) -> np.ndarray:
        """A grid function (element, point, component) at reference points of elements ``elements[g][rows]``, the
        points combined by a matrix (modes, point)."""
        fes, dofs, u, _ = data
        e = self.elements[g][rows]
        N = self._shapes(fes.GetFE(int(e[0])), points)
        return np.matmul(N if matrix is None else matrix @ N, u[dofs.indices[dofs.indptr[e][:, None]
                                                                             + np.arange(N.shape[1])]])

    def positions(self, g: int, rows: np.ndarray, points: np.ndarray, matrix: Any = None) -> np.ndarray:
        """The positions (element, point, 3) at reference points of elements ``elements[g][rows]``."""
        if self._nodes is None:   # (straight elements: MFEM's order-1 shapes of the vertices)
            N = self._shapes(self._linear.FiniteElementForGeometry(g), points)
            x = np.matmul(N if matrix is None else matrix @ N, self.vertices[self.corners[g][rows]])
        else:
            x = self._apply(self._nodes, g, rows, points, matrix)
        return x if self.sdim == 3 else np.pad(x, ((0, 0), (0, 0), (0, 3 - self.sdim)))

    def values(self, g: int, rows: np.ndarray, points: np.ndarray, matrix: Any = None) -> np.ndarray:
        """The field (element, point, component; the component chosen alone), or the attributes."""
        if self._field is None:
            ones = np.ones((len(points), 1)) if matrix is None else matrix @ np.ones((len(points), 1))
            return self.attributes[self.elements[g][rows]][:, None, None] * ones[None]
        v = self._apply(self._field, g, rows, points, matrix)
        return v if self.component is None or v.shape[2] == 1 else v[..., self.component, None]

    def probe(self, element: int, reference: np.ndarray) -> np.ndarray:
        """The components of the field at a reference point of an element."""
        g = next(g for g, e in self.elements.items() if element in e)
        rows = np.flatnonzero(self.elements[g] == element)
        return self._apply(self._field, g, rows, np.asarray(reference, dtype=float)[None])[0, 0]

    def _skewed(self) -> bool:
        """Whether some faces of straight elements are not parallelograms (their map is not linear)."""
        for g, v in self.corners.items():
            for f in _FACES[g]:
                if len(f) == 4:
                    a, b, c, d = (self.vertices[v[:, i]] for i in f)
                    if np.abs(a + c - b - d).max(initial=0.0) > 1e-6 * np.ptp(self.vertices):
                        return True
        return False

    # ---- the faces ---------------------------------------------------------------------------------------------------

    def _faces(self) -> CSR:
        """MFEM's face of each local face of each element (2D: the edges)."""
        return CSR.of_table(self.mesh.ElementToFaceTable() if self.dim == 3 else self.mesh.ElementToEdgeTable())

    def surface(self, shown: np.ndarray) -> tuple[Patches, np.ndarray]:
        """The surface of some elements (a mask) - the faces of exactly one of them; 2D: the elements - and the
        segments (n, 2, 3) of the element edges on it."""
        if self.dim == 2:
            return self._tessellate(lambda g, k: shown[self.elements[g]], None)
        faces = self._faces()
        outer = np.bincount(faces.entries(shown), minlength=self.mesh.GetNumFaces()) == 1
        if self._periodic:
            outer |= self._apart(faces)
        return self._tessellate(
            lambda g, k: shown[self.elements[g]] & outer[faces.indices[faces.indptr[self.elements[g]] + k]], faces)

    def _apart(self, faces: CSR) -> np.ndarray:
        """The faces identified by a periodicity: interior, with two positions."""
        low = np.full((self.mesh.GetNumFaces(), 3), np.inf)
        high = -low
        for g, e in self.elements.items():
            for k, f in enumerate(_FACES[g]):
                at, x = faces.indices[faces.indptr[e] + k], self.points[g][:, list(f)].mean(axis=1)
                np.minimum.at(low, at, x)
                np.maximum.at(high, at, x)
        return (high - low).max(axis=1) > 1e-6 * np.ptp(self.centers, axis=0).max()

    def boundary(self, shown: np.ndarray) -> tuple[Patches, np.ndarray]:
        """Some boundary elements (a mask) and their segments (2D: the edges' segments alone)."""
        of_face = self.of_face()
        faces, wanted = self._faces(), np.zeros(len(of_face), dtype=bool)
        has = of_face >= 0
        wanted[has] = shown[of_face[has]]
        first = np.zeros(len(faces.indices), dtype=bool)   # (an interior face: from one of its elements)
        first[np.unique(faces.indices, return_index=True)[1]] = True
        take = wanted[faces.indices] & first
        if self.dim == 3:
            return self._tessellate(lambda g, k: take[faces.indptr[self.elements[g]] + k], faces)
        r, segments = self.refinement, [np.zeros((0, 2, 3))]
        t = (np.arange(r + 1) / r)[:, None]
        for g, e in self.elements.items():
            v = np.array(_VERTICES[g], dtype=float)
            for k in range(len(v)):
                rows = np.flatnonzero(take[faces.indptr[e] + k])
                if len(rows):
                    x = self.positions(g, rows, (1 - t) * v[k] + t * v[(k + 1) % len(v)])
                    segments.append(np.stack([x[:, :-1], x[:, 1:]], axis=2).reshape(-1, 2, 3))
        return self._tessellate(lambda g, k: np.zeros(len(self.elements[g]), dtype=bool), None)[0], \
            np.concatenate(segments)

    def of_face(self) -> np.ndarray:
        """The boundary element of each MFEM face (-1: none)."""
        return np.asarray(self.mesh.GetFaceToBdrElMap().ToList(), dtype=np.int64)

    def _tessellate(self, chosen: Any, faces: CSR | None) -> tuple[Patches, np.ndarray]:
        """The local faces ``chosen(geometry, local face)`` (a mask of the geometry's elements): a patch per face."""
        picks = [(g, k, np.flatnonzero(chosen(g, k))) for g in self.elements for k in range(len(_FACES[g]))]
        total = sum(len(rows) for _, _, rows in picks)
        while self._auto and self.refinement > 1 and 2 * total * self.refinement ** 2 > 2_000_000:
            self.refinement -= 1   # (a large curved mesh: fewer parts, about two million triangles)
        n = self.degree + 1
        components = 1 if self._field is None or self.component is not None else self._field[2].shape[1]
        X, P, E, F = [np.zeros((0, 3, 6))], [np.zeros(0, int)], [np.zeros(0, int)], [np.zeros(0, int)]
        S, C, first = [np.zeros((0, 2, 3))], [np.zeros((0, n, n, 1, components))], 0
        for g, k, rows in picks:
            if not len(rows):
                continue
            corners = np.array(_VERTICES[g], dtype=float)[list(_FACES[g][k])]
            at, triangles, border = _lattice(len(corners), self.refinement)
            x = self.positions(g, rows, _on_face(corners, at))
            r = np.broadcast_to(np.pad(at, ((0, 0), (0, 1))), (len(rows), len(at), 3))
            X.append(np.concatenate([x, r], axis=2)[:, triangles].reshape(-1, 3, 6))
            S.append(x[:, border].reshape(-1, 2, 3))
            points, modes = _modes(G.TRIANGLE if len(corners) == 3 else G.SQUARE, n - 1)
            C.append(self.values(g, rows, _on_face(corners, points), modes).reshape(-1, n, n, 1, components))
            e = self.elements[g][rows]
            P.append(np.repeat(first + np.arange(len(rows)), len(triangles)))
            E.append(np.repeat(e, len(triangles)))
            F.append(np.repeat(e * 0 - 1 if faces is None else faces.indices[faces.indptr[e] + k], len(triangles)))
            first += len(rows)
        return Patches(*(np.concatenate(a) for a in (X, P, E, F, C))), np.concatenate(S)

    # ---- inside the elements -----------------------------------------------------------------------------------------

    def section(self, shown: np.ndarray, plane: Any) -> list[Patches]:
        """The section of some 3D elements by a plane (point, normal), a set of patches per geometry; a plane on faces
        of the mesh: the elements opposite to the normal."""
        parts = 1 if self.refinement == 1 else self.refinement
        return self._level(shown & self.crossed(plane), lambda x, v: -side(plane, x), parts)

    def isosurface(self, shown: np.ndarray, value: float) -> list[Patches]:
        """The surface where the value (a vector's magnitude) is ``value``, inside some 3D elements."""
        return self._level(shown, lambda x, v: _size(v) - value, max(self.refinement, 2 * self.degree))

    def _level(self, shown: np.ndarray, level: Any, parts: int) -> list[Patches]:
        """The surface level(positions, values) = 0: found on the edges of tetrahedra, parts of the elements, where the
        polynomials have the root."""
        out, n, m = [], self.degree + 1, self.order + 1
        for g, e in self.elements.items() if self.dim == 3 else ():
            tets = np.array(_VERTICES[g], dtype=float)[np.array(_TETS[g])]
            for _ in range(int(np.ceil(np.log2(parts)))):
                tets = _halved(tets)
            points, inverse = np.unique(tets.reshape(-1, 3).round(12), axis=0, return_inverse=True)
            inverse, collapsed = inverse.reshape(-1, 4), g == G.PYRAMID
            at_x, modes_x = _modes(g, m - 1)
            at_v, modes_v = _modes(g, n - 1)
            X, P, E, C, first = [], [], [], [], 0
            rows = np.flatnonzero(shown[e])
            step = max(1, 4_000_000 // len(points))   # (a large mesh by parts: bounded memory)
            for part in (rows[i:i + step] for i in range(0, len(rows), step)):
                phi = level(self.positions(g, part, points), self.values(g, part, points))
                crossed = (phi.min(axis=1) <= 0) & (phi.max(axis=1) > 0)
                if not crossed.any():
                    continue
                part, phi = part[crossed], phi[crossed]
                cx = self.positions(g, part, at_x, modes_x).reshape(len(part), m, m, m, 3)
                cv = self.values(g, part, at_v, modes_v).reshape(len(part), n, n, n, -1)

                def exact(row: np.ndarray, r: np.ndarray, cx: Any = cx, cv: Any = cv) -> np.ndarray:
                    return level(_evaluate(cx, row, r, collapsed), _evaluate(cv, row, r, collapsed))   # noqa: B023

                r, origin = _cut_tetrahedra(np.broadcast_to(points[inverse], (len(part), *inverse.shape, 3))
                                           .reshape(-1, 4, 3), phi[:, inverse].reshape(-1, 4),
                                           lambda tet, r: exact(tet // len(inverse), r))   # noqa: B023
                row = origin // len(inverse)
                x = _evaluate(cx, np.repeat(row, 3), r.reshape(-1, 3), collapsed).reshape(-1, 3, 3)
                X.append(np.concatenate([x, r], axis=2))
                P.append(first + row)
                E.append(e[part[row]])
                C.append(cv)
                first += len(part)
            if X:
                element = np.concatenate(E)
                out.append(Patches(np.concatenate(X), np.concatenate(P), element, np.full(len(element), -1),
                                   np.concatenate(C), collapsed))
        return out

    def crossed(self, plane: Any) -> np.ndarray:
        """Mask of the elements a plane (point, normal) may cross: by their vertices, with a margin for curved ones."""
        mask = np.zeros(self.mesh.GetNE(), dtype=bool)
        for g, e in self.elements.items():
            x = side(plane, self.points[g])
            low, high = x.min(axis=1), x.max(axis=1)
            margin = 1e-9 if self._nodes is None else 0.3 * (high - low)
            mask[e] = (low - margin <= 0) & (high + margin >= 0)
        return mask

    def edges_on(self, plane: Any, shown: np.ndarray) -> np.ndarray:
        """The segments of the plane's section of the elements' faces: the mesh on the section."""
        near = shown & self.crossed(plane)
        x = self._tessellate(lambda g, k: near[self.elements[g]], self._faces())[0].corners[..., :3]
        return _cut_triangles(x, side(plane, x))

    def vectors(self, shown: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
        """Positions and vector values at the centers of at most ``count`` of the elements, evenly taken."""
        X, V = [np.zeros((0, 3))], [np.zeros((0, 3))]
        if self._field is not None and self._field[2].shape[1] > 1:
            chosen = np.flatnonzero(shown)
            take = np.zeros(len(shown), dtype=bool)
            take[chosen[:: max(1, -(-len(chosen) // count))]] = True
            for g, e in self.elements.items():
                rows = np.flatnonzero(take[e])
                if len(rows):
                    center = np.mean(np.array(_VERTICES[g], dtype=float), axis=0, keepdims=True)
                    X.append(self.positions(g, rows, center)[:, 0])
                    v = self._apply(self._field, g, rows, center)[:, 0]
                    V.append(np.pad(v, ((0, 0), (0, 3 - v.shape[1]))))
        return np.concatenate(X), np.concatenate(V)


# ---- polynomials -----------------------------------------------------------------------------------------------------

def _size(values: np.ndarray) -> np.ndarray:
    """A scalar, or the magnitude of a vector (the last axis)."""
    return values[..., 0] if values.shape[-1] == 1 else np.linalg.norm(values, axis=-1)


def _legendre(x: np.ndarray, degree: int) -> np.ndarray:
    """P_0 .. P_degree at 2 x - 1: (point, degree + 1)."""
    return np.polynomial.legendre.legvander(2.0 * x - 1.0, degree)


def _collapse(r: np.ndarray) -> np.ndarray:
    """The coordinates in which the pyramid's shapes are polynomials: (r / (1 - t), s / (1 - t), t)."""
    h = np.maximum(1.0 - r[:, 2:], 1e-12)
    return np.concatenate([r[:, :2] / h, r[:, 2:]], axis=1)


def _modes(g: int, degree: int) -> tuple[np.ndarray, np.ndarray]:
    """Reference points of a geometry, and the matrix (mode, point) from a polynomial's values there to its Legendre
    coefficients, n = degree + 1 per direction (simplices: total degree, the others zero)."""
    n, dim = degree + 1, 2 if g in (G.TRIANGLE, G.SQUARE) else 3
    rule = mfem.IntRules.Get(g, 2 * n + 2)
    points = np.array([[p.x, p.y, p.z if dim == 3 else 0.0] for p in map(rule.IntPoint, range(rule.GetNPoints()))])
    r = _collapse(points) if g == G.PYRAMID else points
    i, j, k = (a.ravel() for a in np.meshgrid(np.arange(n), np.arange(n), np.arange(n if dim == 3 else 1),
                                              indexing="ij"))
    V = _legendre(r[:, 0], degree)[:, i] * _legendre(r[:, 1], degree)[:, j] * _legendre(r[:, 2], degree)[:, k]
    used = {G.TRIANGLE: i + j <= degree, G.PRISM: i + j <= degree, G.TETRAHEDRON: i + j + k <= degree
            }.get(g, i >= 0)
    matrix = np.zeros((len(i), len(points)))
    matrix[used] = np.linalg.pinv(V[:, used])
    return points, matrix


def _evaluate(coefficients: np.ndarray, patch: np.ndarray, r: np.ndarray, collapsed: bool = False) -> np.ndarray:
    """Polynomials (m, i, j, k, component) at a reference point each: (point, component)."""
    r = _collapse(r) if collapsed else r
    out = np.empty((len(r), coefficients.shape[4]))
    for a in range(0, len(r), 200_000):
        s = slice(a, a + 200_000)
        i, j, k = (_legendre(r[s, d], coefficients.shape[1 + d] - 1) for d in range(3))
        c = np.einsum("nijkc,nk->nijc", coefficients[patch[s]], k)
        out[s] = np.einsum("nic,ni->nc", np.einsum("nijc,nj->nic", c, j), i)
    return out


def _on_face(corners: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Points (s, t) of a reference face as points of the element."""
    return corners[0] + at[:, :1] * (corners[1] - corners[0]) + at[:, 1:2] * (corners[-1] - corners[0])


# ---- triangles, tetrahedra and planes as arrays ----------------------------------------------------------------------

def _lattice(n: int, r: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A triangle (n = 3) or a quadrilateral (n = 4) in r parts per edge: its points (s, t), the triangles, the segments
    of its border."""
    if n == 4:
        i, j = (a.ravel() for a in np.meshgrid(np.arange(r + 1), np.arange(r + 1)))
        a = np.flatnonzero((i < r) & (j < r))
        triangles = np.concatenate([np.stack([a, a + 1, a + r + 2], 1), np.stack([a, a + r + 2, a + r + 1], 1)])
        k = np.arange(r)
        sides = [k, k * (r + 1) + r, r * (r + 1) + k, k * (r + 1)]
        border = np.concatenate([np.stack([s, s + d], 1) for s, d in zip(sides, (1, r + 1, 1, r + 1), strict=True)])
        return np.stack([i, j], axis=1) / r, triangles, border
    j, i = (a.ravel() for a in np.meshgrid(np.arange(r + 1), np.arange(r + 1), indexing="ij"))
    inside = i + j <= r
    i, j = i[inside], j[inside]
    place = np.full((r + 2, r + 2), -1)
    place[i, j] = np.arange(len(i))
    up, down = i + j < r, i + j < r - 1
    triangles = np.concatenate([
        np.stack([place[i[up], j[up]], place[i[up] + 1, j[up]], place[i[up], j[up] + 1]], 1),
        np.stack([place[i[down] + 1, j[down]], place[i[down] + 1, j[down] + 1], place[i[down], j[down] + 1]], 1)])
    k = np.arange(r)
    border = np.concatenate([np.stack([place[k, 0], place[k + 1, 0]], 1), np.stack([place[0, k], place[0, k + 1]], 1),
                             np.stack([place[r - k, k], place[r - k - 1, k + 1]], 1)])
    return np.stack([i, j], axis=1) / r, triangles, border


def _halved(tets: np.ndarray) -> np.ndarray:
    """Each tetrahedron (n, 4, 3) as eight."""
    a, b, c, d = (tets[:, i] for i in range(4))
    ab, ac, ad, bc, bd, cd = (a + b) / 2, (a + c) / 2, (a + d) / 2, (b + c) / 2, (b + d) / 2, (c + d) / 2
    parts = [(a, ab, ac, ad), (ab, b, bc, bd), (ac, bc, c, cd), (ad, bd, cd, d),
             (ab, ac, ad, bd), (ab, bc, ac, bd), (ac, cd, ad, bd), (ac, bc, cd, bd)]
    return np.concatenate([np.stack(p, axis=1) for p in parts])


def side(plane: Any, points: np.ndarray) -> np.ndarray:
    """The signed distance of points (..., space dimension) to a plane (point, normal)."""
    n = np.asarray(plane[1], dtype=float)
    dim = points.shape[-1]
    return (points - np.asarray(plane[0], dtype=float)[:dim]) @ (n / np.linalg.norm(n))[:dim]


def _between(x: np.ndarray, phi: np.ndarray, rows: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """The point phi = 0 on the edge (i, j) of some simplices."""
    a, b = phi[rows, i], phi[rows, j]
    t = (a / (a - b))[:, None]
    return (1 - t) * x[rows, i] + t * x[rows, j]


def _cut_tetrahedra(x: np.ndarray, phi: np.ndarray, exact: Any) -> tuple[np.ndarray, np.ndarray]:
    """The triangles of phi = 0 in tetrahedra (n, 4, 3), phi given at the corners and by ``exact(tetrahedron, point)``:
    the root on each crossed edge (false position, Illinois), and the tetrahedron of each triangle."""
    order = np.argsort(phi <= 0, axis=1, kind="stable")   # (the positive corners first)
    positive = (phi > 0).sum(axis=1)

    def root(rows: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
        a, b, fa, fb = x[rows, i], x[rows, j], phi[rows, i].copy(), phi[rows, j].copy()
        ta, tb, last = np.zeros(len(rows)), np.ones(len(rows)), np.zeros(len(rows))
        scale = np.abs(fa) + np.abs(fb)
        for _ in range(25):
            t = ta + (tb - ta) * fa / (fa - fb)
            p = a + t[:, None] * (b - a)
            f = exact(rows, p)
            if not len(f) or (np.abs(f) <= 1e-10 * scale).all():
                break
            up, again = f > 0, np.sign(f) == last   # (the same end moved twice: the other's value halved)
            fa, fb = np.where(up, f, np.where(again, 0.5 * fa, fa)), np.where(up, np.where(again, 0.5 * fb, fb), f)
            last = np.sign(f)
            ta, tb = np.where(up, t, ta), np.where(up, tb, t)
        return p

    T, E = [np.zeros((0, 3, 3))], [np.zeros(0, np.int64)]
    for count, edges in ((1, [(0, 1), (0, 2), (0, 3)]), (3, [(0, 3), (1, 3), (2, 3)]),
                         (2, [(0, 2), (0, 3), (1, 3), (1, 2)])):
        rows = np.flatnonzero(positive == count)
        if not len(rows):
            continue
        p = [root(rows, order[rows, i], order[rows, j]) for i, j in edges]
        for tri in ((0, 1, 2), (0, 2, 3))[: len(p) - 2]:
            T.append(np.stack([p[k] for k in tri], axis=1))
            E.append(rows)
    return np.concatenate(T), np.concatenate(E)


def _cut_triangles(x: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """The segments of phi = 0 in triangles with linear phi."""
    order = np.argsort(phi <= 0, axis=1, kind="stable")
    positive, S = (phi > 0).sum(axis=1), []
    for count, edges in ((1, [(0, 1), (0, 2)]), (2, [(0, 2), (1, 2)])):
        rows = np.flatnonzero(positive == count)
        S.append(np.stack([_between(x, phi, rows, order[rows, i], order[rows, j]) for i, j in edges], axis=1))
    return np.concatenate(S)


def clip(x: np.ndarray, phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The part phi <= 0 of segments (n, 2, k) or triangles (n, 3, k) with linear phi, and the origin of each."""
    n = x.shape[1]
    order = np.argsort(phi > 0, axis=1, kind="stable")   # (the corners kept first)
    if n == 3:   # (the orientation of the triangle kept: a rotation of its corners)
        kept = (phi <= 0).sum(axis=1)
        odd = np.where(kept == 1, np.argmax(phi <= 0, axis=1), np.argmax(phi > 0, axis=1) + 1) % 3
        order = (odd[:, None] + np.arange(3)) % 3
    kept = (phi <= 0).sum(axis=1)
    whole, one = np.flatnonzero(kept == n), np.flatnonzero(kept == 1)
    a = order[one]
    out, origin = [x[whole]], [whole]
    corners = [x[one, a[:, 0]]] + [_between(x, phi, one, a[:, 0], a[:, k]) for k in range(1, n)]
    out.append(np.stack(corners, axis=1))
    origin.append(one)
    if n == 3:
        two = np.flatnonzero(kept == 2)
        a = order[two]
        p, q = _between(x, phi, two, a[:, 1], a[:, 2]), _between(x, phi, two, a[:, 0], a[:, 2])
        out += [np.stack([x[two, a[:, 0]], x[two, a[:, 1]], p], axis=1), np.stack([x[two, a[:, 0]], p, q], axis=1)]
        origin += [two, two]
    return np.concatenate(out), np.concatenate(origin)


def first_hit(triangles: np.ndarray, origin: np.ndarray, direction: np.ndarray) -> tuple[int, np.ndarray] | None:
    """The triangle first met by a ray and the corners' columns there; None if none is."""
    a = triangles[:, 0, :3]
    e1, e2 = triangles[:, 1, :3] - a, triangles[:, 2, :3] - a
    h = np.cross(direction, e2)
    det = np.einsum("ij,ij->i", e1, h)
    f = np.divide(1.0, det, out=np.zeros_like(det), where=det != 0)
    s = origin - a
    u = f * np.einsum("ij,ij->i", s, h)
    q = np.cross(s, e1)
    v, t = f * (q @ direction), f * np.einsum("ij,ij->i", e2, q)
    t[(det == 0) | (u < -1e-9) | (v < -1e-9) | (u + v > 1 + 1e-9) | (t <= 0)] = np.inf
    if not len(t) or not np.isfinite(t.min()):
        return None
    i = int(np.argmin(t))
    return i, (1 - u[i] - v[i]) * triangles[i, 0] + u[i] * triangles[i, 1] + v[i] * triangles[i, 2]
