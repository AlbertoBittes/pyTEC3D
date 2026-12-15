"""Small meshes for the tests."""

import numpy as np
from vtkmodules.util import numpy_support as vtknp
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import (
    VTK_BIQUADRATIC_QUAD,
    VTK_HEXAHEDRON,
    VTK_QUAD,
    VTK_QUADRATIC_HEXAHEDRON,
    VTK_QUADRATIC_QUAD,
    VTK_QUADRATIC_TETRA,
    VTK_QUADRATIC_TRIANGLE,
    VTK_QUADRATIC_WEDGE,
    VTK_TETRA,
    VTK_TRIANGLE,
    VTK_TRIQUADRATIC_HEXAHEDRON,
    VTK_WEDGE,
    vtkCellArray,
    vtkUnstructuredGrid,
)


def grid_of(points, cell_type, cells):
    """An unstructured grid of cells of one type."""
    grid = vtkUnstructuredGrid()
    vtk_points = vtkPoints()
    vtk_points.SetData(vtknp.numpy_to_vtk(np.ascontiguousarray(points, dtype=float), deep=True))
    grid.SetPoints(vtk_points)
    cells = np.asarray(cells, dtype=np.int64)
    array = vtkCellArray()
    array.SetData(
        vtknp.numpy_to_vtkIdTypeArray(np.arange(cells.shape[0] + 1, dtype=np.int64) * cells.shape[1], deep=True),
        vtknp.numpy_to_vtkIdTypeArray(cells.ravel(), deep=True),
    )
    grid.SetCells(cell_type, array)
    return grid


def _block(shape, corners, edges, size=None):
    """Points on a lattice of 2 n + 1 per direction, and the connectivity of the cells from lattice offsets (corners +
    edges: one cell per cube; corners an array (cells, points, dim) and size in place of edges: several)."""
    offsets = np.array(corners + edges)[np.newaxis] if size is not None else np.asarray(corners)
    size = edges if size is None else size
    lattice = [2 * n + 1 for n in shape]
    axes = [np.linspace(-size, size, m) for m in lattice]
    mesh = np.meshgrid(*axes, indexing="ij")
    xyz = np.zeros((mesh[0].size, 3))
    for k, values in enumerate(mesh):
        xyz[:, k] = values.ravel()
    origin = np.stack([m.ravel() for m in np.meshgrid(*[2 * np.arange(n) for n in shape], indexing="ij")], axis=1)
    index = (origin[:, np.newaxis, np.newaxis, :] + offsets[np.newaxis]).reshape(-1, offsets.shape[1], len(shape))
    flat = np.ravel_multi_index(tuple(index[..., k] for k in range(len(shape))), lattice)
    used, inverse = np.unique(flat, return_inverse=True)
    return xyz[used], inverse.reshape(flat.shape)


def quad4(n, size=1.0):
    """n x n first-order quadrilaterals on the square |x|, |y| < size."""
    points, cells = _block((n, n), [(0, 0), (2, 0), (2, 2), (0, 2)], [], size)
    return grid_of(points, VTK_QUAD, cells)


def quad8(n, size=1.0):
    """n x n second-order quadrilaterals on the square |x|, |y| < size."""
    points, cells = _block((n, n), [(0, 0), (2, 0), (2, 2), (0, 2)], [(1, 0), (2, 1), (1, 2), (0, 1)], size)
    return grid_of(points, VTK_QUADRATIC_QUAD, cells)


def hex20(n, size=1.0):
    """n x n x n second-order hexahedra on the cube |x|, |y|, |z| < size."""
    corners = [(0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (0, 0, 2), (2, 0, 2), (2, 2, 2), (0, 2, 2)]
    edges = [(1, 0, 0), (2, 1, 0), (1, 2, 0), (0, 1, 0), (1, 0, 2), (2, 1, 2), (1, 2, 2), (0, 1, 2),
             (0, 0, 1), (2, 0, 1), (2, 2, 1), (0, 2, 1)]
    points, cells = _block((n, n, n), corners, edges, size)
    return grid_of(points, VTK_QUADRATIC_HEXAHEDRON, cells)


def quad9(n, size=1.0):
    """n x n full quadratic quadrilaterals (a centre point) on the square |x|, |y| < size."""
    points, cells = _block((n, n), [(0, 0), (2, 0), (2, 2), (0, 2)], [(1, 0), (2, 1), (1, 2), (0, 1), (1, 1)], size)
    return grid_of(points, VTK_BIQUADRATIC_QUAD, cells)


def hex27(n, size=1.0):
    """n x n x n full quadratic hexahedra (face and centre points, VTK's order) on the cube |x|, |y|, |z| < size."""
    corners = [(0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (0, 0, 2), (2, 0, 2), (2, 2, 2), (0, 2, 2)]
    edges = [(1, 0, 0), (2, 1, 0), (1, 2, 0), (0, 1, 0), (1, 0, 2), (2, 1, 2), (1, 2, 2), (0, 1, 2),
             (0, 0, 1), (2, 0, 1), (2, 2, 1), (0, 2, 1),
             (0, 1, 1), (2, 1, 1), (1, 0, 1), (1, 2, 1), (1, 1, 0), (1, 1, 2), (1, 1, 1)]
    points, cells = _block((n, n, n), corners, edges, size)
    return grid_of(points, VTK_TRIQUADRATIC_HEXAHEDRON, cells)


#: Per kind: the VTK types (linear, quadratic), the corners of its cells in a cube of lattice offsets 0 / 2, and the
#: corner pairs of its edges (VTK's order of the midside points).
KINDS = {
    "quad": ((VTK_QUAD, VTK_QUADRATIC_QUAD), [[(0, 0), (2, 0), (2, 2), (0, 2)]], [(0, 1), (1, 2), (2, 3), (3, 0)]),
    "tri": ((VTK_TRIANGLE, VTK_QUADRATIC_TRIANGLE), [[(0, 0), (2, 0), (2, 2)], [(0, 0), (2, 2), (0, 2)]],
            [(0, 1), (1, 2), (2, 0)]),
    "hex": ((VTK_HEXAHEDRON, VTK_QUADRATIC_HEXAHEDRON),
            [[(0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (0, 0, 2), (2, 0, 2), (2, 2, 2), (0, 2, 2)]],
            [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]),
    "tet": ((VTK_TETRA, VTK_QUADRATIC_TETRA),   # (Kuhn's 6 tetrahedra along the diagonal 0 - 6)
            [[(0, 0, 0), a, b, (2, 2, 2)] for a, b in [((2, 0, 0), (2, 2, 0)), ((2, 0, 0), (2, 0, 2)),
                                                       ((0, 2, 0), (2, 2, 0)), ((0, 2, 0), (0, 2, 2)),
                                                       ((0, 0, 2), (2, 0, 2)), ((0, 0, 2), (0, 2, 2))]],
            [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]),
    "wedge": ((VTK_WEDGE, VTK_QUADRATIC_WEDGE),   # (2 per cube, along z)
              [[(0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 0, 2), (2, 0, 2), (2, 2, 2)],
               [(0, 0, 0), (2, 2, 0), (0, 2, 0), (0, 0, 2), (2, 2, 2), (0, 2, 2)]],
              [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)]),
}


def box(*axes, linear=False, kind=None):
    """Second-order (``linear``: first-order) cells on the product of the corner coordinates of each axis: ``kind``
    (KINDS) quadrilaterals or hexahedra by default; each cube split into triangles, tetrahedra or wedges, their
    midside points on the same lattice."""
    shape = tuple(len(a) - 1 for a in axes)
    types, corners, edges = KINDS[kind or ("quad" if len(shape) == 2 else "hex")]
    corners = np.array(corners)
    for c in corners:   # (VTK's orientation: positive volume; a wedge's 0, 1, 2 turned away from 3, 4, 5)
        e = c[1:len(shape) + 1] - c[0]
        if len(c) in (3, 4) and np.linalg.det(e) < 0 or len(c) == 6 and np.dot(np.cross(*e[:2]), c[3] - c[0]) > 0:
            c[[1, 2]] = c[[2, 1]]
            if len(c) == 6:
                c[[4, 5]] = c[[5, 4]]
    offsets = corners if linear else np.concatenate([corners, corners[:, edges].sum(axis=2) // 2], axis=1)
    points, cells = _block(shape, offsets, 1.0)
    for k, (axis, n) in enumerate(zip(axes, shape, strict=True)):
        points[:, k] = np.interp(0.5 * (points[:, k] + 1.0) * n, np.arange(n + 1), axis)
    return grid_of(points, types[0 if linear else 1], cells)
