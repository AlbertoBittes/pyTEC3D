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
    VTK_TRIQUADRATIC_HEXAHEDRON,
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


def _block(shape, corners, edges, size):
    """Points on a lattice of 2 n + 1 per direction, and the connectivity of the cells from lattice offsets."""
    lattice = [2 * n + 1 for n in shape]
    axes = [np.linspace(-size, size, m) for m in lattice]
    mesh = np.meshgrid(*axes, indexing="ij")
    xyz = np.zeros((mesh[0].size, 3))
    for k, values in enumerate(mesh):
        xyz[:, k] = values.ravel()
    offsets = np.array(corners + edges)
    origin = np.stack([m.ravel() for m in np.meshgrid(*[2 * np.arange(n) for n in shape], indexing="ij")], axis=1)
    index = origin[:, np.newaxis, :] + offsets[np.newaxis, :, :]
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


def box(*axes, linear=False):
    """Second-order (``linear``: first-order) quadrilaterals or hexahedra on the product of the corner coordinates of
    each axis."""
    shape = tuple(len(a) - 1 for a in axes)
    if len(shape) == 2:
        edges = [] if linear else [(1, 0), (2, 1), (1, 2), (0, 1)]
        points, cells = _block(shape, [(0, 0), (2, 0), (2, 2), (0, 2)], edges, 1.0)
        cell_type = VTK_QUAD if linear else VTK_QUADRATIC_QUAD
    else:
        corners = [(0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (0, 0, 2), (2, 0, 2), (2, 2, 2), (0, 2, 2)]
        edges = [] if linear else [(1, 0, 0), (2, 1, 0), (1, 2, 0), (0, 1, 0), (1, 0, 2), (2, 1, 2), (1, 2, 2),
                                   (0, 1, 2), (0, 0, 1), (2, 0, 1), (2, 2, 1), (0, 2, 1)]
        points, cells = _block(shape, corners, edges, 1.0)
        cell_type = VTK_HEXAHEDRON if linear else VTK_QUADRATIC_HEXAHEDRON
    for k, (axis, n) in enumerate(zip(axes, shape, strict=True)):
        points[:, k] = np.interp(0.5 * (points[:, k] + 1.0) * n, np.arange(n + 1), axis)
    return grid_of(points, cell_type, cells)
