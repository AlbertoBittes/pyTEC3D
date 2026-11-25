"""The format converter (pytec3d.convert): VTU -> the MFEM model files (materials, components), and the linear
corner-node grid of an ANSYS mesh."""

import numpy as np
import pytest

pv = pytest.importorskip("pyvista")
pytest.importorskip("mfem.par")
from pytec3d import convert  # noqa: E402
from pytec3d._storage import ModelFiles  # noqa: E402


def _box():
    x, y, z = np.meshgrid(np.arange(4.0), np.arange(3.0), np.arange(2.0), indexing="ij")
    grid = pv.StructuredGrid(x, y, z).cast_to_unstructured_grid()
    grid.cell_data["material"] = np.array([1, 1, 2, 2, 3, 3], dtype=np.int32)
    grid.cell_data["COIL"] = np.where(grid.cell_data["material"] == 2, 1, -1).astype(np.int32)
    grid.point_data["BOTTOM"] = np.where(grid.points[:, 2] < 0.5, 1, -1).astype(np.int32)
    grid.cell_data.active_scalars_name = "material"
    return grid


def test_vtu_to_mfem(tmp_path):
    grid = _box()
    grid.save(str(tmp_path / "box.vtu"), binary=True, compression=None)
    root = convert.MeshConverter.to_mfem(tmp_path / "box.vtu")
    stored = ModelFiles.read(root)
    attributes = np.asarray(stored.mesh.GetAttributeArray()).reshape(-1)
    assert np.array_equal(attributes, grid.cell_data["material"])             # attribute = material
    coil = np.asarray(stored.arrays[("elem", "COIL")].GetDataArray())
    assert np.array_equal(coil, grid.cell_data["COIL"])
    bottom = np.asarray(stored.arrays[("node", "BOTTOM")].GetDataArray())     # VTK point i = MFEM vertex i
    assert np.array_equal(bottom, grid.point_data["BOTTOM"]) and stored.data == {}


def test_linear_corner_grid():
    """Quadratic cells by their corners (the corners come first in VTK's order); unused points dropped."""
    linear = _box()
    pts, cells = np.asarray(linear.points), np.asarray(linear.cells).reshape(-1, 9)[:, 1:]
    mids = np.vstack([pts.mean(0) + k for k in range(12 * len(cells))])
    conn = [np.r_[c, len(pts) + 12 * i + np.arange(12)] for i, c in enumerate(cells)]
    hex20 = pv.UnstructuredGrid(np.concatenate([[20, *c] for c in conn]), np.full(len(cells), 25, np.uint8),
                                np.vstack([pts, mids]))
    out, used = convert.MeshConverter.linear_grid(hex20)
    assert out.celltypes.tolist() == [12] * len(cells) and out.n_points == len(pts)
    assert np.allclose(out.points, pts) and np.array_equal(used, np.arange(len(pts)))
