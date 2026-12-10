"""The mesh converter (pytec3d.convert): VTU -> an MFEM mesh (attribute = the VTU material), the linear corner grid of
quadratic cells."""

import numpy as np
import pytest

from pytec3d import Model
from pytec3d.convert import MeshConverter

pv = pytest.importorskip("pyvista")


def box():
    x, y, z = np.meshgrid(np.arange(4.0), np.arange(3.0), np.arange(2.0), indexing="ij")
    grid = pv.StructuredGrid(x, y, z).cast_to_unstructured_grid()
    grid.cell_data["material"] = np.array([1, 1, 2, 2, 3, 3], dtype=np.int32)
    grid.cell_data.active_scalars_name = "material"
    return grid


def test_vtu_to_mfem(tmp_path):
    grid = box()
    grid.save(str(tmp_path / "box.vtu"), binary=True, compression=None)
    path = MeshConverter.to_mfem(tmp_path / "box.vtu")
    assert path == tmp_path / "box.mesh"
    model = Model.read(path)
    assert model.mesh.GetNE() == 6
    assert np.array_equal(model.select().attributes, grid.cell_data["material"])   # (attribute = material)


def test_linear_corner_grid():
    """Quadratic cells by their corners (the corners come first in VTK's order); unused points dropped."""
    linear = box()
    pts, cells = np.asarray(linear.points), np.asarray(linear.cells).reshape(-1, 9)[:, 1:]
    mids = np.vstack([pts.mean(0) + k for k in range(12 * len(cells))])
    conn = [np.r_[c, len(pts) + 12 * i + np.arange(12)] for i, c in enumerate(cells)]
    hex20 = pv.UnstructuredGrid(np.concatenate([[20, *c] for c in conn]), np.full(len(cells), 25, np.uint8),
                                np.vstack([pts, mids]))
    out, used = MeshConverter.linear_grid(hex20)
    assert out.celltypes.tolist() == [12] * len(cells) and out.n_points == len(pts)
    assert np.allclose(out.points, pts) and np.array_equal(used, np.arange(len(pts)))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
