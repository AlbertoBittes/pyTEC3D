"""The VTK grids of a model shown in ParaView (pytec3d.gui.grids, VTK only): the cells of every geometry as MFEM's own
VTU output has them, the attributes, the attribute sets, the selections and the element arrays."""

import numpy as np
import pytest

from pytec3d import selection as sel
from pytec3d._mfem import mfem
from pytec3d.model import Model

pytest.importorskip("vtkmodules")
from vtkmodules.util.numpy_support import vtk_to_numpy  # noqa: E402
from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader  # noqa: E402

from pytec3d.gui import grids  # noqa: E402

AIR = {"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0}}}


def _mesh(name):
    if name in ("TRIANGLE", "QUADRILATERAL"):
        return mfem.Mesh.MakeCartesian2D(2, 2, getattr(mfem.Element, name), True, 1.0, 1.0)
    return mfem.Mesh.MakeCartesian3D(2, 2, 2, getattr(mfem.Element, name), 1.0, 1.0, 1.0)


def _corners(grid):
    """The coordinates of each cell's corners in order, shape (cells, corners, 3), and the cell types."""
    points = vtk_to_numpy(grid.GetPoints().GetData())
    cells = grid.GetCells()
    offsets = vtk_to_numpy(cells.GetOffsetsArray())
    connectivity = vtk_to_numpy(cells.GetConnectivityArray())
    return points[connectivity].reshape(len(offsets) - 1, -1, 3), vtk_to_numpy(grid.GetCellTypes())


@pytest.mark.parametrize("name", ["TRIANGLE", "QUADRILATERAL", "TETRAHEDRON", "WEDGE", "HEXAHEDRON", "PYRAMID"])
def test_cells_as_mfem_writes_them(name, tmp_path):
    """The cells' corners and types equal those of MFEM's PrintVTU (the reference of the vertex orders)."""
    mesh = _mesh(name)
    stem = str(tmp_path / "mesh")
    mesh.PrintVTU(stem)
    reader = vtkXMLUnstructuredGridReader()
    reader.SetFileName(stem + ".vtu")
    reader.Update()
    expected, expected_types = _corners(reader.GetOutput())
    elements, boundary = grids(Model(mesh, AIR))
    corners, types = _corners(elements)
    assert np.array_equal(types, expected_types)
    assert np.allclose(corners, expected)
    assert boundary.GetNumberOfCells() == mesh.GetNBE()


def test_cell_and_point_data():
    """material / attribute, the sets (1 on their members), the selections of the three locations, the arrays."""
    mesh = mfem.Mesh.MakeCartesian3D(2, 1, 1, mfem.Element.HEXAHEDRON, 1.0, 1.0, 1.0)
    model = Model(mesh, AIR, materials=np.array([1, 2]))
    model.add_array("w", np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), ncomp=3)
    sel.set_attribute_set(model, "coil", [2])
    sel.set_attribute_set(model, "ends", [1, 2], location="boundary")   # (MakeCartesian3D: bottom 1, ..., x = 1: 3)
    sel.select_attribute(model, 2)
    sel.select_attribute(model, 3, location="boundary")
    sel.select_where(model, lambda p: p[:, 0] < 1e-9, location="vertex")
    elements, boundary = grids(model)

    def cell(grid, name):
        return vtk_to_numpy(grid.GetCellData().GetArray(name))

    assert np.array_equal(cell(elements, "material"), [1, 2])
    assert np.array_equal(cell(elements, "set coil"), [0, 1])
    assert np.array_equal(cell(elements, "selected"), [0, 1])
    assert np.array_equal(cell(elements, "w"), [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    attributes = np.asarray(mesh.GetBdrAttributeArray())
    assert np.array_equal(cell(boundary, "attribute"), attributes)
    assert np.array_equal(cell(boundary, "set ends"), np.isin(attributes, [1, 2]))
    assert np.array_equal(cell(boundary, "selected"), attributes == 3)
    x = vtk_to_numpy(elements.GetPoints().GetData())[:, 0]
    for grid in (elements, boundary):
        assert np.array_equal(vtk_to_numpy(grid.GetPointData().GetArray("selected")), x < 1e-9)
