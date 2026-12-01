"""The model in the ParaView GUI: its MFEM mesh shown live, edited from ParaView's Python shell.

pyTEC3D runs inside ParaView (a ParaView of pyTEC3D's Python and NumPy in the same environment: conda-forge's
``paraview``, with PyMFEM on the path). In the Python shell (View > Python Shell)::

    from pytec3d.gui import *              # show, update, pick, grids + Model, the systems, sel, np
    model = Model.read("coil")
    show(model)                            # the sources "Mesh" (the elements) and "Boundary" (the boundary elements,
                                           # hidden at first)
    sel.select_attribute(model, 2)
    update()                               # the cell data "selected" shows the selection
    pick()                                 # the cells / points selected in the view -> the model's selection

The model's mesh stays the only mesh: at each :func:`update` the sources get new VTK grids made from it (views, never
edited, one copy by NumPy; the ordered vertices of the elements in one native call: _native.element_vertices):

* "Mesh": the elements by their corners (a curved mesh is shown straight), the cell data ``material``, ``selected``
  (the element selection), one ``set <name>`` per attribute set (1 on its elements) and the element arrays;
* "Boundary": the boundary elements, the cell data ``attribute``, ``selected`` and one ``set <name>`` per boundary
  attribute set;
* on both, the point data ``selected``: the vertex selection. The cells are the model's (boundary) elements in order,
  the points its vertices: ParaView's ids are the model's indices.

:func:`pick` reads ParaView's selection (interactive, or Find Data) of either source: cells of "Mesh" select elements,
cells of "Boundary" boundary elements, points vertices - combined with the model's selection by the mode of the
selection functions ("s", "a", "r", "u").

Shown: the local part of the mesh, as a serial ParaView sees it (a model loaded on one rank in the GUI is all of it).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import selection as sel
from ._mfem import mfem
from ._native import Native
from .model import Model
from .selection import Selection
from .system import LinearSystem, NonlinearSystem, System

__all__ = ["LinearSystem", "Model", "NonlinearSystem", "grids", "np", "pick", "sel", "show", "shown", "update"]

#: The names of the sources: the elements, the boundary elements.
SOURCES = ("Mesh", "Boundary")

#: The VTK cell type of each MFEM geometry (POINT, SEGMENT, TRIANGLE, SQUARE, TETRAHEDRON, CUBE, PRISM, PYRAMID).
VTK_TYPES = np.array([1, 3, 5, 9, 10, 12, 13, 14], dtype=np.uint8)

#: The MFEM vertex of each VTK corner, by geometry, where they differ (verified on MFEM's own VTU output).
PERMUTATIONS = {mfem.Geometry.PRISM: np.array([0, 2, 1, 3, 5, 4])}


class _Session:
    """What the ParaView session shows (one per session: this module is imported once)."""

    #: The model or system shown (a system: its current model).
    target: Any = None


def _model(target: Any) -> Model:
    model = target.model if isinstance(target, System) else target
    if not isinstance(model, Model):
        raise TypeError(f"expected a pytec3d Model or System, not {type(target).__name__}")
    return model


# ---- the grids (VTK only: no ParaView needed) ------------------------------------------------------------------------

def grids(target: Any) -> tuple[Any, Any]:
    """The VTK grids of a model's mesh: its elements and its boundary elements (see the module documentation).

    Args:
        target: A Model, or a System (its model).

    Returns:
        (elements, boundary elements): two vtkUnstructuredGrid on the same points.
    """
    from vtkmodules.util.numpy_support import numpy_to_vtk
    from vtkmodules.vtkCommonCore import vtkPoints

    model = _model(target)
    selection = Selection.of(model)
    positions = selection.positions("vertex")
    points = np.zeros((len(positions), 3))
    points[:, :positions.shape[1]] = positions
    vtk_points = vtkPoints()
    vtk_points.SetData(numpy_to_vtk(points, deep=True))
    out = []
    for boundary, location in ((False, "elem"), (True, "boundary")):
        grid = _cells(model.mesh, boundary)
        grid.SetPoints(vtk_points)
        cells = grid.GetCellData()
        name = "attribute" if boundary else "material"
        attributes = selection.attributes(location)
        _add(cells, name, attributes.astype(np.int32))
        _add(cells, "selected", selection.masks[location].astype(np.uint8))
        for set_name, members in sel.attribute_sets(model, location).items():
            _add(cells, f"set {set_name}", np.isin(attributes, members).astype(np.uint8))
        if not boundary:
            for array_name in model._arrays:
                _add(cells, array_name, model.array(array_name))
        _add(grid.GetPointData(), "selected", selection.masks["vertex"].astype(np.uint8))
        cells.SetActiveScalars(name)
        out.append(grid)
    return out[0], out[1]


def _cells(mesh: Any, boundary: bool) -> Any:
    """A vtkUnstructuredGrid with the cells of the (boundary) elements of a mesh, no points yet."""
    from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkUnstructuredGrid

    geometries, offsets, vertices = Native.element_vertices(mesh, boundary)
    for geometry, permutation in PERMUTATIONS.items():
        rows = np.flatnonzero(geometries == geometry)
        if rows.size:
            entries = offsets[rows][:, None] + np.arange(len(permutation))
            vertices[entries] = vertices[entries[:, permutation]]
    cells = vtkCellArray()
    cells.SetData(numpy_to_vtkIdTypeArray(offsets, deep=True), numpy_to_vtkIdTypeArray(vertices, deep=True))
    grid = vtkUnstructuredGrid()
    grid.SetCells(numpy_to_vtk(VTK_TYPES[geometries], deep=True), cells)
    return grid


def _add(data: Any, name: str, values: np.ndarray) -> None:
    """Add a copy of an array (one value or row per entity) to VTK point or cell data."""
    from vtkmodules.util.numpy_support import numpy_to_vtk

    array = numpy_to_vtk(np.ascontiguousarray(values), deep=True)
    array.SetName(name)
    data.AddArray(array)


# ---- the ParaView session -------------------------------------------------------------------------------------------

def show(target: Any) -> None:
    """Show a model (or a system's model) in the sources "Mesh" and "Boundary"; :func:`update` shows its changes.

    Args:
        target: A Model, or a System (its current model at each update).
    """
    _model(target)
    _Session.target = target
    update()


def shown() -> Model:
    """The model shown (a system's: its current model).

    Raises:
        RuntimeError: If nothing is shown.
    """
    if _Session.target is None:
        raise RuntimeError("no model is shown: show(model)")
    return _model(_Session.target)


def update() -> None:
    """Show the current state of the model: new grids for the sources (made when missing), the view rendered."""
    from paraview import simple

    for name, grid in zip(SOURCES, grids(shown()), strict=True):
        source = simple.FindSource(name)
        new = source is None
        if new:
            source = simple.TrivialProducer(registrationName=name)
        source.GetClientSideObject().SetOutput(grid)
        source.MarkModified(source)
        source.UpdatePipeline()
        if new:   # (the boundary hidden at first: its faces cover the elements')
            display = simple.Show(source)
            display.SetRepresentationType("Surface With Edges")
            simple.ColorBy(display, ("CELLS", "attribute" if name == "Boundary" else "material"))
            if name == "Boundary":
                simple.Hide(source)
            simple.ResetCamera()
    simple.Render()


def pick(mode: str = "s") -> dict[str, int]:
    """The model's selection from ParaView's: the selected cells and points of "Mesh" and "Boundary" (interactive or
    Find Data), then :func:`update`.

    Args:
        mode: How it combines with the model's selection: "s" replace, "a" add, "r" reselect, "u" unselect.

    Returns:
        The number of entities picked, by location ("elem", "boundary", "vertex"); a location without a ParaView
        selection is left unchanged.
    """
    from paraview import simple

    model = shown()
    selection = Selection.of(model)
    picked: dict[str, int] = {}
    for name, cell_location in zip(SOURCES, ("elem", "boundary"), strict=True):
        source = simple.FindSource(name)
        found = _paraview_selection(source) if source is not None else None
        if found is None:
            continue
        location, ids = found
        location = cell_location if location == "cell" else "vertex"
        mask = np.zeros(selection.count(location), dtype=bool)
        mask[ids] = True
        selection.apply(mask, mode, location)
        picked[location] = int(len(ids))
    update()
    return picked


def _paraview_selection(source: Any) -> tuple[str, np.ndarray] | None:
    """ParaView's selection of a source: ("cell" | "point", the ids), None without one."""
    from paraview import servermanager
    from vtkmodules.util.numpy_support import vtk_to_numpy

    selection_input = source.GetSelectionInput(source.Port)
    if selection_input is None:
        return None
    proxy = servermanager._getPyProxy(selection_input)
    kind = "point" if _selects_points(proxy) else "cell"
    extract = servermanager.filters.ExtractSelection(Input=source, Selection=proxy)
    try:
        extract.UpdatePipeline()
        extracted = servermanager.Fetch(extract)
    finally:
        del extract
    data = extracted.GetPointData() if kind == "point" else extracted.GetCellData()
    array = data.GetArray("vtkOriginalPointIds" if kind == "point" else "vtkOriginalCellIds")
    ids = np.zeros(0, dtype=np.int64) if array is None else np.unique(vtk_to_numpy(array).astype(np.int64))
    return kind, ids


def _selects_points(proxy: Any) -> bool:
    """Whether a ParaView selection selects points: the ``FieldType`` / ``ElementType`` of its selection sources
    (ParaView 6: an AppendSelections of them, ``Input``); text ("POINT", "CELL"), or a number - ``ElementType`` as
    vtkDataObject (POINT 0), ``FieldType`` as vtkSelectionNode (POINT 1). Cells when none says."""
    properties = proxy.ListProperties()
    sources = list(proxy.Input) if proxy.GetXMLName() == "AppendSelections" and "Input" in properties else [proxy]
    for source in sources:
        names = source.ListProperties()
        for name, point in (("ElementType", 0), ("FieldType", 1)):
            if name not in names:
                continue
            value = source.GetPropertyValue(name)
            if isinstance(value, (list, tuple)):
                value = value[0] if value else None
            if value is None:
                continue
            if isinstance(value, (int, float)):
                return int(value) == point
            return "POINT" in str(value).upper()   # (a text, or an EnumerationProperty: its text)
    return False
