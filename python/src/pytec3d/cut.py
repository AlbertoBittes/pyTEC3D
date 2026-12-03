"""Cuts of the T-phi types: the constraints that let a conductor carry a net current (element library, "Cuts").

Outside the conductors H = -grad(PHI), so the loop integral of H around a conductor is zero unless the loop crosses a
cut: a one-cell layer of ``CUT_LAYER`` cells where T = I grad(c), c going from 0 on one face of the layer to 1 on the
other. :func:`cut` writes the constraints of that T on the point arrays, from the selection: the cells of the layer,
and the points of one of its two faces (the face c = 0).

* *planar* edges (both ends on the same face): ``_T`` = 0;
* *crossing* edges (one end on each face): they all carry the same current I. Either they are coupled on one DOF, the
  unknown net current, or ``_T`` = +-I is imposed on them.

It is to a conductor with a net current what :mod:`pytec3d.tree_gauge` is to a gauge: call it after the gauge of the
conductor (n x T = 0 on its surface), because the crossing edges on the conductor surface belong to the cut.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from vtkmodules.util import numpy_support as vtknp
from vtkmodules.vtkCommonCore import VTK_INT

from . import element_library, selection, tree_gauge
from . import mesh as meshes
from ._logging import get_logger
from .model import Model

LOGGER = get_logger("pytec3d.cut")

#: Component of the edge value of an H(curl) field in its Dirichlet array.
_EDGE_COMPONENT = 2


@dataclass(frozen=True)
class Cut:
    """The edges of a cut.

    Attributes:
        crossing: Midside point ids of the crossing edges, in increasing order.
        sign: For each, +1 when the solver orients the edge from the face c = 0 to the other face, else -1: the edge
            value of the net current I is ``sign * I``, and a voltage V around the conductor is the load ``VLTG`` =
            ``sign * V`` on one of them.
        planar: Midside point ids of the planar edges (``_T`` = 0).
        coupling_id: The CP id of the crossing edges (the next two ids are those of the two faces); None for an imposed
            current.
    """

    crossing: np.ndarray
    sign: np.ndarray
    planar: np.ndarray
    coupling_id: int | None


def _cell_domains(model: Model) -> np.ndarray:
    """The domain name of each cell ('' when its TYPE has no row)."""
    types = meshes.array_values(model.mesh, "TYPE", "elem").astype(np.int64)
    unique, inverse = np.unique(types, return_inverse=True)
    names = element_library.domains()
    domains = []
    for type_id in unique.tolist():
        row = model.data["element_types"].get(str(type_id), {})
        option = row.get("option1", "")
        domains.append(option if isinstance(option, str) else names[int(option)])
    return np.array(domains, dtype=object)[inverse]


def _cells_with_points(model: Model, points: np.ndarray) -> np.ndarray:
    """Mask of the cells that have at least one of ``points``."""
    mesh = model.mesh
    offsets, connectivity = meshes.cell_connectivity(mesh)
    marked = np.zeros(mesh.GetNumberOfPoints(), dtype=bool)
    marked[points] = True
    cell_of_entry = np.repeat(np.arange(mesh.GetNumberOfCells()), np.diff(offsets))
    return np.bincount(cell_of_entry, weights=marked[connectivity], minlength=mesh.GetNumberOfCells()) > 0


def cut(
    model: Model,
    *,
    cell_ids: Iterable[int] | None = None,
    face_point_ids: Iterable[int] | None = None,
    current: float | None = None,
    coupling_id: int | None = None,
    coupling_array: str = "CP_0",
) -> Cut:
    """Write the constraints of a cut on the mesh of ``model``.

    ``_T`` = 0 on the planar edges of the layer. The crossing edges: ``_T`` = +-``current`` when it is given; else free
    (``_T`` = NaN) and coupled on one DOF, the net current of the conductor, with three CP ids in ``coupling_array``
    (the crossing edges, and the corner points of the two faces, which tell the solver the orientation of each edge),
    added to the DOF couplings of the model.

    Call it after the gauge of the conductor, before loading the model into the solver.

    Args:
        model: The model; its mesh is made of quadratic cells.
        cell_ids: The cells of the layer (``CUT_LAYER``, one cell thick). Default: the selected cells.
        face_point_ids: The points of one face of the layer, c = 0 (points outside the layer and midside points are
            ignored). Default: the selected points. A positive current crosses the layer from this face to the other.
        current: The imposed net current [A]. Default: an unknown (an induced current, or a voltage).
        coupling_id: First of the three CP ids. Default: the next free ids. Give the one of another cut to put two
            conductors in series (one current).
        coupling_array: The CP point array, added to the mesh when missing.

    Returns:
        The edges of the cut, with their signs, e.g. to change the imposed current at each step::

            selection.select(grid, "ID", the_cut.crossing)
            selection.set_value_on_selection(grid, "_T", the_cut.sign * current(t), 2)

    Raises:
        MissingArrayError: If the mesh has no ``_T`` array.
        ModelLockedError: If the model is locked.
        ValueError: If the cells are not a one-cell layer of CUT_LAYER between two faces, if the layer ends in cells
            without T, or if the points already have a CP id in ``coupling_array``.
    """
    mesh = model.mesh
    cells = selection.selected_ids(mesh, "elem") if cell_ids is None else np.unique(np.fromiter(cell_ids, np.int64))
    face = selection.selected_ids(mesh, "node") if face_point_ids is None else np.fromiter(face_point_ids, np.int64)
    values = vtknp.vtk_to_numpy(meshes.get_array(mesh, "_T", "node"))
    if cells.size == 0:
        raise ValueError("The cut has no cells: select the cells of the layer.")
    domains = _cell_domains(model)
    wrong = int(np.sum(domains[cells] != "CUT_LAYER"))
    if wrong:
        raise ValueError(f"The cells of a cut must be CUT_LAYER; {wrong} of the {cells.size} cells are not.")

    mids, start, end = tree_gauge.edges(mesh, cells)
    on_face = np.zeros(mesh.GetNumberOfPoints(), dtype=bool)
    on_face[face] = True
    crosses = on_face[start] != on_face[end]
    crossing, planar = mids[crosses], mids[~crosses]
    sign = np.where(on_face[start[crosses]], 1.0, -1.0)
    if crossing.size == 0:
        raise ValueError("No edge of the layer crosses it: select the points of one of its two faces.")
    in_layer = np.zeros(mesh.GetNumberOfCells(), dtype=bool)
    in_layer[cells] = True
    touching = _cells_with_points(model, crossing)
    if np.any(in_layer & ~touching):
        raise ValueError(f"{int(np.sum(in_layer & ~touching))} cell(s) of the layer have no crossing edge: the layer "
                         "must be one cell thick, and the selected points those of one whole face of it.")
    outside = touching & ~in_layer & ~np.isin(domains, ("SOLID_CONDUCTOR", "CUT_LAYER"))
    if np.any(outside):
        raise ValueError(f"The layer ends in {int(outside.sum())} cell(s) without T (e.g. cell "
                         f"{int(np.flatnonzero(outside)[0])}): it must end on the conductor or on the boundary of the "
                         "mesh.")

    corners = np.unique(np.concatenate((start[crosses], end[crosses])))
    if current is None:
        coupling_id = _couple(model, crossing, corners[on_face[corners]], corners[~on_face[corners]], coupling_id,
                              coupling_array)
    elif coupling_id is not None:
        raise ValueError("A cut has an imposed current or a coupling, not both.")
    values[planar, _EDGE_COMPONENT] = 0.0
    values[crossing, _EDGE_COMPONENT] = np.nan if current is None else sign * float(current)
    meshes.get_array(mesh, "_T", "node").Modified()
    LOGGER.info("Cut: %d cells, %d planar and %d crossing edges, %s.", cells.size, planar.size, crossing.size,
                f"coupled (CP id {coupling_id})" if current is None else f"current {current:g} A")
    return Cut(crossing, sign, planar, coupling_id)


def _couple(model: Model, crossing: np.ndarray, face_0: np.ndarray, face_1: np.ndarray, coupling_id: int | None,
            array_name: str) -> int:
    """Give the CP ids of the crossing edges and of the two faces, and add them to the DOF couplings."""
    mesh = model.mesh
    if mesh.GetPointData().GetArray(array_name) is None:
        meshes.add_array(mesh, array_name, dtype=VTK_INT)
    array = meshes.get_array(mesh, array_name, "node")
    cp = vtknp.vtk_to_numpy(array)
    groups = (crossing, face_0, face_1)
    if any(np.any(cp[points] != 0) for points in groups):
        raise ValueError(f"Points of the cut already have an id in '{array_name}': give another coupling_array.")
    if coupling_id is None:
        used = model._used_coupling_ids() | {int(i) for i in model.data["dof_couplings"]}
        coupling_id = max(used, default=0) + 1
    model.add_dof_couplings({coupling_id + k: ["T"] for k in range(3)})
    for k, points in enumerate(groups):
        cp[points] = coupling_id + k
    array.Modified()
    return coupling_id
