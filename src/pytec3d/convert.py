"""Mesh format conversion to the MFEM format of the API: serial, independent of the rest of the package.

The API reads its model files only (Model.read, storage.py: an MFEM data collection - mesh, arrays, model data). This
module makes them from other formats, taking the mesh, the materials and the components only:

* ``cdb_to_vtu``: an ANSYS ``.cdb`` mesh (``ansys-mapdl-reader``, pyvista) to a linear VTU file: the cells by their
  corner nodes (quadratic cells become the linear cells of their shape, the points no cell uses are dropped: the
  higher order DOFs are the spaces' business), the material ids (``ansys_material_type``) as the cell data
  ``material`` (MFEM's VTU reader takes it as the element attribute), the ANSYS components (CMBLOCK) as cell / point
  data named after them: +1 on their elements / nodes, -1 elsewhere (selected by > 0). Nothing else.
* ``to_mfem``: a mesh MFEM reads (VTU, Gmsh ``.msh``, ...) saved as the model files (storage.py: an MFEM data
  collection; attribute = material: VTU ``material``, Gmsh physical group) with the components of a VTU as arrays:
  element components on discontinuous L2 of order 0 (one value per element, in the cell order), node components on H1
  of order 1 (one value per vertex: the VTU mesh is linear - MFEM takes VTK point i as vertex i -, the higher order
  DOFs are the spaces' business). No model data: the analysis gives it.

Command line: ``python -m pytec3d.convert mesh.cdb`` (-> ``mesh.vtu``, then the collection ``mesh``),
``... mesh.vtu``, ``... mesh.msh``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

try:  # the serial classes of the parallel PyMFEM (no communication: no ParMesh here), else the serial PyMFEM
    import mfem.par as mfem
except ImportError:
    import mfem.ser as mfem


# ---- ANSYS .cdb -> VTU -------------------------------------------------------------------------------------------

#: VTK cell type -> (its linear cell type, the number of corners): quadratic and Lagrange cells by their corners
#: (linear; quadratic 21-29, 32; VTK Lagrange 68-74 of any order)
LINEAR = {3: (3, 2), 5: (5, 3), 9: (9, 4), 10: (10, 4), 12: (12, 8), 13: (13, 6), 14: (14, 5),
          21: (3, 2), 22: (5, 3), 23: (9, 4), 28: (9, 4), 24: (10, 4), 25: (12, 8), 29: (12, 8), 26: (13, 6),
          32: (13, 6), 27: (14, 5),
          68: (3, 2), 69: (5, 3), 70: (9, 4), 71: (10, 4), 72: (12, 8), 73: (13, 6), 74: (14, 5)}


def linear_grid(grid: Any) -> tuple[Any, np.ndarray]:
    """The linear grid of the corner nodes of the cells (the corners come first in VTK's node order) and, per point of
    it, its point in @p grid."""
    import pyvista as pv
    types = np.asarray(grid.celltypes)
    unknown = sorted(set(types.tolist()) - set(LINEAR))
    if unknown:
        raise ValueError(f"VTK cell types {unknown} are not supported")
    offsets = np.asarray(grid.cell_offsets)
    conn = np.asarray(grid.cell_connectivity)
    linear = np.array([LINEAR[t][0] for t in types.tolist()], dtype=np.uint8)
    corners = np.array([LINEAR[t][1] for t in types.tolist()], dtype=np.int64)
    # the corner node ids of each cell, one after the other
    starts = np.repeat(offsets[:-1], corners)
    local = np.arange(int(corners.sum())) - np.repeat(np.cumsum(corners) - corners, corners)
    ids = conn[starts + local]
    used, renumbered = np.unique(ids, return_inverse=True)
    cells = np.insert(renumbered.reshape(-1).astype(np.int64), np.cumsum(corners) - corners, corners)
    return pv.UnstructuredGrid(cells, linear, np.asarray(grid.points)[used]), used

def cdb_to_vtu(cdb: str | Path, vtu: str | Path | None = None) -> Path:
    """Converts an ANSYS ``.cdb`` mesh to a VTU file (see the module documentation); default: the .cdb path with .vtu.
    Needs ``ansys-mapdl-reader`` (installed by hand: pip install --no-deps ansys-mapdl-reader appdirs tqdm) and
    pyvista. Returns the VTU path."""
    cdb = Path(cdb)
    if not cdb.is_file():
        raise FileNotFoundError(f"mesh file {cdb} not found")
    try:
        from ansys.mapdl import reader as mapdl_reader
    except ImportError as exc:
        raise ImportError("converting .cdb files needs ansys-mapdl-reader: "
                          "pip install --no-deps ansys-mapdl-reader appdirs tqdm") from exc
    archive = mapdl_reader.Archive(str(cdb))
    source = archive.grid
    if source is None:
        raise ValueError(f"{cdb} holds no grid")
    if "ansys_material_type" not in source.cell_data:
        raise ValueError(f"{cdb}: no material ids (ansys_material_type)")
    grid, used = linear_grid(source)   # the mesh only, linear
    grid.cell_data["material"] = np.asarray(source.cell_data["ansys_material_type"], dtype=np.int32)
    elems = np.asarray(source.cell_data["ansys_elem_num"])
    nodes = np.asarray(source.point_data["ansys_node_num"])[used]
    for name, numbers in (archive.element_components or {}).items():
        grid.cell_data[name] = np.where(np.isin(elems, np.asarray(numbers)), 1, -1).astype(np.int32)
    for name, numbers in (archive.node_components or {}).items():
        grid.point_data[name] = np.where(np.isin(nodes, np.asarray(numbers)), 1, -1).astype(np.int32)
    grid.cell_data.active_scalars_name = "material"   # MFEM reads CellData Scalars="material"
    vtu = cdb.with_suffix(".vtu") if vtu is None else Path(vtu)
    grid.save(str(vtu), binary=True, compression=None)   # (an MFEM built without zlib reads uncompressed VTU only)
    return vtu


# ---- mesh -> MFEM ------------------------------------------------------------------------------------------------

def _gridfunction(mesh: Any, fec: Any, values: np.ndarray, keep: list) -> Any:
    """A scalar grid function of @p values on the space of @p fec (the space kept alive in @p keep)."""
    fes = mfem.FiniteElementSpace(mesh, fec)
    gf = mfem.GridFunction(fes)
    gf.GetDataArray()[:] = np.asarray(values, dtype=float)
    keep.append(fes)
    return gf


def to_mfem(source: str | Path, stem: str | Path | None = None) -> Path:
    """Saves a mesh MFEM reads (VTU, Gmsh, ...) as the model files ``<stem>`` (storage.py: an MFEM data collection,
    no model data; default stem: the source path without its suffix), with the components of a VTU as arrays (see the
    module documentation). Returns the root file."""
    from . import storage
    source = Path(source)
    stem = source.with_suffix("") if stem is None else Path(stem)
    mesh = mfem.Mesh(str(source), 1, 1)
    arrays: dict[tuple[str, str], Any] = {}
    keep: list = []
    if source.suffix.lower() == ".vtu":
        import pyvista as pv
        grid = pv.read(str(source))
        dim = mesh.Dimension()
        if grid.n_cells != mesh.GetNE():
            raise ValueError(f"{source}: {grid.n_cells} cells, {mesh.GetNE()} MFEM elements")
        l2 = mfem.L2_FECollection(0, dim)
        h1 = mfem.H1_FECollection(1, dim)   # a linear mesh: VTK point i is MFEM vertex i, the DOF i of H1 of order 1
        keep.extend((l2, h1))
        for name in grid.cell_data:
            if name != "material":
                arrays[("elem", name)] = _gridfunction(mesh, l2, np.asarray(grid.cell_data[name]), keep)
        for name in grid.point_data:
            arrays[("node", name)] = _gridfunction(mesh, h1, np.asarray(grid.point_data[name]), keep)
    return storage.write(stem, mesh, {}, arrays)


def main(argv: list[str] | None = None) -> int:
    """``python -m pytec3d.convert FILE [-o STEM]``: .cdb -> .vtu -> MFEM; .vtu / .msh / ... -> MFEM."""
    parser = argparse.ArgumentParser(description="Convert a mesh to the MFEM format of pyTEC3D.")
    parser.add_argument("source", help="an ANSYS .cdb, a VTU or a mesh MFEM reads (Gmsh .msh, ...)")
    parser.add_argument("-o", "--output", help="the stem of the MFEM files (default: the source without suffix)")
    args = parser.parse_args(argv)
    source = Path(args.source)
    if source.suffix.lower() == ".cdb":
        source = cdb_to_vtu(source)
    print(to_mfem(source, args.output))
    return 0


if __name__ == "__main__":
    sys.exit(main())
