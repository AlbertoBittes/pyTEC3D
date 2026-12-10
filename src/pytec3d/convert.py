"""Mesh format conversion to the MFEM format of the API: serial, independent of the rest of the package.

The API reads meshes MFEM reads (Model.read); this module makes an MFEM ``.mesh`` file from other formats, taking the
mesh and the materials only:

* ``MeshConverter.cdb_to_vtu``: an ANSYS ``.cdb`` mesh (``ansys-mapdl-reader``, pyvista) to a linear VTU file: the
  cells by their corner nodes (quadratic cells become the linear cells of their shape, the points no cell uses are
  dropped: the higher order DOFs are the spaces' business), the material ids (``ansys_material_type``) as the cell data
  ``material`` (MFEM's VTU reader takes it as the element attribute), the ANSYS components (CMBLOCK) as cell / point
  data named after them: +1 on their elements / nodes, -1 elsewhere (selected by > 0). Nothing else.
* ``MeshConverter.to_mfem``: a mesh MFEM reads (VTU, Gmsh ``.msh``, ...) saved in MFEM's format (attribute =
  material: VTU ``material``, Gmsh physical group). Nothing else: the analysis gives the rest.

Command line: ``python -m pytec3d.convert mesh.cdb`` (-> ``mesh.vtu``, then ``mesh.mesh``), ``... mesh.vtu``,
``... mesh.msh``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

try:  # the serial classes of the parallel PyMFEM (no communication: no ParMesh here), else the serial PyMFEM
    import mfem.par as mfem
except ImportError:
    import mfem.ser as mfem

from ._logging import Log

#: The log of the converter.
LOGGER = Log.get("pytec3d.convert")


class MeshConverter:
    """Conversion of meshes to MFEM's format: never instantiated, its methods are class methods."""

    #: VTK cell type -> (its linear cell type, the number of corners): quadratic and Lagrange cells by their corners
    #: (linear; quadratic 21-29, 32; VTK Lagrange 68-74 of any order).
    LINEAR: ClassVar[dict[int, tuple[int, int]]] = {
        3: (3, 2), 5: (5, 3), 9: (9, 4), 10: (10, 4), 12: (12, 8), 13: (13, 6), 14: (14, 5),
        21: (3, 2), 22: (5, 3), 23: (9, 4), 28: (9, 4), 24: (10, 4), 25: (12, 8), 29: (12, 8), 26: (13, 6),
        32: (13, 6), 27: (14, 5),
        68: (3, 2), 69: (5, 3), 70: (9, 4), 71: (10, 4), 72: (12, 8), 73: (13, 6), 74: (14, 5)}

    @classmethod
    def cdb_to_vtu(cls, cdb: str | Path, vtu: str | Path | None = None) -> Path:
        """Convert an ANSYS ``.cdb`` mesh to a linear VTU file (see the module documentation).

        Needs ``ansys-mapdl-reader`` (installed by hand: pip install --no-deps ansys-mapdl-reader appdirs tqdm) and
        pyvista.

        Args:
            cdb: The .cdb file.
            vtu: The VTU file; default: the .cdb path with .vtu.

        Returns:
            The VTU path.

        Raises:
            FileNotFoundError: If the .cdb file does not exist.
            ImportError: If ansys-mapdl-reader is not installed.
            ValueError: If the file holds no grid or no material ids, or has unsupported cells.
        """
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
        grid, used = cls.linear_grid(source)   # the mesh only, linear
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
        LOGGER.info("Converted '%s' to '%s': %s cells, %s points, materials %s, %d element and %d node component(s).",
                    cdb, vtu, f"{grid.n_cells:,}", f"{grid.n_points:,}",
                    np.unique(grid.cell_data["material"]).tolist(), len(archive.element_components or {}),
                    len(archive.node_components or {}))
        return vtu

    @classmethod
    def to_mfem(cls, source: str | Path, target: str | Path | None = None) -> Path:
        """Save a mesh MFEM reads (VTU, Gmsh, ...) in MFEM's format.

        Args:
            source: The mesh file.
            target: The MFEM mesh file; default: the source path with ``.mesh``.

        Returns:
            The MFEM mesh file.
        """
        source = Path(source)
        target = source.with_suffix(".mesh") if target is None else Path(target)
        mesh = mfem.Mesh(str(source), 1, 1)
        mesh.Save(str(target))
        LOGGER.info("Converted '%s' to '%s': %dD, %s elements, %s vertices.", source, target, mesh.Dimension(),
                    f"{mesh.GetNE():,}", f"{mesh.GetNV():,}")
        return target

    @classmethod
    def linear_grid(cls, grid: Any) -> tuple[Any, np.ndarray]:
        """The linear grid of the corner nodes of the cells (the corners come first in VTK's node order).

        Args:
            grid: A pyvista UnstructuredGrid.

        Returns:
            The linear grid and, per point of it, its point in the source grid.

        Raises:
            ValueError: If a cell type is not supported.
        """
        import pyvista as pv
        types = np.asarray(grid.celltypes)
        unknown = sorted(set(types.tolist()) - set(cls.LINEAR))
        if unknown:
            raise ValueError(f"VTK cell types {unknown} are not supported")
        offsets = np.asarray(grid.cell_offsets)
        conn = np.asarray(grid.cell_connectivity)
        linear = np.array([cls.LINEAR[t][0] for t in types.tolist()], dtype=np.uint8)
        corners = np.array([cls.LINEAR[t][1] for t in types.tolist()], dtype=np.int64)
        # the corner node ids of each cell, one after the other
        starts = np.repeat(offsets[:-1], corners)
        local = np.arange(int(corners.sum())) - np.repeat(np.cumsum(corners) - corners, corners)
        ids = conn[starts + local]
        used, renumbered = np.unique(ids, return_inverse=True)
        cells = np.insert(renumbered.reshape(-1).astype(np.int64), np.cumsum(corners) - corners, corners)
        return pv.UnstructuredGrid(cells, linear, np.asarray(grid.points)[used]), used


def main(argv: list[str] | None = None) -> int:
    """The command line: ``python -m pytec3d.convert FILE [-o MESH]`` (.cdb -> .vtu -> .mesh; .vtu / .msh / ... ->
    .mesh).

    Args:
        argv: The arguments; default: sys.argv.

    Returns:
        The exit status (0).
    """
    parser = argparse.ArgumentParser(description="Convert a mesh to the MFEM format of pyTEC3D.")
    parser.add_argument("source", help="an ANSYS .cdb, a VTU or a mesh MFEM reads (Gmsh .msh, ...)")
    parser.add_argument("-o", "--output", help="the MFEM mesh file (default: the source with .mesh)")
    args = parser.parse_args(argv)
    source = Path(args.source)
    if source.suffix.lower() == ".cdb":
        source = MeshConverter.cdb_to_vtu(source)
    print(MeshConverter.to_mfem(source, args.output))
    return 0


if __name__ == "__main__":
    sys.exit(main())
