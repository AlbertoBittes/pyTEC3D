"""The finite element model: an MFEM mesh and its materials.

    model = Model.read("coil.mesh")                  # or Model(mfem_mesh)
    model.materials = {1: Material(), 2: StrandedCoil(...)}  # by attribute
    coil = model.select(attribute=2)
    model.generate_boundary(10, coil)                # boundary elements around the coil, attribute 10
    model.add_set("coil_surface", model.select(attribute=10, kind="boundary"))

Plain data, nothing is checked: defining the model properly is the user's job.

* ``mesh``: the MFEM mesh (a ParMesh once a system distributed it). Every element has one attribute: the material id
  (as MFEM's readers give it: the VTU ``material`` cell data, the Gmsh physical group). Attribute, material and domain
  are one to one.
* ``materials``: the pytec3d.materials objects by attribute (an attribute without one: NON_CONDUCTING, no properties).

:meth:`select` makes selections of its entities (pytec3d.selection.Selection: rules on the model that follow its
changes, not kept by it); the other methods change the mesh, on selections: :meth:`set_attribute` (elements, boundary
elements of a selection),
:meth:`add_set` / :meth:`sets` (named attribute sets, saved with the mesh), :meth:`generate_boundary`,
:meth:`make_periodic`, :meth:`refine`. Model file (:meth:`read` / :meth:`write`): the mesh in MFEM's format (its
attributes, boundary elements and attribute sets); the materials are analysis data, not saved. Circuits,
cuts, loads and conditions belong to the system, which distributes a serial model.
"""

from __future__ import annotations

import base64
import gzip
import os
import re
import shutil
import sys
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np

from ._logging import Log
from ._mfem import CSR, MPI, attribute_marker, mfem
from .errors import ModelError
from .selection import Selection, _attributes, _count, _face_vertices, _matches, _positions

#: The log of the model.
LOGGER = Log.get("pytec3d.model")


class Model:
    """The mesh and its materials (see the module documentation)."""

    def __init__(self, mesh: Any, materials: dict[int, Any] | None = None) -> None:
        """Create a model.

        Args:
            mesh: A serial MFEM Mesh (every rank holds the same serial model; distributed by the system) or a ParMesh.
            materials: The materials by attribute.
        """
        #: The materials (pytec3d.materials) by attribute.
        self.materials: dict[int, Any] = dict(materials or {})
        #: The MFEM mesh (a ParMesh once a system distributed it).
        self.mesh = mesh
        #: The changes of the mesh's entities, by kind (the selections of a kind evaluate their rules again when its
        #: count changes).
        self._version = {"elements": 0, "boundary": 0, "vertices": 0}

    # ---- files -------------------------------------------------------------------------------------------------------

    @classmethod
    def read(cls, path: str | os.PathLike, nonconforming: bool = False) -> Model:
        """Read a model from its mesh file (any mesh MFEM reads; every rank the whole model: distributed by the
        system).

        Args:
            path: The mesh file (``.mesh``: as :meth:`write` saves it).
            nonconforming: Make the mesh non-conforming (adaptive refinement of hexahedra and quadrilaterals).

        Raises:
            FileNotFoundError: If the file does not exist.
            ModelError: If it is not a mesh MFEM reads (its first line; Gmsh: versions 2.2 and 4.1).
        """
        if not Path(path).is_file():
            raise FileNotFoundError(f"model file {path} not found")
        _check_format(Path(path))
        start = time.perf_counter()
        if sys.platform == "win32" and _gzipped(Path(path)):
            # MFEM's gzip stream ends early on Windows ("Required mesh-end tag not found", an abort): unzipped here
            with tempfile.TemporaryDirectory() as folder:
                plain = Path(folder) / Path(path).stem
                with gzip.open(path, "rb") as source, plain.open("wb") as target:
                    shutil.copyfileobj(source, target)
                mesh = mfem.Mesh(str(plain), 1, 1)
        else:
            mesh = mfem.Mesh(str(path), 1, 1)
        if nonconforming:
            mesh.EnsureNCMesh()
        LOGGER.info("Model read from '%s' (%.2f s): %dD, %s elements, %s vertices, %s boundary elements; "
                    "attributes %s.", path, time.perf_counter() - start, mesh.Dimension(), f"{mesh.GetNE():,}",
                    f"{mesh.GetNV():,}", f"{mesh.GetNBE():,}", mesh.attributes.ToList() or "-")
        return cls(mesh)

    def write(self, path: str | os.PathLike) -> Path:
        """Write the mesh in MFEM's format (its attributes, boundary elements and attribute sets; a distributed model
        gathered on rank 0, the elements numbered by rank). Collective.

        Returns:
            The file (``.mesh`` added when it has no suffix).
        """
        path = Path(path)
        path = path if path.suffix else path.with_suffix(".mesh")
        comm = self.comm if self.distributed else MPI.COMM_WORLD
        mesh = self.mesh
        if self.distributed:
            mesh = self.mesh.GetSerialMesh(0)   # (collective)
            for kind in ("attribute_sets", "bdr_attribute_sets"):   # (MFEM's copy may lack the named sets)
                source, target = getattr(self.mesh, kind), getattr(mesh, kind)
                for name in source.GetAttributeSetNames():
                    target.SetAttributeSet(name, source.GetAttributeSet(name))
        error = None
        if comm.Get_rank() == 0:   # (MFEM's stream fails silently: the folder made, the file checked)
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.unlink(missing_ok=True)
                mesh.Save(str(path))
                if not path.is_file():
                    error = f"Model.write: {path} not written"
            except OSError as e:
                error = f"Model.write: {path}: {e}"
        error = comm.bcast(error, root=0)
        if error:
            raise ModelError(error)
        return path

    # ---- the mesh ----------------------------------------------------------------------------------------------------

    @property
    def distributed(self) -> bool:
        """Whether the mesh is a ParMesh."""
        return hasattr(self.mesh, "GetComm")

    def select(self, attribute: Any = None, where: Any = None, nearest: Any = None,
               kind: str | None = None, indices: Any = None) -> Selection:
        """A selection of the model's entities of a kind (``"elements"``, ``"boundary"``, ``"vertices"``; default:
        vertices for ``nearest``, else elements), by one of:

        * ``attribute``: one value, an inclusive range (low, high), a list / array of values, or the name of an
          attribute set (boundary attribute set) - elements, boundary elements;
        * ``where``: a predicate of the positions (vertices; elements, boundary elements: the averages of their
          vertices), shape (n, space dimension), giving n booleans;
        * ``nearest``: a point - the one entity nearest it over all the ranks (ties: the lowest rank; collective);
        * ``indices``: their local indices on the mesh as it is (picked in the viewer; meaningless after a refinement);
        * none of them: every entity of the kind.

        The selection follows the model: its rule is evaluated again after the entities of its kind changed.
        """
        kind = kind or ("vertices" if nearest is not None else "elements")
        if kind not in ("elements", "boundary", "vertices"):
            raise ModelError(f"select: kind {kind!r}: one of 'elements', 'boundary', 'vertices'")
        if attribute is not None:
            def rule(m: Model) -> np.ndarray:
                sets = m.sets(kind == "boundary") if isinstance(attribute, str) else {}
                if isinstance(attribute, str) and attribute not in sets:
                    raise ModelError(f"select: no {'boundary ' if kind == 'boundary' else ''}attribute set "
                                     f"{attribute!r} (the sets: {', '.join(sets) or 'none'}; Model.add_set)")
                return _matches(_attributes(m.mesh, kind), sets[attribute] if isinstance(attribute, str)
                                else attribute)
        elif where is not None:
            def rule(m: Model) -> np.ndarray:
                x = _positions(m.mesh, kind)
                if not len(x):
                    return np.zeros(0, dtype=bool)
                mask = np.asarray(where(x.copy()), dtype=bool).reshape(-1)
                if mask.shape != (len(x),):
                    raise ModelError(f"select: the predicate gave {mask.size} value(s) for {len(x)} positions (one "
                                     "boolean per row of the positions p, e.g. p[:, 0] > 0)")
                return mask
        elif nearest is not None:
            def rule(m: Model) -> np.ndarray:
                x = _positions(m.mesh, kind)
                p = np.asarray(nearest, dtype=float).reshape(-1)
                if p.shape != (x.shape[1],):
                    raise ModelError(f"select: nearest is a point of {x.shape[1]} coordinates (the space dimension), "
                                     f"not {p.size}")
                d = np.linalg.norm(x - p, axis=1) if len(x) else np.zeros(0)
                k = int(np.argmin(d)) if d.size else -1
                best = m.comm.allgather(float(d[k]) if k >= 0 else np.inf)
                rank = int(np.argmin(best))
                mask = np.zeros(len(x), dtype=bool)
                if rank == m.comm.rank and np.isfinite(best[rank]):
                    mask[k] = True
                return mask
        elif indices is not None:
            def rule(m: Model) -> np.ndarray:
                return np.isin(np.arange(_count(m.mesh, kind)), indices)
        else:
            def rule(m: Model) -> np.ndarray:
                return np.ones(_count(m.mesh, kind), dtype=bool)
        return Selection(self, kind, rule)

    def set_attribute(self, selection: Selection, value: Any) -> None:
        """Set the attribute of the elements or boundary elements of a selection. Collective (the attribute list).

        Args:
            selection: Elements or boundary elements.
            value: One attribute (an integer >= 1), or one per entity of the selection (in increasing order).
        """
        mesh, entities = self.mesh, selection.indices
        if selection.kind == "vertices":
            raise ModelError("set_attribute: a selection of elements or boundary elements, not of vertices")
        given = np.asarray(value)
        if given.size and (not np.all(np.isfinite(given.astype(float))) or np.any(given.astype(float) % 1 != 0)
                           or np.any(given.astype(float) < 1)):
            raise ModelError(f"set_attribute: an attribute is an integer >= 1, not {value!r}")
        values = np.broadcast_to(given.astype(np.int64), entities.shape)
        current = _attributes(mesh, selection.kind)
        set_one = mesh.SetAttribute if selection.kind == "elements" else mesh.SetBdrAttribute
        for e, a in zip(entities.tolist(), values.tolist(), strict=True):
            if current[e] != a:
                set_one(e, int(a))
        mesh.SetAttributes()

    def add_set(self, name: str, on: Any, boundary: bool = False) -> None:
        """Name an attribute set (``boundary``: a boundary attribute set), created or replaced; saved with the mesh.

        Args:
            name: The set's name.
            on: A selection of elements or boundary elements (the attributes of its entities, over the ranks), or the
                attributes.
            boundary: A boundary attribute set (implied by a selection of boundary elements).
        """
        if isinstance(on, Selection):
            boundary = on.kind == "boundary"
            on = np.concatenate(self.comm.allgather(np.unique(on.attributes)))
        sets = self.mesh.bdr_attribute_sets if boundary else self.mesh.attribute_sets
        sets.SetAttributeSet(name, mfem.intArray([int(a) for a in np.unique(on)]))

    def sets(self, boundary: bool = False) -> dict[str, np.ndarray]:
        """The named attribute sets (``boundary``: boundary attribute sets): their attributes by name."""
        sets = self.mesh.bdr_attribute_sets if boundary else self.mesh.attribute_sets
        return {name: np.asarray(sets.GetAttributeSet(name).ToList(), dtype=np.int64)
                for name in sets.GetAttributeSetNames()}

    def generate_boundary(self, attribute: int, selection: Selection, other: Any = None,
                          outward_from: Any = None) -> Selection:
        """Generate boundary elements on faces of the serial, conforming mesh; a face with one keeps it, relabelled.

        * a selection of elements: the faces of exactly one of them, oriented outward; ``other``: None (all),
          "exterior", "interior", or the attributes of the elements on the other side;
        * a selection of vertices: the faces whose vertices are all selected, oriented outward from the elements
          ``outward_from`` (a selection of elements, or attributes; each face on their surface, else an error).

        Args:
            attribute: Their boundary attribute (an integer >= 1).
            selection: Elements or vertices.
            other: See above (elements).
            outward_from: See above (vertices).

        Returns:
            The boundary elements of the attribute (``model.select(attribute=attribute, kind="boundary")``).

        Raises:
            ModelError: If the mesh is distributed or non-conforming, or a face on the vertices is not on the surface
                of ``outward_from``.
        """
        mesh = self.mesh
        if self.distributed or mesh.Nonconforming():
            raise ModelError("boundary elements are generated on the serial, conforming mesh")
        table = CSR.of_table(mesh.GetFaceToElementTable())   # per face: Elem1 (vertices outward from it), Elem2
        first = table.indptr[:-1]
        elem1 = table.indices[first]
        elem2 = np.where(table.sizes == 2, table.indices[np.minimum(first + 1, len(table.indices) - 1)], -1)
        exterior = elem2 < 0
        attributes = _attributes(mesh, "elements")
        if selection.kind == "elements":
            s1 = selection.mask[elem1]
            s2 = ~exterior & selection.mask[np.maximum(elem2, 0)]
            around = s1 ^ s2
            if isinstance(other, str):
                around &= exterior if other == "exterior" else ~exterior
            elif other is not None:
                around &= ~exterior & _matches(attributes[np.maximum(np.where(s1, elem2, elem1), 0)], other)
            faces = np.flatnonzero(around)
            flip = ~s1[faces]
        else:
            faces = np.flatnonzero(_face_vertices(mesh, np.arange(mesh.GetNumFaces())).all(selection.mask))
            inside = (outward_from.mask if isinstance(outward_from, Selection)
                      else _matches(attributes, outward_from))
            side1 = inside[elem1[faces]]
            flip = ~exterior[faces] & inside[np.maximum(elem2[faces], 0)]
            bad = faces[side1 == flip]
            if bad.size:
                raise ModelError(f"{bad.size} of the {faces.size} faces on the vertices are not on the surface of the "
                                 f"elements outward_from")
        existing = np.asarray(mesh.GetFaceToBdrElMap().ToList(), dtype=np.int64)[faces]
        added = 0
        for f, reverse, be in zip(faces.tolist(), flip.tolist(), existing.tolist(), strict=True):
            v = [int(i) for i in mesh.GetFaceVertices(f)]
            v = v[::-1] if reverse else v
            if be >= 0:
                mesh.SetBdrAttribute(be, int(attribute))
                if elem2[f] >= 0:   # (an interior face: outward from the selection)
                    mesh.GetBdrElement(be).SetVertices(mfem.intArray(v))
                continue
            {2: mesh.AddBdrSegment, 3: mesh.AddBdrTriangle, 4: mesh.AddBdrQuad}[len(v)](*v, int(attribute))
            added += 1
        if added:
            mesh.FinalizeTopology(False)
        mesh.SetAttributes()
        LOGGER.info("Boundary attribute %d on %d faces: %d boundary elements added, %d relabelled.", attribute,
                    len(faces), added, len(faces) - added)
        self._version["boundary"] += 1
        return self.select(attribute=attribute, kind="boundary")

    def make_periodic(self, boundary: Any, on: Selection, tolerance: float = 1e-6) -> int:
        """Make the serial model periodic: each vertex of a selection (the masters, on one side) identified with the
        vertex at its image by a pytec3d.periodic.PeriodicBoundary (a translation or a rotation).

        Returns:
            The number of vertices identified with another.
        """
        from .periodic import _identify
        n = _identify(self, on.vertices().mask, boundary, tolerance)
        self._version = {k: v + 1 for k, v in self._version.items()}
        return n

    def refine(self, elements: Selection | None = None, nonconforming: bool = True, gridfunctions: tuple = ()) -> None:
        """Refine the mesh (attributes inherited by MFEM); a system must be made again (it solves the stranded coils'
        directions again). Collective.

        Args:
            elements: The elements to refine; None: all (uniform refinement).
            nonconforming: Some elements: MFEM's choice, with hanging nodes (quadrilaterals, hexahedra, wedges, a mesh
                read with ``nonconforming=True``) or by bisection (a conforming mesh of triangles or tetrahedra);
                False: by bisection.
            gridfunctions: Other grid functions to carry (e.g. a solution).

        Raises:
            ModelError: If a conforming mesh cannot be refined so: not simplices by bisection, or distributed already.
        """
        sets = [(boundary, self.sets(boundary)) for boundary in (False, True)]
        if elements is None:
            self.mesh.UniformRefinement()
        else:
            if not self.mesh.Nonconforming() and self.mesh.MeshGenerator() != 1 and (self.distributed or
                                                                                     not nonconforming):
                raise ModelError("refine: some elements of a conforming mesh that are not triangles or tetrahedra: "
                                 "before the system is made and with nonconforming=True (or read the mesh with "
                                 "nonconforming=True)")
            self.mesh.GeneralRefinement(mfem.intArray(elements.indices.tolist()), -1 if nonconforming else 0, 0)
        for boundary, named in sets:   # (MFEM's refined serial non-conforming mesh lacks them)
            for name, attributes in named.items():
                self.add_set(name, attributes, boundary)
        self._updated(gridfunctions)

    def _updated(self, gridfunctions: tuple = ()) -> None:
        """The mesh changed (refined, coarsened, rebalanced): the grid functions carried to it, each after its space (an
        update of a space already up to date does nothing), the selections made again. Collective."""
        for gf in gridfunctions:
            gf.FESpace().Update()
            gf.Update()
        self._version = {k: v + 1 for k, v in self._version.items()}

    # ---- internal ----------------------------------------------------------------------------------------------------

    @property
    def comm(self) -> Any:
        """The communicator: the mesh's (a ParMesh), else COMM_SELF (a serial model: every rank holds all of it)."""
        return self.mesh.GetComm() if self.distributed else MPI.COMM_SELF

    @property
    def _attributes(self) -> np.ndarray:
        """The attribute of each local element."""
        return _attributes(self.mesh, "elements")

    def _distribute(self, comm: Any) -> None:
        """Distribute the serial model by MFEM's partitioning (the attribute sets: copied by MFEM). Collective."""
        self.mesh = mfem.ParMesh(comm, self.mesh, self.mesh.GeneratePartitioning(comm.Get_size()))
        self._version = {k: v + 1 for k, v in self._version.items()}

    def _marker(self, attributes: Any) -> Any:
        """The attribute marker (mfem.intArray) of some attributes."""
        n = self.mesh.attributes.Max() if self.mesh.attributes.Size() else 0
        return attribute_marker(attributes, max(n, *attributes, 1))


__all__ = ["Model"]


#: The first lines of the mesh files MFEM reads (prefixes: VTK).
MESH_HEADERS = ("MFEM mesh v1.0", "MFEM mesh v1.1", "MFEM mesh v1.2", "MFEM mesh v1.3", "MFEM NC mesh v1.0",
                "MFEM NC mesh v1.1", "MFEM NURBS mesh v1.0", "MFEM NURBS mesh v1.1", "MFEM NURBS NC-patch mesh v1.0",
                "MFEM INLINE mesh v1.0", "linemesh", "areamesh2", "curved_areamesh2", "NETGEN", "NETGEN_Neutral_Format",
                "TrueGrid", "$MeshFormat")


#: The VTK cell types MFEM's reader takes: linear, full quadratic, Lagrange (vertex 1, line 3 / 21 / 68).
_VTK_TYPES = {1, 3, 5, 9, 10, 12, 13, 14, 21, 22, 24, 28, 29, 32, *range(68, 75)}


def _gzipped(path: Path) -> bool:
    """Whether the file is gzip-compressed (its magic bytes)."""
    with path.open("rb") as raw:
        return raw.read(2) == b"\x1f\x8b"


def _check_format(path: Path) -> None:
    """Raise a ModelError for a file MFEM would not read (MFEM aborts on it): by its first lines (gzip read
    through)."""
    gzipped = _gzipped(path)
    with (gzip.open(path, "rb") if gzipped else path.open("rb")) as f:
        lines = [f.readline(256).decode("latin-1").rstrip("\r\n") for _ in range(2)]
    first = lines[0]
    if first.startswith(("# vtk DataFile Version", "<VTKFile ", "<?xml")):
        with (gzip.open(path, "rb") if gzipped else path.open("rb")) as f:
            data = f.read()
        types = np.zeros(0, np.int64)   # (the cell types: legacy ASCII / binary; XML ascii, binary or appended, zlib or
        if first.startswith("# vtk"):   # not; none if not found)
            m = re.search(rb"CELL_TYPES\s+(\d+)\s*\n", data)
            if m:
                n, rest = int(m.group(1)), data[m.end():]
                types = (np.frombuffer(rest[:4 * n], dtype=">i4") if re.search(rb"^\s*BINARY", data[:512], re.M)
                         else np.array(rest.split(maxsplit=n)[:n], dtype=np.int64))
        elif m := re.search(rb'<DataArray[^>]*Name="types"[^>]*>', data):
            attr = {k.decode(): v.decode() for k, v in re.findall(rb'(\w+)="([^"]*)"', m.group(0))}
            dtype = np.dtype({"Int8": "i1", "UInt8": "u1", "Int32": "i4", "Int64": "i8", "UInt32": "u4"}.get(
                attr.get("type", "UInt8"), "u1")).newbyteorder("<" if b'"LittleEndian"' in data[:512] else ">")
            header = np.dtype("u8" if b'header_type="UInt64"' in data[:512] else "u4")
            size, fmt = header.itemsize, attr.get("format", "ascii")
            appended = re.search(rb"<AppendedData[^>]*encoding=\"(\w+)\"[^>]*>\s*_", data)
            text = raw = None   # (base64: the header and the data encoded apart when compressed)
            if fmt == "ascii":
                types = np.array(data[m.end():data.index(b"<", m.end())].split(), dtype=np.int64)
            elif fmt == "binary":
                text = data[m.end():data.index(b"<", m.end())].strip()
            elif appended:   # (from the offset after the '_' of <AppendedData>)
                raw = data[appended.end() + int(attr.get("offset", 0)):]
                if appended.group(1) == b"base64":
                    text = raw[:raw.index(b"<")].strip()
            if text is not None or raw is not None:
                if b"vtkZLibDataCompressor" not in data[:512]:
                    raw = base64.b64decode(text + b"==") if text is not None else raw
                    n = int(np.frombuffer(raw[:size], dtype=header)[0])
                    types = np.frombuffer(raw[size:size + n], dtype=dtype)
                else:
                    if text is not None:
                        blocks = int(np.frombuffer(base64.b64decode(text[:-(-3 * size // 3) * 4]), dtype=header)[0])
                        chars = -(-(3 + blocks) * size // 3) * 4
                        raw = base64.b64decode(text[:chars]) + base64.b64decode(text[chars:] + b"==")
                    blocks = int(np.frombuffer(raw[:size], dtype=header)[0])
                    sizes = np.frombuffer(raw[size * 3:size * (3 + blocks)], dtype=header).astype(np.int64)
                    start = size * (3 + blocks)
                    types = np.frombuffer(b"".join(zlib.decompress(raw[start + o:start + o + c]) for o, c in
                                                   zip(np.cumsum(sizes) - sizes, sizes)), dtype=dtype)
        bad = sorted(set(types.astype(np.int64).tolist()) - _VTK_TYPES)
        if bad:
            raise ModelError(f"{path}: VTK cell types {bad} MFEM does not read (it aborts): linear cells, the full "
                             "quadratic ones (tri6 22, tet10 24, quad9 28, hex27 29, wedge18 32) and the Lagrange "
                             "cells (68-74) - not the serendipity ones (quad8 23, hex20 25, wedge15 26, pyramid13 27): "
                             "convert them (e.g. meshio, ParaView)")
        return
    if first not in MESH_HEADERS:
        raise ModelError(f"{path}: not a mesh MFEM reads (first line {first[:40]!r}); the formats: MFEM (.mesh), Gmsh "
                         "(.msh 2.2, 4.1), VTK (.vtk, .vtu), NETGEN, TrueGrid")
    if first == "$MeshFormat" and lines[1].split()[:1] not in (["2.2"], ["4.1"]):
        raise ModelError(f"{path}: Gmsh version {lines[1].split()[:1] or '?'}; MFEM reads 2.2 and 4.1 (Gmsh: "
                         "Mesh.MshFileVersion = 4.1 or 2.2)")
