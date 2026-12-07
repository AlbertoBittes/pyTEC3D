"""The finite element model: an MFEM mesh with its arrays and the model data.

* Materials: every element has one MATERIAL id, its MFEM element attribute (as MFEM's readers give it: the VTU
  ``material`` cell data, the Gmsh physical group, the attribute of an MFEM mesh). A material of the model data
  (``materials``) is a flat dict of properties: its ``domain`` (NON_CONDUCTING by default) and every parameter of the
  element types (``mur``, ``rho``, ``M``, ``turns``, ``cross_section``, ...: what were the real constants of the old
  model data are material properties too). ``materials`` reads them from the attributes; ``set_materials`` sets
  them.
* Materials as objects (pytec3d.materials: ``model.assign({id: Conductor(rho=2e-8), ...})``, ``model.material(id)``):
  typed, validated, stored as their model data entries. A material's ``orientation`` (Rotation, Cylindrical; a coil's
  Azimuthal or computed direction) is the frame of its vector and tensor properties (mur, rho, M, T, ...) and of its
  elements' loads (Js, ...): rotated to global internally (once: a Cartesian frame is one rotation, a curvilinear one a
  rotation per element at its centre; a computed coil direction, an electrokinetic solve at loading). The legacy
  selection API gives frames to element selections instead (selection.set_coordinate_system: analysis data).
* Model data: ``materials``, ``nonlinear_laws`` (per material id) - nothing else. The
  formulation (the element type), the order and the out-of-plane length are not model data: they are given to the
  system, which loads the model.
* Loading (``System.load_model``): the formulation, the order and the out-of-plane length of the system are fixed on
  the model; a serial model is distributed (MFEM's partitioning: the selection is cleared); the materials (ids and
  properties) and the element frames are frozen from then on; the element loads of the formulation get their
  arrays. Loads and boundary conditions are set after, and may change between the steps.
* Arrays: named element arrays - one value or vector per element (an order-0 L2 grid function: the element loads Js,
  element data); ``array()`` gives a zero-copy NumPy view (rows: local elements, columns: components). Names are
  unique.
* Model files (``Model.read`` / ``write``): one MFEM VisIt data collection - the mesh (attribute = material), the
  arrays (e.g. the components), the attribute sets (with the mesh), the model data in its root file; VisIt / GLVis
  open it. Boundary conditions are not saved: the analysis sets them after loading. Other formats (ANSYS .cdb, VTU,
  Gmsh) are converted to it by pytec3d.convert.

Internally the model also holds its regions (one per material, its attribute: a material may mix element
geometries, each integrated with the rule of its geometry - _native.py), the spaces shared on its mesh (_spaces.py),
the block layout of the unknowns (_blocks.py), the boundary conditions (_boundary_conditions.py), the element frames
and the current selection (selection.py).
"""

from __future__ import annotations

import copy
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar

import numpy as np

from . import _library, _spaces
from ._logging import Log
from ._mfem import MPI, MfemHelpers, mfem
from .errors import ModelError

#: The log of the model.
LOGGER = Log.get("pytec3d.model")


@dataclass(frozen=True)
class Region:
    """A material of the mesh: its element attribute (the MATERIAL id) and its domain."""

    #: The element attribute.
    attribute: int
    #: The MATERIAL id (the attribute).
    material: int
    #: The material's domain.
    domain: str


@dataclass(frozen=True)
class Loaded:
    """What the system fixes on the model it loads."""

    #: The formulation.
    element_type: _library.ElementType
    #: The order of the finite elements.
    order: int
    #: ``lz`` of the 2D formulations.
    out_of_plane_length: float


class Model:
    """The mesh, its arrays and the model data (see the module documentation)."""

    #: The sections of the model data.
    DATA_SECTIONS: ClassVar[tuple[str, ...]] = ("materials", "nonlinear_laws")
    def __init__(self, mesh: Any, data: Mapping[str, Any] | None = None, materials: np.ndarray | None = None,
                 element_arrays: Mapping[str, np.ndarray] | None = None) -> None:
        """Create a model.

        Args:
            mesh: A serial MFEM Mesh (every rank holds the same serial model; distributed when the model is loaded) or
                a ParMesh.
            data: The model data (see :meth:`check_data`).
            materials: The MATERIAL id of each (local) element; default: the mesh attributes.
            element_arrays: Element arrays to add, by name (see :meth:`add_array`).

        Raises:
            ModelError: If the model data or the materials are invalid.
        """
        #: The model data: a checked copy (read-only once the model is loaded).
        self.data = self.check_data(data or {})
        #: What the system fixed on the model when it loaded it (None: not loaded).
        self.loaded: Loaded | None = None
        #: The data collection the model was read from (it owns the serial mesh: kept alive until loaded).
        self._source: Any = None
        #: The root file of the model files the model was read from (None: made in the script).
        self._files: Path | None = None
        #: The circuit (pytec3d.circuit.Circuit.attach), given before loading; None: none.
        self._circuit: Any = None
        #: The cuts (selection.set_cut, before loading): per cut layer material, its side - a boundary attribute set
        #: name or boundary attributes (where zeta = 1: the current's positive direction crosses the layer to it).
        self._cuts: dict[int, Any] = {}
        #: The frames of the elements (the materials' orientations, selection.set_coordinate_system), by index: 0 is the
        #: global system (None). Analysis data: not in the model files.
        self._coordinate_systems: list[Any] = [None]
        self._setup(mesh, materials)
        for name, v in (element_arrays or {}).items():
            self.add_array(name, v)

    # ---- the user API ------------------------------------------------------------------------------------------------

    @classmethod
    def read(cls, path: str | os.PathLike, nonconforming: bool = False) -> Model:
        """Read a model from its files (every rank the whole model: it is distributed when loaded).

        Args:
            path: The stem or the root file of the model files (an MFEM data collection: the mesh, the arrays, the
                model data).
            nonconforming: Make the mesh non-conforming (adaptive refinement of hexahedra and quadrilaterals).

        Returns:
            The serial model.

        Raises:
            FileNotFoundError: If there are no model files.
            ModelError: If the model data is invalid.
        """
        from ._storage import ModelFiles
        start = time.perf_counter()
        stored = ModelFiles.read(path, nonconforming)
        model = cls(stored.mesh, stored.data)
        for name, gf in stored.arrays.items():
            values = np.asarray(gf.GetDataArray())
            vdim = gf.FESpace().GetVDim()
            model.add_array(name, values if vdim == 1 else values.reshape(-1, vdim))
        model._source = stored.collection
        model._files = ModelFiles.root_path(ModelFiles._stem(path)).absolute()
        mesh = model.mesh
        LOGGER.info("Model read from '%s' (%.2f s): %dD, %s elements, %s vertices, %s boundary elements; materials %s; "
                    "arrays %s.", model._files, time.perf_counter() - start, mesh.Dimension(), f"{mesh.GetNE():,}",
                    f"{mesh.GetNV():,}", f"{mesh.GetNBE():,}", sorted({r.material for r in model._regions}) or "-",
                    ", ".join(stored.arrays) or "-")
        return model

    def write(self, stem: str | os.PathLike) -> Path:
        """Write the model files. Collective.

        One MFEM data collection ``<stem>`` (VisIt / GLVis open it): the serial mesh (attribute = material; the
        boundary elements and attribute sets), the arrays, the model data. A loaded (distributed) model is gathered on
        rank 0 (the elements numbered by rank); a serial one is written as it is.

        Args:
            stem: The stem of the files.

        Returns:
            The root file.
        """
        from ._storage import ModelFiles
        root = ModelFiles.root_path(stem)
        if not self.distributed:
            if MPI.COMM_WORLD.Get_rank() == 0:
                ModelFiles.write(stem, self.mesh, self._thaw(self.data), self._arrays)
            MPI.COMM_WORLD.Barrier()
            LOGGER.debug("Serial model written to '%s': %d array(s).", root, len(self._arrays))
            return root
        comm = self.comm
        # one serial mesh and its grid functions on rank 0 (ParMesh.SaveAsOne duplicates the vertices of the
        # partition interfaces: a non-conforming mesh); GetSerial* are collective
        serial = self.mesh.GetSerialMesh(0)
        arrays = {key: gf.GetSerialGridFunction(0, serial) for key, gf in self._arrays.items()}
        materials = comm.gather(self.materials, root=0)   # the serial mesh: the ranks' elements one after the other
        if comm.Get_rank() == 0:
            self._set_attributes(serial, np.concatenate(materials))
            for kind in ("attribute_sets", "bdr_attribute_sets"):   # the named sets (MFEM's copy may lack them)
                source, target = getattr(self.mesh, kind), getattr(serial, kind)
                for name in source.GetAttributeSetNames():
                    target.SetAttributeSet(name, source.GetAttributeSet(name))
            ModelFiles.write(stem, serial, self._thaw(self.data), arrays)
        comm.Barrier()
        LOGGER.debug("Loaded model gathered and written to '%s': %d array(s).", root, len(arrays))
        return root

    @staticmethod
    def check_data(data: Mapping[str, Any]) -> dict[str, Any]:
        """Check the model data.

        Args:
            data: The model data: ``materials``, ``nonlinear_laws`` (the sections of the old model data are refused: no
                backward compatibility).

        Returns:
            A copy, each definition checked (a material's domain).

        Raises:
            ModelError: If a section is unknown or a definition is invalid.
        """
        unknown = sorted(set(data) - set(Model.DATA_SECTIONS))
        if unknown:
            hint = ""
            if "element_types" in unknown or "constants" in unknown:
                hint = (" (the formulation and the order are given to the system - LinearSystem(formulation, "
                        "order) -, the real constants are material properties, the domain is the material's 'domain')")
            elif "dof_couplings" in unknown:
                hint = " (the DOF couplings are retired: scalar DOFs per material, pytec3d.circuit)"
            elif "coordinate_systems" in unknown:
                hint = " (a material's frame is its orientation: pytec3d.materials)"
            raise ModelError(f"model data: unknown sections {unknown}; the sections are "
                             f"{', '.join(Model.DATA_SECTIONS)}{hint}")
        out = copy.deepcopy(dict(data))
        for key, section in out.items():
            if not isinstance(section, Mapping):
                raise ModelError(f"model data: {key} must be a dict by id")
        for mid, props in out.get("materials", {}).items():
            if not str(mid).isdigit() or int(mid) < 1:
                raise ModelError(f"materials[{mid}]: material ids are integers >= 1 (MFEM element attributes)")
            if not isinstance(props, Mapping):
                raise ModelError(f"materials[{mid}]: a dict of properties")
            Model._domain(out["materials"], int(mid))
            if "coordinate_system" in props:
                raise ModelError(f"materials[{mid}]: coordinate_system is not a material property (its orientation "
                                 f"is: pytec3d.materials)")
            from .materials import ComputedDirection, Orientation
            if "orientation" in props:
                Orientation.from_data(props["orientation"])
            if "direction" in props:
                try:
                    ComputedDirection(**dict(props["direction"]))
                except (TypeError, ValueError) as err:
                    raise ModelError(f"materials[{mid}]: direction: {err}") from None
        return out

    @property
    def distributed(self) -> bool:
        """Whether the mesh is a ParMesh (the model was loaded, or made on a ParMesh)."""
        return hasattr(self.mesh, "GetComm")

    @property
    def materials(self) -> np.ndarray:
        """The MATERIAL id of each local element (its attribute; a copy)."""
        return self._attributes.astype(np.int64)

    def set_materials(self, values: np.ndarray) -> None:
        """Set the MATERIAL ids of the local elements (their attributes). Collective.

        Args:
            values: One id (an integer >= 1) per local element.

        Raises:
            ModelError: If the model is loaded, or the ids are invalid.
        """
        self._unloaded("the materials")
        self._build_regions(self._ids(values, self.mesh.GetNE(), "MATERIAL"))

    def assign(self, materials: Mapping[int, Any]) -> None:
        """Give materials (pytec3d.materials: Material, Conductor, Coil, ...) to MATERIAL ids, before the model is
        loaded: their entries of the model data (``materials``, their laws in ``nonlinear_laws``) are replaced.

        Args:
            materials: The material of each id.

        Raises:
            ModelError: If the model is loaded, an id is not an integer >= 1 or a value is not a material.
        """
        from .materials import Material
        self._unloaded("the materials")
        data = self._thaw(self.data)
        for mid, material in materials.items():
            if not isinstance(material, Material):
                raise ModelError(f"MATERIAL {mid}: a pytec3d.materials material, got {type(material).__name__}")
            if int(mid) < 1 or int(mid) != mid:
                raise ModelError(f"MATERIAL {mid}: material ids are integers >= 1 (MFEM element attributes)")
            data.setdefault("materials", {})[str(int(mid))] = material.to_data()
            laws = data.setdefault("nonlinear_laws", {})
            law = material.nonlinear_law()
            if law is not None:
                laws[str(int(mid))] = law.entries()
            else:
                laws.pop(str(int(mid)), None)
        if not data.get("nonlinear_laws"):
            data.pop("nonlinear_laws", None)
        self.data = self.check_data(data)
        self._build_regions()

    def material(self, material: int) -> Any:
        """The typed material (pytec3d.materials) of a MATERIAL id, from the model data.

        Raises:
            ModelError: If the id has no entry in the model data, or its entry is invalid.
        """
        from .materials import Material
        props = self.data.get("materials", {}).get(str(int(material)))
        if props is None:
            raise ModelError(f"MATERIAL {material} has no entry in the model data")
        return Material.from_data(props, self.data.get("nonlinear_laws", {}).get(str(int(material))))

    @property
    def element_type(self) -> _library.ElementType:
        """The formulation of the loaded model.

        Raises:
            ModelError: If the model is not loaded.
        """
        return self._require_loaded().element_type

    @property
    def order(self) -> int:
        """The order of the finite elements of the loaded model.

        Raises:
            ModelError: If the model is not loaded.
        """
        return self._require_loaded().order

    @property
    def lz(self) -> float:
        """The out-of-plane length ``lz`` of the loaded model (2D formulations).

        Raises:
            ModelError: If the model is not loaded.
        """
        return self._require_loaded().out_of_plane_length

    def add_array(self, name: str, values: Any = None, ncomp: int = 1) -> np.ndarray:
        """Add an element array (an order-0 L2 grid function: one value or vector per element) to the model.

        Args:
            name: Its name, unique (not MATERIAL: the element attribute).
            values: Its values, one row per local element; default: zeros.
            ncomp: Its number of components when no values are given.

        Returns:
            Its zero-copy view (see :meth:`array`).

        Raises:
            ModelError: If the name is taken or MATERIAL, or the values have the wrong number of rows.
        """
        if name == "MATERIAL":
            raise ModelError("MATERIAL is the element attribute, not an array")
        n = self.mesh.GetNE()
        if values is not None:
            a = np.asarray(values, dtype=float)
            if a.shape[0] != n:
                raise ModelError(f"array {name}: {a.shape[0]} rows for {n} local elements")
            shape = a.shape
        else:
            shape = (n,) if ncomp == 1 else (n, ncomp)
        if name in self._fields:
            raise ModelError(f"an array {name!r} exists already")
        gf = self._spaces.gridfunction(self._spaces.space("l2", 0, 1 if len(shape) == 1 else shape[1]))
        self._fields[name] = gf
        self._collection.RegisterField(name, gf)
        view = self.array(name)
        if values is not None:
            view[...] = a
        return view

    def array(self, name: str) -> np.ndarray:
        """The zero-copy NumPy view of an element array.

        Args:
            name: Its name.

        Returns:
            Shape (local elements,) for one component, (local elements, components) otherwise.

        Raises:
            ModelError: If there is no such array.
        """
        if name not in self._fields:
            raise ModelError(f"no array {name!r}")
        gf = self._fields[name]
        vdim = gf.FESpace().GetVDim()
        data = gf.GetDataArray()
        return data if vdim == 1 else data.reshape(-1, vdim)

    def has_array(self, name: str) -> bool:
        """Whether the model has an element array of a name."""
        return name in self._fields

    def refine(self, elements: np.ndarray | None = None, nonconforming: bool = True,
               gridfunctions: tuple = ()) -> None:
        """Refine the mesh and carry the model onto it by MFEM's transfer operators. Collective.

        Every space is updated, every grid function too: the arrays and ``gridfunctions``; the boundary conditions
        are evaluated again on the new spaces (they are set on boundary attributes, which MFEM's refinement keeps).
        Element attributes (the regions, the materials) are inherited by MFEM. The selection is cleared; a system
        must be made again.

        Args:
            elements: The local elements to refine (indices); None: all (uniform refinement).
            nonconforming: Refine non-conformingly (the mesh read with ``nonconforming=True``); else conformingly.
            gridfunctions: Other grid functions to carry (e.g. a solution).
        """
        if nonconforming and not self.mesh.Nonconforming():
            nonconforming = False   # a conforming ParMesh cannot become non-conforming (Model.read(nonconforming=True))
        if elements is None:
            self.mesh.UniformRefinement()
        else:
            marked = MfemHelpers.int_array(np.asarray(elements, dtype=np.int32))
            self.mesh.GeneralRefinement(marked, 1 if nonconforming else 0, 0)
        # every space first (the layout's are the model's), then every grid function (each Update uses its space's
        # update operator)
        self._spaces.update()
        for gf in [*self._arrays.values(), self._frame_field, *gridfunctions]:
            gf.Update()
        self._layout_cache = None
        self._attribute_values = np.asarray(self.mesh.GetAttributeArray(), dtype=np.int32).reshape(-1)
        self._selection = None   # (the mesh refined in place: new elements, new centroids)
        LOGGER.info("Mesh refined (%s, %s): %s elements.", "uniformly" if elements is None else "locally",
                    "non-conforming" if nonconforming else "conforming", f"{self.comm.allreduce(self.mesh.GetNE()):,}")

    # ---- the entities and the setup on them (pytec3d.entities) -------------------------------------------------------

    @property
    def elements(self) -> Any:
        """Every local element, as an :class:`~pytec3d.entities.Entities` to refine (``.attribute(2)``,
        ``.where(...)``) and combine."""
        from .entities import Entities
        return Entities.all(self, "elements")

    @property
    def boundary(self) -> Any:
        """Every local boundary element (faces in 3D, edges in 2D), as an Entities."""
        from .entities import Entities
        return Entities.all(self, "boundary")

    @property
    def vertices(self) -> Any:
        """Every local vertex, as an Entities."""
        from .entities import Entities
        return Entities.all(self, "vertices")

    def set_attribute(self, value: Any, on: Any) -> None:
        """Set the attribute of elements (their material) or boundary elements, before the model is loaded.

        Args:
            value: One attribute (an integer >= 1), or one per entity of the set (in increasing order).
            on: An Entities of elements or boundary elements.
        """
        from . import selection
        from .entities import KINDS, Scope
        with Scope(self, on):
            selection.set_attribute(self, value, location=KINDS[on.kind])

    def add_set(self, name: str, on: Any) -> None:
        """Name an attribute set (elements) or a boundary attribute set, before the model is loaded: created, or
        replaced. Saved with the mesh.

        Args:
            name: The set's name.
            on: An Entities of elements or boundary elements holding whole attributes, or the attributes of an
                attribute set (a list of material ids).
        """
        from . import selection
        from .entities import KINDS, Entities, Scope
        if isinstance(on, Entities):
            with Scope(self, on):
                selection.set_attribute_set(self, name, location=KINDS[on.kind])
        else:
            selection.set_attribute_set(self, name, attributes=on, location="elem")

    def add_boundary_set(self, name: str, attributes: Any) -> None:
        """Name a boundary attribute set from boundary attributes, before the model is loaded."""
        from . import selection
        selection.set_attribute_set(self, name, attributes=attributes, location="boundary")

    def remove_set(self, name: str, boundary: bool = False) -> None:
        """Delete a named attribute set (``boundary=True``: a boundary attribute set), before the model is loaded."""
        from . import selection
        selection.delete_attribute_set(self, name, location="boundary" if boundary else "elem")

    def sets(self, boundary: bool = False) -> dict[str, np.ndarray]:
        """The named attribute sets (``boundary=True``: boundary attribute sets): their attributes by name."""
        from . import selection
        return selection.attribute_sets(self, "boundary" if boundary else "elem")

    def generate_boundary(self, attribute: int, around: Any = None, on: Any = None, other: Any = None,
                          outward_from: Any = None) -> Any:
        """Generate boundary elements on faces, before the model is loaded: around a set of elements (the faces of
        exactly one of them, oriented outward; ``other``: None all, "exterior", "interior", or the attributes of the
        elements on the other side), or on a set of vertices (the faces whose vertices are all in it, oriented
        outward from the elements of the attributes ``outward_from``). A face with a boundary element keeps it,
        relabelled.

        Args:
            attribute: Their boundary attribute (an integer >= 1).
            around: An Entities of elements.
            on: An Entities of vertices.
            other: See above (``around`` only).
            outward_from: See above (``on`` only).

        Returns:
            The boundary elements generated or relabelled (an Entities, on the new boundary).
        """
        from . import selection
        from .entities import Entities, Scope
        if (around is None) == (on is None):
            raise ValueError("generate_boundary: around= a set of elements, or on= a set of vertices")
        target = around if around is not None else on
        if target.kind != ("elements" if around is not None else "vertices"):
            raise ValueError(f"generate_boundary: around= takes elements, on= vertices, not {target.kind}")
        with Scope(self, target) as scope:
            selection.generate_boundary(self, attribute, other=other, location="elem" if around is not None
                                        else "vertex", outward_from=outward_from)
            out = scope.masks["boundary"].copy()
        return Entities(self, "boundary", out)

    def add_cut(self, material: int, side: Any) -> None:
        """Declare a cut, before the model is loaded: a cut layer (a CUT_LAYER material spanning a hole of a
        conductor) and its side, the boundary elements on one of its faces (zeta = 1 there). The cut's current
        ``ICUT`` is positive across the layer towards the side.

        Args:
            material: The cut layer's material.
            side: Boundary elements (an Entities: whole attributes), a boundary attribute set name, or attribute(s).
        """
        from . import selection
        from .entities import boundary_attributes
        selection.set_cut(self, material, boundary_attributes(side))

    def make_periodic(self, transform: Any, on: Any, tolerance: float = 1e-6) -> int:
        """Make the serial model periodic, before it is loaded: each vertex of a set (the masters, on one side) is
        identified with the vertex at its image by a transform (pytec3d.periodic.Periodic: a translation, or a
        rotation). Any set made on the model before is invalid afterwards (a new mesh).

        Args:
            transform: The Periodic transform.
            on: The master vertices (an Entities of vertices).
            tolerance: The distance within which an image matches a vertex.

        Returns:
            The number of vertices identified with another.
        """
        return transform.apply(self, on, tolerance)

    # ---- internal: the state on a mesh -------------------------------------------------------------------------------

    def _setup(self, mesh: Any, materials: np.ndarray | None = None, frames: np.ndarray | None = None) -> None:
        """Set the model's state on a mesh (a new one: the distributed mesh, a periodic one). Collective.

        Args:
            mesh: The mesh.
            materials: The MATERIAL id of each local element; default: the mesh attributes.
            frames: The frame index of each local element; default: the global system.
        """
        #: The MFEM mesh (a ParMesh once the model is loaded).
        self.mesh = mesh
        #: The communicator of the model's computations: the mesh's (a ParMesh), else COMM_SELF (a serial model:
        #: every rank holds all of it, its reductions are local).
        self.comm = mesh.GetComm() if self.distributed else MPI.COMM_SELF
        #: The spaces shared on the mesh (arrays, the layout's), the element geometries and centres.
        self._spaces = _spaces.Spaces(mesh)
        #: The data collection whose fields are the arrays (not owning them: an owning collection owns the mesh too).
        self._collection = mfem.DataCollection("pytec3d", mesh)
        #: The grid function of each array, by name (kept alive here: PyMFEM does not).
        self._fields: dict[str, Any] = {}
        #: The block layout, built on first use (see :attr:`_layout`).
        self._layout_cache: Any = None
        #: The boundary conditions (_boundary_conditions.BoundaryConditions), created when the model is loaded.
        self._boundary_conditions: Any = None
        #: The boundary fluxes (_boundary_loads.BoundaryLoads), created when the model is loaded.
        self._boundary_loads: Any = None
        #: The point loads and the fixed scalar DOFs (_dof_loads), created when the model is loaded.
        self._point_loads: Any = None
        self._dof_values: Any = None
        #: The frame of each local element, its index in :attr:`_coordinate_systems`: an order-0 L2 grid function
        #: (carried by the distribution and the refinements; not registered: not in the model files).
        self._frame_field = self._spaces.gridfunction(self._spaces.space("l2", 0, 1))
        if frames is not None:
            self._frame_field.GetDataArray()[:] = frames
        #: The current element selection (selection.ElementSelection), created on first use; a new mesh starts a new
        #: one.
        self._selection: Any = None
        n = mesh.GetNE()
        if materials is None:   # the attributes of the mesh are its materials
            materials = np.asarray(mesh.GetAttributeArray(), dtype=np.int64).reshape(-1) if n else np.zeros(0, int)
        self._build_regions(self._ids(materials, n, "MATERIAL"))

    def _distribute(self, comm: Any) -> None:
        """Distribute the serial model by MFEM's partitioning: the ParMesh (the rank's elements: the serial ones of
        its part, in order), the arrays (the attribute sets: copied by MFEM); the selection cleared.
        Collective."""
        serial = self.mesh
        start = time.perf_counter()
        partitioning = serial.GeneratePartitioning(comm.Get_size())
        pmesh = mfem.ParMesh(comm, serial, partitioning)
        LOGGER.debug("Model distributed over %d rank(s) (MFEM's partitioning, %.2f s).", comm.Get_size(),
                     time.perf_counter() - start)

        def local(gf: Any) -> np.ndarray:
            values = mfem.ParGridFunction(pmesh, gf, partitioning).GetDataArray().copy()
            vdim = gf.FESpace().GetVDim()
            return values if vdim == 1 else values.reshape(-1, vdim)

        arrays = {key: local(gf) for key, gf in self._arrays.items()}
        frames = local(self._frame_field)
        ne = pmesh.GetNE()
        attributes = np.asarray(pmesh.GetAttributeArray(), dtype=np.int64).reshape(-1) if ne else np.zeros(0, int)
        self._setup(pmesh, attributes, frames)
        for name, values in arrays.items():
            self.add_array(name, values)
        self._source = None

    def _load(self, element_type: str | int | _library.ElementType, order: int = 1,
              out_of_plane_length: float = 1.0, comm: Any = None) -> None:
        """Load the model into a system (System.load_model). Once. Collective.

        The formulation, order and out-of-plane length are fixed; the materials and the element frames are frozen;
        the domains of the materials are checked; a serial model is distributed (the selection is cleared); the
        element loads get their arrays; the boundary conditions start empty.

        Args:
            element_type: The formulation.
            order: The order of the finite elements.
            out_of_plane_length: ``lz`` of the 2D formulations (the length of a planar model, the fraction of the
                revolution of an axisymmetric one, 1: 360 degrees).
            comm: The communicator a serial model is distributed over; default: COMM_WORLD.

        Raises:
            ModelError: If the model is loaded already, the formulation's dimension is not the mesh's, the order is
                below 1, or a material's domain is not one of the formulation.
        """
        if self.loaded is not None:
            raise ModelError(f"the model is already loaded (formulation {self.loaded.element_type.name})")
        etype = (element_type if isinstance(element_type, _library.ElementType)
                 else _library.Library.element_type(element_type))
        if etype.dimension != self.mesh.Dimension():
            raise ModelError(f"{etype.name} is a {etype.dimension}D formulation, the mesh is {self.mesh.Dimension()}D")
        if int(order) < 1:
            raise ModelError("the order must be >= 1")
        self._build_regions()   # the domains of the materials as they are now
        self._orient()
        if not self.distributed:
            self._distribute(MPI.COMM_WORLD if comm is None else comm)
        for r in self._regions:
            if r.domain not in etype.supported_domains:
                raise ModelError(f"MATERIAL {r.material}: {etype.name} has no domain {r.domain} (domains: "
                                 f"{', '.join(sorted(etype.supported_domains))})")
        self.data = self._freeze(self.data)
        self.loaded = Loaded(etype, int(order), float(out_of_plane_length))
        for name, p in etype.parameters.items():
            if p.source == "element" and any(r.domain in p.domains for r in self._regions) \
                    and not self.has_array(name):
                self.add_array(name, ncomp=3 ** p.rank)
        from ._boundary_conditions import BoundaryConditions
        from ._boundary_loads import BoundaryLoads
        from ._dof_loads import DofValues, PointLoads
        self._boundary_conditions = BoundaryConditions(self)
        self._boundary_loads = BoundaryLoads(self)
        self._point_loads = PointLoads(self)
        self._dof_values = DofValues(self)

    def _orient(self) -> None:
        """Give the elements of the materials with an orientation their frame.

        Raises:
            ModelError: If some of those elements have a frame already (selection.set_coordinate_system).
        """
        from .materials import Orientation
        materials = self.materials
        for mid, props in self.data.get("materials", {}).items():
            if "orientation" not in props:
                continue
            frame = Orientation.from_data(props["orientation"])
            elements = materials == int(mid)
            if self.comm.allreduce(int(np.any(self._frames[elements] != 0)), op=MPI.MAX):
                raise ModelError(f"MATERIAL {mid}: its orientation, and a frame of selection.set_coordinate_system")
            self._set_frame(elements, frame)

    def _require_loaded(self) -> Loaded:
        """What the system fixed on the model. Raises ModelError if the model is not loaded."""
        if self.loaded is None:
            raise ModelError("the model is not loaded: System.load_model(model) first (the formulation, the order)")
        return self.loaded

    def _unloaded(self, what: str) -> None:
        """Check that the model is not loaded (``what`` cannot change after). Raises ModelError otherwise."""
        if self.loaded is not None:
            raise ModelError(f"{what} are fixed once the model is loaded into a system")

    # ---- internal: regions -------------------------------------------------------------------------------------------

    @property
    def _attributes(self) -> np.ndarray:
        """The attribute (the MATERIAL id) of each local element."""
        return self._attribute_values

    def _build_regions(self, materials: np.ndarray | None = None) -> None:
        """Build the regions of the elements' materials (the materials over all the ranks) and set them as the mesh
        attributes. Collective.

        Args:
            materials: The MATERIAL id of each local element; default: the current ones.
        """
        ne = self.mesh.GetNE()
        materials = self.materials if materials is None else np.asarray(materials, dtype=np.int64)
        present = sorted(set().union(*self.comm.allgather(set(np.unique(materials).tolist()))))
        materials_data = self.data.get("materials", {})
        #: The regions, by attribute (one per material).
        self._regions: list[Region] = [Region(int(m), int(m), self._domain(materials_data, int(m))) for m in present]
        #: The largest attribute.
        self._n_attributes = max(present, default=0)
        attributes = materials.astype(np.int32) if ne else np.zeros(0, np.int32)
        current = np.asarray(self.mesh.GetAttributeArray(), dtype=np.int32).reshape(-1) if ne else attributes
        changed = int(not np.array_equal(current, attributes))
        if self.comm.allreduce(changed, op=MPI.MAX):   # (SetAttributes is collective on a ParMesh)
            self._set_attributes(self.mesh, attributes)
        #: The attribute of each local element.
        self._attribute_values = attributes.astype(np.int32)

    def _marker(self, regions: list[Region] | set[int]) -> Any:
        """The attribute marker (mfem.intArray) of some regions (or attribute numbers)."""
        wanted = [r.attribute if isinstance(r, Region) else int(r) for r in regions]
        n = max(self._n_attributes, self.mesh.attributes.Max() if self.mesh.attributes.Size() else 0)
        return MfemHelpers.attribute_marker(wanted, n)

    @staticmethod
    def _set_attributes(mesh: Any, attributes: np.ndarray) -> None:
        """Set the attribute of every element of a mesh, then MFEM's list of attributes.

        PyMFEM's attribute array is a copy: the elements whose attribute changes are set one by one (SetAttribute,
        ~0.4 us each). Collective on a ParMesh (SetAttributes): every rank calls it.

        Args:
            mesh: The (Par)Mesh.
            attributes: Shape (n_elements,): the attribute of each local element.

        Raises:
            ValueError: If there is not one attribute per element.
        """
        new = np.asarray(attributes, dtype=np.int32).reshape(-1)
        if new.size != mesh.GetNE():
            raise ValueError(f"{new.size} attributes for {mesh.GetNE()} elements")
        current = np.asarray(mesh.GetAttributeArray(), dtype=np.int32).reshape(-1) if new.size else new
        for e in np.nonzero(current != new)[0].tolist():
            mesh.SetAttribute(e, int(new[e]))
        mesh.SetAttributes()

    # ---- internal: the loaded model ----------------------------------------------------------------------------------

    @property
    def _layout(self) -> Any:
        """The blocks of unknowns of the DOF fields of the loaded model (built on first use; again after refine)."""
        self._require_loaded()
        if self._layout_cache is None:
            from ._blocks import BlockLayout
            self._layout_cache = BlockLayout(self)
        return self._layout_cache

    # ---- internal: arrays and material properties --------------------------------------------------------------------

    @property
    def _arrays(self) -> dict[str, Any]:
        """The grid functions of the element arrays, by name."""
        return dict(self._fields)

    @property
    def _element_loads(self) -> dict[str, np.ndarray]:
        """The element arrays (views), by name: the element loads are looked up here."""
        return {name: self.array(name) for name in self._fields}

    def _material(self, material: int) -> Mapping[str, Any]:
        """The properties of a material of the model data ({} if it has none)."""
        return self.data.get("materials", {}).get(str(int(material)), {})

    def _region_parameters(self, region: Region) -> dict[str, Any]:
        """The parameters of the formulation in a region, in its elements' frame: the properties of its material,
        else the defaults; undefined ones are absent."""
        etype = self.element_type
        props = self._material(region.material)
        out: dict[str, Any] = {}
        for name, p in etype.parameters.items():
            if region.domain not in p.domains or p.source != "material":
                continue
            value = props.get(name, p.default)
            if value is not None:
                out[name] = self._shaped(value, p.rank, name)
        return out

    @property
    def _frames(self) -> np.ndarray:
        """The frame index of each local element (0: the global system; see :attr:`_coordinate_systems`)."""
        return np.rint(self._frame_field.GetDataArray()).astype(np.int64)

    def _set_frame(self, elements: np.ndarray, coordinate_system: Any) -> None:
        """Give some local elements a frame, before the model is loaded.

        Args:
            elements: Mask of the local elements.
            coordinate_system: A coordinate system (pytec3d.coordinate_system, or its dict); None: the global one.

        Raises:
            ModelError: If the model is loaded, or the coordinate system is invalid.
        """
        self._unloaded("the coordinate systems of the elements")
        cs = coordinate_system
        if cs is not None and not hasattr(cs, "local_to_global_cart") and not hasattr(cs, "element_matrices"):
            from .coordinate_system import CoordinateSystem
            try:
                cs = CoordinateSystem.from_dict(cs)
            except ValueError as err:
                raise ModelError(f"coordinate system: {err}") from None
        index = next((k for k, c in enumerate(self._coordinate_systems) if c is cs), None)
        if index is None:
            index = len(self._coordinate_systems)
            self._coordinate_systems.append(cs)
        self._frame_field.GetDataArray()[np.asarray(elements, dtype=bool)] = index

    # ---- internal: model data helpers --------------------------------------------------------------------------------

    @staticmethod
    def _domain(materials: Mapping[str, Any], material: int) -> str:
        """The domain of a material: a name or its index in domains.json; NON_CONDUCTING by default.

        Raises:
            ModelError: If the domain is unknown.
        """
        value = materials.get(str(int(material)), {}).get("domain", 0)
        try:
            name = _library.Library.domain_name(int(value) if isinstance(value, (int, np.integer)) else str(value))
        except IndexError:
            raise ModelError(f"MATERIAL {material}: unknown domain index {value}") from None
        if name not in _library.Library.domains():
            raise ModelError(f"MATERIAL {material}: unknown domain {value!r} ({', '.join(_library.Library.domains())})")
        return name

    @staticmethod
    def _ids(values: Any, n: int, name: str, minimum: int = 1) -> np.ndarray:
        """Integer ids, one per local element, checked (>= minimum). Raises ModelError otherwise."""
        v = np.asarray(values)
        if v.shape != (n,):
            raise ModelError(f"the {name} ids have shape {v.shape}, the mesh {n} local elements")
        if v.size and not np.array_equal(v, np.rint(v)):
            raise ModelError(f"the {name} ids are integers")
        v = v.astype(np.int64)
        if v.size and int(v.min()) < minimum:
            raise ModelError(f"the {name} ids are integers >= {minimum}")
        return v

    @staticmethod
    def _freeze(obj: Any) -> Any:
        """A read-only copy of the model data (dicts: mapping proxies, lists: tuples, arrays: read-only)."""
        if isinstance(obj, Mapping):
            return MappingProxyType({k: Model._freeze(v) for k, v in obj.items()})
        if isinstance(obj, (list, tuple)):
            return tuple(Model._freeze(v) for v in obj)
        if isinstance(obj, np.ndarray):
            a = obj.copy()
            a.flags.writeable = False
            return a
        return obj

    @staticmethod
    def _thaw(obj: Any) -> Any:
        """A JSON-ready copy of (frozen) model data."""
        if isinstance(obj, Mapping):
            return {k: Model._thaw(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [Model._thaw(v) for v in obj]
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    @staticmethod
    def _shaped(value: Any, rank: int, name: str) -> Any:
        """A material property of a rank: a number stands for a vector with equal components or an isotropic tensor.

        Raises:
            ModelError: If a number is expected and the value is not one.
        """
        a = np.asarray(value, dtype=float)
        if rank == 0:
            if a.ndim != 0:
                raise ModelError(f"the parameter {name} is a number, got {value!r}")
            return float(a)
        if rank == 1:
            return np.full(3, float(a)) if a.ndim == 0 else a.reshape(3)
        return np.eye(3) * float(a) if a.ndim == 0 else a.reshape(3, 3)
