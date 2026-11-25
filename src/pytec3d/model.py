"""The finite element model: an MFEM mesh with its arrays and the model data.

* Materials: every element has one MATERIAL id, its MFEM element attribute (as MFEM's readers give it: the VTU
  ``material`` cell data, the Gmsh physical group, the attribute of an MFEM mesh). A material of the model data
  (``materials``) is a flat dict of properties: its ``domain`` (NON_CONDUCTING by default) and every parameter of the
  element types (``mur``, ``rho``, ``M``, ``turns``, ``cross_section``, ...: what were the real constants of the old
  model data are material properties too). ``materials`` reads them from the attributes; ``set_materials`` sets
  them.
* Coordinate systems: a material is given in its own frame - its property ``coordinate_system``, an id of the model
  data ``coordinate_systems`` (Cartesian, cylindrical, spherical, ...: pytec3d.coordinate_system, by type, origin,
  angles / matrix / points). Its vector and tensor properties (mur, rho, M, T, ...) are rotated to global internally
  (once: a Cartesian frame is one rotation, a curvilinear one a rotation per element at its centre). The element loads
  of its elements (Js, ...) are in its frame too.
* Model data: ``materials``, ``nonlinear_laws`` (per material id), ``coordinate_systems`` - nothing else. The
  formulation (the element type), the order and the out-of-plane length are not model data: they are given to the
  solver, which loads the model. The DOF couplings are set by the analysis after loading (``coupling``).
* Loading (``Solver.load_model``): the formulation, the order and the out-of-plane length of the solver are fixed on
  the model; a serial model is distributed (MFEM's partitioning: the selection is cleared); the materials (ids and
  properties) and the coordinate systems are frozen from then on; the element loads of the formulation get their
  arrays. Loads, boundary conditions and couplings are set after, and may change between the steps.
* Arrays: named grid functions at a location - ``"elem"`` (one value or vector per element, e.g. the element loads
  Js, the element components), ``"node"`` (one per geometric node), ``"edge"``, ``"face"``; ``array()`` gives a
  zero-copy NumPy view (rows: local entities, columns: components). Names are unique.
* Model files (``Model.read`` / ``write``): one MFEM VisIt data collection - the mesh (attribute = material), the
  arrays (e.g. the components), the attribute sets (with the mesh), the model data in its root file; VisIt / GLVis
  open it. Boundary conditions are not saved: the analysis sets them after loading. Other formats (ANSYS .cdb, VTU,
  Gmsh) are converted to it by pytec3d.convert.

Internally the model also holds its regions (the (material, element geometry) pairs, one attribute each: the
integrators of a region take the quadrature rule of its geometry; the attribute of a region is its material, except
when a material has elements of several geometries - its other geometries get attributes above every material id),
the topology of its mesh (_entities.py), the block layout of the unknowns (_blocks.py), the boundary conditions
(_boundary_conditions.py), the couplings (_couplings.py) and the current selection (selection.py).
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

from . import _entities, _library
from ._logging import Log
from ._mfem import MPI, MfemHelpers, mfem
from .errors import ModelError

#: The log of the model.
LOGGER = Log.get("pytec3d.model")


@dataclass(frozen=True)
class Region:
    """A (material, element geometry) pair of the mesh: one element attribute; its domain is the material's."""

    #: The element attribute.
    attribute: int
    #: The MATERIAL id.
    material: int
    #: The MFEM element geometry.
    geometry: int
    #: The material's domain.
    domain: str


@dataclass(frozen=True)
class Loaded:
    """What the solver fixes on the model it loads."""

    #: The formulation.
    element_type: _library.ElementType
    #: The order of the finite elements.
    order: int
    #: ``lz`` of the 2D formulations.
    out_of_plane_length: float
    #: The axis of a 3D axisymmetric formulation: (origin, unit direction).
    axis: tuple[np.ndarray, np.ndarray] = (np.zeros(3), np.array([0.0, 0.0, 1.0]))


class Model:
    """The mesh, its arrays and the model data (see the module documentation)."""

    #: The sections of the model data.
    DATA_SECTIONS: ClassVar[tuple[str, ...]] = ("materials", "nonlinear_laws", "coordinate_systems")
    #: The locations of the arrays.
    LOCATIONS: ClassVar[tuple[str, ...]] = ("node", "edge", "face", "elem")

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
        #: What the solver fixed on the model when it loaded it (None: not loaded).
        self.loaded: Loaded | None = None
        #: The data collection the model was read from (it owns the serial mesh: kept alive until loaded).
        self._source: Any = None
        #: The root file of the model files the model was read from (None: made in the script).
        self._files: Path | None = None
        self._setup(mesh, materials)
        for name, v in (element_arrays or {}).items():
            self.add_array("elem", name, v)

    # ---- the user API ------------------------------------------------------------------------------------------------

    @classmethod
    def read(cls, path: str | os.PathLike, nonconforming: bool = False) -> Model:
        """Read a model from its files (every rank the whole model: it is distributed when loaded).

        Args:
            path: The stem or the root file of the model files (an MFEM data collection: the mesh, the arrays, the
                model data, the boundary conditions and DOF loads - applied when the model is loaded).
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
        for (location, name), gf in stored.arrays.items():
            values = np.asarray(gf.GetDataArray())
            vdim = gf.FESpace().GetVDim()
            model.add_array(location, name, values if vdim == 1 else values.reshape(-1, vdim))
        model._source = stored.collection
        model._files = ModelFiles.root_path(ModelFiles._stem(path)).absolute()
        mesh = model.mesh
        LOGGER.info("Model read from '%s' (%.2f s): %dD, %s elements, %s vertices, %s boundary elements; materials %s; "
                    "arrays %s.", model._files, time.perf_counter() - start, mesh.Dimension(), f"{mesh.GetNE():,}",
                    f"{mesh.GetNV():,}", f"{mesh.GetNBE():,}", sorted({r.material for r in model._regions}) or "-",
                    ", ".join(f"{n} ({loc})" for (loc, n) in stored.arrays) or "-")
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
            data: The model data: ``materials``, ``nonlinear_laws``, ``coordinate_systems`` (the sections of the old
                model data are refused: no backward compatibility).

        Returns:
            A copy, each definition checked (a material's domain and coordinate system, each coordinate system built).

        Raises:
            ModelError: If a section is unknown or a definition is invalid.
        """
        unknown = sorted(set(data) - set(Model.DATA_SECTIONS))
        if unknown:
            hint = ""
            if "element_types" in unknown or "constants" in unknown:
                hint = (" (the formulation and the order are given to the solver - Solver(formulation, order) -, the "
                        "real constants are material properties, the domain is the material's 'domain')")
            elif "dof_couplings" in unknown:
                hint = " (the DOF couplings are set by the analysis, after loading: Model.coupling)"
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
            cs_id = props.get("coordinate_system")
            if cs_id is not None and str(cs_id) not in out.get("coordinate_systems", {}):
                raise ModelError(f"materials[{mid}]: coordinate_system {cs_id} is not in coordinate_systems")
        if out.get("coordinate_systems"):
            from .coordinate_system import CoordinateSystem
            for cs_id, spec in out["coordinate_systems"].items():
                try:
                    CoordinateSystem.from_dict(spec)
                except ValueError as err:
                    raise ModelError(f"coordinate_systems[{cs_id}]: {err}") from None
        return out

    @property
    def distributed(self) -> bool:
        """Whether the mesh is a ParMesh (the model was loaded, or made on a ParMesh)."""
        return hasattr(self.mesh, "GetComm")

    @property
    def materials(self) -> np.ndarray:
        """The MATERIAL id of each local element (a copy)."""
        return self._material_of[self._attributes]

    def set_materials(self, values: np.ndarray) -> None:
        """Set the MATERIAL ids of the local elements (their attributes). Collective.

        Args:
            values: One id (an integer >= 1) per local element.

        Raises:
            ModelError: If the model is loaded, or the ids are invalid.
        """
        self._unloaded("the materials")
        self._build_regions(self._ids(values, self.mesh.GetNE(), "MATERIAL"))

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

    def add_array(self, location: str, name: str, values: Any = None, ncomp: int = 1) -> np.ndarray:
        """Add an array (a grid function) to the model.

        Args:
            location: "elem", "node", "edge" or "face" (3D).
            name: Its name, unique (not MATERIAL: the element attribute).
            values: Its values, one row per local entity; default: zeros.
            ncomp: Its number of components when no values are given.

        Returns:
            Its zero-copy view (see :meth:`array`).

        Raises:
            ModelError: If the name is taken or MATERIAL, the location unknown, or the values have the wrong number
                of rows.
        """
        if name == "MATERIAL":
            raise ModelError("MATERIAL is the element attribute, not an array")
        n = self._count(location)
        if values is not None:
            a = np.asarray(values, dtype=float)
            if a.shape[0] != n:
                raise ModelError(f"array {name}: {a.shape[0]} rows for {n} local {location}s")
            shape = a.shape
        else:
            shape = (n,) if ncomp == 1 else (n, ncomp)
        if name in self._locations:
            raise ModelError(f"an array {name!r} exists already (at {self._locations[name]})")
        gf = self._topology.gridfunction(self._space(location, 1 if len(shape) == 1 else shape[1]))
        self._fields[name] = gf
        self._collection.RegisterField(name, gf)
        self._locations[name] = location
        view = self.array(location, name)
        if values is not None:
            view[...] = a
        return view

    def array(self, location: str, name: str) -> np.ndarray:
        """The zero-copy NumPy view of an array.

        Args:
            location: Its location.
            name: Its name.

        Returns:
            Shape (local entities,) for one component, (local entities, components) otherwise.

        Raises:
            ModelError: If there is no such array.
        """
        if not self.has_array(location, name):
            raise ModelError(f"no {location} array {name!r}")
        gf = self._fields[name]
        vdim = gf.FESpace().GetVDim()
        data = gf.GetDataArray()
        return data if vdim == 1 else data.reshape(-1, vdim)

    def has_array(self, location: str, name: str) -> bool:
        """Whether the model has an array of a name at a location."""
        return self._locations.get(name) == location

    def coupling(self, name: str, elements: np.ndarray) -> Any:
        """Couple the DOFs of a field or block on some elements: they share one value. Collective.

        After the model is loaded. Every DOF of a global field (VOLT, EMF, the 2D V) must be coupled: one coupling
        per instance (a coil, a conductor), on its elements.

        Args:
            name: A field (all its blocks) or a block (``A_z``) of an H1, L2 or global field.
            elements: Mask of the local elements: the DOFs of their closure (the field is constant on the patch, at
                any order).

        Returns:
            The coupling.

        Raises:
            CouplingError: If the field is ND / RT, or fewer than two DOFs are coupled.
            ModelError: If the model is not loaded.
        """
        from ._couplings import Coupling
        coupling = Coupling(self, name, elements)
        self._couplings.append(coupling)
        LOGGER.info("Coupling %d of %s: %s DOFs share one value.", len(self._couplings), name, f"{coupling.size:,}")
        return coupling

    def refine(self, elements: np.ndarray | None = None, nonconforming: bool = True,
               gridfunctions: tuple = ()) -> None:
        """Refine the mesh and carry the model onto it by MFEM's transfer operators. Collective.

        Every space is updated, every grid function too: the arrays and ``gridfunctions``; the boundary conditions
        are evaluated again on the new spaces (they are set on boundary attributes, which MFEM's refinement keeps).
        Element attributes (the regions, the materials) are inherited by MFEM. The selection is cleared; a solver
        must be made again.

        Args:
            elements: The local elements to refine (indices); None: all (uniform refinement).
            nonconforming: Refine non-conformingly (the mesh read with ``nonconforming=True``); else conformingly.
            gridfunctions: Other grid functions to carry (e.g. a solution).
        """
        topo = self._topology
        if nonconforming and not self.mesh.Nonconforming():
            nonconforming = False   # a conforming ParMesh cannot become non-conforming (Model.read(nonconforming=True))
        if elements is None:
            self.mesh.UniformRefinement()
        else:
            marked = MfemHelpers.int_array(np.asarray(elements, dtype=np.int32))
            self.mesh.GeneralRefinement(marked, 1 if nonconforming else 0, 0)
        # every space first (the layout's are the topology's), then every grid function (each Update uses its
        # space's update operator)
        topo.update_spaces()
        for gf in list(self._arrays.values()) + list(gridfunctions):
            gf.Update()
        self._topology = topo.refined()   # (new tables and caches; the updated spaces)
        self._layout_cache = None
        self._attribute_values = np.asarray(self.mesh.GetAttributeArray(), dtype=np.int32).reshape(-1)
        self._selection = None   # (the mesh refined in place: new elements, new centroids)
        LOGGER.info("Mesh refined (%s, %s): %s elements.", "uniformly" if elements is None else "locally",
                    "non-conforming" if nonconforming else "conforming", f"{self.comm.allreduce(self.mesh.GetNE()):,}")

    # ---- internal: the state on a mesh -------------------------------------------------------------------------------

    def _setup(self, mesh: Any, materials: np.ndarray | None = None) -> None:
        """Set the model's state on a mesh (a new one: the distributed mesh, a periodic one). Collective.

        Args:
            mesh: The mesh.
            materials: The MATERIAL id of each local element; default: the mesh attributes.
        """
        #: The MFEM mesh (a ParMesh once the model is loaded).
        self.mesh = mesh
        #: The communicator of the model's computations: the mesh's (a ParMesh), else COMM_SELF (a serial model:
        #: every rank holds all of it, its reductions are local).
        self.comm = mesh.GetComm() if self.distributed else MPI.COMM_SELF
        #: The topology of the mesh: its entities, tables, spaces and reductions.
        self._topology = _entities.Topology(mesh)
        #: The data collection whose fields are the arrays (not owning them: an owning collection owns the mesh too).
        self._collection = mfem.DataCollection("pytec3d", mesh)
        #: The location of each array, by name.
        self._locations: dict[str, str] = {}
        #: The grid function of each array, by name (kept alive here: PyMFEM does not).
        self._fields: dict[str, Any] = {}
        #: The block layout, built on first use (see :attr:`_layout`).
        self._layout_cache: Any = None
        #: The boundary conditions (_boundary_conditions.BoundaryConditions), created when the model is loaded.
        self._boundary_conditions: Any = None
        #: The couplings of DOFs (:meth:`couple`).
        self._couplings: list[Any] = []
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
        ne = pmesh.GetNE()
        attributes = np.asarray(pmesh.GetAttributeArray(), dtype=np.int64).reshape(-1) if ne else np.zeros(0, int)
        self._setup(pmesh, self._material_of[attributes])   # (the attributes of the regions back to materials)
        for (location, name), values in arrays.items():
            self.add_array(location, name, values)
        self._source = None

    def _load(self, element_type: str | int | _library.ElementType, order: int = 1,
              out_of_plane_length: float = 1.0, comm: Any = None, axis: Any = None) -> None:
        """Load the model into a system (Solver.load_model through its system). Once. Collective.

        The formulation, order and out-of-plane length are fixed; the materials and the coordinate systems are frozen;
        the domains of the materials are checked; a serial model is distributed (the selection is cleared); the
        element loads get their arrays; the boundary conditions start empty.

        Args:
            element_type: The formulation.
            order: The order of the finite elements.
            out_of_plane_length: ``lz`` of the 2D formulations (the length of a planar model, the fraction of the
                revolution of an axisymmetric one, 1: 360 degrees).
            comm: The communicator a serial model is distributed over; default: COMM_WORLD.
            axis: The axis of a 3D axisymmetric formulation, a cylindrical coordinate system (object or dict: its
                origin and local z axis); default: the global z axis.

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
        if not self.distributed:
            self._distribute(MPI.COMM_WORLD if comm is None else comm)
        for r in self._regions:
            if r.domain not in etype.supported_domains:
                raise ModelError(f"MATERIAL {r.material}: {etype.name} has no domain {r.domain} (domains: "
                                 f"{', '.join(sorted(etype.supported_domains))})")
        self.data = self._freeze(self.data)
        self.loaded = Loaded(etype, int(order), float(out_of_plane_length), self._axis(axis))
        for name, p in etype.parameters.items():
            if p.source == "element" and any(r.domain in p.domains for r in self._regions) \
                    and not self.has_array("elem", name):
                self.add_array("elem", name, ncomp=3 ** p.rank)
        from ._boundary_conditions import BoundaryConditions
        self._boundary_conditions = BoundaryConditions(self)

    def _require_loaded(self) -> Loaded:
        """What the solver fixed on the model. Raises ModelError if the model is not loaded."""
        if self.loaded is None:
            raise ModelError("the model is not loaded: Solver.load_model(model) first (the formulation, the order)")
        return self.loaded

    def _unloaded(self, what: str) -> None:
        """Check that the model is not loaded (``what`` cannot change after). Raises ModelError otherwise."""
        if self.loaded is not None:
            raise ModelError(f"{what} are fixed once the model is loaded into a system")

    # ---- internal: regions -------------------------------------------------------------------------------------------

    @property
    def _attributes(self) -> np.ndarray:
        """The region (attribute) of each local element."""
        return self._attribute_values

    def _build_regions(self, materials: np.ndarray | None = None) -> None:
        """Build the regions of the elements' materials and set them as the mesh attributes. Collective.

        The (material, geometry) pairs over all the ranks, an attribute each: the material for the lowest geometry of
        a material, attributes above every material for its other ones.

        Args:
            materials: The MATERIAL id of each local element; default: the current ones.
        """
        ne = self.mesh.GetNE()
        materials = self.materials if materials is None else materials
        geometries = self._topology.geometries("elem")   # (collective: on every rank, with elements or not)
        local = np.stack([materials, geometries], axis=1) if ne else np.zeros((0, 2), np.int64)
        unique_rows, inverse = np.unique(local, axis=0, return_inverse=True)
        pairs = sorted(set().union(*self.comm.allgather({(int(m), int(g)) for m, g in unique_rows})))
        top = max((m for m, _ in pairs), default=0)
        attribute: dict[tuple[int, int], int] = {}
        for m, g in pairs:
            if any(k[0] == m for k in attribute):
                top += 1
                attribute[(m, g)] = top
            else:
                attribute[(m, g)] = m
        materials_data = self.data.get("materials", {})
        #: The regions, by attribute.
        self._regions: list[Region] = sorted((Region(attribute[(m, g)], m, g, self._domain(materials_data, m))
                                             for m, g in pairs), key=lambda r: r.attribute)
        #: The largest attribute.
        self._n_attributes = max((r.attribute for r in self._regions), default=0)
        #: attribute -> material.
        self._material_of = np.zeros(self._n_attributes + 1, dtype=np.int64)
        for r in self._regions:
            self._material_of[r.attribute] = r.material
        row_attribute = np.array([attribute[(int(m), int(g))] for m, g in unique_rows], dtype=np.int32)
        attributes = row_attribute[np.asarray(inverse).reshape(-1)] if ne else np.zeros(0, np.int32)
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

    def _space(self, location: str, ncomp: int) -> Any:
        """The space of the arrays of a location: one DOF per element (L2_0), node (H1 of the mesh order), edge
        (Nedelec order 1) or face (Raviart-Thomas order 0); byVDIM: the view's rows are the entities."""
        topo = self._topology
        if location == "elem":
            return topo.space("l2", 0, ncomp)
        if location == "node":
            return topo.space("h1", topo.mesh_order, ncomp)
        if location == "edge":
            return topo.space("nd", 1, ncomp)
        if location == "face" and self.mesh.Dimension() == 3:
            return topo.space("rt", 0, ncomp)
        raise ModelError(f"arrays are on 'elem', 'node', 'edge' or 'face' (3D), not {location!r}")

    def _count(self, location: str) -> int:
        """The number of local entities of a location."""
        return self._topology.n_nodes if location == "node" else self._topology.n[location]

    @property
    def _arrays(self) -> dict[tuple[str, str], Any]:
        """The grid functions of the arrays, by (location, name)."""
        return {(loc, name): self._fields[name] for name, loc in self._locations.items()}

    @property
    def _element_loads(self) -> dict[str, np.ndarray]:
        """The element arrays (views), by name: the element loads are looked up here."""
        return {name: self.array(loc, name) for (loc, name) in self._arrays if loc == "elem"}

    def _material(self, material: int) -> Mapping[str, Any]:
        """The properties of a material of the model data ({} if it has none)."""
        return self.data.get("materials", {}).get(str(int(material)), {})

    def _region_parameters(self, region: Region) -> dict[str, Any]:
        """The parameters of the formulation in a region, in the material's frame: the properties of its material,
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

    def _frame(self, region: Region) -> Any:
        """The coordinate system of a region's material (its property ``coordinate_system``), None for the global
        system."""
        cs_id = self._material(region.material).get("coordinate_system")
        if cs_id is None:
            return None
        from .coordinate_system import CoordinateSystem
        return CoordinateSystem.from_dict(self._thaw(self.data["coordinate_systems"][str(int(cs_id))]))

    # ---- internal: model data helpers --------------------------------------------------------------------------------

    @staticmethod
    def _axis(spec: Any) -> tuple[np.ndarray, np.ndarray]:
        """(origin, unit direction) of an axis given as a cylindrical coordinate system (object or dict; None: z)."""
        if spec is None:
            return np.zeros(3), np.array([0.0, 0.0, 1.0])
        if not hasattr(spec, "local_to_global_cart"):
            from .coordinate_system import CoordinateSystem
            spec = CoordinateSystem.from_dict(spec)
        direction = np.asarray(spec.local_to_global_cart, dtype=float)[:, 2]
        return np.asarray(spec.origin, dtype=float), direction / np.linalg.norm(direction)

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
