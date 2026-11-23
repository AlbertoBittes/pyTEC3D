"""The finite element model: an MFEM parallel mesh with its arrays and the model data.

* Materials: every element has one MATERIAL id, its MFEM element attribute (as MFEM's readers give it: the VTU
  ``material`` cell data, the Gmsh physical group, the attribute of an MFEM mesh). A material of the model data
  (``materials``) is a flat dict of properties: its ``domain`` (NON_CONDUCTING by default) and every parameter of the
  element types (``mur``, ``rho``, ``M``, ``turns``, ``cross_section``, ...: what were the real constants of the old
  model data are material properties too). ``materials`` reads them from the attributes; ``set_materials`` sets
  them.
* Regions: the (material, element geometry) pairs of the mesh, one attribute each: the integrators of a region take the
  quadrature rule of its geometry. The attribute of a region is its material, except when a material has elements of
  several geometries (hexahedra and wedges): its other geometries get attributes above every material id. The model
  files keep attribute = material.
* Coordinate systems: a material is given in its own frame - its property ``coordinate_system``, an id of the model
  data ``coordinate_systems`` (Cartesian, cylindrical, spherical, ...: pytec3d.coordinate_system, by type, origin,
  angles / matrix / points; ``frame``). Its vector and tensor properties (mur, rho, M, T, ...) are rotated to global
  internally (coefficients.py, once: a Cartesian frame is one rotation, a curvilinear one a rotation per element at
  its centre). The element loads of its elements (Js, ...) are in its frame too.
* Model data: ``materials``, ``dof_couplings``, ``nonlinear_laws`` (per material id), ``coordinate_systems`` -
  nothing else. The formulation
  (the element type), the order and the out-of-plane length are not model data: they are given
  to the system (system.py), which loads the model.
* Loading (``load``, by ``Solver.load_model`` through its system): the formulation, the order and the out-of-plane
  length of the system fixed on the model; the materials (ids and properties) and the coordinate systems are frozen
  from then on (the coefficients of the materials are evaluated once); the block layout of the unknowns is built
  (``layout``, blocks.py) and the element loads of the formulation get their arrays. Loads, boundary conditions and
  couplings are set after.
* Arrays: named grid functions, the fields of the model's MFEM data collection (``collection``), each at
  a location - ``"elem"`` (L2 order 0: one value or vector per element, e.g. the element loads Js, the element
  components) and ``"node"`` (the scalar H1 space of the mesh order: one per geometric node); ``array()`` gives a
  zero-copy NumPy view (rows: local elements / nodes, columns: components). Names are unique.
* Boundary conditions and DOF loads: per block a ``Constraint`` (``constraints["A_z"]``, ``loads["V"]``), in the
  block's space: the values (a grid function) and the mask (MFEM's local DOF marker, an ``intArray``) of its fixed /
  loaded DOFs; the systems take their true DOFs by MFEM's own path (Synchronize, restriction BooleanMult,
  MarkerToList). Set through the selections (selection.py) once the model is loaded, read by the systems at every
  step. The current selection is kept here too (``selection``).
* Model files (``Model.read`` / ``write``, storage.py): one MFEM VisIt data collection - the mesh (attribute =
  material), the arrays (e.g. the components), the boundary conditions and DOF loads, the model data in its root
  file; VisIt / GLVis open it. Other formats (ANSYS .cdb, VTU, Gmsh) are converted to it by convert.py. The results
  are written by output.py (ParaView, VisIt, MFEM / GLVis).
"""

from __future__ import annotations

import copy
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from . import entities, library
from ._mfem import MPI, mfem, set_attributes
from .constraint import Constraint

#: the sections of the model data
DATA_SECTIONS = ("materials", "dof_couplings", "nonlinear_laws", "coordinate_systems")
LOCATIONS = ("node", "edge", "face", "elem")


class ModelError(ValueError):
    """A model the solver cannot build."""


@dataclass(frozen=True)
class Region:
    """A (material, element geometry) pair of the mesh: one element attribute; its domain is the material's."""

    attribute: int
    material: int
    geometry: int
    domain: str


@dataclass(frozen=True)
class Loaded:
    """What a system fixes on the model it loads (Model.load)."""

    element_type: library.ElementType
    order: int
    out_of_plane_length: float
    #: the axis of a 3D axisymmetric formulation: (origin, unit direction)
    axis: tuple[np.ndarray, np.ndarray] = (np.zeros(3), np.array([0.0, 0.0, 1.0]))


class Model:
    """The mesh, its arrays and the model data (see the module documentation)."""

    def __init__(self, mesh: Any, data: Mapping[str, Any] | None = None, materials: np.ndarray | None = None,
                 element_arrays: Mapping[str, np.ndarray] | None = None):
        """@p mesh: a serial MFEM Mesh (distributed when the model is loaded; every rank holds the same serial model)
        or a ParMesh; @p materials: the MATERIAL id of each (local) element (default: the mesh attributes)."""
        self.data = check_data(data or {})
        self.loaded: Loaded | None = None
        #: boundary conditions and DOF loads read from the model files: serial grid functions in the block spaces,
        #: set when the model is loaded; the object owning them (the read data collection)
        self._stored: dict[str, dict[str, tuple[Any, Any]]] = {}
        self._source: Any = None
        self._setup(mesh, materials)
        for name, v in (element_arrays or {}).items():
            self.add_array("elem", name, v)

    def _setup(self, mesh: Any, materials: np.ndarray | None = None) -> None:
        """The model's state on a mesh (a new one: the distributed mesh, a periodic one): topology, arrays (none),
        selection, constraints, couplings, materials (default: the mesh attributes), regions."""
        self.mesh = mesh
        #: the communicator of the model's computations: the mesh's (a ParMesh), else COMM_SELF (a serial model:
        #: every rank holds all of it, its reductions are local)
        self.comm = mesh.GetComm() if self.distributed else MPI.COMM_SELF
        self.topology = entities.Topology(mesh)
        #: the arrays of the model: the fields of an MFEM data collection, by name (not owning them: an owning
        #: collection owns the mesh too); their locations; the grid functions kept alive here (PyMFEM does not)
        self.collection = mfem.DataCollection("pytec3d", mesh)
        self._locations: dict[str, str] = {}
        self._fields: dict[str, Any] = {}
        self._layout: Any = None
        #: the boundary conditions per block (``constraint()`` creates them, once the model is loaded)
        self.constraints: dict[str, Constraint] = {}
        #: the DOF loads per block (library ``dof_loads``: values on the loaded DOFs; ``load()`` creates them)
        self.loads: dict[str, Constraint] = {}
        #: the couplings of DOFs (couplings.py): each set shares one value
        self.couplings: list[Any] = []
        self.selection: dict[str, np.ndarray] = {}
        n = mesh.GetNE()
        if materials is None:   # the attributes of the mesh are its materials
            materials = np.asarray(mesh.GetAttributeArray(), dtype=np.int64).reshape(-1) if n else np.zeros(0, int)
        self._build_regions(_ids(materials, n, "MATERIAL"))

    @property
    def distributed(self) -> bool:
        """Whether the mesh is a ParMesh (the model was loaded, or made on a ParMesh)."""
        return hasattr(self.mesh, "GetComm")

    def _distribute(self, comm: Any) -> None:
        """The serial model distributed over @p comm by MFEM's partitioning (the rank's elements: the serial ones of
        its part, in order): the ParMesh, the arrays, the stored boundary conditions and DOF loads; the selection
        cleared. Collective."""
        serial = self.mesh
        partitioning = serial.GeneratePartitioning(comm.Get_size())
        pmesh = mfem.ParMesh(comm, serial, partitioning)

        def local(gf: Any) -> np.ndarray:
            values = mfem.ParGridFunction(pmesh, gf, partitioning).GetDataArray().copy()
            vdim = gf.FESpace().GetVDim()
            return values if vdim == 1 else values.reshape(-1, vdim)

        arrays = {key: local(gf) for key, gf in self.arrays.items()}
        stored = {tag: {block: (local(v), np.rint(local(f)).astype(np.int32)) for block, (v, f) in store.items()}
                  for tag, store in self._stored.items()}
        ne = pmesh.GetNE()
        attributes = np.asarray(pmesh.GetAttributeArray(), dtype=np.int64).reshape(-1) if ne else np.zeros(0, int)
        self._setup(pmesh, self._material_of[attributes])   # (the attributes of the regions back to materials)
        for (location, name), values in arrays.items():
            self.add_array(location, name, values)
        self._stored, self._source = stored, None

    # ---- materials: the element attributes -------------------------------------------------------------------------

    @property
    def materials(self) -> np.ndarray:
        """The material of each local element: its attribute (through the regions: the attribute of a material's
        further geometry is above every material id)."""
        return self._material_of[self.attributes]

    def set_materials(self, values: np.ndarray) -> None:
        """New materials of the local elements (a full array): their attributes. Before the model is loaded."""
        self._unloaded("the materials")
        self._build_regions(_ids(values, self.mesh.GetNE(), "MATERIAL"))

    # ---- regions -------------------------------------------------------------------------------------------------

    @property
    def attributes(self) -> np.ndarray:
        """The region (attribute) of each local element."""
        return self._attributes

    def _build_regions(self, materials: np.ndarray | None = None) -> None:
        """The regions of the elements' @p materials (default: the current ones): the (material, geometry) pairs over
        all the ranks, an attribute each (the material for the lowest geometry of a material, attributes above every
        material for its other ones), set as the mesh attributes."""
        ne = self.mesh.GetNE()
        materials = self.materials if materials is None else materials
        geometries = self.topology._geometries("elem")   # (collective: on every rank, with elements or not)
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
        materials = self.data.get("materials", {})
        self.regions: list[Region] = [Region(attribute[(m, g)], m, g, _domain(materials, m)) for m, g in pairs]
        self.regions.sort(key=lambda r: r.attribute)
        self.n_attributes = max((r.attribute for r in self.regions), default=0)
        self._material_of = np.zeros(self.n_attributes + 1, dtype=np.int64)   # attribute -> material
        for r in self.regions:
            self._material_of[r.attribute] = r.material
        row_attribute = np.array([attribute[(int(m), int(g))] for m, g in unique_rows], dtype=np.int32)
        attributes = row_attribute[np.asarray(inverse).reshape(-1)] if ne else np.zeros(0, np.int32)
        current = np.asarray(self.mesh.GetAttributeArray(), dtype=np.int32).reshape(-1) if ne else attributes
        changed = int(not np.array_equal(current, attributes))
        if self.comm.allreduce(changed, op=MPI.MAX):   # (SetAttributes is collective on a ParMesh)
            set_attributes(self.mesh, attributes)
        self._attributes = attributes.astype(np.int32)

    def marker(self, regions: list[Region] | set[int]) -> Any:
        """An attribute marker (mfem.intArray) of the given regions (or attribute numbers)."""
        from ._mfem import attribute_marker
        wanted = [r.attribute if isinstance(r, Region) else int(r) for r in regions]
        n = max(self.n_attributes, self.mesh.attributes.Max() if self.mesh.attributes.Size() else 0)
        return attribute_marker(wanted, n)

    # ---- loading by a system -----------------------------------------------------------------------------------------

    def load(self, element_type: str | int | library.ElementType, order: int = 1,
             out_of_plane_length: float = 1.0, comm: Any = None, axis: Any = None) -> None:
        """Fixes the formulation (@p element_type), the @p order and the @p out_of_plane_length (the symbol ``lz`` of
        the 2D element types: the length of a planar model, the fraction of the revolution of an axisymmetric one, 1:
        360 degrees) of the system loading the model (Solver.load_model); the materials and the coordinate systems
        are frozen; the domains of the materials are checked; a serial model is distributed over @p comm (default
        COMM_WORLD; the selection is cleared); the element loads get their arrays. @p axis: the axis of a 3D
        axisymmetric formulation, a cylindrical coordinate system (pytec3d.coordinate_system object or dict: its origin
        and local z axis; default the global z axis). Once. Collective."""
        if self.loaded is not None:
            raise ModelError(f"the model is already loaded (formulation {self.loaded.element_type.name})")
        etype = element_type if isinstance(element_type, library.ElementType) else library.element_type(element_type)
        if etype.dimension != self.mesh.Dimension():
            raise ModelError(f"{etype.name} is a {etype.dimension}D formulation, the mesh is {self.mesh.Dimension()}D")
        if int(order) < 1:
            raise ModelError("the order must be >= 1")
        self._build_regions()   # the domains of the materials as they are now
        if not self.distributed:
            self._distribute(MPI.COMM_WORLD if comm is None else comm)
        for r in self.regions:
            if r.domain not in etype.supported_domains:
                raise ModelError(f"MATERIAL {r.material}: {etype.name} has no domain {r.domain} (domains: "
                                 f"{', '.join(sorted(etype.supported_domains))})")
        self.data = _freeze(self.data)
        self.loaded = Loaded(etype, int(order), float(out_of_plane_length), _axis(axis))
        for name, p in etype.parameters.items():
            if p.source == "element" and any(r.domain in p.domains for r in self.regions) \
                    and not self.has_array("elem", name):
                self.add_array("elem", name, ncomp=3 ** p.rank)
        for tag, store in self._stored.items():   # the stored boundary conditions and loads, in the block spaces
            make = self.constraint if tag == "bc" else self.load_values
            for name, (values, fixed) in store.items():
                bc = make(name)
                bc.values[:] = values
                bc.fixed[:] = fixed
        self._stored = {}

    def _loaded(self) -> Loaded:
        if self.loaded is None:
            raise ModelError("the model is not loaded: Solver.load_model(model) first (the formulation, the order)")
        return self.loaded

    def _unloaded(self, what: str) -> None:
        if self.loaded is not None:
            raise ModelError(f"{what} are fixed once the model is loaded into a system")

    @property
    def element_type(self) -> library.ElementType:
        """The formulation of the loaded model."""
        return self._loaded().element_type

    @property
    def order(self) -> int:
        """The order of the finite elements of the loaded model."""
        return self._loaded().order

    @property
    def lz(self) -> float:
        """The out-of-plane length of the loaded model (``lz``)."""
        return self._loaded().out_of_plane_length

    @property
    def layout(self) -> Any:
        """The blocks of unknowns of the DOF fields of the loaded model (built on first use; rebuilt after refine)."""
        self._loaded()
        if self._layout is None:
            from .blocks import BlockLayout
            self._layout = BlockLayout(self)
        return self._layout

    def field_regions(self, name: str) -> list[Region]:
        """The regions where the DOF field @p name exists."""
        etype = self.element_type
        return [r for r in self.regions if any(f.name == name for f in etype.fields_in(r.domain))]

    def couple(self, name: str, elements: np.ndarray | None = None, vertices: np.ndarray | None = None) -> Any:
        """Couples the DOFs of a field or block @p name (H1, L2, global) on the given local elements (their closure) or
        vertices (the entities all of whose vertices are given): one shared value (couplings.py). Collective."""
        from .couplings import Coupling
        coupling = Coupling(self, name, elements=elements, vertices=vertices)
        self.couplings.append(coupling)
        return coupling

    def constraint(self, name: str) -> Constraint:
        """The boundary conditions of the block @p name (``A_z``, ``V``; created all free)."""
        if name not in self.constraints:
            block = self.layout.block(name)
            self.constraints[name] = Constraint(block.fes, block.field.fec)
        return self.constraints[name]

    def has_constraints(self, name: str) -> bool:
        return name in self.constraints

    def load_values(self, name: str) -> Constraint:
        """The DOF loads of the block @p name (the values on its loaded DOFs; created all unloaded)."""
        if name not in self.loads:
            block = self.layout.block(name)
            self.loads[name] = Constraint(block.fes, block.field.fec)
        return self.loads[name]

    # ---- arrays ------------------------------------------------------------------------------------------------

    def _space(self, location: str, ncomp: int) -> Any:
        """The space of the arrays of @p location: one DOF per element (L2_0), node (H1 of the mesh order), edge
        (Nedelec order 1) or face (Raviart-Thomas order 0); byVDIM: the view's rows are the entities."""
        topo = self.topology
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
        topo = self.topology
        return topo.n_nodes if location == "node" else topo.n[location]

    def add_array(self, location: str, name: str, values: Any = None, ncomp: int = 1) -> np.ndarray:
        """A new array (grid function) at @p location ("elem", "node", "edge", "face"): @p values (rows: the local
        entities), or zeros of @p ncomp components. Returns its view."""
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
        gf = self.topology.gridfunction(self._space(location, 1 if len(shape) == 1 else shape[1]))
        self._fields[name] = gf
        self.collection.RegisterField(name, gf)
        self._locations[name] = location
        view = self.array(location, name)
        if values is not None:
            view[...] = a
        return view

    def array(self, location: str, name: str) -> np.ndarray:
        """The zero-copy NumPy view of an array (rows: local elements / nodes)."""
        if not self.has_array(location, name):
            raise ModelError(f"no {location} array {name!r}")
        gf = self._fields[name]
        vdim = gf.FESpace().GetVDim()
        data = gf.GetDataArray()
        return data if vdim == 1 else data.reshape(-1, vdim)

    def has_array(self, location: str, name: str) -> bool:
        return self._locations.get(name) == location

    @property
    def arrays(self) -> dict[tuple[str, str], Any]:
        """The grid functions of the arrays by (location, name) (the collection's fields)."""
        return {(loc, name): self._fields[name] for name, loc in self._locations.items()}

    @property
    def element_loads(self) -> dict[str, np.ndarray]:
        """The element arrays (views): the element loads (``element_loads``) are looked up here."""
        return {name: self.array(loc, name) for (loc, name) in self.arrays if loc == "elem"}

    # ---- material properties ---------------------------------------------------------------------------------------

    def material(self, material: int) -> Mapping[str, Any]:
        """The properties of a material of the model data ({} if it has none)."""
        return self.data.get("materials", {}).get(str(int(material)), {})

    def region_parameters(self, region: Region) -> dict[str, Any]:
        """The values of the parameters of the formulation in a region, in the element coordinate system: the
        properties of its material, else the defaults; undefined ones are absent."""
        etype = self.element_type
        props = self.material(region.material)
        out: dict[str, Any] = {}
        for name, p in etype.parameters.items():
            if region.domain not in p.domains or p.source != "material":
                continue
            value = props.get(name, p.default)
            if value is not None:
                out[name] = _shaped(value, p.rank, name)
        return out

    def frame(self, region: Region) -> Any:
        """The coordinate system of a region's material (its property ``coordinate_system``: an id of the model data
        ``coordinate_systems``; pytec3d.coordinate_system), None for the global system."""
        cs_id = self.material(region.material).get("coordinate_system")
        if cs_id is None:
            return None
        from pytec3d.coordinate_system import coordinate_system_from_dict
        return coordinate_system_from_dict(_thaw(self.data["coordinate_systems"][str(int(cs_id))]))

    # ---- model files -------------------------------------------------------------------------------------------

    @classmethod
    def read(cls, path: str | os.PathLike, nonconforming: bool = False) -> Model:
        """The serial model of its files (storage.py: the MFEM data collection ``<stem>``: mesh, arrays, model data, the
        boundary conditions and DOF loads - set when the model is loaded). @p path: the stem or the root file. Every
        rank reads the whole model; it is distributed when loaded (Solver.load_model)."""
        from . import storage
        stored = storage.read(path, nonconforming)
        model = cls(stored.mesh, stored.data)
        for (location, name), gf in stored.arrays.items():
            values = np.asarray(gf.GetDataArray())
            vdim = gf.FESpace().GetVDim()
            model.add_array(location, name, values if vdim == 1 else values.reshape(-1, vdim))
        model._stored, model._source = stored.stores, stored.collection
        return model

    def write(self, stem: str | os.PathLike) -> Path:
        """Writes the model files (storage.py: one MFEM data collection ``<stem>``, VisIt / GLVis can open it): the
        serial mesh (attribute = material), the arrays, the boundary conditions and DOF loads, the model data. A loaded
        (distributed) model is gathered on rank 0 (the elements numbered by rank); a serial one written as it is.
        Collective. Returns the root file."""
        from . import storage
        root = storage.root_path(stem)
        if not self.distributed:
            if MPI.COMM_WORLD.Get_rank() == 0:
                storage.write(stem, self.mesh, _thaw(self.data), self.arrays)
            MPI.COMM_WORLD.Barrier()
            return root
        comm = self.comm
        # one serial mesh and its grid functions on rank 0 (ParMesh.SaveAsOne duplicates the vertices of the
        # partition interfaces: a non-conforming mesh); GetSerial* are collective
        serial = self.mesh.GetSerialMesh(0)
        arrays = {key: gf.GetSerialGridFunction(0, serial) for key, gf in self.arrays.items()}
        stores: dict[str, dict[str, tuple[Any, Any]]] = {}
        for tag, store in zip(storage.STORES, (self.constraints, self.loads)):
            stores[tag] = {}
            for name, bc in store.items():
                fixed = mfem.ParGridFunction(bc.fes)
                fixed.GetDataArray()[:] = bc.fixed != 0
                stores[tag][name] = (bc.gf.GetSerialGridFunction(0, serial), fixed.GetSerialGridFunction(0, serial))
        materials = comm.gather(self.materials, root=0)   # the serial mesh: the ranks' elements one after the other
        if comm.Get_rank() == 0:
            set_attributes(serial, np.concatenate(materials))
            storage.write(stem, serial, _thaw(self.data), arrays, stores)
        comm.Barrier()
        return root

    # ---- adaptive refinement ---------------------------------------------------------------------------------------

    def refine(self, elements: np.ndarray | None = None, nonconforming: bool = True,
               gridfunctions: tuple = ()) -> None:
        """Refines the local @p elements (indices; None: all) of the mesh (ParMesh::GeneralRefinement, non-conforming
        by default) and carries the model onto the refined mesh by MFEM's own transfer operators: every space is
        updated, every grid function too (the arrays, the boundary conditions - values, and the fixed mask as a 0 / 1
        grid function, re-thresholded), and @p gridfunctions (e.g. a system's state). Element attributes (the
        regions, the materials) are inherited by MFEM. The selection is cleared; a system must be rebuilt.
        Collective."""
        topo = self.topology
        stores = [self.constraints, self.loads]
        masks = {}
        for k, store in enumerate(stores):
            for name, bc in store.items():
                m = mfem.ParGridFunction(bc.fes)
                m.GetDataArray()[:] = bc.fixed != 0
                masks[(k, name)] = m
        if nonconforming and not self.mesh.Nonconforming():
            nonconforming = False   # a conforming ParMesh cannot become non-conforming (Model.read(nonconforming=True))
        if elements is None:
            self.mesh.UniformRefinement()
        else:
            from ._mfem import int_array
            marked = int_array(np.asarray(elements, dtype=np.int32))
            self.mesh.GeneralRefinement(marked, 1 if nonconforming else 0, 0)
        # every space first (the layout's are the topology's), then every grid function (each Update uses its
        # space's update operator)
        for fes in topo._spaces.values():
            fes.Update()   # with its transfer operator (the grid functions below)
        gfs = list(self.arrays.values()) + list(masks.values()) + list(gridfunctions)
        for store in stores:
            gfs.extend(bc.gf for bc in store.values())
        for gf in gfs:
            gf.Update()
        for k, store in enumerate(stores):
            for name, bc in store.items():
                n = bc.fes.GetVSize()
                bc.marker = mfem.intArray(n)
                bc.marker.Assign(0)
                if n:
                    bc.fixed[:] = (masks[(k, name)].GetDataArray() > 0.5).astype(np.int32)
        # the topology (tables, caches) of the new mesh; its spaces are the updated ones
        new = entities.Topology(self.mesh)
        new._spaces = topo._spaces
        new._keep = topo._keep
        self.topology = new
        self._layout = None
        self._attributes = np.asarray(self.mesh.GetAttributeArray(), dtype=np.int32).reshape(-1)
        self.selection = {}


def check_data(data: Mapping[str, Any]) -> dict[str, Any]:
    """The model data (a copy), its sections checked: materials, dof_couplings, nonlinear_laws, coordinate_systems
    (each definition built; a material's coordinate_system defined); the sections of the old model data refused (no
    backward compatibility)."""
    unknown = sorted(set(data) - set(DATA_SECTIONS))
    if unknown:
        hint = ""
        if "element_types" in unknown or "constants" in unknown:
            hint = (" (the formulation and the order are given to the system - System(formulation, order) -, the "
                    "real constants are material properties, the domain is the material's 'domain')")
        raise ModelError(f"model data: unknown sections {unknown}; the sections are {', '.join(DATA_SECTIONS)}{hint}")
    out = copy.deepcopy(dict(data))
    for key, section in out.items():
        if not isinstance(section, Mapping):
            raise ModelError(f"model data: {key} must be a dict by id")
    for mid, props in out.get("materials", {}).items():
        if not str(mid).isdigit() or int(mid) < 1:
            raise ModelError(f"materials[{mid}]: material ids are integers >= 1 (MFEM element attributes)")
        if not isinstance(props, Mapping):
            raise ModelError(f"materials[{mid}]: a dict of properties")
        _domain(out["materials"], int(mid))
        cs_id = props.get("coordinate_system")
        if cs_id is not None and str(cs_id) not in out.get("coordinate_systems", {}):
            raise ModelError(f"materials[{mid}]: coordinate_system {cs_id} is not in coordinate_systems")
    if out.get("coordinate_systems"):
        from pytec3d.coordinate_system import coordinate_system_from_dict
        for cs_id, spec in out["coordinate_systems"].items():
            try:
                coordinate_system_from_dict(spec)
            except ValueError as err:
                raise ModelError(f"coordinate_systems[{cs_id}]: {err}") from None
    return out


def _axis(spec: Any) -> tuple[np.ndarray, np.ndarray]:
    """(origin, unit direction) of an axis given as a cylindrical coordinate system (object or dict; None: z)."""
    if spec is None:
        return np.zeros(3), np.array([0.0, 0.0, 1.0])
    if not hasattr(spec, "local_to_global_cart"):
        from pytec3d.coordinate_system import coordinate_system_from_dict
        spec = coordinate_system_from_dict(spec)
    direction = np.asarray(spec.local_to_global_cart, dtype=float)[:, 2]
    return np.asarray(spec.origin, dtype=float), direction / np.linalg.norm(direction)


def _domain(materials: Mapping[str, Any], material: int) -> str:
    """The domain of a material (a name or its index in domains.json; NON_CONDUCTING by default)."""
    value = materials.get(str(int(material)), {}).get("domain", 0)
    try:
        name = library.domain_name(int(value) if isinstance(value, (int, np.integer)) else str(value))
    except IndexError:
        raise ModelError(f"MATERIAL {material}: unknown domain index {value}") from None
    if name not in library.domains():
        raise ModelError(f"MATERIAL {material}: unknown domain {value!r} ({', '.join(library.domains())})")
    return name


def _ids(values: Any, n: int, name: str, minimum: int = 1) -> np.ndarray:
    v = np.asarray(values)
    if v.shape != (n,):
        raise ModelError(f"the {name} ids have shape {v.shape}, the mesh {n} local elements")
    if v.size and not np.array_equal(v, np.rint(v)):
        raise ModelError(f"the {name} ids are integers")
    v = v.astype(np.int64)
    if v.size and int(v.min()) < minimum:
        raise ModelError(f"the {name} ids are integers >= {minimum}")
    return v


def _freeze(obj: Any) -> Any:
    """A read-only copy of the model data (dicts: mapping proxies, lists: tuples)."""
    if isinstance(obj, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in obj.items()})
    if isinstance(obj, (list, tuple)):
        return tuple(_freeze(v) for v in obj)
    if isinstance(obj, np.ndarray):
        a = obj.copy()
        a.flags.writeable = False
        return a
    return obj


def _thaw(obj: Any) -> Any:
    """A JSON-ready copy of (frozen) model data."""
    if isinstance(obj, Mapping):
        return {k: _thaw(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_thaw(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def _shaped(value: Any, rank: int, name: str) -> Any:
    """A number stands for a vector with equal components or an isotropic tensor."""
    a = np.asarray(value, dtype=float)
    if rank == 0:
        if a.ndim != 0:
            raise ModelError(f"the parameter {name} is a number, got {value!r}")
        return float(a)
    if rank == 1:
        return np.full(3, float(a)) if a.ndim == 0 else a.reshape(3)
    return np.eye(3) * float(a) if a.ndim == 0 else a.reshape(3, 3)


