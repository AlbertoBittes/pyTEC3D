"""The finite element model: an MFEM parallel mesh with its arrays, and the model data - as the VTK grid with its
point / cell arrays and the model data JSON of the C++ solver.

* Ids: every element has TYPE, MATERIAL, CONSTANT and COORDINATE_SYSTEM. Each distinct combination is a *region*,
  numbered the same on every rank: the region is the (integer) MFEM element attribute, and named attribute sets
  ``"TYPE:106"``, ``"MATERIAL:2"``, ... give the attributes of each id value. The ids live only there (integers, saved
  in the mesh file); ``ids`` / ``attributes`` read them back as int arrays.
* Arrays: named grid functions by location - ``"elem"`` (L2 order 0: one value or vector per element, e.g. the element
  loads Js) and ``"node"`` (the scalar H1 space of the mesh order: one per geometric node); ``array()`` gives a
  zero-copy NumPy view (rows: local elements / nodes, columns: components).
* Model data: the dict of ``element_types``, ``materials``, ``constants``, ``nonlinear_laws`` (see
  ``solver/include/model_data.h``); ``element_types`` rows give per TYPE id the element type, the ``domain`` and the
  ``order`` (old model data: translated by the converter, convert.model_data). One order for the whole model (every
  row gives the same); ``out_of_plane_length`` (default 1) is the symbol ``lz`` of the 2D element types: the length of
  a planar model, the fraction of the revolution of an axisymmetric one (1: 360 degrees).
* Unknowns: the block layout of the DOF fields (``layout``, blocks.py: the spaces, one block per field or H1 / L2
  component, the inactive DOFs outside the field's regions), built from the regions on first use.
* Boundary conditions and DOF loads: per block a ``Constraint`` (``constraints["A_z"]``, ``loads["V"]``), in the
  block's space: the values (a grid function) and the mask (MFEM's local DOF marker, an ``intArray``) of its fixed /
  loaded DOFs; the systems take their true DOFs by MFEM's own path (Synchronize, restriction BooleanMult,
  MarkerToList). Set through the selections (selection.py), read by the systems at every step. Kept apart from the
  arrays (no name clash with a field or an array); the current selection is kept here too (``selection``).
* Model files (``Model.read`` / ``write``): the input is always an MFEM mesh file (serial: the attributes and their
  id sets, the curved geometry, a periodic identification) and the model data JSON (with the list of the arrays, of
  the boundary conditions and of the DOF loads saved next to it as serial grid functions). Other mesh formats are
  converted to it
  (convert.to_mfem); the results are written by output.py (ParaView, VisIt, MFEM / GLVis).

``element_rotations`` (local elements, 3 x 3, local to global) rotate the element loads and the material tensors;
by default from the coordinate systems of the model data at the element centres (COORDINATE_SYSTEM ids).
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import entities, library
from ._mfem import MPI, ext, mfem
from .blocks import BlockLayout

ID_NAMES = ("TYPE", "MATERIAL", "CONSTANT", "COORDINATE_SYSTEM")
LOCATIONS = ("node", "edge", "face", "elem")


class ModelError(ValueError):
    """A model the solver cannot build."""


@dataclass(frozen=True)
class Region:
    """A distinct (TYPE, MATERIAL, CONSTANT, COORDINATE_SYSTEM, element geometry) combination: one element attribute.
    One geometry per attribute: the integrators of a region take the quadrature rule of its geometry."""

    attribute: int
    type_id: int
    material: int
    constant: int
    coordinate_system: int
    element_type: library.ElementType
    domain: str
    order: int
    geometry: int


class Constraint:
    """The essential conditions of one block, in its space @p fes (collection @p fec: H1, L2, ND, RT): ``values``
    (zero-copy view of the grid function ``gf``) on the fixed local DOFs, and ``fixed`` (zero-copy int view of
    ``marker``, MFEM's local DOF marker: nonzero = fixed). The solver fixes the true DOFs of the marker
    (``true_dofs``) to the ``true_values``."""

    def __init__(self, fes: Any, fec: str = "H1"):
        self.fes = fes
        self.fec = fec
        self.gf = mfem.ParGridFunction(fes)
        self.gf.Assign(0.0)
        self.marker = mfem.intArray(fes.GetVSize())
        self.marker.Assign(0)

    @property
    def values(self) -> np.ndarray:
        return self.gf.GetDataArray()

    @property
    def fixed(self) -> np.ndarray:
        return self.marker.GetDataArray()

    def synchronized(self) -> Any:
        """The marker made consistent over the ranks (a shared DOF fixed on one rank is fixed on all: Synchronize, a
        bitwise OR over the copies); a copy."""
        m = mfem.intArray(self.marker)
        self.fes.Synchronize(m)
        return m

    def true_dofs(self) -> np.ndarray:
        """The fixed true DOFs of this rank: MFEM's ldof marker to true DOF list (Synchronize, R.BooleanMult,
        MarkerToList - as ParFiniteElementSpace::GetEssentialTrueDofs)."""
        t = mfem.intArray(self.fes.GetTrueVSize())
        self.fes.GetRestrictionMatrix().BooleanMult(self.synchronized(), t)
        out = mfem.intArray()
        mfem.FiniteElementSpace.MarkerToList(t, out)
        return np.array(out.GetDataArray(), dtype=np.int32)

    def true_values(self) -> np.ndarray:
        """The fixed values on the true DOFs: the mean over the ranks that fixed each shared DOF (ParallelAssemble of
        the values and of the marker)."""
        fixed = self.fixed != 0
        num = mfem.ParGridFunction(self.fes)
        cnt = mfem.ParGridFunction(self.fes)
        num.GetDataArray()[:] = np.where(fixed, self.values, 0.0)
        cnt.GetDataArray()[:] = fixed
        a, c = num.ParallelAssemble(), cnt.ParallelAssemble()
        a, c = a.GetDataArray(), c.GetDataArray()
        return np.divide(a, c, out=np.zeros_like(a), where=c > 0)

    def free(self, ldofs: np.ndarray) -> None:
        self.fixed[ldofs] = 0
        self.values[ldofs] = 0.0

    def fix(self, ldofs: np.ndarray, values: Any) -> None:
        self.fixed[ldofs] = 1
        self.values[ldofs] = values

    def fix_boundary(self, attributes: Any, value: Any = 0.0) -> None:
        """Fixes the DOFs on the boundary elements of the given boundary attributes to @p value: a number or a function
        of the point coordinates (H1 / L2: a number; ND / RT: a vector, of which the tangential / normal trace is
        taken). MFEM's essential boundary DOFs (GetEssentialVDofs) and boundary projections (ProjectBdrCoefficient,
        ...Tangent, ...Normal)."""
        from ._mfem import attribute_marker
        mesh = self.fes.GetParMesh() if hasattr(self.fes, "GetParMesh") else self.fes.GetMesh()
        n = mesh.bdr_attributes.Max() if mesh.bdr_attributes.Size() else 0
        if hasattr(mesh, "GetComm") and hasattr(mesh.GetComm(), "allreduce"):
            n = mesh.GetComm().allreduce(n, op=MPI.MAX)
        marker = attribute_marker([int(a) for a in np.atleast_1d(attributes)], n)
        ess = mfem.intArray()
        self.fes.GetEssentialVDofs(marker, ess)
        ldofs = np.nonzero(np.asarray(ess.GetDataArray()) != 0)[0] if ess.Size() else np.zeros(0, dtype=np.int64)
        vector = self.fec in ("ND", "RT")
        dim = mesh.SpaceDimension()
        if callable(value):
            coeff = _VectorFunction(value, dim) if vector else _ScalarFunction(value)
        elif vector:
            constant = np.broadcast_to(np.asarray(value, float), (dim,)).copy()
            coeff = mfem.VectorConstantCoefficient(mfem.Vector(constant))
        else:
            coeff = mfem.ConstantCoefficient(float(value))
        gf = mfem.ParGridFunction(self.fes)
        gf.Assign(0.0)
        if self.fec == "ND":
            gf.ProjectBdrCoefficientTangent(coeff, marker)
        elif self.fec == "RT":
            gf.ProjectBdrCoefficientNormal(coeff, marker)
        else:
            gf.ProjectBdrCoefficient(coeff, marker)
        self.fix(ldofs, np.asarray(gf.GetDataArray())[ldofs])


class _ScalarFunction(mfem.PyCoefficient):
    """A number of the point coordinates (boundary values)."""

    def __init__(self, f: Any):
        super().__init__()
        self.f = f

    def EvalValue(self, x: Any) -> float:
        return float(self.f(np.asarray(x)))


class _VectorFunction(mfem.VectorPyCoefficient):
    """A vector of the point coordinates (boundary values)."""

    def __init__(self, f: Any, dim: int):
        super().__init__(dim)
        self.f = f
        self.dim = dim

    def EvalValue(self, x: Any) -> Any:
        return np.asarray(self.f(np.asarray(x)), dtype=float)[: self.dim]


class Model:
    """The mesh, its arrays and the model data (see the module documentation)."""

    def __init__(self, mesh: Any, ids: Mapping[str, np.ndarray], data: Mapping[str, Any],
                 element_loads: Mapping[str, np.ndarray] | None = None, element_rotations: np.ndarray | None = None,
                 element_numbers: np.ndarray | None = None):
        self.mesh = mesh
        self.data = data
        self.comm = mesh.GetComm()
        self.topology = entities.Topology(mesh)
        self.element_rotations = element_rotations
        #: the number of each local element in the original (serial) mesh, if known: the "ID" of the selections
        self.element_numbers = None if element_numbers is None else np.asarray(element_numbers, dtype=np.int64)
        self.arrays: dict[tuple[str, str], Any] = {}
        self._shapes: dict[tuple[str, str], tuple[int, ...]] = {}
        self._keep: list[Any] = []
        self._layout: BlockLayout | None = None
        #: the boundary conditions per DOF field (``constraint()`` creates them)
        self.constraints: dict[str, Constraint] = {}
        #: the DOF loads per block (library ``dof_loads``: values on the loaded DOFs; ``load()`` creates them)
        self.loads: dict[str, Constraint] = {}
        #: the couplings of DOFs (couplings.py): each set shares one value
        self.couplings: list[Any] = []
        self.selection: dict[str, np.ndarray] = {}
        n = mesh.GetNE()
        values = {}
        for name in ID_NAMES:
            v = np.asarray(ids[name])
            if v.shape != (n,):
                raise ModelError(f"the id array {name} has shape {v.shape}, the mesh {n} local elements")
            values[name] = v.astype(np.int64)
        self._auto_rotations = element_rotations is None
        self.set_ids(values)
        for name, v in (element_loads or {}).items():
            self.add_array("elem", name, v)
        self._add_element_loads()

    def _add_element_loads(self) -> None:
        """Zero element arrays for the element loads (``element_loads``) of the element types that have none."""
        for r in self.regions:
            for name, p in r.element_type.parameters.items():
                if p.source == "element" and r.domain in p.domains and ("elem", name) not in self.arrays:
                    self.add_array("elem", name, ncomp=self._load_components(r, name, p))

    def _load_components(self, region: Region, name: str, p: Any) -> int:
        """The components of the element load @p name: 3 ** rank (vectors and tensors are 3D, also in 2D)."""
        return 3 ** p.rank

    # ---- ids: element attributes and attribute sets -----------------------------------------------------------------

    @property
    def attributes(self) -> np.ndarray:
        """The region (attribute) of each local element."""
        if self._attributes is None:
            self._attributes = np.asarray(self.mesh.GetAttributeArray(), dtype=np.int32).reshape(-1)
        return self._attributes

    @property
    def ids(self) -> dict[str, np.ndarray]:
        """The ids of the local elements (int arrays, read from the attributes; a copy)."""
        table = np.zeros((len(self.regions) + 1, 4), dtype=np.int64)
        for r in self.regions:
            table[r.attribute] = (r.type_id, r.material, r.constant, r.coordinate_system)
        rows = table[self.attributes]
        return {name: rows[:, k].copy() for k, name in enumerate(ID_NAMES)}

    def set_ids(self, values: Mapping[str, np.ndarray]) -> None:
        """Sets ids of the local elements (full arrays; the others kept): rebuilds the regions, the attributes and the
        attribute sets. Before the DofSystem is built (the layout and forms follow the regions)."""
        current = self.ids if getattr(self, "regions", None) else {}
        ids = {name: np.asarray(values.get(name, current.get(name)), dtype=np.int64) for name in ID_NAMES}
        self._build_regions(ids)
        self._layout = None
        write_attribute_sets(self.mesh, self.regions)
        if getattr(self, "_auto_rotations", False):   # the element coordinate systems follow COORDINATE_SYSTEM
            self.element_rotations = self._rotations()

    # ---- regions -------------------------------------------------------------------------------------------------

    def _build_regions(self, ids: Mapping[str, np.ndarray]) -> None:
        geometries = self.topology._geometries("elem") if self.mesh.GetNE() else np.zeros(0, np.int64)
        local = (np.stack([ids[k] for k in ID_NAMES] + [geometries], axis=1) if self.mesh.GetNE()
                 else np.zeros((0, 5), np.int64))
        unique_rows, inverse = np.unique(local, axis=0, return_inverse=True)
        combos = {tuple(int(v) for v in row) for row in unique_rows}
        all_combos = sorted(set().union(*_comm(self.comm).allgather(combos)))
        self.regions: list[Region] = []
        rows = self.data.get("element_types", {})
        for attribute, (type_id, material, constant, cs, geometry) in enumerate(all_combos, start=1):
            row = rows.get(str(type_id), rows.get(type_id))
            if row is None:
                raise ModelError(f"TYPE {type_id} has no row in the model data element_types")
            old = sorted(set(row) & {"option1", "option2", "option3"})
            if old:
                raise ModelError(f"TYPE {type_id}: old model data keys {old} (domain, order: convert.model_data)")
            if row.get("axisymmetric"):
                raise ModelError(f"TYPE {type_id}: axisymmetric is the geometry of an element type, not a TYPE option")
            etype = library.element_type(row.get("element_type", 0))
            domain = library.domain_name(row.get("domain", 0))
            if domain not in etype.supported_domains:
                raise ModelError(f"TYPE {type_id}: the element type {etype.name} has no domain {domain}")
            order = int(row.get("order", 1))
            if order < 1:
                raise ModelError(f"TYPE {type_id}: the order must be >= 1")
            self.regions.append(Region(attribute, type_id, material, constant, cs, etype, domain, order, geometry))
        index = {(r.type_id, r.material, r.constant, r.coordinate_system, r.geometry): r.attribute
                 for r in self.regions}
        row_attribute = np.array([index[tuple(int(v) for v in row)] for row in unique_rows], dtype=np.int32)
        attributes = row_attribute[np.asarray(inverse).reshape(-1)] if len(local) else np.zeros(0, np.int32)
        ext().set_attributes(self.mesh, np.ascontiguousarray(attributes, dtype=np.int32))
        self._attributes = attributes.astype(np.int32)
        dims = {r.element_type.dimension for r in self.regions}
        if dims != {self.mesh.Dimension()}:
            raise ModelError(f"element types of dimension {sorted(dims)} on a mesh of dimension "
                             f"{self.mesh.Dimension()}")
        geometries = {r.element_type.geometry for r in self.regions}
        if len(geometries) > 1:
            raise ModelError(f"element types of geometries {sorted(geometries)} in one model")
        orders = {r.order for r in self.regions}
        if len(orders) > 1:
            raise ModelError(f"the TYPE rows give the orders {sorted(orders)}: one order for the whole model")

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
        n = self._count(location)
        if values is not None:
            a = np.asarray(values, dtype=float)
            if a.shape[0] != n:
                raise ModelError(f"array {name}: {a.shape[0]} rows for {n} local {location}s")
            shape = a.shape
        else:
            shape = (n,) if ncomp == 1 else (n, ncomp)
        gf = mfem.ParGridFunction(self._space(location, 1 if len(shape) == 1 else shape[1]))
        gf.Assign(0.0)
        self.arrays[(location, name)] = gf
        self._shapes[(location, name)] = shape
        view = self.array(location, name)
        if values is not None:
            view[...] = a
        return view

    def array(self, location: str, name: str) -> np.ndarray:
        """The zero-copy NumPy view of an array (rows: local elements / nodes)."""
        key = (location, name)
        if key not in self.arrays:
            raise ModelError(f"no {location} array {name!r}")
        return self.arrays[key].GetDataArray().reshape(self._shapes[key])

    @property
    def element_loads(self) -> dict[str, np.ndarray]:
        """The element arrays (views): the element loads (``element_loads``) are looked up here."""
        return {name: self.array(loc, name) for (loc, name) in self.arrays if loc == "elem"}

    # ---- model-wide values and the unknowns ------------------------------------------------------------------------

    @property
    def order(self) -> int:
        """The order of the finite elements (the same in every TYPE row)."""
        return self.regions[0].order if self.regions else 1

    @property
    def lz(self) -> float:
        """``out_of_plane_length`` of the model data (default 1): the length of a planar model, the fraction of the
        revolution of an axisymmetric one."""
        return float(self.data.get("out_of_plane_length", 1.0))

    @property
    def layout(self) -> BlockLayout:
        """The blocks of unknowns of the DOF fields (built on first use; rebuilt after set_ids / refine)."""
        if self._layout is None:
            self._layout = BlockLayout(self)
        return self._layout

    def field_regions(self, name: str) -> list[Region]:
        """The regions where the DOF field @p name exists."""
        return [r for r in self.regions if any(f.name == name for f in r.element_type.fields_in(r.domain))]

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

    def load(self, name: str) -> Constraint:
        """The DOF loads of the block @p name (the values on its loaded DOFs; created all unloaded)."""
        if name not in self.loads:
            block = self.layout.block(name)
            self.loads[name] = Constraint(block.fes, block.field.fec)
        return self.loads[name]

    def _stores(self) -> dict[str, tuple[dict[str, Constraint], Any]]:
        """The per-block stores saved with the model: file tag -> (store, its creator)."""
        return {"bc": (self.constraints, self.constraint), "load": (self.loads, self.load)}

    # ---- model files -------------------------------------------------------------------------------------------

    @classmethod
    def read(cls, mesh_path: str | os.PathLike, data: str | os.PathLike | Mapping[str, Any] | None = None,
             comm: Any = None, nonconforming: bool = False) -> Model:
        """The model of an MFEM mesh file (serial: attributes with the id attribute sets, curved geometry, periodic
        identification) and its model data JSON (default: the mesh path with .json), distributed over @p comm. The
        arrays, boundary conditions and DOF loads listed in the JSON (``"arrays"``, ``"constraints"``, ``"loads"``,
        written by write()) are read too.
        Other formats are converted to this one (convert.to_mfem)."""
        from . import convert
        mesh_path = Path(mesh_path)
        comm = MPI.COMM_WORLD if comm is None else comm
        if data is None:
            data = mesh_path.with_suffix(".json")
        if not isinstance(data, Mapping):
            data = json.loads(Path(data).read_text())
        data = dict(data)
        arrays = data.pop("arrays", {})
        data.pop("circuit", None)   # (the circuit drives of the old solver: couplings and DOF loads now)
        stored = {"bc": data.pop("constraints", {}), "load": data.pop("loads", {})}
        serial = mfem.Mesh(str(mesh_path))
        if nonconforming:   # adaptive refinement (Model.refine) of hexahedra / quads needs a non-conforming mesh
            serial.EnsureNCMesh(True)
        ids_serial = ids_from_attribute_sets(serial)
        pmesh, glob = convert.distribute(serial, comm)
        model = cls(pmesh, {k: v[glob] for k, v in ids_serial.items()}, data, element_numbers=glob)
        owner = np.zeros(serial.GetNE(), dtype=np.int32)
        for rank, g in enumerate(_comm(comm).allgather(glob)):
            owner[g] = rank
        part = mfem.intArray(owner.size)
        if owner.size:
            part.GetDataArray()[:] = owner
        for key, spec in arrays.items():
            loc, _, name = key.partition(":")
            gs = mfem.GridFunction(serial, str(mesh_path.parent / spec["file"]))
            loaded = mfem.ParGridFunction(pmesh, gs, part.GetData()).GetDataArray().copy()
            model.add_array(loc, name, loaded.reshape((-1, *spec.get("shape", [])[1:])))
        for tag, (_, make) in model._stores().items():   # in the model's own block spaces (the same numbering)
            for name, spec in stored[tag].items():
                bc = make(name)
                for key, target in (("values", bc.values), ("fixed", bc.fixed)):
                    gs = mfem.GridFunction(serial, str(mesh_path.parent / spec[key]))
                    target[:] = mfem.ParGridFunction(pmesh, gs, part.GetData()).GetDataArray()
        return model

    def write(self, stem: str | os.PathLike) -> Path:
        """Writes the model files: ``<stem>.mesh`` (one serial MFEM mesh: attributes and their id sets, geometry),
        ``<stem>.<location>.<array>.gf`` (one serial grid function per array), ``<stem>.bc.<block>.values.gf`` /
        ``.fixed.gf`` (the boundary conditions; ``.load.`` the DOF loads) and ``<stem>.json`` (the model data, with the
        list of arrays, boundary conditions and DOF loads). Collective. Returns the mesh path. Elements are numbered by
        rank in the written mesh (the order of the ranks' local elements)."""
        stem = Path(stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        mesh_path = stem.with_suffix(".mesh")
        comm = _comm(self.comm)
        # one serial mesh and its grid functions on rank 0 (ParMesh.SaveAsOne duplicates the vertices of the
        # partition interfaces: a non-conforming mesh)
        serial = self.mesh.GetSerialMesh(0)
        listed, serial_gfs = {}, []
        for (loc, name), gf in self.arrays.items():
            fname = f"{stem.name}.{loc}.{name}.gf"
            serial_gfs.append((fname, gf.GetSerialGridFunction(0, serial)))
            local_shape = self._shapes[(loc, name)]
            shape = [int(comm.allreduce(local_shape[0]))] + [int(n) for n in local_shape[1:]]
            listed[f"{loc}:{name}"] = {"file": fname, "shape": shape}
        saved: dict[str, dict[str, dict[str, str]]] = {}
        for tag, (store, _) in self._stores().items():
            saved[tag] = {}
            for name, bc in store.items():
                fixed = mfem.ParGridFunction(bc.fes)
                fixed.GetDataArray()[:] = bc.fixed != 0
                saved[tag][name] = {}
                for key, gf in (("values", bc.gf), ("fixed", fixed)):
                    fname = f"{stem.name}.{tag}.{name}.{key}.gf"
                    serial_gfs.append((fname, gf.GetSerialGridFunction(0, serial)))
                    saved[tag][name][key] = fname
        if comm.Get_rank() == 0:
            write_attribute_sets(serial, self.regions)
            serial.Save(str(mesh_path))
            for fname, sg in serial_gfs:
                sg.Save(str(stem.parent / fname))
            out = dict(self.data)
            out["arrays"] = listed
            out["constraints"] = saved["bc"]
            out["loads"] = saved["load"]
            stem.with_suffix(".json").write_text(json.dumps(out, indent=1))
        comm.Barrier()
        return mesh_path

    # ---- element coordinate systems ---------------------------------------------------------------------------------

    def _rotations(self) -> np.ndarray | None:
        """The element rotations (local to global) of the coordinate systems of the model data at the element centres
        (COORDINATE_SYSTEM ids), None if every element is in the global system."""
        systems = self.data.get("coordinate_systems") or {}
        cs_ids = self.ids["COORDINATE_SYSTEM"]
        local = bool((cs_ids != 0).any())
        if not bool(_comm(self.comm).allreduce(int(local), op=MPI.MAX)):
            return None
        from pytec3d.coordinate_system import coordinate_system_from_dict
        ne = self.mesh.GetNE()
        rotations = np.tile(np.eye(3), (ne, 1, 1))
        centres = self.topology.centres("elem")
        if centres.shape[1] < 3:
            centres = np.hstack([centres, np.zeros((ne, 3 - centres.shape[1]))])
        for cs_id in np.unique(cs_ids):
            if cs_id == 0:
                continue
            if str(int(cs_id)) not in systems:
                raise ModelError(f"COORDINATE_SYSTEM {int(cs_id)} is not in the model data coordinate_systems")
            rows = np.nonzero(cs_ids == cs_id)[0]
            cs = coordinate_system_from_dict(systems[str(int(cs_id))])
            rotations[rows] = cs.local_to_global_matrices(centres[rows])
        return rotations

    # ---- adaptive refinement ---------------------------------------------------------------------------------------

    def refine(self, elements: np.ndarray | None = None, nonconforming: bool = True,
               gridfunctions: tuple = ()) -> None:
        """Refines the local @p elements (indices; None: all) of the mesh (ParMesh::GeneralRefinement, non-conforming
        by default) and carries the model onto the refined mesh by MFEM's own transfer operators: every space is
        updated, every grid function too (the arrays, the boundary conditions - values, and the fixed mask as a 0 / 1
        grid function, re-thresholded -, the element numbers and rotations as L2_0 grid functions: the children
        inherit their parent's), and @p gridfunctions (e.g. a system's state). Element attributes (the regions) are
        inherited by MFEM. The selection is cleared; a DofSystem must be rebuilt (DofSystem.refine). Collective."""
        topo = self.topology
        carried = []
        # the element numbers and rotations, and the constraint masks, as grid functions (transferred by Update)
        l2 = topo.space("l2", 0)
        num = None
        if self.element_numbers is not None:
            num = topo.gridfunction(l2)
            num.GetDataArray()[:] = self.element_numbers
            carried.append(num)
        rot = None
        if self.element_rotations is not None and not self._auto_rotations:
            rot = topo.gridfunction(topo.space("l2", 0, 9))
            rot.GetDataArray()[:] = np.asarray(self.element_rotations, float).reshape(-1)
            carried.append(rot)
        stores = [store for store, _ in self._stores().values()]
        masks = {}
        for k, store in enumerate(stores):
            for name, bc in store.items():
                m = mfem.ParGridFunction(bc.fes)
                m.GetDataArray()[:] = bc.fixed != 0
                masks[(k, name)] = m
        if nonconforming and not self.mesh.Nonconforming():
            nonconforming = False   # a conforming ParMesh cannot become non-conforming (Model.read(nonconforming=True))
        marked = mfem.intArray()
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
        gfs = list(self.arrays.values()) + carried + list(masks.values()) + list(gridfunctions)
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
        self._attributes = None
        self._layout = None
        for key, shape in self._shapes.items():   # the rows follow the refined mesh
            self._shapes[key] = (self._count(key[0]), *shape[1:])
        if num is not None:
            self.element_numbers = np.rint(num.GetDataArray()).astype(np.int64)
        if rot is not None:
            self.element_rotations = rot.GetDataArray().reshape(-1, 3, 3).copy()
        elif self._auto_rotations:
            self.element_rotations = self._rotations()
        self.selection = {}

    def marker(self, regions: list[Region] | set[int]) -> Any:
        """An attribute marker (mfem.intArray) of the given regions (or attribute numbers)."""
        from ._mfem import attribute_marker
        wanted = [r.attribute if isinstance(r, Region) else int(r) for r in regions]
        n = max(len(self.regions), self.mesh.attributes.Max() if self.mesh.attributes.Size() else 0)
        return attribute_marker(wanted, n)

    # ---- parameters ----------------------------------------------------------------------------------------------

    def region_parameters(self, region: Region) -> dict[str, Any]:
        """The region values of the parameters of a region's element type, in the element coordinate system: from the
        material of the region, else its real constants (not both), else the default; undefined ones are absent."""
        etype = region.element_type
        material = self.data.get("materials", {}).get(str(region.material), {})
        constants = self.data.get("constants", {}).get(str(region.constant), {})
        out: dict[str, Any] = {}
        for name, p in etype.parameters.items():
            if region.domain not in p.domains or p.source != "region":
                continue
            if name in material and name in constants:
                raise ModelError(f"{name} of TYPE {region.type_id}: given both in materials[{region.material}] and "
                                 f"in constants[{region.constant}]")
            value = material.get(name, constants.get(name, p.default))
            if value is not None:
                out[name] = _shaped(value, p.rank, name)
        return out

    def rotation(self, region: Region) -> np.ndarray | None:
        """The rotation (local to global) of a region's elements, None when it varies inside the region."""
        if self.element_rotations is None:
            return np.eye(3)
        mask = self.attributes == region.attribute
        if not mask.any():
            return np.eye(3)
        r = self.element_rotations[mask].reshape(-1, 3, 3)
        return r[0] if np.allclose(r, r[0]) else None   # (local: Coefficients decides globally)


def write_attribute_sets(mesh: Any, regions: list) -> None:
    """The id attribute sets of a mesh (``"MATERIAL:2"``: the attributes of the regions of MATERIAL 2, ...), from the
    regions (or (attribute, type, material, constant, coordinate system) tuples); the previous id sets replaced."""
    sets = mesh.attribute_sets
    for name in list(sets.GetAttributeSetNames()):
        if name.split(":")[0] in ID_NAMES:
            sets.DeleteAttributeSet(name)
    rows = [(r.attribute, r.type_id, r.material, r.constant, r.coordinate_system) if isinstance(r, Region) else tuple(r)
            for r in regions]
    for k, name in enumerate(ID_NAMES):
        by_value: dict[int, list[int]] = {}
        for row in rows:
            by_value.setdefault(int(row[k + 1]), []).append(int(row[0]))
        for value, attrs in sorted(by_value.items()):
            set_name = f"{name}:{value}"
            sets.CreateAttributeSet(set_name)
            for a in attrs:
                sets.AddToAttributeSet(set_name, a)


def ids_from_attribute_sets(mesh: Any) -> dict[str, np.ndarray]:
    """The ids of the elements of a mesh from its id attribute sets (missing: TYPE, MATERIAL, CONSTANT = the
    attribute, COORDINATE_SYSTEM = 0)."""
    sets = mesh.attribute_sets
    by_attribute: dict[int, dict[str, int]] = {}
    for set_name in sets.GetAttributeSetNames():
        kind, _, value = set_name.partition(":")
        if kind in ID_NAMES and value.lstrip("-").isdigit():
            from ._mfem import int_values
            for a in int_values(sets.GetAttributeSet(set_name)):
                by_attribute.setdefault(int(a), {})[kind] = int(value)
    attrs = np.asarray(mesh.GetAttributeArray(), dtype=np.int64).reshape(-1)
    top = int(max([*by_attribute, int(attrs.max()) if attrs.size else 0])) + 1
    out = {}
    for name in ID_NAMES:   # a table per attribute, looked up for all the elements at once
        table = np.zeros(top, dtype=np.int64) if name == "COORDINATE_SYSTEM" else np.arange(top, dtype=np.int64)
        for a, ids in by_attribute.items():
            if name in ids:
                table[a] = ids[name]
        out[name] = table[attrs]
    return out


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


def _comm(comm: Any) -> Any:
    """The mpi4py communicator of a PyMFEM ParMesh."""
    return comm if hasattr(comm, "allgather") else MPI.COMM_WORLD
