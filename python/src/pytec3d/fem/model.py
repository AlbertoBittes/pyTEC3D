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
  ``solver/include/model_data.h``); ``element_types`` rows give per TYPE id the element type, the ``domain``, the
  ``order`` and ``axisymmetric`` (old model data: translated by the converter, convert.model_data).
* Boundary conditions: per DOF field a ``Constraint`` (``constraints["A"]``), in the field's own space (the model owns
  the field spaces, the DofSystem uses them): the fixed values (a grid function) and the fixed mask (MFEM's local DOF
  marker, an ``intArray``); the DofSystem turns the mask into essential true DOFs by MFEM's own path (Synchronize,
  restriction BooleanMult, MarkerToList). Kept apart from the arrays (no name clash with a field or an array).
  Circuit drives (VOLT / CURR of a coil, V / AMPS of a conductor) per (field, CONSTANT): ``circuit``. All set through the selections (selection.py), read by the DofSystem at every step; the
  current selection is kept here too (``selection``).
* Model files (``Model.read`` / ``write``): the input is always an MFEM mesh file (serial: the attributes and their
  id sets, the curved geometry, a periodic identification) and the model data JSON (with the list of the arrays and
  of the boundary conditions saved next to it as serial grid functions, and the circuit drives). Other mesh formats are converted to it
  (convert.to_mfem); the results are written by output.py (ParaView, VisIt, MFEM / GLVis).

``element_rotations`` (local elements, 3 x 3, local to global) rotate the element loads and the material tensors;
by default from the coordinate systems of the model data at the element centres (COORDINATE_SYSTEM ids).
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import entities
from . import expressions as ex
from . import library
from ._mfem import MPI, ext, mfem

ID_NAMES = ("TYPE", "MATERIAL", "CONSTANT", "COORDINATE_SYSTEM")
LOCATIONS = ("node", "edge", "face", "elem")


class ModelError(ValueError):
    """A model the solver cannot build."""


@dataclass(frozen=True)
class Region:
    """A distinct (TYPE, MATERIAL, CONSTANT, COORDINATE_SYSTEM) combination: one element attribute."""

    attribute: int
    type_id: int
    material: int
    constant: int
    coordinate_system: int
    element_type: library.ElementTypeDef
    domain: str
    order: int
    axisymmetric: bool


class Constraint:
    """The boundary conditions of one DOF field, in its space @p fes: ``values`` (zero-copy view of the grid function
    ``gf``) on the fixed local DOFs, and ``fixed`` (zero-copy int view of ``marker``, MFEM's local DOF marker:
    nonzero = fixed). The DofSystem fixes the true DOFs of the marker (``true_dofs``) to the ``true_values``."""

    def __init__(self, fes: Any):
        self.fes = fes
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
        self._spaces: dict[tuple, tuple[Any, Any, Any]] = {}
        #: circuit drives by (field, CONSTANT id): {"fixed": value or None, "load": value}
        self.circuit: dict[tuple[str, int], dict[str, Any]] = {}
        #: the boundary conditions per DOF field (``constraint()`` creates them)
        self.constraints: dict[str, Constraint] = {}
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
        """The components of the element load @p name: 3 for a vector parameter, and in 3D for a load of a vector test
        operand (Js of the A or Hs equations: the old 3-component element arrays); else 1 (2D: out of plane)."""
        if p.rank == 1:
            return 3
        if self.mesh.Dimension() != 3:
            return 1
        fields = {f.name: f for f in region.element_type.dof_fields(region.domain)}
        for t in region.element_type.terms:
            if t.coefficient != name or t.trial is not None or t.test is None or t.test.field not in fields:
                continue
            kind = field_kind(fields[t.test.field], 3)
            if t.test.operator in ("curl", "grad") or (t.test.operator == "value" and kind in ("nd", "vh1")):
                return 3
        return 1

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
        attribute sets. Before the DofSystem is built (the spaces and forms follow the regions)."""
        current = self.ids if getattr(self, "regions", None) else {}
        ids = {name: np.asarray(values.get(name, current.get(name)), dtype=np.int64) for name in ID_NAMES}
        self._build_regions(ids)
        write_attribute_sets(self.mesh, self.regions)
        if getattr(self, "_auto_rotations", False):   # the element coordinate systems follow COORDINATE_SYSTEM
            self.element_rotations = self._rotations()

    # ---- regions -------------------------------------------------------------------------------------------------

    def _build_regions(self, ids: Mapping[str, np.ndarray]) -> None:
        local = np.stack([ids[k] for k in ID_NAMES], axis=1) if self.mesh.GetNE() else np.zeros((0, 4), np.int64)
        unique_rows, inverse = np.unique(local, axis=0, return_inverse=True)
        combos = {tuple(int(v) for v in row) for row in unique_rows}
        all_combos = sorted(set().union(*_comm(self.comm).allgather(combos)))
        self.regions: list[Region] = []
        rows = self.data.get("element_types", {})
        for attribute, (type_id, material, constant, cs) in enumerate(all_combos, start=1):
            row = rows.get(str(type_id), rows.get(type_id))
            if row is None:
                raise ModelError(f"TYPE {type_id} has no row in the model data element_types")
            old = sorted(set(row) & {"option1", "option2", "option3"})
            if old:
                raise ModelError(f"TYPE {type_id}: old model data keys {old} (domain, order, axisymmetric: "
                                 f"convert.model_data)")
            etype = library.element_type(row.get("element_type", 0))
            domain = library.domain_name(row.get("domain", 0))
            if domain not in etype.supported_domains:
                raise ModelError(f"TYPE {type_id}: the element type {etype.name} has no domain {domain}")
            order = int(row.get("order", 1))
            if order < 1:
                raise ModelError(f"TYPE {type_id}: the order must be >= 1")
            self.regions.append(Region(attribute, type_id, material, constant, cs, etype, domain, order,
                                       bool(row.get("axisymmetric", 0))))
        index = {(r.type_id, r.material, r.constant, r.coordinate_system): r.attribute for r in self.regions}
        row_attribute = np.array([index[tuple(int(v) for v in row)] for row in unique_rows], dtype=np.int32)
        attributes = row_attribute[np.asarray(inverse).reshape(-1)] if len(local) else np.zeros(0, np.int32)
        ext().set_attributes(self.mesh, np.ascontiguousarray(attributes, dtype=np.int32))
        self._attributes = attributes.astype(np.int32)
        dims = {r.element_type.dimension for r in self.regions}
        if dims != {self.mesh.Dimension()}:
            raise ModelError(f"element types of dimension {sorted(dims)} on a mesh of dimension {self.mesh.Dimension()}")

    # ---- arrays -------------------------------------------------------------------------------------------------------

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

    # ---- fields of the element types and their spaces ------------------------------------------------------------

    def field_definitions(self, name: str) -> list[tuple[Region, library.FieldDef]]:
        """The regions where the DOF field @p name exists, with its definition there."""
        out = []
        for r in self.regions:
            for f in r.element_type.dof_fields(r.domain):
                if f.name == name:
                    out.append((r, f))
        return out

    def field_space(self, name: str) -> dict[str, Any]:
        """The finite elements of the DOF field @p name: family, order, kind (h1 | nd | oop | vh1), ncomp, and the
        MFEM collection / spaces (fes; sfes the scalar space of a component), shared with the DofSystem."""
        defs = self.field_definitions(name)
        if not defs:
            raise ModelError(f"no element type of the model has the DOF field {name}")
        dim = self.mesh.Dimension()
        info = None
        for region, fdef in defs:
            kind = field_kind(fdef, dim)
            this = (fdef.family, region.order, kind, dim if kind == "vh1" else 1)
            if info is not None and info != this:
                raise ModelError(f"field {name}: different finite elements in TYPE {region.type_id}")
            info = this
        family, order, kind, ncomp = info
        fec, fes, sfes = self.space(family, order, kind, ncomp)
        return {"family": family, "order": order, "kind": kind, "ncomp": ncomp, "fec": fec, "fes": fes, "sfes": sfes}

    def space(self, family: str, order: int, kind: str, ncomp: int) -> tuple[Any, Any, Any]:
        """(collection, space, scalar space) of the given finite elements (one per model: cached)."""
        key = (family, order, kind, ncomp)
        if key not in self._spaces:
            dim = self.mesh.Dimension()
            fec = mfem.ND_FECollection(order, dim) if family == "ND" else mfem.H1_FECollection(order, dim)
            if kind == "vh1":
                # byNODES: the true DOFs are those of the scalar space per component, one block after the other
                fes = mfem.ParFiniteElementSpace(self.mesh, fec, ncomp, mfem.Ordering.byNODES)
                sfes = mfem.ParFiniteElementSpace(self.mesh, fec)
            else:
                fes = mfem.ParFiniteElementSpace(self.mesh, fec)
                sfes = fes
            self._spaces[key] = (fec, fes, sfes)
        return self._spaces[key]

    def constraint(self, name: str) -> Constraint:
        """The boundary conditions of the DOF field @p name (created all free)."""
        if name not in self.constraints:
            self.constraints[name] = Constraint(self.field_space(name)["fes"])
        return self.constraints[name]

    def has_constraints(self, name: str) -> bool:
        return name in self.constraints

    # ---- model files ---------------------------------------------------------------------------------------------------

    @classmethod
    def read(cls, mesh_path: str | os.PathLike, data: str | os.PathLike | Mapping[str, Any] | None = None,
             comm: Any = None, nonconforming: bool = False) -> "Model":
        """The model of an MFEM mesh file (serial: attributes with the id attribute sets, curved geometry, periodic
        identification) and its model data JSON (default: the mesh path with .json), distributed over @p comm. The
        arrays, boundary conditions and circuit drives listed in the JSON (``"arrays"``, ``"constraints"``,
        ``"circuit"``, written by write()) are read too.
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
        circuit = data.pop("circuit", [])
        constraints = data.pop("constraints", {})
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
        for name, spec in constraints.items():   # in the model's own field spaces (the same numbering)
            bc = model.constraint(name)
            for key, target in (("values", bc.values), ("fixed", bc.fixed)):
                gs = mfem.GridFunction(serial, str(mesh_path.parent / spec[key]))
                target[:] = mfem.ParGridFunction(pmesh, gs, part.GetData()).GetDataArray()
        model.circuit = {(f, int(c)): v for f, c, v in circuit}
        return model

    def write(self, stem: str | os.PathLike) -> Path:
        """Writes the model files: ``<stem>.mesh`` (one serial MFEM mesh: attributes and their id sets, geometry),
        ``<stem>.<location>.<array>.gf`` (one serial grid function per array), ``<stem>.bc.<field>.values.gf`` /
        ``.fixed.gf`` (the boundary conditions) and ``<stem>.json`` (the model data, with the list of arrays and
        boundary conditions and the circuit drives). Collective. Returns the mesh path. Elements are numbered by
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
            shape = [int(comm.allreduce(self._shapes[(loc, name)][0]))] + [int(n) for n in self._shapes[(loc, name)][1:]]
            listed[f"{loc}:{name}"] = {"file": fname, "shape": shape}
        bcs = {}
        for name, bc in self.constraints.items():
            fixed = mfem.ParGridFunction(bc.fes)
            fixed.GetDataArray()[:] = bc.fixed != 0
            bcs[name] = {}
            for key, gf in (("values", bc.gf), ("fixed", fixed)):
                fname = f"{stem.name}.bc.{name}.{key}.gf"
                serial_gfs.append((fname, gf.GetSerialGridFunction(0, serial)))
                bcs[name][key] = fname
        if comm.Get_rank() == 0:
            write_attribute_sets(serial, self.regions)
            serial.Save(str(mesh_path))
            for fname, sg in serial_gfs:
                sg.Save(str(stem.parent / fname))
            out = dict(self.data)
            out["arrays"] = listed
            out["constraints"] = bcs
            out["circuit"] = [[f, c, v] for (f, c), v in self.circuit.items()]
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
        masks = {}
        for name, bc in self.constraints.items():
            m = mfem.ParGridFunction(bc.fes)
            m.GetDataArray()[:] = bc.fixed != 0
            masks[name] = m
        if nonconforming and not self.mesh.Nonconforming():
            nonconforming = False   # a conforming ParMesh cannot become non-conforming (Model.read(nonconforming=True))
        marked = mfem.intArray()
        if elements is None:
            self.mesh.UniformRefinement()
        else:
            from ._mfem import int_array
            marked = int_array(np.asarray(elements, dtype=np.int32))
            self.mesh.GeneralRefinement(marked, 1 if nonconforming else 0, 0)
        # every space first, then every grid function (each Update uses its space's update operator)
        spaces = [fes for fes in topo._spaces.values()]
        for fec, fes, sfes in self._spaces.values():
            spaces += [fes] if fes is sfes else [fes, sfes]
        seen = set()
        for fes in spaces:
            if id(fes) not in seen:
                seen.add(id(fes))
                fes.Update()   # with its transfer operator (the grid functions below)
        gfs = list(self.arrays.values()) + carried + list(masks.values()) + list(gridfunctions)
        for bc in self.constraints.values():
            gfs.append(bc.gf)
        for gf in gfs:
            gf.Update()
        for name, bc in self.constraints.items():
            n = bc.fes.GetVSize()
            bc.marker = mfem.intArray(n)
            bc.marker.Assign(0)
            if n:
                bc.fixed[:] = (masks[name].GetDataArray() > 0.5).astype(np.int32)
        # the topology (tables, caches) of the new mesh; its spaces are the updated ones
        new = entities.Topology(self.mesh)
        new._spaces = topo._spaces
        new._keep = topo._keep
        self.topology = new
        self._attributes = None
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

    def region_scope(self, region: Region) -> dict[str, Any]:
        """The constants, material properties, real constants and expressions of a region (linear values)."""
        etype = region.element_type
        scope: dict[str, Any] = {"axisymmetric": region.axisymmetric}
        for name, text in etype.constants.items():
            scope[name] = ex.evaluate(text, scope)
        material = self.data.get("materials", {}).get(str(region.material), {})
        constants = self.data.get("constants", {}).get(str(region.constant), {})
        for name, p in etype.parameters.items():
            if region.domain not in p.domains or p.source != "region":
                continue
            # a region value: the material of the region, then its real constants (not both), else the default
            if name in material and name in constants:
                raise ModelError(f"{name} of TYPE {region.type_id}: given both in materials[{region.material}] and "
                                 f"in constants[{region.constant}]")
            value = material.get(name, constants.get(name, p.default))
            if value is None:
                continue  # undefined: an error only if a term of the region needs it
            scope[name] = _shaped(value, p.rank, name)
        for name, (text, doms, _rank) in etype.expressions.items():
            if region.domain not in doms:
                continue
            try:
                scope[name] = ex.evaluate(text, scope)
            except ex.ExpressionError:
                pass  # depends on an undefined parameter: an error only if used
        return scope

    def rotation(self, region: Region) -> np.ndarray | None:
        """The constant rotation of a region's elements, or None when they differ (or identity everywhere)."""
        if self.element_rotations is None:
            return None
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


def field_kind(fdef: library.FieldDef, dim: int) -> str:
    """h1 | nd | oop (2D: the out-of-plane component, a scalar H1) | vh1 (nodal vector: dim components)."""
    if fdef.family not in ("H1", "ND"):
        raise ModelError(f"field {fdef.name}: space {fdef.family} not supported yet (H1, ND)")
    if fdef.family == "ND":
        return "nd"
    if dim == 2 and fdef.components == (2,):
        return "oop"
    return "vh1" if fdef.vector else "h1"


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
