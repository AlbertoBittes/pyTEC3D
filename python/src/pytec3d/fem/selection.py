"""Selections and values on them, in the style of the APDL selection commands - the commands of the VTK-based API on
the MFEM model (``Model``: the mesh with its arrays and the model data).

The current selection is kept on the model, one mask per location over the local entities of each rank:

* ``"node"``: all the geometric nodes of the mesh (vertices, mid-edge, face and cell nodes of a curved mesh);
* ``"elem"``: the elements;
* ``"edge"``, ``"face"``: the edges and (3D) the faces of the mesh - where the DOFs of edge (Nedelec) fields live.

Every selecting function takes a ``mode``: ``"s"`` replace the selection, ``"a"`` add to it, ``"r"`` reselect within
it, ``"u"`` remove from it. A typical sequence (an edge field fixed on the outer boundary, a coil load)::

    from pytec3d.fem import selection as sel

    sel.select_all(model)
    sel.select_ext(model, "edge")                       # the edges on the outside of the selected elements
    sel.set_boundary_condition(model, "A", 0.0, location="edge")
    sel.select(model, "MATERIAL", 2, location="elem")
    sel.set_load(model, "Js", 1e6, component=2, location="elem")

Components (``cm``, ``cmsel``): named selections stored as arrays of the model (saved with it), combined with the
current selection by the modes.

Values on the selection - three commands, each with its own meaning:

* ``set_attribute``: the element ids TYPE / MATERIAL / CONSTANT / COORDINATE_SYSTEM (integers: the element attributes);
* ``set_boundary_condition``: a DOF field fixed on the DOFs of the selected entities (the entities holding them:
  edges / faces for an edge field, nodes for a nodal one; ``None`` frees them); the coil terminal VOLT, EMF, V
  (circuit scalars) fixed or freed;
* ``set_load``: element loads (Js, ...: the element arrays) and circuit loads (CURR, AMPS on the selected conductor).

The boundary conditions are kept per field in ``model.constraints[field]`` (values and the fixed mask over the
field's local DOFs, MFEM's DOF marker: the DofSystem fixes those DOFs by MFEM's essential path); the field name alone
(``"A"``) names them - no ``"_A"`` array. ``get_selection_values`` reads arrays, ids, and with a DofSystem the
solution and derived fields (at the nodes, or element means). Collective calls: every rank must call the same
commands (shared entities are made consistent across the ranks).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import entities
from ._mfem import mfem
from .model import ID_NAMES, Model, ModelError

MODES = ("s", "a", "r", "u")
LOCATIONS = ("node", "edge", "face", "elem")
#: the pseudo array name of the element numbers of the original mesh (Model.element_numbers)
ID = "ID"
#: fields carried by circuit scalar unknowns (system.SCALAR_FIELDS)
SCALAR_FIELDS = ("VOLT", "EMF", "V")


def _is_scalar(model: Model, field: str) -> bool:
    """A circuit scalar of this model: VOLT, EMF; V only where it is the voltage drop of 2D circuit-coupled
    conductors (system.SCALAR_FIELDS; in 3D A-V elements V is a nodal field)."""
    if field not in SCALAR_FIELDS:
        return False
    defs = model.field_definitions(field)
    if field == "V":
        return bool(defs) and all(r.domain == "CIRCUIT_COUPLED_CONDUCTOR" for r, _ in defs)
    return bool(defs)


def _model(obj: Any) -> Model:
    return obj if isinstance(obj, Model) else obj.model


def _check_location(model: Model, location: str) -> str:
    if location not in LOCATIONS:
        raise ValueError(f"unknown location {location!r}: use one of {LOCATIONS}")
    if location == "face" and model.mesh.Dimension() != 3:
        raise ValueError("no 'face' location on a 2D mesh: the faces of 2D elements are their edges ('edge')")
    return location


def _count(model: Model, location: str) -> int:
    topo = model.topology
    return topo.n_nodes if location == "node" else topo.n[location]


# ---------------------------------------------------------------------------------------------------- masks


def selection_mask(model: Any, location: str = "node") -> np.ndarray:
    """The boolean mask of the selected local entities (a view: the state itself)."""
    model = _model(model)
    _check_location(model, location)
    if location not in model.selection:
        model.selection[location] = np.zeros(_count(model, location), dtype=bool)
    return model.selection[location]


def selected_ids(model: Any, location: str = "node") -> np.ndarray:
    """Indices of the selected local entities, increasing."""
    return np.flatnonzero(selection_mask(model, location))


def apply_mask(model: Any, mask: np.ndarray, location: str = "node", mode: str = "s") -> None:
    """Combines a boolean mask (one per local entity) with the current selection by @p mode."""
    if mode not in MODES:
        raise ValueError(f"unknown selection mode {mode!r}: use one of {MODES}")
    current = selection_mask(model, location)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != current.shape:
        raise ValueError(f"the selection mask has shape {mask.shape}, expected {current.shape}")
    if mode == "a":
        mask = mask | current
    elif mode == "r":
        mask = mask & current
    elif mode == "u":
        mask = current & ~mask
    current[:] = mask


def _matches(values: np.ndarray, value: Any) -> np.ndarray:
    """A range (tuple), a set of values (list, set, 1D array) or one value."""
    if isinstance(value, tuple):
        if len(value) != 2:
            raise ValueError("a range must be a tuple (low, high)")
        return (values >= value[0]) & (values <= value[1])
    if isinstance(value, (list, set, frozenset, np.ndarray)):
        return np.isin(values, np.asarray(list(value) if not isinstance(value, np.ndarray) else value))
    return values == value


def _values(model: Model, name: str, component: int | str, location: str) -> np.ndarray:
    """One value per local entity: the ids, the element numbers ("ID"), or a component / the magnitude of an array."""
    if name == ID:
        if location != "elem" or model.element_numbers is None:
            raise ModelError("'ID' selects elements by their number in the original mesh (Model.element_numbers)")
        return model.element_numbers
    if name in ID_NAMES:
        if location != "elem":
            raise ModelError(f"{name} is an element id: location='elem'")
        return model.ids[name]
    values = model.array(location, name)
    if component == "magnitude":
        return np.abs(values) if values.ndim == 1 else np.linalg.norm(values, axis=1)
    return values if values.ndim == 1 else values[:, int(component)]


# ---------------------------------------------------------------------------------------------------- select


def select(model: Any, array_name: str, value: Any, component: int | str = 0, location: str = "node",
           mode: str = "s") -> None:
    """Selects the entities whose array value matches @p value: one value, a tuple (low, high) (inclusive), or a
    list / set / 1D array of values. @p array_name: an id (location 'elem'), "ID", or an array of the model."""
    model = _model(model)
    _check_location(model, location)
    apply_mask(model, _matches(_values(model, array_name, component, location), value), location, mode)


def select_pos(model: Any, axis: int, value: Any, mode: str = "s", coordinate_system: Any = None,
               location: str = "node") -> None:
    """Selects the entities whose coordinate @p axis (0, 1, 2; local coordinates of @p coordinate_system, e.g. r,
    theta, z) matches @p value (usually a range): nodes by their position, edges / faces / elements by their centre."""
    model = _model(model)
    _check_location(model, location)
    x = model.topology.centres(location)
    if x.shape[1] < 3:
        x = np.hstack([x, np.zeros((len(x), 3 - x.shape[1]))])
    if coordinate_system is not None:
        x = coordinate_system.to_local(x)
    apply_mask(model, _matches(x[:, axis], value), location, mode)


def select_where(model: Any, predicate, location: str = "node", mode: str = "s") -> None:
    """Selects the entities whose position (nodes) or centre satisfies @p predicate, a function of the coordinates
    (n, sdim) -> bool."""
    model = _model(model)
    _check_location(model, location)
    apply_mask(model, np.asarray(predicate(model.topology.centres(location)), dtype=bool), location, mode)


def _fill(model: Any, location: str | None, update) -> None:
    model = _model(model)
    for where in (LOCATIONS if model.mesh.Dimension() == 3 else ("node", "edge", "elem")) if location is None \
            else (_check_location(model, location),):
        m = selection_mask(model, where)
        m[:] = update(m)


def select_all(model: Any, location: str | None = None) -> None:
    """Selects every entity of @p location, or of every location (None)."""
    _fill(model, location, lambda m: np.ones_like(m))


def unselect_all(model: Any, location: str | None = None) -> None:
    """Unselects every entity of @p location, or of every location (None)."""
    _fill(model, location, lambda m: np.zeros_like(m))


def inv(model: Any, location: str | None = None) -> None:
    """Inverts the selection of @p location, or of every location (None)."""
    _fill(model, location, lambda m: ~m)


# ---------------------------------------------------------------------------------------------------- topology


def select_from(model: Any, location: str, source: str, all_entities: bool = True, mode: str = "s") -> None:
    """Selects the entities of @p location attached to the selected entities of @p source:

    * from entities of higher dimension (e.g. the nodes or edges of the selected elements): those in them;
    * from entities of lower dimension (e.g. the elements of the selected nodes): those all of whose (or, with
      ``all_entities=False``, any of whose) sub-entities / nodes are selected."""
    model = _model(model)
    _check_location(model, location)
    _check_location(model, source)
    topo = model.topology
    src = selection_mask(model, source)
    dim = {"node": 0, "vertex": 0, "edge": 1, "face": 2, "elem": 3}
    if location == source:
        apply_mask(model, src.copy(), location, mode)
        return
    if dim[source] > dim[location]:      # down: the entities in the selected ones
        out = np.zeros(_count(model, location), dtype=bool)
        table = topo.node_dofs(source) if location == "node" else topo.sub(location, source)
        out[table.entries(src)] = True
        out = topo.any_rank(location, out)
    else:                                # up: all (any) of their sub-entities selected
        table = topo.node_dofs(location) if source == "node" else topo.sub(source, location)
        out = table.all(src) if all_entities else table.any(src)
        out = topo.any_rank(location, out)
    apply_mask(model, out, location, mode)


def nsle(model: Any, mode: str = "s") -> None:
    """Selects the nodes of the selected elements (APDL NSLE)."""
    select_from(model, "node", "elem", mode=mode)


def esln(model: Any, all_nodes: bool = True, mode: str = "s") -> None:
    """Selects the elements whose nodes are all (or, with ``all_nodes=False``, any) selected (APDL ESLN)."""
    select_from(model, "elem", "node", all_entities=all_nodes, mode=mode)


def select_ext(model: Any, location: str = "node", mode: str = "s") -> None:
    """Selects the entities of @p location on the external boundary of the selected elements (faces of only one
    selected element; in 2D the boundary edges): its nodes, edges, faces (3D), or the elements having such a face."""
    model = _model(model)
    _check_location(model, location)
    topo = model.topology
    side = "face" if topo.dim == 3 else "edge"
    cells = selection_mask(model, "elem")
    subs = topo.sub(side, "elem")
    counts = np.bincount(subs.entries(cells), minlength=topo.n[side]).astype(float)
    ext = np.abs(topo.reduce(side, counts) - 1.0) < 0.5
    if location == side:
        out = ext
    elif location == "elem":
        out = cells & subs.any(ext)
    else:
        out = np.zeros(_count(model, location), dtype=bool)
        lower = topo.node_dofs(side) if location == "node" else topo.sub(location, side)
        out[lower.entries(ext)] = True
        out = topo.any_rank(location, out)
    apply_mask(model, out, location, mode)


def select_one(model: Any, location: str = "node") -> None:
    """Keeps one entity of the selection: the one of lowest global number (nodes: their global DOF number in the
    node space; elements: Model.element_numbers, else the parallel global number) - one node of a conductor, e.g. to
    fix a floating potential. Selects nothing if nothing is selected."""
    model = _model(model)
    if location not in ("node", "elem"):
        raise ModelError("select_one: nodes or elements")
    mask = selection_mask(model, location)
    idx = np.nonzero(mask)[0]
    from ._mfem import MPI
    comm = model.comm if hasattr(model.comm, "allreduce") else MPI.COMM_WORLD
    if location == "node":
        # a vertex if any is selected (it holds DOFs of the fields of every order)
        vertex = np.zeros(mask.size, dtype=bool)
        vertex[model.topology.vertex_nodes()] = True
        if comm.allreduce(int(np.any(vertex[idx])), op=MPI.MAX):
            idx = idx[vertex[idx]]
        # the global number of the owned nodes (the owner of a shared node has it selected too)
        fes = model.topology.node_space
        lt = model.topology.ldof_to_ltdof(fes)[idx]
        idx = idx[lt >= 0]
        numbers = lt[lt >= 0] + (fes.GetMyTDofOffset() if hasattr(fes, "GetMyTDofOffset") else 0)
    elif model.element_numbers is not None:
        numbers = model.element_numbers[idx]
    else:
        numbers = idx + (model.mesh.GetGlobalElementNum(0) if model.mesh.GetNE() else 0)
    best = int(numbers.min()) if numbers.size else np.iinfo(np.int64).max
    best_all = comm.allreduce(best, op=MPI.MIN)
    out = np.zeros_like(mask)
    out[idx[numbers == best_all]] = True
    apply_mask(model, out, location, "s")


def cm(model: Any, name: str, location: str = "elem") -> np.ndarray:
    """Stores the current selection of @p location as the component @p name: an array of the model at that location
    (1 on the selected entities; saved with the model). Returns its view."""
    model = _model(model)
    mask = selection_mask(model, location)
    if (location, name) not in model.arrays:
        model.add_array(location, name)
    view = model.array(location, name)
    view[:] = mask
    return view


def cmsel(model: Any, name: str, location: str = "elem", mode: str = "s") -> None:
    """Selects the component @p name by @p mode: "s" its entities, "a" adds them, "r" reselects within them, "u"
    removes them - the boolean combinations of components and selections."""
    model = _model(model)
    apply_mask(model, model.array(location, name) != 0.0, location, mode)


def nsel_ext(model: Any, mode: str = "s") -> None:
    """Selects the nodes on the external boundary of the selected elements."""
    select_ext(model, "node", mode)


# ---------------------------------------------------------------------------------------------------- values


def _per_selected(value: Any, n: int, ncomp: int | None, what: str) -> np.ndarray:
    data = np.asarray(value, dtype=float)
    shape = (n,) if ncomp is None else (n, ncomp)
    try:
        return np.broadcast_to(data, shape) if data.ndim else np.full(shape, float(data))
    except ValueError:
        raise ValueError(f"{what}: values of shape {data.shape} for {shape} (one value, or one per selected "
                         f"entity)") from None


def set_attribute(model: Any, name: str, value: Any, location: str = "elem") -> None:
    """Sets the element id @p name (TYPE, MATERIAL, CONSTANT, COORDINATE_SYSTEM) of the selected elements: one value
    or one per selected element. Rebuilds the regions: before the DofSystem is built."""
    model = _model(model)
    if name not in ID_NAMES:
        raise ModelError(f"{name} is not an element id ({', '.join(ID_NAMES)})")
    if location != "elem":
        raise ModelError("the ids are element attributes: location='elem'")
    ids = model.ids
    sel = selected_ids(model, "elem")
    ids[name][sel] = _per_selected(value, sel.size, None, f"set_attribute({name})").astype(np.int64)
    model.set_ids(ids)


def _load_parameter(model: Model, name: str):
    for r in model.regions:
        p = r.element_type.parameters.get(name)
        if p is not None:
            return p
    return None


def _circuit_field(model: Model, load: str) -> str | None:
    """The circuit scalar field whose nodal load is @p load (CURR -> VOLT, AMPS -> V)."""
    for r in model.regions:
        for f in r.element_type.dof_fields(r.domain):
            if f.nodal_load == load and _is_scalar(model, f.name):
                return f.name
    return None


def _conductors(model: Model, field: str, location: str) -> list[int]:
    """The CONSTANT ids of the conductors (groups of the circuit field @p field) with a selected entity: elements of
    the field's regions that are selected (location 'elem') or have a selected node."""
    regions = {r.attribute: r.constant for r, _ in model.field_definitions(field)}
    attrs = model.attributes
    if location == "elem":
        cells = selection_mask(model, "elem")
    elif location == "node":
        cells = model.topology.node_dofs("elem").any(selection_mask(model, "node"))
    else:
        raise ModelError(f"a circuit scalar ({field}) is selected by its nodes or elements, not {location!r}")
    local = {regions[int(a)] for a in np.unique(attrs[cells]) if int(a) in regions}
    from ._mfem import MPI
    comm = model.comm if hasattr(model.comm, "allgather") else MPI.COMM_WORLD
    return sorted(set().union(*comm.allgather(local)))


def set_load(model: Any, name: str, value: Any, component: int | None = None, location: str | None = None) -> None:
    """Sets a load on the selection.

    * Element loads (``element_loads`` of the element types, e.g. Js; location 'elem'): the element array @p name
      (created at zero) on the selected elements, @p component or all of them; one value / vector or one per element.
    * Circuit loads (CURR of a stranded coil, AMPS of a conductor; location 'node' or 'elem'): the load of the circuit
      scalar of each conductor with a selected node / element (its terminal).
    * Any other array of the model at @p location (default 'elem'; Model.add_array): its values on the selection."""
    model = _model(model)
    p = _load_parameter(model, name)
    if p is not None and p.source == "element":
        location = location or "elem"
        if location != "elem":
            raise ModelError(f"{name} is an element load: location='elem'")
        if ("elem", name) not in model.arrays:
            model.add_array("elem", name, ncomp=3 if p.rank == 1 else 1)
        arr = model.array("elem", name)
        sel = selected_ids(model, "elem")
        if arr.ndim == 1 and model.mesh.Dimension() == 2 and p.rank == 0:
            # a 2D out-of-plane load (its z component, as the old arrays): component 2 or None; 0 / 1 must be zero
            if component in (0, 1):
                if np.any(np.asarray(value, dtype=float) != 0.0):
                    raise ModelError(f"{name} is out of plane in 2D: only its component 2")
                return
            if component is None and np.ndim(value) == 1 and np.size(value) == 3:
                value = np.asarray(value, dtype=float)[2]
            component = None
        if arr.ndim == 1 or component is not None:
            target = arr if arr.ndim == 1 else arr[:, int(component)]
            target[sel] = _per_selected(value, sel.size, None, f"set_load({name})")
        else:
            arr[sel] = _per_selected(value, sel.size, arr.shape[1], f"set_load({name})")
        return
    field = _circuit_field(model, name)
    if field is not None:
        for c in _conductors(model, field, location or "node"):
            model.circuit.setdefault((field, c), {"fixed": None, "load": 0.0})["load"] = float(value)
        return
    if (location or "elem", name) in model.arrays:   # any other array of the model (one value or one per entity)
        location = location or "elem"
        arr = model.array(location, name)
        sel = selected_ids(model, location)
        if arr.ndim == 1 or component is not None:
            target = arr if arr.ndim == 1 else arr[:, int(component)]
            target[sel] = _per_selected(value, sel.size, None, f"set_load({name})")
        else:
            arr[sel] = _per_selected(value, sel.size, arr.shape[1], f"set_load({name})")
        return
    raise ModelError(f"{name} is neither an element load, a circuit load of the model's element types, nor an array "
                     f"of the model at {location or 'elem'!r}")


def set_boundary_condition(model: Any, field: str, value: Any = 0.0, component: int | None = None,
                           location: str | None = None) -> None:
    """Fixes the DOF field @p field on the DOFs of the selected entities (``value=None`` frees them).

    @p location: the entities holding the DOFs - 'edge' (default) or 'face' for an edge (Nedelec) field, 'node'
    (default) for a nodal one; 'elem' fixes all the DOFs of the elements. An entity is covered when it is selected,
    or when all its sub-entities of @p location are (edges selected: the faces between them too, for the face DOFs of
    higher orders); with its closure. @p value: a number (nodal fields), a vector (edge / vector nodal fields), a
    function of the coordinates (n, sdim) -> values, or one value per selected node (nodal fields of the mesh order).
    @p component: of a vector nodal field (2D out-of-plane fields: 2 or None).

    Circuit scalars (VOLT, EMF, V; location 'node' or 'elem'): the scalar of each conductor with a selected node /
    element fixed to @p value (None: free, driven by its load)."""
    model = _model(model)
    if _is_scalar(model, field):
        for c in _conductors(model, field, location or "node"):
            spec = model.circuit.setdefault((field, c), {"fixed": None, "load": 0.0})
            spec["fixed"] = None if value is None else float(value)
        return
    info = model.field_space(field)
    kind = info["kind"]
    location = location or ("edge" if kind == "nd" else "node")
    _check_location(model, location)
    if kind == "nd" and location == "node":
        raise ModelError(f"{field} is an edge field: its DOFs are on the edges (and faces): select edges "
                         f"(select_ext(model, 'edge'), select_from(model, 'edge', 'elem')) and use location='edge'")
    if kind == "oop":
        if component not in (None, 2):
            raise ModelError(f"{field} is out of plane (2D): component 2 or None")
        component = None
    if component is not None and kind != "vh1":
        raise ModelError(f"{field} is not a vector nodal field: no component")
    topo = model.topology
    fes, sfes = info["fes"], info["sfes"]
    mask = selection_mask(model, location)
    same_nodes = location == "node" and kind != "nd" and info["order"] == topo.node_space.GetMaxElementOrder()
    if same_nodes:   # the nodes are the DOFs (scalar numbering of the field's space)
        ldofs = np.nonzero(mask)[0]
    else:
        ldofs = topo.entity_dofs(sfes, entities.filled(topo, location, mask))
    ns = sfes.GetVSize()
    comps = [component] if component is not None else list(range(info["ncomp"]))
    vdofs = np.concatenate([c * ns + ldofs for c in comps]) if kind == "vh1" else ldofs
    from ._mfem import MPI
    comm = model.comm if hasattr(model.comm, "allreduce") else MPI.COMM_WORLD
    if comm.allreduce(int(mask.any()), op=MPI.MAX) and not comm.allreduce(int(vdofs.size), op=MPI.SUM):
        raise ModelError(f"set_boundary_condition({field}): the selected {location}s hold no DOF of {field} (order "
                         f"{info['order']}: e.g. mid-edge nodes for a linear field; select its vertices, edges or faces)")
    bc = model.constraint(field)
    if value is None:
        bc.free(vdofs)
        return
    bc.fix(vdofs, _projected(model, info, value, component, vdofs, ldofs, mask, same_nodes))


def _projected(model: Model, info: dict, value: Any, component: int | None, vdofs: np.ndarray, ldofs: np.ndarray,
               mask: np.ndarray, same_nodes: bool) -> np.ndarray:
    """The values of the fixed DOFs: @p value projected on the field's space (exact for constants)."""
    kind, dim = info["kind"], model.mesh.Dimension()
    a = None if callable(value) else np.asarray(value, dtype=float)
    if a is not None and a.ndim == 0 and float(a) == 0.0:
        return np.zeros(vdofs.size)
    if a is not None and a.ndim == 1 and a.size == int(mask.sum()) and kind != "nd" and (a.size != dim or kind == "h1"):
        if not same_nodes:
            raise ModelError("one value per selected node: for nodal fields of the mesh order only")
        per_node = np.zeros(mask.size)
        per_node[np.nonzero(mask)[0]] = a
        out = per_node[ldofs]
        return np.tile(out, vdofs.size // max(ldofs.size, 1))
    gf = mfem.ParGridFunction(info["fes"])
    gf.Assign(0.0)
    scalar = kind in ("h1", "oop") or (kind == "vh1" and component is not None)
    sdim = model.mesh.SpaceDimension()
    if scalar:
        if a is not None and a.ndim != 0:
            raise ModelError(f"{info} : one number per DOF, got {a.shape}")
        coeff = mfem.ConstantCoefficient(float(a)) if a is not None else _ScalarFunction(value, sdim)
        if kind == "vh1":
            target = mfem.ParGridFunction(info["sfes"])
            target.ProjectCoefficient(coeff)
            ns = info["sfes"].GetVSize()
            full = np.zeros(gf.Size())
            full[component * ns:(component + 1) * ns] = target.GetDataArray()
            return full[vdofs]
        gf.ProjectCoefficient(coeff)
        return gf.GetDataArray()[vdofs].copy()
    vdim = info["ncomp"] if kind == "vh1" else dim
    if a is not None:
        if a.ndim == 0:
            raise ModelError("a vector value for an edge / vector field")
        v = np.zeros(vdim)
        v[: min(vdim, a.size)] = a[:vdim]
        coeff = mfem.VectorConstantCoefficient(mfem.Vector(v))
    else:
        coeff = _VectorFunction(value, sdim, vdim)
    gf.ProjectCoefficient(coeff)
    return gf.GetDataArray()[vdofs].copy()


class _ScalarFunction(mfem.PyCoefficient):
    def __init__(self, fn, sdim):
        super().__init__()
        self.fn, self.sdim = fn, sdim

    def EvalValue(self, x):
        return float(np.asarray(self.fn(np.asarray(x, dtype=float).reshape(1, -1)[:, : self.sdim])).reshape(-1)[0])


class _VectorFunction(mfem.VectorPyCoefficient):
    def __init__(self, fn, sdim, vdim):
        super().__init__(vdim)
        self.fn, self.sdim, self.vdim = fn, sdim, vdim

    def EvalValue(self, x):
        v = np.asarray(self.fn(np.asarray(x, dtype=float).reshape(1, -1)[:, : self.sdim]), dtype=float).reshape(-1)
        return list(v[: self.vdim])


# ---------------------------------------------------------------------------------------------------- reading


def get_values(model: Any, array_name: str, location: str = "elem") -> np.ndarray:
    """The whole array (zero-copy view; ids: an int copy) of the local entities."""
    model = _model(model)
    if array_name in ID_NAMES:
        return model.ids[array_name]
    return model.array(location, array_name)


def get_selection_values(obj: Any, array_name: str, component: int | str | None = 0, location: str = "node") -> np.ndarray:
    """The values at the selected entities (a copy, increasing index): ids, "ID", arrays of the model; with a
    DofSystem also the solution fields and the derived fields (B, H, Jt, ...): at the nodes (interpolated) or element
    means (location 'elem'). @p component: of a vector, "magnitude", or None (all)."""
    model = _model(obj)
    sel = selected_ids(model, location)
    system = None if isinstance(obj, Model) else obj
    if system is not None and _is_scalar(model, array_name):
        # a circuit scalar: the value of the conductor of each selected node / element (its CONSTANT group)
        values = _scalar_values(system, array_name, location)
        return values[sel]
    if system is not None and array_name not in ID_NAMES and array_name != ID and (location, array_name) not in model.arrays:
        values = _field_values(system, array_name, location)
    elif array_name in ID_NAMES or array_name == ID:
        return _values(model, array_name, 0, location)[sel]
    else:
        values = model.array(location, array_name)
    values = values[sel]
    if values.ndim == 1 or component is None:
        return values.copy()
    if component == "magnitude":
        return np.linalg.norm(values, axis=1)
    return values[:, int(component)].copy()


def _scalar_values(system: Any, field: str, location: str) -> np.ndarray:
    """Per local node / element: the value of the circuit scalar @p field of its conductor (NaN outside)."""
    model = system.model
    by_constant = {}
    for sc in system.scalars:
        if sc.field == field and "[" in sc.name:
            by_constant[int(sc.name.split("[", 1)[1].rstrip("]"))] = sc.value
    regions = {r.attribute: r.constant for r, _ in model.field_definitions(field)}
    by_attribute = np.full(len(model.regions) + 1, np.nan)
    for a, c in regions.items():
        by_attribute[a] = by_constant.get(c, np.nan)
    per_elem = by_attribute[model.attributes]
    if location == "elem":
        return per_elem
    if location != "node":
        raise ModelError(f"a circuit scalar at the nodes or elements, not {location!r}")
    out = np.full(model.topology.n_nodes, np.nan)
    nd = model.topology.node_dofs("elem")
    inside = ~np.isnan(per_elem)
    out[nd.entries(inside)] = per_elem[nd.rows[inside[nd.rows]]]
    return out


def _element_means(system: Any, coeff: Any, vdim: int) -> np.ndarray:
    """The element means of a (vector) coefficient, (ne,) or (ne, vdim), vectorised: the coefficient evaluated by
    MFEM at all the points of a QuadratureSpace (Coefficient::Project), summed per element with the physical weights
    (numpy). Quadrature order p + 2 m (p the highest field order, m the mesh order): exact for the operands of the
    fields (values, curls, gradients, times piecewise constant coefficients) on the elements of the mesh order."""
    topo = system.model.topology
    cache = system.__dict__.setdefault("_mean_cache", {})
    if "qs" not in cache:
        order = max(f.order for f in system.fields.values()) + 2 * topo.mesh_order
        qs = mfem.QuadratureSpace(system.mesh, order)
        offsets = np.array(qs.Offsets(mfem.QSpaceOffsetStorage_FULL).GetDataArray(), dtype=np.int64)
        from ._mfem import ext
        w = ext().quadrature_weights(qs)   # (qs.GetWeights crashes on the L2 nodes of periodic meshes)
        cache.update(qs=qs, starts=offsets[:-1], w=w, volume=np.add.reduceat(w, offsets[:-1]) if w.size else w,
                     qf={})
    if vdim not in cache["qf"]:
        cache["qf"][vdim] = mfem.QuadratureFunction(cache["qs"], vdim)
    qf, w, starts = cache["qf"][vdim], cache["w"], cache["starts"]
    if not w.size:
        return np.zeros((0,) if vdim == 1 else (0, vdim))
    coeff.Project(qf)
    v = qf.GetDataArray()
    if vdim == 1:
        return np.add.reduceat(v * w, starts) / cache["volume"]
    return np.add.reduceat(v.reshape(-1, vdim) * w[:, None], starts, axis=0) / cache["volume"][:, None]


def _field_values(system: Any, name: str, location: str) -> np.ndarray:
    """A solution or derived field at the local nodes (interpolated) or as element means."""
    model = system.model
    topo = model.topology
    if name in system.fields:
        # through the operands of the derived fields: Cartesian values also for vector nodal fields in cylindrical
        # components (rotational periodicity)
        from .library import Operand
        coeff, rank = system.field_coefficients.operand(Operand(name, "value", 0))
        vector = rank == 1
    else:
        coeff, rank = system.field_coefficients.coefficient(name)
        system.field_coefficients.refresh()
        vector = rank == 1
    if location == "elem":
        return _element_means(system, coeff, coeff.GetVDim() if vector else 1)
    if location != "node":
        raise ModelError(f"field values at the nodes or elements, not {location!r}")
    # at the nodes: the field interpolated on the node space (MFEM projection; a shared node from one element)
    nc = coeff.GetVDim() if vector else 1
    gf = topo.gridfunction(topo.space("h1", topo.mesh_order, nc))
    gf.ProjectCoefficient(coeff)
    data = gf.GetDataArray()
    return data.reshape(-1, nc).copy() if vector else data.copy()

__all__ = [
    "ID", "apply_mask", "cm", "cmsel", "esln", "get_selection_values", "get_values", "inv", "nsel_ext", "nsle", "select",
    "select_all", "select_ext", "select_from", "select_one", "select_pos", "select_where", "selected_ids", "selection_mask",
    "set_attribute", "set_boundary_condition", "set_load", "unselect_all",
]
