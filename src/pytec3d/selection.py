"""Selections and values on them, in the style of the APDL selection commands - the commands of the VTK-based API on
the MFEM model (``Model``: the mesh with its arrays and the model data).

The current selection is kept on the model, one mask per location over the local entities of each rank - working
state, not saved with the model (the components are: ``cm``):

* ``"node"``: all the geometric nodes of the mesh (vertices, mid-edge, face and cell nodes of a curved mesh);
* ``"elem"``: the elements;
* ``"edge"``, ``"face"``: the edges and (3D) the faces of the mesh - where the DOFs of edge (Nedelec) fields live.

Every selecting function takes a ``mode``: ``"s"`` replace the selection, ``"a"`` add to it, ``"r"`` reselect within
it, ``"u"`` remove from it. A typical sequence (an edge field fixed on the outer boundary, a coil load)::

    from pytec3d import selection as sel

    solver.load_model(model)                            # the formulation of the solver: the fields, the loads
    sel.select_all(model)
    sel.select_ext(model, "edge")                       # the edges on the outside of the selected elements
    sel.set_boundary_condition(model, "A", 0.0, location="edge")
    sel.select(model, "MATERIAL", 2, location="elem")
    sel.set_load(model, "Js", 1e6, component=2, location="elem")

Components (``cm``, ``cmsel``): named selections stored as arrays of the model (saved with it; +1 on their entities,
-1 elsewhere, selected by > 0 - the components of an ANSYS mesh come so from the converter, convert.py), combined with
the current selection by the modes.

Values on the selection - three commands, each with its own meaning:

* ``set_material``: the MATERIAL of the elements (the element attribute, an integer), before the model is loaded;
* ``set_boundary_condition``: a DOF field (or one component block, ``component``) fixed on the DOFs of the selected
  entities - nodes for H1 fields, edges / faces for ND / RT ones, elements for L2 and global ones (``None`` frees
  them); kept per block in ``model.constraints``;
* ``set_load``: element loads (Js, ...: the element arrays), DOF loads (``dof_loads`` of the formulation: AMPS,
  CURR, CSG, VLTG on the DOFs of their field, per block in ``model.loads``; on a coupled set - a conductor's or a
  coil's global DOFs - the value counts once per set), or any other array of the model.

Global fields (VOLT, EMF, the 2D V) are ordinary blocks (one value per element of their regions) whose instances are
couplings (``Model.couple``): fixing or loading the elements of a conductor fixes or loads its instance.

``get_selection_values`` reads arrays, ids and, with a system, the solution (a field or one of its blocks) and the
output fields (B, H, E, Jt, ...): at the nodes (interpolated) or element means. Boundary conditions and loads need the
formulation: the model loaded into a solver (Solver.load_model). Collective calls: every rank must call the same
commands (shared entities are made consistent across the ranks).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import entities
from ._mfem import mfem
from .library import CYLINDRICAL
from .model import Model, ModelError

MODES = ("s", "a", "r", "u")
#: the name selecting by material (the element attribute)
MATERIAL = "MATERIAL"
LOCATIONS = ("node", "edge", "face", "elem")
def _model(obj: Any) -> Model:
    """The model of a Model, a Solver or a system."""
    return obj if isinstance(obj, Model) else obj.model


def _system(obj: Any) -> Any:
    """The system of a Solver (or the system itself)."""
    return obj.system if hasattr(obj, "load_model") and hasattr(obj, "system") else obj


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
    """One value per local entity: the materials, or a component / the magnitude of an array."""
    if name == MATERIAL:
        if location != "elem":
            raise ModelError("MATERIAL is the element attribute: location='elem'")
        return model.materials
    values = model.array(location, name)
    if component == "magnitude":
        return np.abs(values) if values.ndim == 1 else np.linalg.norm(values, axis=1)
    return values if values.ndim == 1 else values[:, int(component)]


# ---------------------------------------------------------------------------------------------------- select


def select(model: Any, array_name: str, value: Any, component: int | str = 0, location: str = "node",
           mode: str = "s") -> None:
    """Selects the entities whose array value matches @p value: one value, a tuple (low, high) (inclusive), or a
    list / set / 1D array of values. @p array_name: an id (location 'elem') or an array of the model."""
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
    node space; elements: their parallel global number) - one node of a conductor, e.g. to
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
    else:
        first = model.mesh.GetGlobalElementNum(0) if model.distributed and model.mesh.GetNE() else 0
        numbers = idx + first
    best = int(numbers.min()) if numbers.size else np.iinfo(np.int64).max
    best_all = comm.allreduce(best, op=MPI.MIN)
    out = np.zeros_like(mask)
    out[idx[numbers == best_all]] = True
    apply_mask(model, out, location, "s")


def cm(model: Any, name: str, location: str = "elem") -> np.ndarray:
    """Stores the current selection of @p location as the component @p name: an array of the model at that location
    (+1 on the selected entities, -1 elsewhere; saved with the model). Returns its view."""
    model = _model(model)
    mask = selection_mask(model, location)
    if not model.has_array(location, name):
        model.add_array(location, name)
    view = model.array(location, name)
    view[:] = np.where(mask, 1.0, -1.0)
    return view


def cmsel(model: Any, name: str, location: str = "elem", mode: str = "s") -> None:
    """Selects the component @p name (its entities: value > 0) by @p mode: "s" its entities, "a" adds them, "r"
    reselects within them, "u" removes them - the boolean combinations of components and selections."""
    model = _model(model)
    apply_mask(model, model.array(location, name) > 0.0, location, mode)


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


def set_material(model: Any, value: Any) -> None:
    """Sets the MATERIAL (the element attribute) of the selected elements: one id or one per selected element. Before
    the model is loaded (the materials are fixed by Solver.load_model)."""
    model = _model(model)
    values = model.materials
    sel = selected_ids(model, "elem")
    values[sel] = _per_selected(value, sel.size, None, "set_material").astype(np.int64)
    model.set_materials(values)


def _load_parameter(model: Model, name: str):
    return model.element_type.parameters.get(name)


def _dof_load_field(model: Model, name: str) -> str | None:
    """The DOF field of a DOF load of the formulation (AMPS -> V, CURR -> VOLT, CSG -> A, VLTG -> T)."""
    load = model.element_type.dof_loads.get(name)
    return None if load is None else load.field


def _component_index(label: str) -> int:
    """The flattened index of a component label in a 3D value ("" a scalar: 0, "z": 2, "xy": 1; the cylindrical
    components of a cyclic type: "r" 0, "phi" 1, "z" 2 of a value in cylindrical components)."""
    if label in CYLINDRICAL:
        return CYLINDRICAL.index(label)
    k = 0
    for axis in label:
        k = 3 * k + "xyz".index(axis)
    return k


def _blocks(model: Model, name: str, component: int | str | None) -> list[Any]:
    """The blocks of a DOF field (all, or the one of @p component: an index of a vector field or a label) or the
    block @p name itself."""
    layout = model.layout
    if name not in layout.fields:
        return [layout.block(name)]
    blocks = layout.field_blocks(name)
    if component is None:
        return blocks
    label = "xyz"[component] if isinstance(component, (int, np.integer)) else str(component)
    chosen = [b for b in blocks if b.component == label]
    if not chosen:
        raise ModelError(f"{name} has no component {component!r} (blocks: {[b.name for b in blocks]})")
    return chosen


def _default_location(model: Model, block: Any) -> str:
    """Where the DOFs of a block are selected: nodes (H1), edges (ND; 2D RT), faces (3D RT), elements (L2, global)."""
    fec = block.field.fec
    if fec == "ND" or (fec == "RT" and model.mesh.Dimension() == 2):
        return "edge"
    if fec == "RT":
        return "face"
    return "node" if fec == "H1" else "elem"


def _selected_dofs(model: Model, name: str, component: int | str | None,
                   location: str | None) -> list[tuple[Any, np.ndarray, bool, np.ndarray, str]]:
    """Per block: (block, its local DOFs on the selection, whether they are the selected nodes themselves, the
    selection mask, the location). An entity is covered when selected or when all its sub-entities of the location
    are, with its closure. Collective."""
    from ._mfem import MPI
    topo = model.topology
    comm = model.comm if hasattr(model.comm, "allreduce") else MPI.COMM_WORLD
    out = []
    for b in _blocks(model, name, component):
        where = _check_location(model, location or _default_location(model, b))
        if b.field.fec in ("ND", "RT") and where in ("node", "elem"):
            raise ModelError(f"{b.field.name} is an {b.field.fec} field: its DOFs are on the edges (and faces): select "
                             "them (select_ext(model, 'edge'), select_from(model, 'edge', 'elem')) and use location="
                             "'edge' or 'face'")
        mask = selection_mask(model, where)
        same_nodes = where == "node" and b.fes is topo.node_space
        ldofs = np.nonzero(mask)[0] if same_nodes else topo.entity_dofs(b.fes, entities.filled(topo, where, mask))
        if comm.allreduce(int(mask.any()), op=MPI.MAX) and not comm.allreduce(int(ldofs.size)):
            raise ModelError(f"the selected {where}s hold no DOF of {b.name} (e.g. mid-edge nodes of a linear field: "
                             "select its vertices, edges or faces)")
        out.append((b, ldofs, same_nodes, mask, where))
    return out


def set_load(model: Any, name: str, value: Any, component: int | None = None, location: str | None = None) -> None:
    """Sets a load on the selection.

    * Element loads (``element_loads`` of the formulation, e.g. Js; location 'elem'): the element array @p name
      (created at zero; 3D vectors also in 2D) on the selected elements, @p component or all of them; one value /
      vector or one per element.
    * DOF loads (``dof_loads`` of the formulation: AMPS, CURR, CSG, VLTG): the value on each DOF of their field on
      the selection (nodes, edges / faces, elements as set_boundary_condition; @p component: one block); on a coupled
      set (a conductor's global DOFs) the value counts once per set. ``None`` removes them.
    * Any other array of the model at @p location (default 'elem'; Model.add_array): its values on the selection."""
    model = _model(model)
    p = _load_parameter(model, name)
    if p is not None and p.source == "element":
        location = location or "elem"
        if location != "elem":
            raise ModelError(f"{name} is an element load: location='elem'")
        if not model.has_array("elem", name):
            model.add_array("elem", name, ncomp=3 ** p.rank)
        _set_array(model, "elem", name, value, component)
        return
    field = _dof_load_field(model, name)
    if field is not None:
        for b, ldofs, same_nodes, mask, _ in _selected_dofs(model, field, component, location):
            load = model.load_values(b.name)
            if value is None:
                load.free(ldofs)
            else:
                load.fix(ldofs, _per_dof(value, ldofs, same_nodes, mask, f"set_load({name})"))
        return
    if model.has_array(location or "elem", name):   # any other array of the model (one value or one per entity)
        _set_array(model, location or "elem", name, value, component)
        return
    raise ModelError(f"{name} is neither an element load, a DOF load of {model.element_type.name}, nor an array of "
                     f"the model at {location or 'elem'!r}")


def _set_array(model: Model, location: str, name: str, value: Any, component: int | None) -> None:
    arr = model.array(location, name)
    sel = selected_ids(model, location)
    if arr.ndim == 1 or component is not None:
        target = arr if arr.ndim == 1 else arr[:, int(component)]
        target[sel] = _per_selected(value, sel.size, None, f"set_load({name})")
    else:
        arr[sel] = _per_selected(value, sel.size, arr.shape[1], f"set_load({name})")


def _per_dof(value: Any, ldofs: np.ndarray, same_nodes: bool, mask: np.ndarray, what: str) -> np.ndarray:
    """One number for every DOF, or one per selected node (DOFs on the selected nodes themselves)."""
    a = np.asarray(value, dtype=float)
    if a.ndim == 0:
        return np.full(ldofs.size, float(a))
    if a.ndim == 1 and same_nodes and a.size == int(mask.sum()):
        per_node = np.zeros(mask.size)
        per_node[np.nonzero(mask)[0]] = a
        return per_node[ldofs]
    raise ModelError(f"{what}: one number, or one per selected node (fields of the mesh order), got {a.shape}")


def set_boundary_condition(model: Any, field: str, value: Any = 0.0, component: int | str | None = None,
                           location: str | None = None) -> None:
    """Fixes a DOF field (all its blocks, or the block of @p component; or a block by its name, ``A_z``) on the DOFs
    of the selected entities (``value=None`` frees them).

    @p location: the entities holding the DOFs - nodes (default for H1 fields), edges / faces (default for ND / RT),
    elements (default for L2 and global fields; for H1: all the DOFs of the elements). An entity is covered when it is
    selected, or when all its sub-entities of @p location are; with its closure. @p value: a number, a 3D vector (the
    component of each block; ND / RT: the tangential / normal trace), a function of the coordinates (n, sdim) ->
    values, or one value per selected node (H1 fields of the mesh order). A global field fixed on elements of an
    instance fixes the instance (couplings)."""
    model = _model(model)
    for b, ldofs, same_nodes, mask, _ in _selected_dofs(model, field, component, location):
        bc = model.constraint(b.name)
        if value is None:
            bc.free(ldofs)
        else:
            bc.fix(ldofs, _projected(model, b, value, ldofs, same_nodes, mask))


def _projected(model: Model, block: Any, value: Any, ldofs: np.ndarray, same_nodes: bool,
               mask: np.ndarray) -> np.ndarray:
    """The values of the fixed DOFs: @p value projected on the block's space (exact for constants)."""
    a = None if callable(value) else np.asarray(value, dtype=float)
    if a is not None and a.ndim == 0 and float(a) == 0.0:
        return np.zeros(ldofs.size)
    vector = block.field.fec in ("ND", "RT")
    if a is not None and a.ndim == 1 and same_nodes and a.size == int(mask.sum()) and a.size != 3:
        return _per_dof(a, ldofs, same_nodes, mask, f"set_boundary_condition({block.name})")
    sdim = model.mesh.SpaceDimension()
    k = None if vector or not block.component else _component_index(block.component)
    if a is None:   # a function: projected on the elements holding the DOFs, evaluated once on all their points
        return _project_function(block.fes, value, ldofs, sdim, vector, k)
    gf = mfem.ParGridFunction(block.fes)
    gf.Assign(0.0)
    if vector:
        if a.ndim != 1:
            raise ModelError(f"{block.name}: a vector value for an {block.field.fec} field")
        v = np.zeros(sdim)
        v[: min(sdim, a.size)] = a[:sdim]
        coeff = mfem.VectorConstantCoefficient(mfem.Vector(v))
    else:
        number = float(a) if a.ndim == 0 else float(np.asarray(a).reshape(-1)[k or 0])
        coeff = mfem.ConstantCoefficient(number)
    gf.ProjectCoefficient(coeff)
    return np.asarray(gf.GetDataArray())[ldofs].copy()


def _project_function(fes: Any, fn: Any, ldofs: np.ndarray, sdim: int, vector: bool, k: int | None) -> np.ndarray:
    """The values on the local DOFs @p ldofs of a function of the coordinates (n, sdim) -> values, projected on the
    space @p fes as MFEM's GridFunction::ProjectCoefficient does it (each element's projection, FiniteElement::Project:
    nodal values, tangential / normal moments of the edge / face DOFs), on the elements holding the DOFs only. The
    function is called once: a first pass records the points of the element projections, a second one replays the
    values (MFEM evaluates the coefficient at the same points in the same order)."""
    out = np.zeros(fes.GetVSize())
    if not ldofs.size:
        return out[ldofs]
    from .entities import CSR
    table = CSR.of_table(fes.GetElementToDofTable())
    wanted = np.zeros(fes.GetVSize(), dtype=bool)
    wanted[ldofs] = True
    elements = np.flatnonzero(table.any(wanted))
    recorder = _Recorder(sdim, sdim if vector else 0)
    vals, vdofs = mfem.Vector(), mfem.intArray()
    mesh = fes.GetMesh()
    T = mfem.IsoparametricTransformation()   # (owned here: PyMFEM's GetElementTransformation(e) is a temporary)
    for replay in (False, True):
        recorder.start(replay, fn, k)
        for e in elements.tolist():
            mesh.GetElementTransformation(e, T)
            fe = fes.GetFE(e)
            vals.SetSize(fe.GetDof())   # (sized by the caller, as GridFunction::ProjectCoefficient does)
            fe.Project(recorder.coeff, T, vals)
            if replay:
                fes.GetElementVDofs(e, vdofs)
                d = np.asarray(vdofs.GetDataArray())
                v = np.asarray(vals.GetDataArray())
                out[np.where(d >= 0, d, -1 - d)] = np.where(d >= 0, v, -v)
    return out[ldofs].copy()


class _Recorder:
    """A coefficient of a vectorized function for the element projections of _project_function: first records the
    points it is evaluated at (returning zeros), then replays the function's values at them in the same order."""

    def __init__(self, sdim: int, vdim: int):
        self.sdim, self.vdim = sdim, vdim
        recorder = self

        if vdim:
            class _Coefficient(mfem.VectorPyCoefficient):
                def EvalValue(self, x):
                    return recorder.value(x)
            self.coeff = _Coefficient(vdim)
        else:
            class _Coefficient(mfem.PyCoefficient):
                def EvalValue(self, x):
                    return recorder.value(x)
            self.coeff = _Coefficient()

    def start(self, replay: bool, fn: Any, k: int | None) -> None:
        if replay:
            x = np.array(self.points, dtype=float).reshape(-1, self.sdim) if self.points else np.zeros((0, self.sdim))
            v = np.asarray(fn(x), dtype=float).reshape(len(x), -1) if len(x) else np.zeros((0, max(self.vdim, 1)))
            if self.vdim:
                self.values = v[:, : self.vdim]
            else:
                self.values = v[:, k or 0] if v.shape[1] > 1 else v[:, 0]
        else:
            self.points: list = []
        self.replay, self.count = replay, 0

    def value(self, x):
        if not self.replay:
            self.points.append(np.asarray(x, dtype=float)[: self.sdim].copy())
            return [0.0] * self.vdim if self.vdim else 0.0
        v = self.values[self.count]
        self.count += 1
        return list(map(float, v)) if self.vdim else float(v)


# ---------------------------------------------------------------------------------------------------- reading


def get_values(model: Any, array_name: str, location: str = "elem") -> np.ndarray:
    """The whole array (zero-copy view; MATERIAL: the materials, a copy) of the local entities."""
    model = _model(model)
    if array_name == MATERIAL:
        return model.materials
    return model.array(location, array_name)


def get_selection_values(obj: Any, array_name: str, component: int | str | None = 0,
                         location: str = "node") -> np.ndarray:
    """The values at the selected entities (a copy, increasing index): ids, arrays of the model; with a solver
    also its solution (a DOF field, 3D vectors, or one block) and the output fields of the formulation (B, H, E,
    Jt, ...): at the nodes (interpolated) or element means (location 'elem'). @p component: of a vector, "magnitude",
    or None (all)."""
    model = _model(obj)
    sel = selected_ids(model, location)
    if array_name == MATERIAL:
        return _values(model, array_name, 0, location)[sel]
    if isinstance(obj, Model) or model.has_array(location, array_name):
        values = model.array(location, array_name)
    else:
        values = _system_values(_system(obj), array_name, location)
    values = values[sel]
    if values.ndim == 1 or component is None:
        return values.copy()
    if component == "magnitude":
        return np.linalg.norm(values, axis=1)
    return values[:, int(component)].copy()


def _tools(system: Any) -> tuple[Any, Any]:
    """The output fields and the projections of a system's quadrature (built once per system)."""
    from .outputs import Outputs, Projection
    cache = system.__dict__.setdefault("_selection_cache", {})
    if "outputs" not in cache:
        cache["outputs"] = Outputs(system.layout, system.forms.coefficients)
        cache["projection"] = Projection(system.model, system.forms.coefficients)
    return cache["outputs"], cache["projection"]


def _point_values(system: Any, name: str) -> np.ndarray:
    """A DOF field (its 3D values), a block (its own values: a component in its frame) or an output field of a system
    at every quadrature point: (points, components)."""
    from .library import Operand
    outputs, _ = _tools(system)
    vectors = (system.x, system.v, system.a)
    layout = system.model.layout
    if name in layout.fields:
        return outputs.operand(Operand(name), vectors)
    if name in [b.name for b in layout.blocks]:
        return outputs.quantity(layout.block(name), "s", vectors[0])
    points = outputs.model_field(system.model, name, vectors)
    if points is None:
        raise ModelError(f"{name}: neither a DOF field or block nor an output field of the model")
    return points


def _system_values(system: Any, name: str, location: str) -> np.ndarray:
    """A solution field / block or an output field of a system: element means or values at the nodes."""
    model = system.model
    if location not in ("node", "elem"):
        raise ModelError(f"system values at the nodes or elements, not {location!r}")
    _, projection = _tools(system)
    points = _point_values(system, name)
    squeeze = points.shape[1] == 1
    if location == "elem":
        out = projection.means(points)
    else:   # the L2 projection interpolated at the nodes (a node shared by elements: one element's value)
        dofs = projection.project(points)
        topo = model.topology
        out = np.zeros((topo.n_nodes, points.shape[1]))
        for k in range(points.shape[1]):
            l2 = mfem.ParGridFunction(projection.l2)
            l2.GetDataArray()[:] = dofs[k]
            node = topo.gridfunction(topo.node_space)
            node.ProjectCoefficient(mfem.GridFunctionCoefficient(l2))
            out[:, k] = node.GetDataArray()
    return out[:, 0] if squeeze else out


def _h1_field_at(system: Any, name: str, points: np.ndarray) -> np.ndarray | None:
    """An H1 scalar or vector field at physical points from its blocks, each on its own space (exact; its 3D
    values: Cartesian components as they are, the cylindrical components of an axisymmetric type rotated with the
    frame at the points), None for other fields (ND, RT, L2, tensors)."""
    from .locate import probe
    layout = system.model.layout
    field = layout.fields.get(name)
    if field is None or field.fec != "H1":
        return None
    blocks = layout.field_blocks(name)
    labels = [b.component for b in blocks]
    if labels == [""]:
        return probe(system.gridfunction(blocks[0].name), points)
    if any(lab not in ("x", "y", "z", *CYLINDRICAL) for lab in labels):
        return None
    pts = np.zeros((len(points), 3))
    pts[:, : np.shape(points)[1]] = points
    cylindrical = system.model.element_type.axisymmetric and system.model.mesh.Dimension() == 3
    if cylindrical:
        origin, a = system.model.loaded.axis
        d = pts - origin
        radial = d - np.outer(d @ a, a)
        r = np.linalg.norm(radial, axis=1)
        e_r = np.divide(radial, r[:, None], out=np.zeros_like(radial), where=r[:, None] > 0)
        frame = {"r": e_r, "phi": np.cross(a, e_r), "z": np.broadcast_to(a, pts.shape)}
    out = np.zeros((len(points), 3))
    for b in blocks:
        v = probe(system.gridfunction(b.name), points)
        if cylindrical:
            out += v[:, None] * frame[b.component]
        else:
            out[:, "xyz".index(b.component)] += v
    return out


def get_values_at(obj: Any, name: str, points: Any, component: int | str | None = None) -> np.ndarray:
    """The values of a solution field / block or an output field of a solver at physical @p points (n, 3; any rank
    may give any points, GSLIB): a block on its own space; an H1 field from its blocks (its 3D values: the
    cylindrical components of an axisymmetric type rotated to Cartesian; exact); another field (its 3D values) or an
    output field on the L2 projection of its quadrature values, element by element (exact for polynomial fields; not
    on pyramids, whose H1 basis is rational). NaN outside the mesh. @p component: of a vector, "magnitude", or None
    (all). Collective."""
    from .locate import probe
    system = _system(obj)
    layout = system.model.layout
    h1 = _h1_field_at(system, name, np.atleast_2d(np.asarray(points, dtype=float)))
    if h1 is not None:
        values = h1
    elif name in [b.name for b in layout.blocks] and name not in layout.fields:
        values = probe(system.gridfunction(name), points)
    else:
        _, projection = _tools(system)
        dofs = projection.project(_point_values(system, name))
        columns = []
        for k in range(dofs.shape[0]):
            gf = mfem.ParGridFunction(projection.l2)
            gf.GetDataArray()[:] = dofs[k]
            columns.append(probe(gf, points))
        values = np.stack(columns, axis=1) if len(columns) > 1 else columns[0]
    if values.ndim == 1 or component is None:
        return values
    if component == "magnitude":
        return np.linalg.norm(values, axis=1)
    return values[:, int(component)]


def integrate(obj: Any, quantity: Any, fields: tuple[str, ...] = (), component: int | None = None) -> Any:
    """The integral over the selected elements of a solver's solution field / block or output field @p quantity (a
    name), or of a function of fields (@p quantity callable: values -> one value or vector per point, @p values the
    point values of @p fields by name, e.g. the loss density ``lambda v: (v["E"] * v["Jt"]).sum(axis=1)``): a number or
    a vector (all the components, or @p component). The physical measure: 2D formulations with their out-of-plane
    measure dl (lz, or lz 2 pi r axisymmetric). The sum over the ranks. Collective."""
    system = _system(obj)
    model = system.model
    q = system.forms.coefficients.quadrature
    _, projection = _tools(system)
    if callable(quantity):
        values = np.asarray(quantity({f: _point_values(system, f) for f in fields}), dtype=float)
    else:
        values = _point_values(system, quantity)
    values = values.reshape(q.size, -1)
    if component is not None:
        values = values[:, [int(component)]]
    weights = projection.weights.copy()
    etype = model.element_type
    if etype.geometry == "planar":
        coefficients = system.forms.coefficients
        dl = coefficients.value(etype, "dl", tuple(model.regions))
        weights *= dl.points if dl.level == "point" else coefficients._region_points(dl)
    inside = selection_mask(model, "elem")[q.element]
    local = (values[inside] * weights[inside, None]).sum(axis=0)
    total = np.array(model.comm.allreduce(local)) if values.shape[1] else local
    return float(total[0]) if total.size == 1 else total


__all__ = [
    "apply_mask", "cm", "cmsel", "esln", "get_selection_values", "get_values", "get_values_at", "integrate", "inv",
    "nsel_ext", "nsle",
    "select", "select_all", "select_ext", "select_from", "select_one", "select_pos", "select_where", "selected_ids",
    "selection_mask", "set_material", "set_boundary_condition", "set_load", "unselect_all",
]
