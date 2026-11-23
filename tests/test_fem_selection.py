"""Selections and values on them (pytec3d.fem.selection): masks and modes, ids and arrays, boundary conditions and
loads on blocks, reading solutions and output fields - the APDL-style commands of the model."""

import numpy as np
import pytest
from fem_models import cartesian_model

from pytec3d.fem import selection as sel
from pytec3d.fem._mfem import MPI
from pytec3d.fem.model import ModelError
from pytec3d.fem.system import LinearSystem

pytest.importorskip("numba")

AIR = {"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0}}}


def _total(a):
    return MPI.COMM_WORLD.allreduce(int(np.sum(a)))


def test_masks_modes_ids_and_components():
    model = cartesian_model(2, 0, domains=("NON_CONDUCTING",) * 2, data=AIR, n=4)
    sel.select(model, "MATERIAL", 2, location="elem")                      # x < 0.5: 8 of 16 elements
    assert _total(sel.selection_mask(model, "elem")) == 8
    sel.select_pos(model, 1, (0.0, 0.3), location="elem", mode="r")     # and y < 0.3: 2 elements
    assert _total(sel.selection_mask(model, "elem")) == 2
    sel.cm(model, "corner")
    sel.select_all(model, "elem")
    sel.cmsel(model, "corner", mode="u")
    assert _total(sel.selection_mask(model, "elem")) == 14
    sel.cmsel(model, "corner")
    owned = model.topology.ldof_to_ltdof(model.topology.node_space) >= 0    # count each shared node once
    sel.nsle(model)                                                    # the 6 nodes of the two corner elements
    assert _total(sel.selection_mask(model, "node") & owned) == 6
    sel.select_all(model, "elem")
    sel.select_ext(model, "node")                                      # the 16 boundary nodes of the 5 x 5 grid
    assert _total(sel.selection_mask(model, "node") & owned) == 16
    sel.select_one(model, "node")
    assert _total(sel.selection_mask(model, "node") & owned) == 1
    with pytest.raises(ModelError, match="fixed once the model is loaded"):   # (cartesian_model loads it)
        sel.set_material(model, 7)
    model = cartesian_model(2, None, domains=("NON_CONDUCTING",) * 2, data=AIR, n=4)
    sel.select_where(model, lambda p: p[:, 0] < 0.3, location="elem")
    sel.set_material(model, 7)
    chosen = sel.selection_mask(model, "elem")
    assert (model.materials[chosen] == 7).all() and (model.materials[~chosen] != 7).all()
    assert np.array_equal(model.attributes, model.materials)           # attribute = material


def test_potential_driven_by_selections():
    """A_z fixed by selections at x = 0 (0) and x = 1 (1): A_z = x; read at the nodes and B as element means."""
    model = cartesian_model(2, 0, domains=("NON_CONDUCTING",) * 2, data=AIR, n=4)
    sel.select_pos(model, 0, (-1e-9, 1e-9))
    sel.set_boundary_condition(model, "A", 0.0, component=2)
    sel.select_pos(model, 0, (1 - 1e-9, 1 + 1e-9))
    sel.set_boundary_condition(model, "A_z", lambda p: np.ones(len(p)))
    assert set(model.constraints) == {"A_z"}
    system = LinearSystem.of(model)
    system.solve()
    sel.select_all(model, "node")
    x = model.topology.centres("node")[:, 0]
    assert np.allclose(sel.get_selection_values(system, "A_z", location="node"), x)
    assert np.allclose(sel.get_selection_values(system, "A", component=None, location="node"),
                       np.stack([0 * x, 0 * x, x], axis=1))
    sel.select_all(model, "elem")
    assert np.allclose(sel.get_selection_values(system, "B", component=None, location="elem"), [0.0, -1.0, 0.0])
    # freeing the boundary condition of x = 1
    sel.select_pos(model, 0, (1 - 1e-9, 1 + 1e-9))
    sel.set_boundary_condition(model, "A_z", None)
    assert MPI.COMM_WORLD.allreduce(len(model.constraint("A_z").true_dofs())) == 5


def test_edge_field_conditions_and_errors():
    model = cartesian_model(3, 8, data={"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0, "rho": 1.0}}})
    sel.select_all(model, "elem")
    sel.select_ext(model, "edge")
    sel.select_pos(model, 2, (-1e-9, 1e-9), location="edge", mode="r")   # the 12 edges of the face z = 0
    sel.set_boundary_condition(model, "A", [1.0, 0.0, 0.0])
    values = model.constraint("A").true_values()[model.constraint("A").true_dofs()]
    assert MPI.COMM_WORLD.allreduce(len(values)) == 12
    assert MPI.COMM_WORLD.allreduce(int(np.isclose(np.abs(values), 0.5).sum())) == 6
    with pytest.raises(ModelError, match="DOFs are on the edges"):
        sel.set_boundary_condition(model, "A", 0.0, location="node")
    with pytest.raises(ModelError, match="neither an element load"):
        sel.set_load(model, "NOPE", 1.0)


def test_element_and_dof_loads(monkeypatch):
    """Js on the selected elements; CURR on the global VOLT of the elements x < 0.5 (one instance per region):
    2 VOLT = CURR integrated per instance: VOLT = 6 on the loaded instance (area 1/2), 0 on the other - the load
    counts once per coupled set, whatever the number of its selected elements."""
    from pytec3d.fem import library
    types = dict(library.element_types())
    types["Elem99"] = library.parse({"Elem99": {
        "geometry": "planar", "time_order": 0, "dof_fields": {"VOLT": {"fec": "global"}},
        "dof_loads": {"CURR": {"field": "VOLT"}},
        "dof_kernels": {"K": [{"trial": "VOLT", "coeff": "4.0", "test": "VOLT"}]}}})["Elem99"]
    monkeypatch.setattr(library, "element_types", lambda: types)
    model = cartesian_model(2, 99, n=4)
    for r in model.regions:
        model.couple("VOLT", elements=model.attributes == r.attribute)
    sel.select_pos(model, 0, (0.0, 0.5), location="elem")
    sel.set_load(model, "CURR", 3.0)
    system = LinearSystem.of(model)
    system.solve()
    centres = model.topology.centres("elem")[:, 0]
    assert np.allclose(system.gridfunction("VOLT").GetDataArray(), np.where(centres < 0.5, 1.5, 0.0))
    js_model = cartesian_model(2, 0, domains=("NON_CONDUCTING", "STRANDED_CONDUCTOR"), data=AIR)
    sel.select(js_model, "MATERIAL", 2, location="elem")
    sel.set_load(js_model, "Js", 5.0, component=2)
    js = js_model.array("elem", "Js")
    selected = sel.selection_mask(js_model, "elem")
    assert np.allclose(js[selected], [0.0, 0.0, 5.0]) and np.allclose(js[~selected], 0.0)


def test_system_of_a_formulation_loads_the_model(tmp_path):
    """The user's sequence: the model (materials with their domain) -> System(formulation, order) -> load_model ->
    boundary conditions by selections -> solve; then the model files (attribute = material, the model data, the
    boundary conditions) written and read back into a new system."""
    from pathlib import Path

    from pytec3d.fem.model import Model
    model = cartesian_model(2, None, domains=("NON_CONDUCTING",) * 2, data=AIR, n=4)
    with pytest.raises(ModelError, match="not loaded"):
        sel.set_boundary_condition(model, "A_z", 0.0)
    system = LinearSystem("Elem0", order=2, out_of_plane_length=0.5)
    system.load_model(model)
    assert model.order == 2 and model.lz == 0.5 and system.layout is model.layout
    sel.select_pos(model, 0, (-1e-9, 1e-9))
    sel.set_boundary_condition(model, "A_z", 0.0)
    sel.select_pos(model, 0, (1 - 1e-9, 1 + 1e-9))
    sel.set_boundary_condition(model, "A_z", 1.0)
    system.solve()
    sel.select_all(model, "node")
    x = model.topology.centres("node")[:, 0]
    assert np.allclose(sel.get_selection_values(system, "A_z", location="node"), x)
    # the model files
    directory = Path(MPI.COMM_WORLD.bcast(str(tmp_path), root=0))
    mesh_path = model.write(directory / "m")
    import json

    from pytec3d.fem import storage
    root = json.loads(storage.root_path(directory / "m").read_text())
    assert set(root[storage.KEY]["data"]) == {"materials"}       # the model data, in the collection's root file
    read = Model.read(mesh_path)                                       # serial: every rank holds all of it
    assert int((read.materials == 2).sum()) == 8
    assert np.array_equal(read.attributes, read.materials)
    again = LinearSystem("Elem0", order=2, out_of_plane_length=0.5, model=read)
    assert set(read.constraints) == {"A_z"}
    again.solve()
    sel.select_all(read, "node")
    assert np.allclose(sel.get_selection_values(again, "A_z", location="node"), read.topology.centres("node")[:, 0])
    with pytest.raises(Exception, match="loaded with"):
        LinearSystem("Elem0", order=1, model=read)
