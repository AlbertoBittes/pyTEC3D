"""The model (pytec3d.fem.model): regions and ids, arrays, parameters, rotations, block constraints; the MFEM helpers
of pytec3d.fem._mfem."""

import numpy as np
import pytest
from fem_models import cartesian_model

from pytec3d.fem._mfem import MPI, attribute_marker, int_array, int_values, mfem
from pytec3d.fem.model import Model, ModelError


def test_mfem_helpers():
    a = int_array([3, 1, 2])
    assert int_values(a).tolist() == [3, 1, 2] and int_values(mfem.intArray()).tolist() == []
    assert int_values(attribute_marker([2, 4, 9], 4)).tolist() == [0, 1, 0, 1]


def test_materials_are_the_attributes_and_arrays():
    data = {"materials": {"1": {"mur": 1.0}, "2": {"mur": 2.0}}}
    model = cartesian_model(2, data=data)
    assert model.loaded is None
    with pytest.raises(ModelError, match="not loaded"):
        _ = model.layout
    assert {r.geometry for r in model.regions} == {mfem.Geometry.SQUARE}
    assert [(r.attribute, r.material, r.domain) for r in model.regions] == [(1, 1, "NON_CONDUCTING"),
                                                                            (2, 2, "SOLID_CONDUCTOR")]
    materials = model.materials
    assert np.array_equal(materials, model.attributes)
    assert int_values(model.marker([model.regions[1]])).tolist() == [0, 1]
    view = model.add_array("elem", "w", ncomp=3)
    view[:] = 1.5
    assert model.array("elem", "w").shape == (model.mesh.GetNE(), 3) and (model.arrays[("elem", "w")]
                                                                            .GetDataArray() == 1.5).all()
    with pytest.raises(ModelError, match="no elem array"):
        model.array("elem", "missing")
    # new material ids before loading: the attributes follow (attribute = material)
    model.data["materials"]["7"] = {"mur": 3.0, "domain": "SOLID_CONDUCTOR"}
    model.set_materials(np.where(materials == 2, 7, 1))
    assert [(r.attribute, r.material) for r in model.regions] == [(1, 1), (7, 7)]
    assert np.array_equal(np.asarray(model.mesh.GetAttributeArray()).reshape(-1), model.materials)
    model.load(0, order=2, out_of_plane_length=2.5)
    assert model.order == 2 and model.lz == 2.5 and model.element_type.name == "Elem0"
    assert MPI.COMM_WORLD.allreduce(model.layout.size) > 0
    # loaded: materials and their properties are fixed
    with pytest.raises(ModelError, match="fixed once the model is loaded"):
        model.set_materials(model.materials)
    with pytest.raises(TypeError):
        model.data["materials"]["1"]["mur"] = 5.0
    with pytest.raises(ModelError, match="already loaded"):
        model.load(0)


def test_model_data_sections():
    with pytest.raises(ModelError, match="unknown sections.*real constants are material properties"):
        cartesian_model(2, data={"element_types": {}, "constants": {}})
    with pytest.raises(ModelError, match="unknown domain"):
        cartesian_model(2, data={"materials": {"1": {"domain": "NOPE"}}})


def test_material_parameters():
    data = {"materials": {"1": {"mur": 2.0}, "2": {"mur": np.diag([1.0, 2.0, 3.0]).tolist(), "rho": 1e-7}}}
    model = cartesian_model(3, 6, data=data)
    p1, p2 = (model.region_parameters(r) for r in model.regions)
    assert np.allclose(p1["mur"], 2 * np.eye(3)) and np.allclose(p1["M"], 0.0)      # number: isotropic; default
    assert "rho" not in p1   # (NON_CONDUCTING: no rho in Elem6)
    assert np.allclose(p2["mur"], np.diag([1.0, 2.0, 3.0]))
    assert np.isclose(p2["rho"], 1e-7 * np.eye(3)).all()
    assert model.frame(model.regions[0]) is None   # no coordinate_system: the global system


def test_mixed_geometries_of_a_material():
    """Triangles and quadrilaterals of one material: two regions, the material's attribute and one above."""
    text = """MFEM mesh v1.0

dimension
2

elements
3
3 3 0 1 4 3
5 3 1 2 5 4
5 2 3 4 6

boundary
0

vertices
7
2
0 0
1 0
2 0
0 1
1 1
2 1
0.5 2
"""
    import io
    serial = mfem.Mesh(io.StringIO(text), 1, 0, True)
    mesh = mfem.ParMesh(MPI.COMM_WORLD, serial)
    model = Model(mesh, {"materials": {"3": {"mur": 1.0}, "5": {"mur": 1.0}}})
    pairs = [(r.attribute, r.material, r.geometry) for r in model.regions]
    # material 5: its lowest geometry keeps the attribute 5, its quadrilateral gets 6 (above every material)
    assert pairs == [(3, 3, mfem.Geometry.SQUARE), (5, 5, mfem.Geometry.TRIANGLE), (6, 5, mfem.Geometry.SQUARE)]
    assert set(model.materials.tolist()) <= {3, 5}
    assert np.array_equal(model.attributes, np.asarray(model.mesh.GetAttributeArray()).reshape(-1))


def test_block_constraints():
    model = cartesian_model(2, 0, order=2, data={"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0}}})
    bc = model.constraint("A_z")
    assert bc.fes is model.layout.block("A_z").fes and bc.fec == "H1"
    bc.fix_boundary([4], lambda p: 3.0 + p[1])           # x = 0
    tdofs = bc.true_dofs()
    comm = MPI.COMM_WORLD
    assert comm.allreduce(len(tdofs)) == 5               # the H1_2 nodes of x = 0
    assert np.allclose(np.sort(np.concatenate(comm.allgather(bc.true_values()[tdofs]))),
                       3.0 + np.array([0.0, 0.25, 0.5, 0.75, 1.0]))
    bc.free(np.nonzero(bc.fixed)[0])
    assert comm.allreduce(len(bc.true_dofs())) == 0


def test_tangential_constraint_on_edges():
    model = cartesian_model(3, 8, data={"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0, "rho": 1.0}}})
    bc = model.constraint("A")
    assert bc.fec == "ND"
    bc.fix_boundary([1], [1.0, 0.0, 0.0])               # z = 0: circulation of (1, 0, 0) along its edges
    values = bc.true_values()[bc.true_dofs()]
    comm = MPI.COMM_WORLD
    # 12 edges on the face z = 0 (2 x 2 cells): 6 along x (circulation +-1/2), 6 along y (0)
    assert comm.allreduce(len(values)) == 12
    assert comm.allreduce(int(np.isclose(np.abs(values), 0.5).sum())) == 6

