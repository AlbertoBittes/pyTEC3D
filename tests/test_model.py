"""The model (pytec3d.model): regions and ids, arrays, parameters, rotations, block constraints; the MFEM helpers
of pytec3d._mfem."""

import numpy as np
import pytest
from fem_models import cartesian_model

from pytec3d._mfem import MPI, MfemHelpers, mfem
from pytec3d.errors import ModelError
from pytec3d.formulations import AV
from pytec3d.model import Model


def test_mfem_helpers():
    a = MfemHelpers.int_array([3, 1, 2])   # (kept: GetDataArray is a view of the array)
    assert a.GetDataArray().tolist() == [3, 1, 2] and MfemHelpers.int_array([]).Size() == 0
    marker = MfemHelpers.attribute_marker([2, 4, 9], 4)
    assert marker.GetDataArray().tolist() == [0, 1, 0, 1]


def test_materials_are_the_attributes_and_arrays():
    data = {"materials": {"1": {"mur": 1.0}, "2": {"mur": 2.0}}}
    model = cartesian_model(2, data=data)
    assert model.loaded is None
    with pytest.raises(ModelError, match="not loaded"):
        _ = model._layout
    assert [(r.attribute, r.material, r.domain) for r in model._regions] == [(1, 1, "NON_CONDUCTING"),
                                                                            (2, 2, "SOLID_CONDUCTOR")]
    materials = model.materials
    assert np.array_equal(materials, model._attributes)
    marker = model._marker([model._regions[1]])
    assert marker.GetDataArray().tolist() == [0, 1]
    view = model.add_array("w", ncomp=3)
    view[:] = 1.5
    assert model.array("w").shape == (model.mesh.GetNE(), 3) and (model._arrays["w"].GetDataArray() == 1.5).all()
    with pytest.raises(ModelError, match="no array"):
        model.array("missing")
    # new material ids before loading: the attributes follow (attribute = material)
    model.data["materials"]["7"] = {"mur": 3.0, "domain": "SOLID_CONDUCTOR"}
    model.set_materials(np.where(materials == 2, 7, 1))
    assert [(r.attribute, r.material) for r in model._regions] == [(1, 1), (7, 7)]
    assert np.array_equal(np.asarray(model.mesh.GetAttributeArray()).reshape(-1), model.materials)
    model._load(AV(dim=2), order=2, out_of_plane_length=2.5)
    assert model.order == 2 and model.lz == 2.5 and model.element_type.name == "AV(dim=2)"
    assert MPI.COMM_WORLD.allreduce(model._layout.size) > 0
    # loaded: materials and their properties are fixed
    with pytest.raises(ModelError, match="fixed once the model is loaded"):
        model.set_materials(model.materials)
    with pytest.raises(TypeError):
        model.data["materials"]["1"]["mur"] = 5.0
    with pytest.raises(ModelError, match="already loaded"):
        model._load(AV(dim=2))


def test_model_data_sections():
    with pytest.raises(ModelError, match="unknown sections.*real constants are material properties"):
        cartesian_model(2, data={"element_types": {}, "constants": {}})
    with pytest.raises(ModelError, match="unknown domain"):
        cartesian_model(2, data={"materials": {"1": {"domain": "NOPE"}}})


def test_material_parameters():
    data = {"materials": {"1": {"mur": 2.0}, "2": {"mur": np.diag([1.0, 2.0, 3.0]).tolist(), "rho": 1e-7}}}
    model = cartesian_model(3, AV(dim=3), data=data)
    p1, p2 = (model._region_parameters(r) for r in model._regions)
    assert np.allclose(p1["mur"], 2 * np.eye(3)) and np.allclose(p1["M"], 0.0)      # number: isotropic; default
    assert "rho" not in p1   # (NON_CONDUCTING: no rho in AV(dim=3))
    assert np.allclose(p2["mur"], np.diag([1.0, 2.0, 3.0]))
    assert np.isclose(p2["rho"], 1e-7 * np.eye(3)).all()
    assert not model._frames.any()   # no frame set: the global system


def test_mixed_geometries_of_a_material():
    """Triangles and quadrilaterals of one material: one region, its attribute the material (the integrators take the
    rule of each element's geometry: _native.py)."""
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
    assert [(r.attribute, r.material) for r in model._regions] == [(3, 3), (5, 5)]
    assert set(model.materials.tolist()) <= {3, 5}
    assert np.array_equal(model.materials, model._attributes)
    assert np.array_equal(model._attributes, np.asarray(model.mesh.GetAttributeArray()).reshape(-1))
