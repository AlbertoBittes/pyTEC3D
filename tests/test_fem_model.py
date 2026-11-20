"""The model (pytec3d.fem.model): regions and ids, arrays, parameters, rotations, block constraints; the MFEM helpers
of pytec3d.fem._mfem."""

import numpy as np
import pytest
from fem_models import cartesian_model

from pytec3d.fem._mfem import MPI, attribute_marker, int_array, int_values, mfem
from pytec3d.fem.model import ModelError


def test_mfem_helpers():
    a = int_array([3, 1, 2])
    assert int_values(a).tolist() == [3, 1, 2] and int_values(mfem.intArray()).tolist() == []
    assert int_values(attribute_marker([2, 4, 9], 4)).tolist() == [0, 1, 0, 1]


def test_regions_ids_and_arrays():
    data = {"materials": {"1": {"mur": 1.0}, "2": {"mur": 2.0}}, "out_of_plane_length": 2.5}
    model = cartesian_model(2, 0, orders=(2, 2), data=data)
    assert model.order == 2 and model.lz == 2.5
    assert {r.geometry for r in model.regions} == {mfem.Geometry.SQUARE}
    ids = model.ids
    assert np.array_equal(ids["TYPE"], model.attributes) and not ids["COORDINATE_SYSTEM"].any()
    assert int_values(model.marker([model.regions[1]])).tolist() == [0, 1]
    view = model.add_array("elem", "w", ncomp=3)
    view[:] = 1.5
    assert model.array("elem", "w").shape == (model.mesh.GetNE(), 3) and (model.arrays[("elem", "w")]
                                                                            .GetDataArray() == 1.5).all()
    with pytest.raises(ModelError, match="no elem array"):
        model.array("elem", "missing")
    # new ids: the regions and the layout follow
    layout = model.layout
    model.set_ids({"MATERIAL": np.where(ids["TYPE"] == 2, 7, 1)})
    assert model._layout is None and model.layout is not layout


def test_region_parameters_and_rotations():
    data = {"materials": {"1": {"mur": 2.0}, "2": {"mur": np.diag([1.0, 2.0, 3.0]).tolist()}},
            "constants": {"2": {"rho": 1e-7}}}
    model = cartesian_model(3, 6, data=data)
    p1, p2 = (model.region_parameters(r) for r in model.regions)
    assert np.allclose(p1["mur"], 2 * np.eye(3)) and np.allclose(p1["M"], 0.0)      # number: isotropic; default
    assert np.allclose(p2["mur"], np.diag([1.0, 2.0, 3.0]))
    assert np.isclose(p2["rho"], 1e-7 * np.eye(3)).all()
    assert np.allclose(model.rotation(model.regions[0]), np.eye(3))
    bad = cartesian_model(3, 6, data={"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0, "rho": 1.0}},
                                      "constants": {"2": {"rho": 2.0}}})
    with pytest.raises(ModelError, match="both in materials"):
        bad.region_parameters(bad.regions[1])


def test_block_constraints():
    model = cartesian_model(2, 0, orders=(2, 2), data={"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0}}})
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
