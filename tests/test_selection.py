"""Selections (pytec3d.selection): rules on a model - attributes, predicates of the positions, the nearest entity,
operators, conversions - their masks evaluated again when the model's entities change (distributed, refined, boundary
elements generated), not when attributes change."""

import numpy as np
import pytest

from pytec3d import AV, Domain, Field, LinearSystem, Material, Model
from pytec3d._mfem import MPI, mfem
from pytec3d.errors import ModelError


def square(n=4):
    """n x n quadrilaterals of the unit square; attribute 2 on x < 0.5. Boundary attributes 1 y = 0, 2 x = 1, 3 y = 1,
    4 x = 0."""
    model = Model(mfem.Mesh.MakeCartesian2D(n, n, mfem.Element.QUADRILATERAL, True, 1.0, 1.0))
    model.set_attribute(model.select(where=lambda p: p[:, 0] < 0.5), 2)
    return model


def test_making():
    model = square()
    assert len(model.select()) == 16 and len(model.select(kind="boundary")) == 16
    assert len(model.select(kind="vertices")) == 25
    assert len(model.select(attribute=2)) == 8
    assert len(model.select(attribute=(1, 2))) == 16 and len(model.select(attribute=[1])) == 8
    assert len(model.select(attribute=[2, 4], kind="boundary")) == 8
    model.add_set("left", [2])
    assert len(model.select(attribute="left")) == 8
    corner = model.select(nearest=(1.1, 1.1))
    assert np.allclose(corner.positions, [[1.0, 1.0]])
    assert np.allclose(model.select(where=lambda p: p[:, 0] > 0.9, kind="boundary").positions[:, 0], 1.0)
    assert set(model.select(attribute=2).attributes) == {2}


def test_operators_and_conversions():
    model = square()
    left, bottom = model.select(attribute=2), model.select(where=lambda p: p[:, 1] < 0.5)
    assert len(left | bottom) == 12 and len(left & bottom) == 4 and len(left - bottom) == 4 and len(~left) == 8
    assert len(left.vertices()) == 15                       # (3 columns of 5 vertices)
    assert len(left.vertices().elements()) == 8
    assert len(left.vertices().elements(all_vertices=False)) == 12
    assert len(left.boundary()) == 8                        # (x = 0: 4, y = 0 and y = 1: 2 each)
    assert np.array_equal(left.indices, np.flatnonzero(left.mask))


def test_selections_follow_the_distribution_and_refinement():
    """Made on the serial model, evaluated again on the ranks' part of the distributed model, then on the refined
    one: the counts over the ranks follow (the vertices on the ranks' interfaces counted on each rank)."""
    model = square()
    left = model.select(attribute=2)
    right = model.select(where=lambda p: p[:, 0] > 0.5)
    edge = model.select(attribute=2, kind="boundary")
    corner = model.select(nearest=(1.0, 1.0))
    both = left | right
    model.materials = {a: Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)}) for a in (1, 2)}
    LinearSystem(model, AV(dim=2))   # (distributes the model)
    assert model.distributed
    assert left.count() == 8 and right.count() == 8 and both.count() == 16 and edge.count() == 4
    assert corner.count() == 1
    model.refine()
    assert left.count() == 32 and right.count() == 32 and both.count() == 64 and edge.count() == 8
    assert np.allclose(np.concatenate(MPI.COMM_WORLD.allgather(corner.positions)), [[1.0, 1.0]])


def test_generated_boundary_elements():
    """generate_boundary changes the boundary elements: the boundary selections are evaluated again, the element
    selections are kept; it returns the selection of its attribute."""
    model = square()
    left = model.select(attribute=2)
    boundary = model.select(kind="boundary")
    assert len(boundary) == 16
    faces = model.generate_boundary(9, left, other="interior")   # (the interface x = 0.5)
    assert len(faces) == 4 and len(boundary) == 20
    assert np.allclose(faces.positions[:, 0], 0.5)
    assert len(left) == 8


def test_attributes_set_on_a_selection_keep_its_entities():
    """set_attribute does not change the entities: a selection by attribute keeps its mask (the elements it had)."""
    model = square()
    left = model.select(attribute=2)
    assert len(left) == 8
    model.set_attribute(left, 3)
    assert len(left) == 8 and set(left.attributes) == {3}
    model.set_attribute(left, 2)   # (restored on the same elements)
    assert len(model.select(attribute=2)) == 8


def test_errors():
    """What would select wrongly or fail inside MFEM: told."""
    model = square()
    with pytest.raises(ModelError, match="no attribute set 'no such set'"):
        len(model.select(attribute="no such set"))
    with pytest.raises(ModelError, match="kind 'faces'"):
        model.select(kind="faces")
    for where in (lambda p: p[:2, 0] > 0, lambda p: True):
        with pytest.raises(ModelError, match="the predicate gave"):
            len(model.select(where=where))
    for value in (0, -3, 2.5, np.nan):
        with pytest.raises(ModelError, match="integer >= 1"):
            model.set_attribute(model.select(attribute=2), value)
    with pytest.raises(ModelError, match="not of vertices"):
        model.set_attribute(model.select(kind="vertices"), 3)



def test_ranks_without_elements():
    """A mesh of two elements on more ranks (one rank, or a model never distributed: an empty mesh): selections of
    every kind, by positions and nearest, and a step."""
    model = Model(mfem.Mesh.MakeCartesian2D(2, 1, mfem.Element.QUADRILATERAL, True, 2.0, 1.0))
    model.add_set("all", [1, 2, 3, 4], boundary=True)
    model.materials[1] = Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)})
    system = LinearSystem(model, AV(dim=2))
    m = system.model
    assert m.comm.allreduce(m.mesh.GetNE()) == 2
    for kind in ("elements", "boundary", "vertices"):
        x = m.select(kind=kind).positions
        assert x.shape[1] == 2 and m.comm.allreduce(len(m.select(where=lambda p: p[:, 0] > 1.0, kind=kind))) > 0
    assert m.comm.allreduce(len(m.select(nearest=(2.0, 1.0)))) == 1
    system.boundary_condition(Field.A, "all", 0.0)
    system.step(1.0, static=True)
    empty = mfem.Mesh(2, 0, 0, 0, 2)
    empty.FinalizeTopology()
    nothing = Model(empty)
    assert nothing.select(kind="vertices").positions.shape == (0, 2)
    assert len(nothing.select(where=lambda p: p[:, 0] > 0)) == 0 and len(nothing.select(nearest=(0, 0))) == 0

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


def test_a_curved_mesh_moved():
    """A curved mesh moved (MFEM moves its nodes, not its vertex array): the positions from the nodes."""
    model = Model(mfem.Mesh.MakeCartesian2D(4, 4, mfem.Element.QUADRILATERAL, True, 1.0, 1.0))
    model.mesh.SetCurvature(2)
    model.mesh.Transform(mfem.jit.vector(shape=(2,))(lambda p: np.array([p[0] + 10.0, p[1]])))
    assert len(model.select(where=lambda p: p[:, 0] > 10.4)) == 8
    assert np.allclose(model.select(nearest=(11.1, 1.1)).positions, [[11.0, 1.0]])
