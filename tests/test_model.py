"""The model (pytec3d.model): attributes, attribute sets, generated boundary elements (around elements, on vertices),
the model file, refinement, the domains a formulation lacks."""

import numpy as np
import pytest

from pytec3d import AV, Domain, LinearSystem, Material, Model
from pytec3d._mfem import MPI, mfem
from pytec3d.errors import ModelError


def cube(n=4):
    """n^3 hexahedra of the unit cube; attribute 2 on x < 0.5. Boundary attributes 1 z = 0, 2 y = 0, 3 x = 1, 4 y = 1,
    5 x = 0, 6 z = 1."""
    model = Model(mfem.Mesh.MakeCartesian3D(n, n, n, mfem.Element.HEXAHEDRON, 1.0, 1.0, 1.0))
    model.set_attribute(model.select(where=lambda p: p[:, 0] < 0.5), 2)
    return model


def test_attributes_and_sets():
    model = cube()
    assert model.mesh.attributes.ToList() == [1, 2]
    values = np.where(model.select(attribute=2).positions[:, 1] < 0.5, 3, 4)
    model.set_attribute(model.select(attribute=2), values)   # (one value per entity)
    assert model.mesh.attributes.ToList() == [1, 3, 4]
    model.add_set("left", model.select(attribute=(3, 4)))
    model.add_set("sides", [3, 5], boundary=True)
    assert np.array_equal(model.sets()["left"], [3, 4]) and np.array_equal(model.sets(boundary=True)["sides"], [3, 5])


@pytest.mark.parametrize("other, faces, added", [(None, 64, 16), ("exterior", 48, 0), ("interior", 16, 16),
                                                 (1, 16, 16)])
def test_generate_boundary_around_elements(other, faces, added):
    """The faces of the elements x < 0.5 (16 on x = 0, 32 on y = 0, 1 and z = 0, 1, 16 on the interface x = 0.5):
    all, the exterior ones (relabelled), the interior ones (added), those on attribute 1."""
    model = cube()
    generated = model.generate_boundary(10, model.select(attribute=2), other=other)
    assert len(generated) == faces
    assert model.mesh.GetNBE() == 6 * 16 + added


def test_generate_boundary_on_vertices():
    """The faces on the vertices of the plane x = 0.5, oriented outward from attribute 2; from both sides: an error."""
    model = cube()
    plane = model.select(where=lambda p: np.isclose(p[:, 0], 0.5), kind="vertices")
    faces = model.generate_boundary(10, plane, outward_from=[2])
    assert len(faces) == 16 and np.allclose(faces.positions[:, 0], 0.5)
    with pytest.raises(ModelError):
        model.generate_boundary(11, plane, outward_from=[1, 2])
    model.mesh.EnsureNCMesh()
    with pytest.raises(ModelError):
        model.generate_boundary(11, model.select(attribute=2))


def test_file(tmp_path):
    """The mesh file keeps the attributes, the boundary elements and the sets (here written from the distributed
    model)."""
    tmp_path = type(tmp_path)(MPI.COMM_WORLD.bcast(str(tmp_path)))
    model = cube()
    model.generate_boundary(10, model.select(attribute=2), other="interior")
    model.add_set("left", [2])
    model.materials = {a: Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)}) for a in (1, 2)}
    LinearSystem(model, AV(dim=3))   # (distributed)
    path = model.write(tmp_path / "cube")
    assert path.suffix == ".mesh"
    other = Model.read(path)
    assert other.mesh.GetNE() == 64 and other.mesh.attributes.ToList() == [1, 2]
    assert len(other.select(attribute=10, kind="boundary")) == 16
    assert np.array_equal(other.sets()["left"], [2])
    with pytest.raises(FileNotFoundError):
        Model.read(tmp_path / "missing.mesh")


def test_refine():
    """Uniform and local (non-conforming) refinement: attributes inherited."""
    model = cube(2)
    model.refine()
    assert model.mesh.GetNE() == 64 and len(model.select(attribute=2)) == 32
    model.mesh.EnsureNCMesh()
    model.refine(model.select(where=lambda p: np.all(p < 0.25, axis=1)))
    assert model.mesh.GetNE() == 64 + 7 and model.mesh.Nonconforming()
    model = cube(2)   # (a conforming mesh of hexahedra: hanging nodes, no bisection)
    with pytest.raises(ModelError, match="refine"):
        model.refine(model.select(indices=[0]), nonconforming=False)
    model.refine(model.select(indices=[0]))
    assert model.mesh.GetNE() == 8 + 7 and model.mesh.Nonconforming()


def test_a_domain_the_formulation_lacks():
    model = cube(2)
    model.materials = {2: Material(Domain.CUT_LAYER)}
    with pytest.raises(ModelError, match="CUT_LAYER"):
        LinearSystem(model, AV(dim=3))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
