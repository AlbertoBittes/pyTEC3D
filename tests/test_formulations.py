"""The formulations (pytec3d.formulation): every shipped one builds a system on a small model; a formulation is plain
data (its attributes), the base class abstract."""

import numpy as np
import pytest

from pytec3d import AV, Domain, Formulation, LinearSystem, Material, Model, ReducedPhi, TPhi
from pytec3d._mfem import mfem
from pytec3d.errors import ModelError

SHIPPED = [AV(dim=2), AV(dim=2, axisymmetric=True), AV(dim=2, time_integrated=True), AV(dim=3),
           AV(dim=3, time_integrated=True), TPhi(dim=2), TPhi(dim=2, axisymmetric=True), TPhi(dim=3), ReducedPhi()]


@pytest.mark.parametrize("formulation", SHIPPED, ids=lambda f: f"{type(f).__name__}{f.geometry}"
                         f"{'a' if f.axisymmetric else ''}{f.time_order}")
def test_every_shipped_formulation_builds(formulation):
    if formulation.geometry == 3:
        mesh = mfem.Mesh.MakeCartesian3D(2, 2, 2, mfem.Element.HEXAHEDRON, 1.0, 1.0, 1.0)
    else:
        mesh = mfem.Mesh.MakeCartesian2D(2, 2, mfem.Element.QUADRILATERAL, True, 1.0, 1.0)
        mesh.Transform(mfem.jit.vector(shape=(2,))(lambda x: np.array([x[0] + 1.0, x[1]])))   # (r > 0: axisymmetric)
    model = Model(mesh)
    model.materials = {1: Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)})}
    system = LinearSystem(model, formulation)
    assert system.formulation is formulation and system.spaces and formulation.integrators
    assert set(formulation.outputs) == set(system.outputs)


def test_a_missing_property_is_an_error():
    """No default: a property a coefficient reads (mur) must be given; the error on every rank, also on those without
    the material's elements (here one element's)."""
    model = Model(mfem.Mesh.MakeCartesian2D(2, 2, mfem.Element.QUADRILATERAL, True, 1.0, 1.0))
    model.mesh.SetAttribute(0, 2)
    model.mesh.SetAttributes()
    model.materials = {1: Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)}), 2: Material(Domain.NON_CONDUCTING)}
    with pytest.raises(ModelError, match="needs 'mur'"):
        LinearSystem(model, AV(dim=2))


def test_the_base_is_abstract():
    with pytest.raises(TypeError):
        Formulation()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
