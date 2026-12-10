"""Adaptive refinement (LinearSystem.adapt): the error estimate, the refinement, the system made again (the loads
applied again by the user)."""

import numpy as np
import pytest

from pytec3d import Domain, Field, LinearSystem, Material, Model, TPhi
from pytec3d._mfem import mfem

MAGNET, BOX = 2, (1, 6)   # (BOX: the faces of MFEM's Cartesian box, a range)


def magnet_system():
    """A cube magnet (0.25 < x, y, z < 0.75, M = 1e6 A/m along z) in a unit box of air, PHI = 0 on the box: the
    static T-phi field (PHI alone); a non-conforming hexahedral mesh (local refinement)."""
    mesh = mfem.Mesh.MakeCartesian3D(4, 4, 4, mfem.Element.HEXAHEDRON, 1.0, 1.0, 1.0)
    mesh.EnsureNCMesh()
    model = Model(mesh)
    model.set_attribute(model.select(where=lambda p: np.all((p > 0.25) & (p < 0.75), axis=1)), MAGNET)
    model.materials = {1: Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)}),
                       MAGNET: Material(Domain.HARD_MAGNETIC, {"mur": np.eye(3), "M": np.array([0.0, 0.0, 1e6])})}
    model.add_set("box", list(range(BOX[0], BOX[1] + 1)), boundary=True)
    return LinearSystem(model, TPhi(dim=3))


def apply_loads(system):
    system.boundary_condition(Field.PHI, "box", 0.0)


def test_the_adaptive_loop_refines_and_lowers_the_error():
    system = magnet_system()
    errors, elements = [], []
    for _ in range(3):
        apply_loads(system)
        system.step(1.0, static=True)
        elements.append(system.model.comm.allreduce(system.model.mesh.GetNE()))
        errors.append(system.adapt(fraction=0.5))
    assert elements[0] < elements[1] < elements[2]
    assert errors[2] < errors[0]
    assert not system.boundary_conditions   # (the loads are the user's to apply again)


def test_no_refinement_below_the_tolerance():
    system = magnet_system()
    apply_loads(system)
    system.step(1.0, static=True)
    before = system.model.mesh.GetNE()
    error = system.adapt(fraction=0.5, tolerance=10.0)
    assert 0.0 < error <= 10.0
    assert system.model.mesh.GetNE() == before
    assert system.boundary_conditions   # (the system and its solution kept)
    assert np.abs(np.asarray(system.solution[Field.PHI].GetDataArray())).max() > 0.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
