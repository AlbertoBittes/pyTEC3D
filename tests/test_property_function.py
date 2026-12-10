"""Material properties given as functions of the points, f(x): evaluated once at the quadrature points of the
material, their coefficients point coefficients."""

import numpy as np
import pytest

from pytec3d import Domain, Field, LinearSystem, Material, Model, TPhi
from pytec3d._mfem import mfem

CONDUCTOR, SURFACE, BOX = 2, 40, (1, 6)   # (BOX: the faces of MFEM's Cartesian box, a range)
H0 = 1e5


def system_with(rho):
    """A conducting cube (0.25 < x, y, z < 0.75) in a unit box of air, T-phi, the field H0 along z switched on at
    t = 0; the conductor's resistivity ``rho`` (a tensor or a function of the points)."""
    mesh = mfem.Mesh.MakeCartesian3D(4, 4, 4, mfem.Element.HEXAHEDRON, 1.0, 1.0, 1.0)
    model = Model(mesh)
    inside = model.select(where=lambda p: np.all((p > 0.25) & (p < 0.75), axis=1))
    model.set_attribute(inside, CONDUCTOR)
    model.materials = {1: Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)}),
                       CONDUCTOR: Material(Domain.SOLID_CONDUCTOR, {"mur": np.eye(3), "rho": rho})}
    model.generate_boundary(SURFACE, model.select(attribute=CONDUCTOR))
    model.add_set("surface", [SURFACE], boundary=True)
    model.add_set("box", list(range(BOX[0], BOX[1] + 1)), boundary=True)
    system = LinearSystem(model, TPhi(dim=3))
    model = system.model
    surface = model.select(attribute=SURFACE, kind="boundary")
    system.boundary_condition(Field.T, "surface", [0.0, 0.0, 0.0])
    system.vertex_constraint(Field.PHI, model.select(attribute=CONDUCTOR).vertices() - surface.vertices(), 0.0)
    system.boundary_condition(Field.PHI, "box", lambda x: -H0 * x[2])
    return system


def state(system):
    """The solution as one vector (T, then PHI)."""
    return np.concatenate([np.asarray(system.solution[f].GetDataArray()) for f in (Field.T, Field.PHI)])


def test_a_constant_function_is_the_constant_property():
    tensor = 1e-6 * np.eye(3)
    systems = [system_with(tensor), system_with(lambda x: np.broadcast_to(tensor, (len(x), 3, 3)))]
    for system in systems:
        for t in (0.01, 0.02):
            system.step(t)
    reference, other = (state(s) for s in systems)
    assert np.abs(reference).max() > 0.0
    np.testing.assert_allclose(other, reference, rtol=0.0, atol=1e-10 * np.abs(reference).max())


def test_a_function_is_evaluated_once_at_the_quadrature_points():
    calls = []

    def rho(x):
        calls.append(len(x))
        return (1.0 + x[:, 0])[:, None, None] * 1e-6 * np.eye(3)   # (varies with x)

    system = system_with(rho)
    for t in (0.01, 0.02, 0.03):
        system.step(t)
    assert len(calls) == 1   # (cached: not per assembly nor per step)
    points = system._points_of[CONDUCTOR]
    assert calls[0] == len(points)
    _, p = system._at_points(CONDUCTOR, points)
    x = system._X[points]
    np.testing.assert_allclose(p["rho_k"][:, 0, 0], 1e-6 * (1.0 + x[:, 0]), rtol=1e-14)
    np.testing.assert_allclose(p["rho_k"][:, 0, 1], 0.0)


def test_a_varying_property_changes_the_solution():
    constant, varying = system_with(1e-6 * np.eye(3)), system_with(
        lambda x: (1.0 + 4.0 * x[:, 0])[:, None, None] * 1e-6 * np.eye(3))
    for system in (constant, varying):
        system.step(0.01)
    difference = np.abs(state(varying) - state(constant)).max()
    assert difference > 1e-3 * np.abs(state(constant)).max()


def test_a_magnetization_function_is_the_constant_magnetization():
    """M = f(x) reaches the right-hand side (a property with no default: its coefficients become point ones)."""
    phi = []
    for m in (np.array([0.0, 0.0, 1e6]), lambda x: np.broadcast_to([0.0, 0.0, 1e6], (len(x), 3))):
        model = Model(mfem.Mesh.MakeCartesian3D(4, 4, 4, mfem.Element.HEXAHEDRON, 1.0, 1.0, 1.0))
        model.set_attribute(model.select(where=lambda p: np.all((p > 0.25) & (p < 0.75), axis=1)), CONDUCTOR)
        model.materials = {1: Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)}),
                           CONDUCTOR: Material(Domain.HARD_MAGNETIC, {"mur": np.eye(3), "M": m})}
        model.add_set("box", list(range(BOX[0], BOX[1] + 1)), boundary=True)
        system = LinearSystem(model, TPhi(dim=3))
        system.boundary_condition(Field.PHI, "box", 0.0)
        system.step(1.0, static=True)
        phi.append(np.asarray(system.solution[Field.PHI].GetDataArray()).copy())
    assert np.abs(phi[0]).max() > 0.0
    np.testing.assert_allclose(phi[1], phi[0], rtol=0.0, atol=1e-10 * np.abs(phi[0]).max())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
