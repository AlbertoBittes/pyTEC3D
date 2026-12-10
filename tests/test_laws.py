"""Nonlinear laws (pytec3d.materials: NonlinearLaw, Curve) solved by NonlinearSystem: curves analytical and by points,
Newton against an exact nonlinear solution, the line search, a law of a linear curve as the linear system."""

import numpy as np
import pytest
from points import MU0, at, norm

from pytec3d import (
    AV,
    Curve,
    Domain,
    Field,
    LinearSystem,
    Material,
    Model,
    NonlinearLaw,
    NonlinearSystem,
)
from pytec3d._mfem import mfem


def test_curves():
    """A curve by its function; by points: multilinear interpolation, linear extrapolation (one and two inputs)."""
    assert Curve(lambda x: 2 * x)(np.array([1.0, 2.0])) == pytest.approx([2.0, 4.0])
    one = Curve(axes=(np.array([0.0, 1.0, 3.0]),), values=np.array([0.0, 2.0, 3.0]))
    assert one(np.array([0.5, 2.0, 4.0, -1.0])) == pytest.approx([1.0, 2.5, 3.5, -2.0])
    two = Curve(axes=(np.array([0.0, 1.0]), np.array([0.0, 2.0])), values=np.array([[0.0, 2.0], [1.0, 3.0]]))
    assert two(np.array([0.5, 2.0]), np.array([1.0, 4.0])) == pytest.approx([1.5, 6.0])   # (x + y, extrapolated)


def strip(law, order=2):
    """A 2D strip, Js = 1e6 everywhere, A = 0 on y = 0, 1, the nonlinear reluctivity of the law: H_x = J (1/2 - y)."""
    model = Model(mfem.Mesh.MakeCartesian2D(2, 64, mfem.Element.QUADRILATERAL, True, 1.0, 1.0),
                  {1: Material(Domain.NON_CONDUCTING, laws=[law])})
    model.add_set("all", [1])
    model.add_set("ends", [1, 3], boundary=True)
    system = NonlinearSystem(model, AV(dim=2, order=order))
    system.body_load(Field.JS, "all", 1e6)
    system.boundary_condition(Field.A, "ends", 0.0)
    return system


@pytest.mark.parametrize("line_search", [0, 4])
def test_newton_against_the_exact_solution(line_search):
    """|H| = |B| / mu0 (1 + |B|^2): at y = 1/4 H_x = J / 4, B_x the root of the curve."""
    system = strip(NonlinearLaw("nu", [Field.B], Curve(lambda b: b / MU0 * (1.0 + b * b))))
    system.line_search = line_search
    system.step(1.0, static=True)
    b = at(system.solution[Field.A], [0.3, 0.25], "gradient")[1]
    roots = np.roots([1.0 / MU0, 0.0, 1.0 / MU0, -0.25e6])
    exact = float(roots[np.abs(roots.imag) < 1e-12].real[0])
    assert b == pytest.approx(exact, rel=5e-4)   # (the discretization error: not a polynomial)


def test_a_curve_by_points():
    """The same law by points (fine table): the same solution to the table's accuracy."""
    b = np.linspace(0.0, 2.0, 2001)
    by_points = strip(NonlinearLaw("nu", [Field.B], Curve(axes=(b,), values=b / MU0 * (1.0 + b * b))))
    analytic = strip(NonlinearLaw("nu", [Field.B], Curve(lambda b: b / MU0 * (1.0 + b * b))))
    for system in (by_points, analytic):
        system.step(1.0, static=True)
    a, c = (np.asarray(s.solution[Field.A].GetDataArray()) for s in (by_points, analytic))
    assert norm(a - c) <= 1e-5 * norm(c)


def test_power_law_of_a_linear_curve_is_the_linear_system():
    """3D A-V, a conductor beside a bar of rising Js: a law of sigma, J = E / rho, gives the linear solve (E, B)."""
    def run(cls, laws):
        model = Model(mfem.Mesh.MakeCartesian3D(6, 6, 6, mfem.Element.HEXAHEDRON, 1.0, 1.0, 1.0),
                      {1: Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)}),
                       2: Material(Domain.SOLID_CONDUCTOR, {"mur": np.eye(3), "rho": 1e-6 * np.eye(3)}, laws),
                       3: Material(Domain.STRANDED_CONDUCTOR, {"mur": np.eye(3)})})
        model.set_attribute(model.select(where=lambda p: np.all(abs(p - 0.5) < 0.2, axis=1)), 2)
        model.set_attribute(model.select(where=lambda p: (abs(p[:, 1] - 0.1) < 0.06) & (abs(p[:, 2] - 0.5) < 0.2)),
                            3)
        model.add_set("boundary", [1, 2, 3, 4, 5, 6], boundary=True)
        model.add_set("bar", [3])
        system = cls(model, AV(dim=3))
        system.boundary_condition(Field.A, "boundary", [0.0, 0.0, 0.0])
        system.vertex_constraint(Field.V, model.select(nearest=(0.5, 0.5, 0.5)), 0.0)
        system.body_load(Field.JS, "bar", lambda x, t: np.array([1e9 * t, 0.0, 0.0]))
        for t in (1e-4, 2e-4):
            system.step(t)
        return system
    linear = run(LinearSystem, [])
    newton = run(NonlinearSystem, [NonlinearLaw("sigma", [Field.E], Curve(lambda e: e / 1e-6))])
    for f in (Field.E, Field.B):
        a, b = (np.asarray(s.outputs[f].GetDataArray()) for s in (linear, newton))
        assert norm(a - b) <= 1e-6 * norm(a)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
