"""A*-A (AStar): A-V without V. A conducting ring with corners (a square ring: V is not zero in A-V) in an axial field
switched on: A* = A + grad of the time integral of V, a gradient of the edge space, so B, E and Jt equal A-V's to the
solver's precision."""

import numpy as np

from pytec3d import AV, AStar, Domain, Field, LinearSystem, Material, Model
from pytec3d._mfem import mfem


def ring() -> Model:
    mesh = mfem.Mesh.MakeCartesian3D(8, 8, 6, mfem.Element.HEXAHEDRON, 2.0, 2.0, 1.5)
    mesh.Transform(mfem.jit.vector(shape=(3,))(lambda p: np.array([p[0] - 1.0, p[1] - 1.0, p[2] - 0.75])))
    model = Model(mesh)
    square = lambda p: np.maximum(np.abs(p[:, 0]), np.abs(p[:, 1]))   # noqa: E731
    model.set_attribute(model.select(where=lambda p: (square(p) > 0.25) & (square(p) < 0.75)
                                     & (np.abs(p[:, 2]) < 0.25)), 2)
    model.add_set("outer", [1, 2, 3, 4, 5, 6], boundary=True)
    ring = Material(Domain.SOLID_CONDUCTOR, {"mur": np.eye(3), "rho": 1e-6 * np.eye(3)})
    model.materials = {1: Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)}), 2: ring}
    return model


def outputs(formulation) -> list[np.ndarray]:
    model = ring()
    system = LinearSystem(model, formulation)
    system.rel_tol = 1e-12
    system.boundary_condition(Field.A, "outer", lambda x: np.array([-0.5 * x[1], 0.5 * x[0], 0.0]))
    if Field.V in formulation.dof_fields:
        system.vertex_constraint(Field.V, model.select(nearest=(0.5, 0.0, 0.0)), 0.0)
    for k in range(1, 4):
        system.step(0.01 * k)
    return [np.asarray(system.outputs[f].GetDataArray()).copy() for f in (Field.B, Field.E, Field.JT)]


def test_astar_equals_av():
    for order in (1, 2):
        for a, b in zip(outputs(AStar(order=order)), outputs(AV(dim=3, order=order))):
            assert np.abs(b).max() > 0.0
            assert np.abs(a - b).max() <= 1e-7 * np.abs(b).max()
