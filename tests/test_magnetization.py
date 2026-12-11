"""The magnetization M (B = mu0 mur H + mu0 M, M the remanent magnetization): a magnet of mur 3 filling z < 1/2 of
the unit cube, M along z, between z = 0 and z = 1 at the same potential (no net H around): the 1D field
B = mu0 M / (mur + 1) everywhere, H = -M / (mur + 1) in the magnet, M / (mur + 1) above. The same in every
formulation, the magnet a HARD_MAGNETIC or a conductor (M optional there)."""

import numpy as np
import pytest

from pytec3d import AV, Domain, Field, LinearSystem, Material, Model, ReducedPhi, TPhi
from pytec3d._mfem import mfem

MU0, MUR, M = 4e-7 * np.pi, 3.0, 1e6
MAGNET, ENDS = 2, [1, 6]   # (ENDS: MFEM's Cartesian box faces z = 0 and z = 1)
B, H = MU0 * M / (MUR + 1), M / (MUR + 1)


def solve(formulation, domain):
    model = Model(mfem.Mesh.MakeCartesian3D(2, 2, 4, mfem.Element.HEXAHEDRON, 1.0, 1.0, 1.0))
    model.set_attribute(model.select(where=lambda p: p[:, 2] < 0.5), MAGNET)
    magnet = {"mur": MUR * np.eye(3), "M": np.array([0.0, 0.0, M])}
    if domain == Domain.SOLID_CONDUCTOR:
        magnet["rho"] = 1e-6 * np.eye(3)
    model.materials = {1: Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)}), MAGNET: Material(domain, magnet)}
    model.add_set("boundary", [1, 2, 3, 4, 5, 6], boundary=True)
    model.add_set("ends", ENDS, boundary=True)
    system = LinearSystem(model, formulation)
    system.rel_tol = 1e-12   # (exact to round-off: a tight solve)
    if isinstance(formulation, AV):
        a = lambda x: B / 2 * np.array([-x[1], x[0], 0.0])   # noqa: E731
        system.boundary_condition(Field.A, "boundary", a)
        if domain == Domain.SOLID_CONDUCTOR:
            system.vertex_constraint(Field.V, model.select(nearest=(0.5, 0.5, 0.25)), 0.0)
    else:
        system.boundary_condition(Field.PHI, "ends", 0.0)
    if isinstance(formulation, ReducedPhi):
        system.element_constraint(Field.HS, model.select(), [0.0, 0.0, 0.0])
    system.step(1.0, static=True)
    return system


@pytest.mark.parametrize(("formulation", "domain"), [
    (TPhi(dim=3), Domain.HARD_MAGNETIC), (TPhi(dim=3), Domain.SOLID_CONDUCTOR),
    (ReducedPhi(), Domain.HARD_MAGNETIC), (ReducedPhi(), Domain.STRANDED_CONDUCTOR),
    (AV(dim=3), Domain.HARD_MAGNETIC), (AV(dim=3), Domain.SOLID_CONDUCTOR)],
    ids=lambda v: getattr(v, "name", type(v).__name__))
def test_magnet_between_plates(formulation, domain):
    system = solve(formulation, domain)
    inside = system.model.select(attribute=MAGNET)
    assert system.integrate(Field.B) == pytest.approx([0.0, 0.0, B], abs=1e-9 * B)   # (the unit cube)
    assert system.integrate(Field.H, inside) / 0.5 == pytest.approx([0.0, 0.0, -H], abs=1e-9 * H)


def test_a_magnet_law_reads_b_minus_mu0_m():
    """A law of nu reading B and M, its variable B - mu0 M, the linear curve |H| = |B - mu0 M| / (mu0 mur): the linear
    magnet (Newton; the nonlinear reversible curve: the benchmark magnet_bh)."""
    from pytec3d import Curve, NonlinearLaw, NonlinearSystem
    model = Model(mfem.Mesh.MakeCartesian3D(2, 2, 4, mfem.Element.HEXAHEDRON, 1.0, 1.0, 1.0))
    model.set_attribute(model.select(where=lambda p: p[:, 2] < 0.5), MAGNET)
    law = NonlinearLaw("nu", [Field.B, "M"], Curve(lambda x: x / (MU0 * MUR)), lambda B, M: [B - MU0 * M])
    magnet = Material(Domain.HARD_MAGNETIC, {"mur": MUR * np.eye(3), "M": np.array([0.0, 0.0, M])}, [law])
    model.materials = {1: Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)}), MAGNET: magnet}
    model.add_set("boundary", [1, 2, 3, 4, 5, 6], boundary=True)
    system = NonlinearSystem(model, AV(dim=3))
    system.boundary_condition(Field.A, "boundary", lambda x: B / 2 * np.array([-x[1], x[0], 0.0]))
    system.step(1.0, static=True)
    h = system.integrate(Field.H, system.model.select(attribute=MAGNET)) / 0.5
    assert h == pytest.approx([0.0, 0.0, -H], abs=1e-6 * H)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
