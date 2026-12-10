"""Cut layers of T-phi (CutLayer: the loop current ICUT carried by T): a square conducting ring around a hole, its cut
a layer of the hole - the net current imposed (ICUT fixed), its direction (the side), the voltage around the loop
(VLTG: the Joule power V I, the discrete energy balance); serial and parallel."""

import numpy as np
import pytest

from pytec3d import CutLayer, Domain, Field, LinearSystem, Material, Model, TPhi
from pytec3d._mfem import mfem
from pytec3d.errors import ModelError

RHO = 2e-6
H = 1.0 / 6.0
AIR, RING, LAYER = 1, 2, 3


def ring_system(side_z=0.5, side="side"):
    """6^3 cells of the unit cube: the ring the band of cells around the hole |x|, |y| - 1/2 < 1/6, inside 1/3, for
    |z - 1/2| < 1/6; the cut layer the hole's cells 1/3 < z < 1/2, its side the face z = side_z; n x T = 0 on the
    ring's surface (40), PHI = 0 on the box and inside the ring (the gauge)."""
    model = Model(mfem.Mesh.MakeCartesian3D(6, 6, 6, mfem.Element.HEXAHEDRON, 1.0, 1.0, 1.0))
    c = lambda p: np.abs(p - 0.5)   # noqa: E731
    hole = lambda p: (c(p)[:, 0] < H) & (c(p)[:, 1] < H)   # noqa: E731
    model.set_attribute(model.select(where=lambda p: (c(p)[:, 0] < 2 * H) & (c(p)[:, 1] < 2 * H) & ~hole(p)
                                        & (c(p)[:, 2] < H)), RING)
    model.set_attribute(model.select(where=lambda p: hole(p) & (p[:, 2] > 2 * H) & (p[:, 2] < 0.5)), LAYER)
    model.materials = {AIR: Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)}),
                       RING: Material(Domain.SOLID_CONDUCTOR, {"mur": np.eye(3), "rho": RHO * np.eye(3)}),
                       LAYER: CutLayer(properties={"mur": np.eye(3)}, side=side)}
    faces = model.generate_boundary(30, model.select(attribute=LAYER), other=AIR)
    model.set_attribute(faces & model.select(where=lambda p: np.isclose(p[:, 2], side_z), kind="boundary"), 31)
    model.add_set("side", [31], boundary=True)
    model.generate_boundary(40, model.select(attribute=RING))
    model.add_set("surface", [40], boundary=True)
    model.add_set("box", [1, 2, 3, 4, 5, 6], boundary=True)
    model.add_set("layer", [LAYER])
    system = LinearSystem(model, TPhi(dim=3))
    surface = model.select(attribute=40, kind="boundary")
    system.boundary_condition(Field.T, "surface", [0.0, 0.0, 0.0])
    system.boundary_condition(Field.PHI, "box", 0.0)
    system.vertex_constraint(Field.PHI, model.select(attribute=RING).vertices() - surface.vertices(), 0.0)
    return system


def leg_current(system):
    """int Jt_y over the straight part of the leg 2/3 < x < 5/6, |y - 1/2| < 1/6: the current times 1/3."""
    model = system.model
    leg = model.select(attribute=RING) & model.select(where=lambda p: (p[:, 0] > 4 * H) & (np.abs(p[:, 1] - 0.5) < H))
    return system.integrate(Field.JT, leg)[1] / (2 * H)


@pytest.mark.parametrize("side_z", [0.5, 1.0 / 3.0])
def test_current_drive(side_z):
    """ICUT fixed to I0 (static): the leg carries I0, its sign by the side (the bottom face reverses it)."""
    I0 = 50.0
    currents = []
    for z in (side_z, 1.0 / 3.0 if side_z == 0.5 else 0.5):
        system = ring_system(z)
        system.boundary_condition(Field.ICUT, "layer", I0)
        system.step(1.0, static=True)
        assert system.solution[Field.ICUT][0] == pytest.approx(I0)
        currents.append(leg_current(system))
    assert abs(currents[0]) == pytest.approx(I0, rel=1e-6)
    assert currents[1] == pytest.approx(-currents[0], rel=1e-6)


def test_voltage_drive():
    """VLTG = V around the loop (static, ICUT free): the Joule power int rho J^2 = V I (the energy balance of the
    discrete system); the leg carries I."""
    V = 1e-3
    system = ring_system()
    system.vertex_load(Field.VLTG, system.model.select(attribute=LAYER), V)
    system.step(1.0, static=True)
    current = system.solution[Field.ICUT][0]
    assert current != 0.0
    jt = mfem.VectorGridFunctionCoefficient(system.outputs[Field.JT])
    density = mfem.ProductCoefficient(RHO, mfem.InnerProductCoefficient(jt, jt))
    fec = mfem.L2_FECollection(0, 3)   # (one function per element: the sum of the entries is the integral)
    fes = mfem.ParFiniteElementSpace(system.model.mesh, fec)
    lf = mfem.ParLinearForm(fes)
    marker = system.model._marker([RING])
    lf.AddDomainIntegrator(mfem.DomainLFIntegrator(density, 0, 4), marker)
    lf.Assemble()
    power = system.model.comm.allreduce(float(np.sum(lf.GetDataArray())))
    assert power == pytest.approx(V * current, rel=1e-6)
    assert abs(leg_current(system)) == pytest.approx(abs(current), rel=1e-6)


def test_a_cut_needs_its_side():
    with pytest.raises(ModelError, match="side"):
        ring_system(side=None)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
