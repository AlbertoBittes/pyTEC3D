"""Cut layers of T-phi (the scalar DOF ICUT carried by T: selection.set_cut, _blocks.BlockLayout._carrier): a square
conducting ring around a hole, its cut a layer of the hole - the net current imposed (ICUT fixed), its direction (the
side), the voltage around the loop (VLTG: the Joule power V I, the discrete energy balance); serial and parallel."""

import numpy as np
import pytest
from fem_models import element_centres

from pytec3d import selection as sel
from pytec3d._mfem import MPI, mfem
from pytec3d.errors import LayoutError
from pytec3d.formulations import TPhi
from pytec3d.model import Model
from pytec3d.system import LinearSystem

pytest.importorskip("numba")

RHO = 2e-6
H = 1.0 / 6.0
MU = 4e-7 * np.pi


def _ring_model(side_z=0.5):
    """6 x 6 x 6 cells of the unit cube: the ring (material 2) the band of cells around the hole x, y in (1/3, 2/3),
    inside x, y in (1/6, 5/6), for z in (1/3, 2/3); the cut layer (3) the hole's cells z in (1/3, 1/2); air (1). The
    cut's side: the layer's face z = side_z (its top 1/2, or its bottom 1/3); n x T = 0 on the ring's surface
    (boundary attribute 40), PHI = 0 on the box (1)."""
    mesh = mfem.Mesh.MakeCartesian3D(6, 6, 6, mfem.Element.HEXAHEDRON, 1.0, 1.0, 1.0)
    c = element_centres(mesh)
    hole = (np.abs(c[:, 0] - 0.5) < H) & (np.abs(c[:, 1] - 0.5) < H)
    inside = (np.abs(c[:, 0] - 0.5) < 2 * H) & (np.abs(c[:, 1] - 0.5) < 2 * H)
    height = np.abs(c[:, 2] - 0.5) < H
    materials = np.ones(len(c), dtype=int)
    materials[inside & ~hole & height] = 2
    materials[hole & (c[:, 2] > 2 * H) & (c[:, 2] < 0.5)] = 3
    data = {"materials": {"1": {"domain": "NON_CONDUCTING", "mur": 1.0},
                          "2": {"domain": "SOLID_CONDUCTOR", "mur": 1.0, "rho": RHO},
                          "3": {"domain": "CUT_LAYER", "mur": 1.0}}}
    model = Model(mesh, data, materials=materials)
    sel.select_attribute(model, 3)
    sel.generate_boundary(model, 30, other=1)                                  # the layer's faces on the air
    sel.select_position(model, 2, (side_z - 1e-9, side_z + 1e-9), mode="r", location="boundary")
    sel.set_attribute(model, 31, location="boundary")
    sel.set_attribute_set(model, "side", location="boundary")
    sel.select_attribute(model, 2)
    sel.generate_boundary(model, 40)                                           # the ring's surface
    sel.set_cut(model, 3, "side")
    return model


def _system(model):
    system = LinearSystem(TPhi(dim=3), order=1)
    system.load_model(model)
    sel.set_boundary_condition(system, "T", 0.0, boundary=40)
    sel.set_boundary_condition(system, "PHI", 0.0, boundary=1)
    system.time_step["transient_effects"] = False
    return system


def _leg_current(system):
    """int Jt_y over the straight part of the leg x in (2/3, 5/6), y in (1/3, 2/3): the current times 1/3."""
    c = sel.positions(system, "elem")
    leg = (system.model.materials == 2) & (c[:, 0] > 4 * H) & (np.abs(c[:, 1] - 0.5) < H)
    sel.select_mask(system, leg)
    return sel.integrate(system, "Jt", component=1) / (2 * H)


def _icut(system):
    b = system.layout.block("ICUT")
    return float(MPI.COMM_WORLD.bcast(np.asarray(system.x.GetDataArray())[b.offset:b.offset + b.size].copy(),
                                      root=0)[0])


@pytest.mark.parametrize("side_z", [0.5, 1.0 / 3.0])
def test_current_drive(side_z):
    """ICUT fixed to I0 (static): the leg carries I0 (its sign: the side - the bottom face reverses it)."""
    I0 = 50.0
    system = _system(_ring_model(side_z))
    sel.set_dof_value(system, "ICUT", I0, material=3)
    system.solve()
    current = _leg_current(system)
    assert np.isclose(abs(current), I0, rtol=1e-6)
    sign = np.sign(current)
    system.close()
    other = _system(_ring_model(1.0 / 3.0 if side_z == 0.5 else 0.5))
    sel.set_dof_value(other, "ICUT", I0, material=3)
    other.solve()
    assert np.isclose(_leg_current(other), -sign * I0, rtol=1e-6)
    other.close()


def test_voltage_drive():
    """VLTG = V around the loop (static, ICUT free): the steady current I = V / R, the Joule power int rho J^2 = V I
    (the energy balance of the discrete system); the leg carries I."""
    V = 1e-3
    system = _system(_ring_model())
    sel.set_point_load(system, "VLTG", V, material=3)
    system.solve()
    current = _icut(system)
    assert current != 0.0
    sel.select_attribute(system, 2)
    power = sel.integrate(system, lambda v: RHO * np.einsum("ij,ij->i", v["Jt"], v["Jt"]), ("Jt",))
    assert np.isclose(power, V * current, rtol=1e-6)
    assert np.isclose(abs(_leg_current(system)), abs(current), rtol=1e-6)
    system.close()


def test_a_cut_needs_its_side():
    mesh = _ring_model()
    mesh._cuts.clear()
    system = LinearSystem(TPhi(dim=3), order=1)
    with pytest.raises(LayoutError, match="no side"):
        system.load_model(mesh)
        _ = system.layout
