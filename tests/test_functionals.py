"""Results as functionals and fields (System.joule_loss, magnetic_energy, lorentz_force, torque, current, field);
serial and parallel."""

import numpy as np
import pytest
from fem_models import cartesian_model

from pytec3d.errors import ModelError
from pytec3d.formulations import AV
from pytec3d.materials import Coil, Material, TerminalConductor, Winding
from pytec3d.system import LinearSystem
from pytec3d.transient import Static

pytest.importorskip("numba")

RHO, LZ = 2e-7, 3.0


def _conductor(lz=LZ):
    """A 2D planar terminal conductor (x < 0.5 of the unit square, n = 4) driven by AMPS = 10 A, static."""
    model = cartesian_model(2, domains=("NON_CONDUCTING", "CIRCUIT_COUPLED_CONDUCTOR"), n=4)
    model.assign({1: Material(), 2: TerminalConductor(rho=RHO)})
    system = LinearSystem(AV(dim=2), order=1, out_of_plane_length=lz, log_file=False)
    system.load_model(model)
    system.fix("A", 0.0, on=[1, 2, 3, 4])
    system.point_load("AMPS", 10.0, instance=2)
    system.step(1.0, Static())
    return system


def test_joule_loss_and_current():
    """A uniform current I through the cross-section S = 0.5: P = rho I^2 lz / S; the net current -I (AMPS flows
    along -z); integrate(measure="area") drops the out-of-plane length."""
    system = _conductor()
    assert np.isclose(system.current(on=2), -10.0, rtol=1e-8)
    assert np.isclose(system.joule_loss(on=2), RHO * 100.0 * LZ / 0.5, rtol=1e-8)
    assert np.isclose(system.joule_loss(), system.joule_loss(on=2))
    assert np.isclose(system.integrate("Jt", on=2, component=2), LZ * system.current(on=2))
    with pytest.raises(ValueError, match="measure"):
        system.integrate("Jt", on=2, measure="surface")
    system.close()


def test_magnetic_energy_is_half_linkage_times_current():
    """A stranded coil at a static current: 1/2 int B . H = 1/2 Psi I (the discrete energy u^T K u / 2)."""
    model = cartesian_model(2, domains=("NON_CONDUCTING", "STRANDED_COIL"), n=6)
    model.assign({1: Material(), 2: Coil(turns=10, cross_section=0.5, resistance=1.0, direction=(0.0, 0.0, 1.0))})
    system = LinearSystem(AV(dim=2), order=2, log_file=False)
    system.load_model(model)
    system.fix("A", 0.0, on=[1, 2, 3, 4])
    system.fix("ICOIL", 3.0, instance=2)
    system.step(1.0, Static())
    coil = system.coil(2)
    assert np.isclose(system.magnetic_energy(), 0.5 * coil.linkage * coil.current, rtol=1e-8)
    system.close()


def _two_wires():
    """Two parallel planar conductors, mirror images about x = 1/2 (materials 2: 1/8 < x < 3/8, 3: 5/8 < x < 7/8, both
    1/4 < y < 3/4), the same Js."""
    model = cartesian_model(2, domains=("NON_CONDUCTING", "STRANDED_CONDUCTOR"), n=8)
    p = model.elements.positions
    band = (p[:, 1] > 0.25) & (p[:, 1] < 0.75)
    model.set_materials(np.where(band & (p[:, 0] > 0.125) & (p[:, 0] < 0.375), 2,
                                 np.where(band & (p[:, 0] > 0.625) & (p[:, 0] < 0.875), 3, 1)))
    model.assign({1: Material(), 2: Winding(), 3: Winding()})
    system = LinearSystem(AV(dim=2), order=2, log_file=False)
    system.load_model(model)
    system.fix("A", 0.0, on=[1, 2, 3, 4])
    system.load("Js", [0.0, 0.0, 1e6], on=[2, 3])
    system.step(1.0, Static())
    return system


def test_lorentz_force_and_torque():
    """Parallel currents attract: mirror conductors, opposite forces along x; the torque moves with the origin as
    T(o2) = T(o1) + ((o1 - o2) x F)_z."""
    system = _two_wires()
    f2, f3 = system.lorentz_force(on=2), system.lorentz_force(on=3)
    assert np.allclose(system.lorentz_force(on=[2, 3]), f2 + f3)
    assert f2[0] > 0.0 and np.allclose(f3, -f2, rtol=1e-8, atol=1e-8 * abs(f2[0]))
    assert abs(f2[1]) < 1e-8 * abs(f2[0]) and f2[2] == 0.0
    o1, o2 = np.array([0.0, 0.0, 0.0]), np.array([0.3, -0.2, 0.0])
    t1, t2 = system.torque(on=3, origin=o1), system.torque(on=3, origin=o2)
    assert np.isclose(t2, t1 + np.cross(o1 - o2, f3)[2], rtol=1e-10, atol=1e-10 * np.linalg.norm(f3))
    system.close()


def test_fields():
    """field(): a DOF field in its space; B of an edge A exactly curl A in RT (equal to the probed B); an output field
    L2-projected; a 2D net current refused in 3D."""
    model = cartesian_model(3, domains=("NON_CONDUCTING", "STRANDED_CONDUCTOR"), n=3)
    model.assign({1: Material(), 2: Winding()})
    system = LinearSystem(AV(dim=3), order=1, log_file=False)
    system.load_model(model)
    system.fix("A", 0.0, on=[1, 2, 3, 4, 5, 6])
    system.load("Js", [0.0, 0.0, 1e6], on=2)
    system.step(1.0, Static())
    a = system.field("A")
    assert a.ParFESpace().FEColl().Name().startswith("ND")
    b = system.field("B")
    assert b.ParFESpace().FEColl().Name().startswith("RT")
    centres = system.model._spaces.element_centres()
    from pytec3d._mfem import mfem
    coefficient = mfem.VectorGridFunctionCoefficient(b)
    mesh = system.model.mesh
    values = np.zeros((len(centres), 3))
    for e in range(len(centres)):   # (the centres of the local elements: each in its element)
        T = mesh.GetElementTransformation(e)
        ip = mfem.IntegrationPoint()
        ip.Set3(0.5, 0.5, 0.5)
        T.SetIntPoint(ip)
        v = mfem.Vector(3)
        coefficient.Eval(v, T, ip)
        values[e] = v.GetDataArray()
    probed = system.probe("B", centres)
    assert np.allclose(values, probed, atol=1e-9 * np.abs(probed).max(initial=1.0))
    h = system.field("H")
    assert h.ParFESpace().GetVDim() == 3
    with pytest.raises(ModelError, match="2D only"):
        system.current(on=2)
    with pytest.raises(ModelError, match="neither"):
        system.field("Q")
    system.close()
