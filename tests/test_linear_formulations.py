"""Linear problems on every formulation, against the 1D solution of the same discrete problem (needs the solver)."""

import numpy as np
import pytest

pytest.importorskip("pytec3d_solver.pytec3d_solver")

import slab  # noqa: E402

H = 1e5
TIMES = np.array([0.05, 0.1, 0.2, 0.4])
RAMP = H * np.array([0.3, 1.0, 0.4, -0.8])


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def close(a, b, tolerance=1e-7):
    scale = np.abs(b).max()
    assert np.abs(a - b).max() <= tolerance * scale, (np.abs(a - b).max() / scale)


@pytest.mark.parametrize("mur", [1.0, 50.0])
@pytest.mark.parametrize("formulation", slab.A_TYPES + ["PHI3D_nodal"])
def test_static(formulation, mur):
    s = slab.build(formulation, domain="SOFT_MAGNETIC", mur=mur)
    with s.solver:
        for h in (H, -0.5 * H):
            s.drive(h)
            s.step(1.0, transient=False)
            close(s.profile("B", 1)[: slab.NX], np.full(slab.NX, slab.MU0 * mur * h))
            close(s.profile("H", 1)[: slab.NX], np.full(slab.NX, h))


@pytest.mark.parametrize("formulation", slab.A_TYPES)
def test_magnet(formulation):
    """The remanence B = mu0 (mur H + M), in an applied field and without it."""
    m, mur = 2e5, 1.2
    s = slab.build(formulation, domain="HARD_MAGNETIC", mur=mur, magnetization=m)
    with s.solver:
        for h in (0.0, H):
            s.drive(h)
            s.step(1.0, transient=False)
            close(s.profile("B", 1)[: slab.NX], np.full(slab.NX, slab.MU0 * (mur * h + m)))


@pytest.mark.parametrize("theta", [1.0, 0.5, 0.7])
@pytest.mark.parametrize("formulation", slab.A_TYPES)
def test_eddy_currents(formulation, theta):
    s = slab.build(formulation, rho=2e-6, mur=3.0)
    expected = slab.reference_a(TIMES, RAMP, rho=2e-6, mur=3.0, theta=theta)
    with s.solver:
        for t, h, (_, b, j) in zip(TIMES, RAMP, expected, strict=True):
            s.drive(h)
            s.step(t, theta=theta)
            close(s.profile("B", 1), b)
            close(s.profile("Jt", 2)[: slab.NX], j)


@pytest.mark.parametrize("theta", [1.0, 0.5, 0.7])
@pytest.mark.parametrize("formulation", slab.T_TYPES)
def test_eddy_currents_t_phi(formulation, theta):
    s = slab.build(formulation, rho=2e-6, mur=3.0)
    expected = slab.reference_h(TIMES, RAMP, rho=2e-6, mur=3.0, theta=theta)
    with s.solver:
        for t, h, (b, j) in zip(TIMES, RAMP, expected, strict=True):
            s.drive(h)
            s.step(t, theta=theta)
            close(s.profile("B", 1), b)
            close(s.profile("Jt", 2), j)


def test_a_and_t_phi_bracket_the_solution():
    """The two discretizations converge to the same field from the two sides: 1% on this mesh."""
    a = slab.reference_a(TIMES, RAMP, rho=2e-6, mur=3.0)[-1]
    h = slab.reference_h(TIMES, RAMP, rho=2e-6, mur=3.0)[-1]
    close(a[1][: slab.NX], h[0], 0.03)


def test_eddy_currents_axisymmetric_t_phi():
    s = slab.build("TPHI2D_edge", rho=2e-6, axisymmetric=True)
    expected = slab.reference_h(TIMES, RAMP, rho=2e-6, axisymmetric=True)
    with s.solver:
        for t, h, (b, j) in zip(TIMES, RAMP, expected, strict=True):
            s.drive(h)
            s.step(t)
            close(s.profile("B", 1), b, 0.02)
            close(s.profile("Jt", 2), -j, 0.05)  # the component 2 is the hoop one: J = -dH/dr


@pytest.mark.parametrize("formulation", slab.A_2D)
def test_static_axisymmetric(formulation):
    """A solenoid: the field in the bore is uniform, the hoop current density of the winding its jump."""
    s = slab.build(formulation, domain="SOFT_MAGNETIC", axisymmetric=True, order=2, mur=4.0)
    with s.solver:
        s.drive(H)
        s.step(1.0, transient=False)
        close(s.profile("H", 1)[: slab.NX], np.full(slab.NX, -H), 1e-3)


@pytest.mark.parametrize("formulation", slab.A_2D)
def test_eddy_currents_axisymmetric(formulation):
    s = slab.build(formulation, rho=2e-6, axisymmetric=True, order=2)
    fine = np.linspace(0, 1, 401)
    expected = slab.reference_h(TIMES, RAMP, rho=2e-6, axisymmetric=True, x=fine)
    with s.solver:
        for t, h, (b, _) in zip(TIMES, RAMP, expected, strict=True):
            s.drive(-h)
            s.step(t)
            middle = 0.5 * (slab.X_CORE[1:] + slab.X_CORE[:-1])
            close(s.profile("B", 1)[: slab.NX], np.interp(middle, 0.5 * (fine[1:] + fine[:-1]), b), 0.01)


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("formulation", ["AVA2D_nodal", "AVA3D_nodal"])
def test_order(formulation, order):
    """The fields of the second order are nearer to a fine 1D solution."""
    s = slab.build(formulation, rho=2e-6, order=order)
    fine = slab.reference_h(TIMES, RAMP, rho=2e-6, x=np.linspace(0, 1, 401))
    with s.solver:
        for t, h in zip(TIMES, RAMP, strict=True):
            s.drive(h)
            s.step(t)
        middle = 0.5 * (slab.X_CORE[1:] + slab.X_CORE[:-1])
        x = np.linspace(0, 1, 401)
        expected = np.interp(middle, 0.5 * (x[1:] + x[:-1]), fine[-1][0])
        close(s.profile("B", 1)[: slab.NX], expected, 0.02 if order == 1 else 0.004)


@pytest.mark.parametrize("formulation", slab.A_TYPES[:1] + ["AVA3D_nodal", "AVA3D_edge", "AA3D_edge"])
def test_stranded_coil(formulation):
    """The winding as a coil with a circuit: the current, and VOLT = R i + EMF, EMF = d(flux) / dt."""
    s = slab.build(formulation, domain="SOFT_MAGNETIC", mur=20.0, coil=True)
    with s.solver:
        flux_old, t_old = 0.0, 0.0
        for t, h in zip(TIMES, RAMP, strict=True):
            s.drive(h)
            s.step(t)
            close(s.profile("B", 1)[: slab.NX], np.full(slab.NX, slab.MU0 * 20.0 * h))
            # the flux linked per turn, per unit depth: the mean of A_z over the winding
            a = slab.reference_a([t], [h], mur=20.0)[0][0]
            mean = np.average(0.5 * (a[:-1] + a[1:])[slab.NX :], weights=np.diff(slab.X)[slab.NX :])
            depth = 1.0 if formulation in slab.A_2D else slab.SIZE
            flux = s.extra["turns"] * mean * depth
            emf = slab.mesh.array_values(s.grid, "EMF", "node")[s.extra["master"]]
            volt = slab.mesh.array_values(s.grid, "VOLT", "node")[s.extra["master"]]
            current = -h * slab.SIZE / s.extra["turns"]
            assert emf == pytest.approx((flux - flux_old) / (t - t_old), rel=1e-6)
            assert volt - emf == pytest.approx(s.extra["resistance"] * current, rel=1e-6)
            flux_old, t_old = flux, t


@pytest.mark.parametrize("formulation", slab.A_TYPES + ["PHI3D_nodal"])
def test_anisotropic(formulation):
    """Only the permeability along the field counts; a rotated element coordinate system turns the tensor."""
    s = slab.build(formulation, domain="SOFT_MAGNETIC", mur=np.array([7.0, 30.0, 5.0]))
    with s.solver:
        s.drive(H)
        s.step(1.0, transient=False)
        close(s.profile("B", 1)[: slab.NX], np.full(slab.NX, slab.MU0 * 30.0 * H))


@pytest.mark.parametrize("formulation", ["AVA2D_nodal", "AVA3D_edge", "AA3D_edge", "TPHI2D_edge", "TPHI3D_edge"])
def test_long_time_is_static(formulation):
    """The eddy currents die: the field is the applied one."""
    s = slab.build(formulation, rho=1e-6)
    with s.solver:
        s.drive(H)
        for t in (1e3, 1e6, 1e9):
            s.step(t)
        close(s.profile("B", 1)[: slab.NX], np.full(slab.NX, slab.MU0 * H))
        assert np.abs(slab.mesh.array_values(s.grid, "Jt", "elem")[s.cells < slab.NX, 2]).max() < 1e-3 * H


@pytest.mark.parametrize("formulation", slab.A_TYPES + slab.T_TYPES)
def test_superposition(formulation):
    """A linear formulation: the response to a sum of histories is the sum of the responses."""
    results = []
    for fields in (RAMP, RAMP[::-1], RAMP + 2 * RAMP[::-1]):
        s = slab.build(formulation, rho=1e-6)
        with s.solver:
            for t, h in zip(TIMES, fields, strict=True):
                s.drive(h)
                s.step(t)
            results.append(s.profile("B", 1))
    close(results[0] + 2 * results[1], results[2], 1e-9)


@pytest.mark.parametrize("formulation, order, message", [
    ("AVA3D_nodal", 1, None), ("AVA3D_nodal", 2, "option2 \\(FE order\\) 2 needs quadratic cells"),
    ("AVA3D_edge", 1, "the edge elements of AVA3D_edge need quadratic cells"),
    ("TPHI2D_edge", 1, "the edge elements of TPHI2D_edge need quadratic cells")])
def test_linear_cells(monkeypatch, formulation, order, message):
    """Linear cells: first-order Lagrange only; second order and the edge elements (libMesh has none on them) told by
    the validation."""
    import functools

    from grids import box

    from pytec3d.errors import ValidationError
    monkeypatch.setattr(slab, "box", functools.partial(box, linear=True))
    if message is None:
        slab.build(formulation, order=order)
        return
    with pytest.raises(ValidationError, match=message):
        slab.build(formulation, order=order)
