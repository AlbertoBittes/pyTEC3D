"""Nonlinear problems on every formulation, against the 1D solution of the same discrete problem (needs the solver)."""

import numpy as np
import pytest

pytest.importorskip("pytec3d_solver.pytec3d_solver")

import slab  # noqa: E402
from slab import IRON, MU0, NX, mesh  # noqa: E402

from pytec3d import ConvergenceError  # noqa: E402

TIMES = np.array([0.1, 0.2, 0.4, 0.6, 0.8])
#: Up to deep saturation, back through zero: the knee is crossed at every step.
FIELDS = np.array([5e3, 5e4, 3e5, 1e4, -1e5])
LEVELS = [100.0, 2e3, 1e4, 1e5, 5e6]  # fields of the static tests: on every segment of the curve and beyond it
SMOOTH = np.column_stack((h := np.concatenate(([0.0], np.geomspace(1.0, 1e7, 1500))), MU0 * h + 1.8 * h / (h + 3e3)))


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def close(a, b, tolerance=1e-6):
    scale = np.abs(b).max()
    assert np.abs(a - b).max() <= tolerance * scale, (np.abs(a - b).max() / scale)


def b_of(h, table=IRON):
    return np.sign(h) * slab.curve(table)[0](np.abs(h))


# ------------------------------------------------------------------------------------------------ B-H curve, static


@pytest.mark.parametrize("h", LEVELS)
@pytest.mark.parametrize("formulation", slab.A_TYPES + ["PHI3D_nodal"])
def test_bh_static(formulation, h):
    """The field H is imposed: B is the curve, whatever the segment, in one step from zero."""
    s = slab.build(formulation, domain="SOFT_MAGNETIC", law=slab.magnetic_law(IRON))
    with s.solver:
        s.drive(h)
        s.step(1.0, transient=False)
        close(s.profile("B", 1)[:NX], np.full(NX, b_of(h)))
        close(s.profile("H", 1)[:NX], np.full(NX, h))


@pytest.mark.parametrize("formulation", slab.A_TYPES + ["PHI3D_nodal"])
def test_bh_is_odd_and_has_no_memory(formulation):
    s = slab.build(formulation, domain="SOFT_MAGNETIC", law=slab.magnetic_law(IRON))
    with s.solver:
        for h in (1e5, -1e5, 2e3, -5e6, 100.0):
            s.drive(h)
            s.step(1.0, transient=False)
            close(s.profile("B", 1)[:NX], np.full(NX, b_of(h)))


@pytest.mark.parametrize("formulation", slab.A_TYPES)
def test_linear_curve_is_the_linear_material(formulation):
    """A straight B-H curve gives the linear solution, in eddy-current steps too."""
    mur = 40.0
    straight = np.array([[0.0, 0.0], [1e3, MU0 * mur * 1e3], [1e6, MU0 * mur * 1e6]])
    results = []
    for law in (slab.magnetic_law(straight), None):
        s = slab.build(formulation, mur=mur, law=law)
        with s.solver:
            for t, h in zip(TIMES, FIELDS, strict=True):
                s.drive(h)
                s.step(t)
            results.append((s.profile("B", 1), s.profile("Jt", 2)))
    close(results[0][0], results[1][0], 1e-9)
    close(results[0][1], results[1][1], 1e-9)


@pytest.mark.parametrize("formulation", slab.A_TYPES)
def test_bh_magnet(formulation):
    """A magnet with a B-H curve of B - mu0 M: H = H(B - mu0 M)."""
    m = 3e4
    s = slab.build(formulation, domain="HARD_MAGNETIC", law=slab.magnetic_law(IRON), magnetization=m)
    remanence = None
    with s.solver:
        for h in (0.0, 2e4):
            s.drive(h)
            s.step(1.0, transient=False)
            b = s.profile("B", 1)[:NX]
            remanence = remanence or b.mean()
            assert np.ptp(b) < 1e-6 * np.abs(b).max()
            # the law reads B - mu0 M: the curve is shifted by the remanence mu0 M
            close(b, np.full(NX, b_of(h) + MU0 * m))


# ------------------------------------------------------------------------------------------------ B-H, eddy currents


@pytest.mark.parametrize("theta", [1.0, 0.6])
@pytest.mark.parametrize("formulation", slab.A_TYPES)
def test_bh_eddy(formulation, theta):
    s = slab.build(formulation, rho=1e-6, law=slab.magnetic_law(IRON))
    expected = slab.reference_a(TIMES, FIELDS, rho=1e-6, bh=IRON, theta=theta)
    with s.solver:
        for t, h, (_, b, j) in zip(TIMES, FIELDS, expected, strict=True):
            s.drive(h)
            s.step(t, theta=theta)
            close(s.profile("B", 1), b)
            close(s.profile("Jt", 2)[:NX], j)


@pytest.mark.parametrize("theta", [1.0, 0.6])
@pytest.mark.parametrize("formulation", slab.T_TYPES)
def test_bh_eddy_t_phi(formulation, theta):
    """The rate of B(H), not the secant times the rate of H."""
    s = slab.build(formulation, rho=1e-6, law=slab.magnetic_law(IRON))
    expected = slab.reference_h(TIMES, FIELDS, rho=1e-6, bh=IRON, theta=theta)
    with s.solver:
        for t, h, (b, j) in zip(TIMES, FIELDS, expected, strict=True):
            s.drive(h)
            s.step(t, theta=theta)
            close(s.profile("B", 1), b)
            close(s.profile("Jt", 2), j)


@pytest.mark.parametrize("formulation", ["AVA2D_nodal", "AVA3D_edge", "AA3D_edge", "AVA3D_nodal"])
def test_bh_eddy_after_a_static_step(formulation):
    """The transient starts from the saturated static state: the rate of the static step is zero."""
    s = slab.build(formulation, rho=1e-6, law=slab.magnetic_law(IRON))
    expected = slab.reference_a(TIMES, FIELDS, rho=1e-6, bh=IRON, h_static=2e5)
    start = 0.05
    with s.solver:
        s.drive(2e5)
        s.step(start, transient=False)
        close(s.profile("B", 1)[:NX], np.full(NX, b_of(2e5)))
        for t, h, (_, b, _) in zip(TIMES, FIELDS, expected, strict=True):
            s.drive(h)
            s.step(start + t)
            close(s.profile("B", 1), b)


def test_bh_eddy_axisymmetric():
    """The flux of a saturating cylinder (A), against a fine 1D solution, once the front is some cells deep."""
    fine = np.linspace(0, 1, 301)
    expected = slab.reference_h(TIMES, FIELDS, rho=1e-6, bh=SMOOTH, axisymmetric=True, x=fine)
    s = slab.build("AVA2D_nodal", rho=1e-6, law=slab.magnetic_law(SMOOTH), axisymmetric=True, order=2)
    with s.solver:
        for k, (t, h, (b, _)) in enumerate(zip(TIMES, FIELDS, expected, strict=True)):
            s.drive(-h)
            s.step(t)
            flux = s.profile("B", 1)[:NX] @ np.diff(slab.X_CORE**2)
            if k >= 2:
                assert flux == pytest.approx(b @ np.diff(fine**2), rel=0.1)


def test_bh_eddy_axisymmetric_t_phi():
    s = slab.build("TPHI2D_edge", rho=1e-6, law=slab.magnetic_law(SMOOTH), axisymmetric=True)
    expected = slab.reference_h(TIMES, FIELDS, rho=1e-6, bh=SMOOTH, axisymmetric=True)
    with s.solver:
        for t, h, (b, j) in zip(TIMES, FIELDS, expected, strict=True):
            s.drive(h)
            s.step(t)
            close(s.profile("B", 1), b, 0.01)  # the means over a cell are not weighted by r in the reference
            close(s.profile("Jt", 2), -j, 0.01)


def test_bh_a_and_t_phi_agree():
    """A and T-phi are different discretizations of the same saturated diffusion."""
    results = []
    for formulation in ("AVA3D_edge", "TPHI3D_edge"):
        s = slab.build(formulation, rho=1e-6, law=slab.magnetic_law(SMOOTH))
        with s.solver:
            for t, h in zip(TIMES, FIELDS, strict=True):
                s.drive(h)
                s.step(t)
            size = np.diff(slab.X_CORE)
            results.append((s.profile("B", 1)[:NX] @ size, s.profile("Jt", 2)[:NX] @ size))
    assert results[0][0] == pytest.approx(results[1][0], rel=0.1)
    assert results[0][1] == pytest.approx(results[1][1], rel=0.1)  # the net current is the jump of H


@pytest.mark.parametrize("formulation", ["AVA2D_nodal", "AVA3D_nodal", "AVA3D_edge", "AA3D_edge"])
def test_bh_stranded_coil(formulation):
    """A coil on a saturating core: EMF is the rate of the flux of the saturated field."""
    s = slab.build(formulation, domain="SOFT_MAGNETIC", law=slab.magnetic_law(IRON), coil=True)
    flux_old, t_old = 0.0, 0.0
    with s.solver:
        for t, h in zip(TIMES, FIELDS, strict=True):
            s.drive(h)
            s.step(t)
            close(s.profile("B", 1)[:NX], np.full(NX, b_of(h)))
            a = slab.reference_a([t], [h], bh=IRON)[0][0]
            mean = np.average(0.5 * (a[:-1] + a[1:])[NX:], weights=np.diff(slab.X)[NX:])
            flux = s.extra["turns"] * mean * (1.0 if formulation in slab.A_2D else slab.SIZE)
            emf = mesh.array_values(s.grid, "EMF", "node")[s.extra["master"]]
            assert emf == pytest.approx((flux - flux_old) / (t - t_old), rel=1e-5)
            flux_old, t_old = flux, t


@pytest.mark.parametrize("bh", [True, False], ids=["iron", "linear"])
@pytest.mark.parametrize("formulation", slab.A_2D)
def test_circuit_coupled_conductor(formulation, bh):
    """The terminal current is the integral of Jt, then (voltage zero) the conductor is a SOLID_CONDUCTOR."""
    s = slab.build(formulation, domain="CIRCUIT_COUPLED_CONDUCTOR", rho=1e-6,
                   law=slab.magnetic_law(IRON) if bh else None)
    areas = np.diff(slab.X_CORE) * slab.SIZE
    terminal = s.extra["terminal"]
    with s.solver:
        for t, current in zip(TIMES, (1e3, 2e4, 5e4, -1e4, 0.0), strict=True):
            mesh.array_values(s.grid, "AMPS", "node")[terminal] = current
            s.step(t)
            assert s.profile("Jt", 2)[:NX] @ areas == pytest.approx(current, rel=1e-7, abs=1e-4)
    shorted = slab.build(formulation, domain="CIRCUIT_COUPLED_CONDUCTOR", rho=1e-6,
                         law=slab.magnetic_law(IRON) if bh else None)
    mesh.array_values(shorted.grid, "_V", "node")[shorted.extra["terminal"]] = 0.0
    expected = slab.reference_a(TIMES, FIELDS, rho=1e-6, bh=IRON if bh else None)
    with shorted.solver:
        for t, h, (_, b, _) in zip(TIMES, FIELDS, expected, strict=True):
            shorted.drive(h)
            shorted.step(t)
            close(shorted.profile("B", 1), b)


# ------------------------------------------------------------------------------------------------ forms of the curve


ANALYTIC = {"B": ("mu0 * H + 1.8 * H / (H + 3e3)", "mu0 + 1.8 * 3e3 / (H + 3e3)^2")}


@pytest.mark.parametrize("formulation", ["TPHI2D_edge", "TPHI3D_edge"])
def test_analytic_curve(formulation):
    """The analytic law and the dense table of it."""
    results = []
    for law in (
        slab.magnetic_law(SMOOTH),
        lambda m: m.set_nonlinear_law(1, "bh_curve_h", B=ANALYTIC["B"][0], dB=ANALYTIC["B"][1]),
    ):
        s = slab.build(formulation, rho=1e-6, law=law)
        with s.solver:
            for t, h in zip(TIMES, FIELDS, strict=True):
                s.drive(h)
                s.step(t)
            results.append(s.profile("B", 1))
    close(results[0], results[1], 1e-3)


def test_wrong_derivative_changes_the_iterations_not_the_solution():
    results, iterations = [], []
    for slope in ("mu0 + 1.8 * 3e3 / (H + 3e3)^2", "mu0 + 2.2 * 3e3 / (H + 3e3)^2"):
        s = slab.build("TPHI2D_edge", rho=1e-6, settings={"max_iterations": 200, "require_residual_reduction": True},
                       law=lambda m, d=slope: m.set_nonlinear_law(1, "bh_curve_h", B=ANALYTIC["B"][0], dB=d))
        with s.solver:
            s.drive(3e4)
            s.step(0.1)
            results.append(s.profile("B", 1))
            iterations.append(s.solver.steps[-1]["newton_iterations"])
    close(results[0], results[1])
    assert iterations[1] > iterations[0]


@pytest.mark.parametrize("formulation", ["AVA2D_nodal", "AVA3D_edge", "TPHI2D_edge"])
def test_operating_range(formulation):
    """The report gives the largest input of the law."""
    s = slab.build(formulation, rho=1e-6, law=slab.magnetic_law(IRON))
    with s.solver:
        s.drive(1e5)
        s.step(0.1)
        (row,) = s.solver.steps[-1]["report"]["law_ranges"]
        name = "H" if formulation.startswith("T") else "B"
        expected = np.linalg.norm(mesh.array_values(s.grid, name, "elem")[s.cells < NX], axis=1).max()
        assert row["id"] == 1 and row["max_input"] == pytest.approx(expected, rel=0.05)


# ------------------------------------------------------------------------------------------------ superconductors


POWER = {"absolute_residual_tolerance": 1e-16, "relative_residual_tolerance": 1e-30, "max_iterations": 200}
SC_TIMES = np.array([1.0, 2.0, 3.0, 4.0])
SC_FIELDS = 3e5 * np.array([0.5, 1.0, 0.2, -0.6])


@pytest.mark.parametrize("n", [1, 5, 20, 50])
@pytest.mark.parametrize("formulation", slab.T_TYPES)
def test_power_law(formulation, n):
    table = slab.power_table(n=n, points=1000)
    table = table[table[:, 1] < 1e2 * 1e-4]
    table = np.vstack((table, [2e7, table[-1, 1] + 1e-6 * (2e7 - table[-1, 0])]))  # the normal state
    law = lambda m: m.set_nonlinear_law(1, "power_law", J=table[:, 0], E=table[:, 1])  # noqa: E731
    s = slab.build(formulation, law=law, settings=POWER)
    expected = slab.reference_h(SC_TIMES, SC_FIELDS, ej=table)
    with s.solver:
        for t, h, (b, j) in zip(SC_TIMES, SC_FIELDS, expected, strict=True):
            s.drive(h)
            s.step(t)
            close(s.profile("B", 1), b, 1e-5)
            close(s.profile("Jt", 2), j, 1e-5)
            # the E output is the law at the J output
            e_value = slab.curve(table)[0]
            close(s.profile("E", 2), np.sign(j) * e_value(np.abs(j)), 1e-3)


@pytest.mark.parametrize("formulation", slab.T_TYPES)
def test_critical_state(formulation):
    """n = 100: the field falls along a line of slope Jc from the surface, as in the Bean model, and the memory of
    the shielded field stays when the field goes back to zero."""
    jc, rise = 1e6, 3e5
    table = slab.power_table(jc=jc, n=100, points=4000)
    table = table[table[:, 1] < 1e-2]
    table = np.vstack((table, [1e7, table[-1, 1] + 1e-6 * (1e7 - table[-1, 0])]))
    law = lambda m: m.set_nonlinear_law(1, "power_law", J=table[:, 0], E=table[:, 1])  # noqa: E731
    s = slab.build(formulation, law=law, settings=POWER)
    middle = 0.5 * (slab.X_CORE[1:] + slab.X_CORE[:-1])
    with s.solver:
        for k in range(1, 11):
            s.drive(rise * k / 10)
            s.step(float(k))
        bean = MU0 * np.maximum(0.0, rise - jc * (1.0 - middle))
        close(s.profile("B", 1), bean, 0.12)
        assert np.abs(s.profile("Jt", 2)).max() < 1.1 * jc
        for k in range(9, -1, -1):
            s.drive(rise * k / 10)
            s.step(20.0 - k)
        trapped = s.profile("B", 1)
        assert trapped.max() > 0.3 * MU0 * rise  # the peak at half the penetration depth: 0.5 in the Bean model


@pytest.mark.parametrize("formulation", slab.T_TYPES)
def test_power_law_forms(formulation):
    """E(J, B) as a table and as an expression: the same solution."""
    jc, ec, n, b0 = 1e6, 1e-4, 8, 0.2
    bt = np.linspace(0.0, 0.6, 601)
    j = np.concatenate(([0.0], jc * np.geomspace(1e-2, 10.0, 1500)))
    e_table = 1e-10 * j[:, None] + ec * (j[:, None] * (1 + bt / b0) / jc) ** n
    laws = [
        lambda m: m.set_nonlinear_law(1, "power_law_jb", J=j, Bt=bt, E=e_table),
        lambda m: m.set_nonlinear_law(
            1, "power_law_jb", E=f"1e-10 * J + {ec} * (J * (1 + Bt / {b0}) / {jc})^{n}",
            dE=f"1e-10 + {ec} * {n} * (1 + Bt / {b0}) / {jc} * (J * (1 + Bt / {b0}) / {jc})^{n - 1}"),
    ]
    results = []
    for law in laws:
        s = slab.build(formulation, law=law, settings=POWER)
        with s.solver:
            for t, h in zip(SC_TIMES[:3], SC_FIELDS[:3], strict=True):
                s.drive(h)
                s.step(t)
            results.append((s.profile("B", 1), s.profile("Jt", 2)))
    for other in results[1:]:
        close(other[0], results[0][0], 2e-3)
        close(other[1], results[0][1], 1e-2)


def test_field_dependence_lowers_the_current():
    """With Jc(B) the field enters deeper."""
    table = slab.power_table(n=15)
    penetration = []
    bt = np.linspace(0.0, 1.0, 51)
    scaled = slab.curve(table)[0](table[:, :1] / (1.0 - 0.8 * bt))  # E0(J / s(B)), s from 1 at 0 T to 0.2 at 1 T
    scaled[0] = 0.0
    laws = (lambda m: m.set_nonlinear_law(1, "power_law", J=table[:, 0], E=table[:, 1]),
            lambda m: m.set_nonlinear_law(1, "power_law_jb", J=table[:, 0], Bt=bt, E=scaled))
    for law in laws:
        s = slab.build("TPHI2D_edge", law=law, settings=POWER)
        with s.solver:
            for t, h in zip(SC_TIMES[:2], SC_FIELDS[:2], strict=True):
                s.drive(h)
                s.step(t)
            penetration.append(s.profile("B", 1) @ np.diff(slab.X_CORE))
    assert penetration[1] > 1.05 * penetration[0]


@pytest.mark.parametrize("n", [1, 3, 5])
@pytest.mark.parametrize("formulation", ["AVA3D_edge", "AVA3D_nodal"])
def test_power_law_e(formulation, n):
    """sigma = J(E) / E in the A, V-A types, at the low exponents where it converges: against T-phi."""
    table = slab.power_table(jc=1e5, ec=1e-1, n=n, floor=1e-7)
    results = []
    for kind in (formulation, "TPHI3D_edge"):
        law = "power_law" if kind.startswith("TPHI") else "power_law_e"
        s = slab.build(kind, law=lambda m, law=law: m.set_nonlinear_law(1, law, J=table[:, 0], E=table[:, 1]),
                       settings={"max_iterations": 200})
        with s.solver:
            for t, h in zip(SC_TIMES[:2], (4e4, 8e4), strict=True):
                s.drive(h)
                s.step(t)
            results.append(s.profile("B", 1)[:NX])
    close(results[0], results[1], 0.06)


# ------------------------------------------------------------------------------------------------ the Newton settings


SETTINGS = {
    "default": {},
    "backtracking": {"brent_line_search": False},
    "residual reduction": {"require_residual_reduction": True},
    "backtracking with reduction": {"brent_line_search": False, "require_residual_reduction": True},
    "small steps": {"require_residual_reduction": True, "minimum_step_length": 1e-8},
    "silent": {"verbose": False},
}


@pytest.mark.parametrize("settings", SETTINGS.values(), ids=SETTINGS.keys())
@pytest.mark.parametrize("formulation", ["AVA2D_nodal", "AVA3D_edge", "AA3D_edge", "TPHI3D_edge"])
def test_settings_do_not_change_the_solution(formulation, settings):
    if formulation in slab.T_TYPES and not settings.get("require_residual_reduction"):
        pytest.skip("the full steps of T-phi cycle: test_full_steps_cycle_in_t_phi")
    s = slab.build(formulation, rho=1e-6, law=slab.magnetic_law(IRON), settings=settings)
    with s.solver:
        for t, h in zip(TIMES[:3], FIELDS[:3], strict=True):
            s.drive(h)
            s.step(t)
        reference = slab.reference_h if formulation in slab.T_TYPES else slab.reference_a
        close(s.profile("B", 1), reference(TIMES[:3], FIELDS[:3], rho=1e-6, bh=IRON)[-1][-2])


@pytest.mark.parametrize("formulation", ["AVA2D_nodal", "AVA3D_edge"])
def test_picard_finds_the_same_solution_with_more_iterations(formulation):
    results, iterations = [], []
    for picard in (False, True):
        s = slab.build(formulation, rho=1e-6, law=slab.magnetic_law(SMOOTH),
                       settings={"picard": picard, "max_iterations": 300, "relative_residual_tolerance": 1e-8})
        with s.solver:
            s.drive(3e3)
            s.step(0.1)
            results.append(s.profile("B", 1))
            iterations.append(s.solver.steps[-1]["newton_iterations"])
    close(results[0], results[1], 1e-5)
    assert iterations[1] > iterations[0]


@pytest.mark.parametrize("formulation", slab.A_TYPES + slab.T_TYPES)
def test_newton_is_quadratic(formulation):
    """The Jacobian is exact: the last iterations square the residual."""
    s = slab.build(formulation, rho=1e-6, law=slab.magnetic_law(IRON))
    with s.solver:
        s.drive(1e5)
        s.step(0.1)
        s.drive(1.05e5)
        s.step(0.2)
        r = np.array([row["residual"] for row in s.solver.steps[-1]["report"]["newton_history"]])
        assert len(r) <= 8
        assert (r[1:] / r[:-1]).min() < 1e-4


def test_history_of_the_iterations():
    s = slab.build("AVA2D_nodal", rho=1e-6, law=slab.magnetic_law(IRON))
    with s.solver:
        s.drive(1e5)
        s.step(0.1)
        row = s.solver.steps[-1]
        history = row["report"]["newton_history"]
        assert row["nonlinear"] and len(history) == row["newton_iterations"] + 1
        assert history[0]["step"] is None
        assert history[-1]["residual"] < 1e-6 * history[0]["residual"]
        assert all(0 < h["step_length"] <= 1.0 + 1e-9 for h in history[1:] if h["step_length"] is not None)


@pytest.mark.parametrize("formulation", ["AVA2D_nodal", "AVA3D_edge", "TPHI2D_edge"])
def test_too_few_iterations(formulation):
    """A step that stops at the limit raises; the state it leaves can be solved again with more iterations."""
    s = slab.build(formulation, rho=1e-6, law=slab.magnetic_law(IRON), settings={"max_iterations": 1})
    with s.solver:
        s.drive(1e5)
        with pytest.raises(ConvergenceError):
            s.step(0.1)
        reduction = {"require_residual_reduction": formulation in slab.T_TYPES}
        s.solver.solver_settings = {"nonlinear": slab.TIGHT | reduction}
        s.step(0.1)
        reference = slab.reference_h if formulation in slab.T_TYPES else slab.reference_a
        close(s.profile("B", 1), reference([0.1], [1e5], rho=1e-6, bh=IRON)[-1][-2])


def test_full_steps_cycle_in_t_phi():
    """B(H) is steep at the origin and flat in saturation: full Newton steps jump from one to the other for ever (the
    advice of the user manual, "The nonlinear solver settings in practice")."""
    s = slab.build("TPHI2D_edge", rho=1e-6, law=slab.magnetic_law(IRON), settings={})
    with s.solver:
        s.drive(FIELDS[0])
        with pytest.raises(ConvergenceError, match="maximum iterations"):
            s.step(TIMES[0])


@pytest.mark.parametrize("formulation", ["AVA2D_nodal", "AVA3D_edge", "TPHI2D_edge"])
def test_retry_from_a_saved_state(formulation):
    """A failed step, the state before it put back, the step again: as if it had never failed."""
    reduction = {"require_residual_reduction": formulation in slab.T_TYPES}
    s = slab.build(formulation, rho=1e-6, law=slab.magnetic_law(IRON))
    reference = slab.reference_h if formulation in slab.T_TYPES else slab.reference_a
    expected = reference(TIMES[:3], FIELDS[:3], rho=1e-6, bh=IRON)
    with s.solver:
        s.drive(FIELDS[0])
        s.step(TIMES[0])
        for k in (1, 2):
            state = s.solver.get_state()
            s.solver.solver_settings = {"nonlinear": slab.TIGHT | reduction | {"max_iterations": 1}}
            s.drive(FIELDS[k])
            with pytest.raises(ConvergenceError):
                s.step(TIMES[k])
            s.solver.set_state(state)
            s.solver.solver_settings = {"nonlinear": slab.TIGHT | reduction}
            s.drive(FIELDS[k])
            s.step(TIMES[k])
            close(s.profile("B", 1), expected[k][-2])


def test_loose_tolerance_stops_early():
    iterations = []
    for tolerance in (1e-1, 1e-11):
        s = slab.build("AVA2D_nodal", rho=1e-6, law=slab.magnetic_law(IRON),
                       settings={"relative_residual_tolerance": tolerance})
        with s.solver:
            s.drive(1e5)
            s.step(0.1)
            iterations.append(s.solver.steps[-1]["newton_iterations"])
    assert iterations[0] < iterations[1]


def test_no_load_converges_at_once():
    s = slab.build("AVA2D_nodal", rho=1e-6, law=slab.magnetic_law(IRON))
    with s.solver:
        s.drive(1e5)
        s.step(1.0, transient=False)
        s.step(2.0, transient=False)  # the same load again
        assert s.solver.steps[-1]["newton_iterations"] <= 2
