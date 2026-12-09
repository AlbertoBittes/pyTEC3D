"""Nonlinear laws (pytec3d._laws): selection from the model data, secant and tangent values, Newton solves."""

import numpy as np
import pytest
from fem_models import cartesian_model, fix, project, step

from pytec3d._coefficients import Coefficients
from pytec3d._laws import Laws, LawSelection
from pytec3d._mfem import MPI
from pytec3d.errors import ModelError
from pytec3d.formulations import AV, ReducedPhi, TPhi
from pytec3d.system import NonlinearSystem

pytest.importorskip("numba")

MU0 = 4e-7 * np.pi
NU0 = 1.0 / MU0
B_TABLE = np.linspace(0.0, 3.0, 301)
H_TABLE = 3e5 * B_TABLE + 2e5 * B_TABLE ** 3      # sampled from a smooth curve: Newton on a fine table


def _model(law=None, **kw):
    """Air (x >= 0.5) and a soft magnetic material with a B-H curve (x < 0.5, MATERIAL 2), planar A_z."""
    law = law or {"type": "bh_curve", "B": B_TABLE.tolist(), "H": H_TABLE.tolist()}
    data = {"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0}}, "nonlinear_laws": {"2": law}}
    return cartesian_model(2, AV(dim=2), domains=("NON_CONDUCTING", "SOFT_MAGNETIC"), data=data, **kw)


def test_selections():
    model = _model()
    (sel,) = LawSelection.of_model(model)
    assert sel.name == "bh_curve" and sel.coefficients == {"nu": True}   # AV(dim=2) has no nu_gauge
    assert [r.material for r in sel.regions] == [2] and sel.inputs == ["B"]
    with pytest.raises(ModelError, match="unknown law"):
        LawSelection.of_model(_model({"type": "no_such_law"}))
    with pytest.raises(ModelError, match="the curve 'H' is missing"):
        Laws(*_laws_setup({"type": "bh_curve", "B": [0.0, 1.0]}))
    with pytest.raises(ModelError, match="needs its derivative"):
        Laws(*_laws_setup({"type": "bh_curve", "H": "B / mu0"}))


def _laws_setup(law):
    model = _model(law)
    return model, Coefficients(model)


def _evaluate(model, coefficients, laws, b):
    """The law arrays at A_z = b x (B = (0, -b, 0)) and the points of the soft material."""
    from pytec3d._forms import Forms
    forms = Forms(model, coefficients)
    a = project(forms, {"A": lambda p: np.array([0.0, 0.0, b * p[0]])})
    zero = model._layout.vector()
    laws.update((a, zero, zero))
    q = coefficients.quadrature
    return np.isin(model._attributes[q.element], [r.attribute for r in laws.selections[0].regions])


def test_analytic_curve():
    """bh_curve given as an analytic law H(B) = B / mu0 + c B^3 with dH = 1 / mu0 + 3 c B^2: the secant H(b) / b and
    the tangent as from its formula."""
    c, b = 2e5, 0.8
    law = {"type": "bh_curve", "H": "B / mu0 + 2e5 * B^3", "dH": "1 / mu0 + 3 * 2e5 * B^2"}
    model, coefficients = _laws_setup(law)
    laws = Laws(model, coefficients)
    soft = _evaluate(model, coefficients, laws, b)
    nu_s = 1 / MU0 + c * b ** 2
    slope = 1 / MU0 + 3 * c * b ** 2
    B = np.array([0.0, -b, 0.0])
    assert np.allclose(laws.arrays["nu"][soft], nu_s * np.eye(3))
    assert np.allclose(laws.arrays["nu_t"][soft], nu_s * np.eye(3) + (slope - nu_s) / b ** 2 * np.outer(B, B))


def test_table_curve_with_an_argument():
    """power_law_jb on the planar T-PHI type: E(J, Bt) = J (1 + Bt) on a table (bilinear: exact), rho = E / J = 1 +
    mu0 |H| at every point of the conductor (T with curl 1: J = 1; H = T, PHI = 0)."""
    from pytec3d._forms import Forms
    from pytec3d._outputs import Outputs
    J, Bt = [0.0, 0.5, 2.0], [0.0, 1e-6, 1.0]
    E = [[j * (1 + bt) for bt in Bt] for j in J]
    data = {"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0, "rho": 1.0}},
            "nonlinear_laws": {"2": {"type": "power_law_jb", "J": J, "Bt": Bt, "E": E}}}
    model = cartesian_model(2, TPhi(dim=2), domains=("NON_CONDUCTING", "SOLID_CONDUCTOR"), data=data)
    coefficients = Coefficients(model)
    laws = Laws(model, coefficients)
    forms = Forms(model, coefficients)
    x = project(forms, {"T": lambda p: np.array([-p[1], p[0], 0.0]) / 2})
    zero = model._layout.vector()
    laws.update((x, zero, zero))
    q = coefficients.quadrature
    conductor = np.isin(model._attributes[q.element], [r.attribute for r in laws.selections[0].regions])
    h = Outputs(model._layout, coefficients).field(model.element_type, "H", tuple(model._regions), (x, zero, zero))
    expected = 1 + MU0 * np.linalg.norm(h[conductor], axis=1)
    assert np.allclose(laws.arrays["rho"][conductor], expected[:, None, None] * np.eye(3))
    assert np.allclose(laws.arrays["rho_t"][conductor], expected[:, None, None] * np.eye(3))   # E linear in J


def test_secant_and_tangent_values():
    """A uniform B = (0, -b, 0) (A_z = b x): nu = H(b) / b I, nu_t = nu + (H'(b) - nu) / b^2 B B^T."""
    model = _model()
    coefficients = Coefficients(model)
    laws = Laws(model, coefficients)
    from pytec3d._forms import Forms
    forms = Forms(model, coefficients)
    b = 1.234
    a = project(forms, {"A": lambda p: np.array([0.0, 0.0, b * p[0]])})
    zero = model._layout.vector()
    laws.update((a, zero, zero))
    q = coefficients.quadrature
    soft = np.isin(model._attributes[q.element], [r.attribute for r in laws.selections[0].regions])
    h = np.interp(b, B_TABLE, H_TABLE)
    i = np.searchsorted(B_TABLE, b) - 1
    slope = (H_TABLE[i + 1] - H_TABLE[i]) / (B_TABLE[i + 1] - B_TABLE[i])
    nu_s = h / b
    B = np.array([0.0, -b, 0.0])
    assert np.allclose(laws.arrays["nu"][soft], nu_s * np.eye(3))
    assert np.allclose(laws.arrays["nu_t"][soft], nu_s * np.eye(3) + (slope - nu_s) / b ** 2 * np.outer(B, B))
    assert np.allclose(laws.arrays["nu"][~soft], 0.0)   # not overridden there: the expression's values are used
    # the coefficients follow: nu is the law's in the soft material, the expression's in the air
    forms.update()
    nu = coefficients.value(model.element_type, "nu", tuple(model._regions))
    assert nu.level == "point" and np.allclose(nu.points[soft], nu_s * np.eye(3))
    assert np.allclose(nu.points[~soft], NU0 * np.eye(3))


def test_newton_on_two_materials_in_series():
    """A_z = 0 at x = 0, 1 at x = 1, free elsewhere: slopes b1 (law, x < 0.5), b2 (air) with b1 + b2 = 2 and
    H(b1) = nu0 b2; the FE solution is piecewise linear, exact (the curve interpolated as the law does)."""
    model = _model(n=4)
    fix(model, "A_z", [4], 0.0)
    fix(model, "A_z", [2], 1.0)
    system = NonlinearSystem.of(model, newton_rel_tol=1e-12)
    step(system)
    lo, hi = 0.0, 2.0
    for _ in range(200):   # bisection on the interpolated curve
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if np.interp(mid, B_TABLE, H_TABLE) < NU0 * (2.0 - mid) else (lo, mid)
    b1 = 0.5 * (lo + hi)
    b2 = 2.0 - b1
    assert 1.0 < b1 < 1.3   # the nonlinear part of the curve
    exact = {"A": lambda p: np.array([0.0, 0.0, b1 * p[0] if p[0] <= 0.5 else 0.5 * b1 + b2 * (p[0] - 0.5)])}
    xe = project(system.forms, exact)
    err = MPI.COMM_WORLD.allreduce(float(np.abs(system.x.GetDataArray() - xe.GetDataArray()).max(initial=0.0)),
                                   op=MPI.MAX)
    assert err <= 1e-6
    assert system.newton_info.converged and 1 < system.newton_info.iterations < 15
    # the linear part (the air) is a static form, assembled once; only the law's region is assembled at each iterate
    forms = system.forms
    assert forms.bilinear["K"] and forms.dynamic["K"]
    static_K = forms._static_matrices["K"]
    system.update(system.x)            # (an iterate: the laws evaluated, the forms updated)
    forms.matrices("K")
    assert forms._static_matrices["K"] is static_K


def test_newton_line_search():
    """A stiff curve H = 10 B + 1e6 B^5 (two materials in series, A_z = 0 and 3 on the sides): the full steps overshoot
    - the backtracking line search (newton_line_search: the step halved until the residual norm decreases) converges
    in fewer iterations, to the same solution; on the mild curve (A_z = 1) it takes the full steps (the same
    iterates)."""
    stiff = {"type": "bh_curve", "B": B_TABLE.tolist(), "H": (10 * B_TABLE + 1e6 * B_TABLE ** 5).tolist()}
    runs = {}
    for law in (stiff, None):
        for halvings in (0, 10):
            model = _model(law, n=4)
            fix(model, "A_z", [4], 0.0)
            fix(model, "A_z", [2], 3.0 if law is stiff else 1.0)
            system = NonlinearSystem.of(model, newton_rel_tol=1e-10, newton_max_iter=40, newton_line_search=halvings)
            step(system)
            runs[law is stiff, halvings] = (system.newton_info, np.array(system.x.GetDataArray()))
    for stiff_law in (True, False):
        (plain, x0), (searched, x1) = runs[stiff_law, 0], runs[stiff_law, 10]
        assert plain.converged and searched.converged
        assert _gmax(x1 - x0) <= 1e-6 * _gmax(x0)
        if stiff_law:
            assert searched.iterations < plain.iterations
        else:
            assert searched.iterations == plain.iterations and _gmax(x1 - x0) == 0.0


def _tphi_slab(h_table, b_table, n=6):
    """2D planar T-PHI (TPhi(dim=2)): a conductor (x < 0.5, MATERIAL 2: bh_curve_h, rho) and air, T = (0, h) on the
    conductor's boundary edges, PHI = 0 on the box."""
    data = {"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0, "rho": 1e-6}},
            "nonlinear_laws": {"2": {"type": "bh_curve_h", "H": h_table.tolist(), "B": b_table.tolist()}}}
    return cartesian_model(2, TPhi(dim=2), domains=("NON_CONDUCTING", "SOLID_CONDUCTOR"), data=data, n=n)


def test_rate_of_the_law_output():
    """T-phi with mu(H) in C: the step residual is dB(H)/dt (Q(u) - Q(u_n)) / dt, Q(u) = C(u) u, not mu_s(H) dH/dt;
    with it Newton's tangent c_v C_t is exact (quadratic convergence)."""
    h = np.linspace(0.0, 4e5, 401)
    b = 1.8 * np.tanh(h / 2e4) + MU0 * h          # saturating
    model = _tphi_slab(h, b)
    system = NonlinearSystem.of(model, newton_rel_tol=1e-12)
    assert system.output_rates.forms == ("C",)
    fix(model, "PHI", [1, 2, 3, 4], 0.0)
    dt, iterations = 0.01, []
    for k in range(1, 4):
        value = 2e4 * k
        fix(model, "T", [1, 2, 3, 4], lambda p, v=value: np.array([0.0, v, 0.0]))
        states = [system.layout.vector() for _ in range(3)]
        for w, s in zip(states, (system.x, system.v, system.a)):
            w.GetDataArray()[:] = s.GetDataArray()
        step(system, dt)
        iterations.append(system.newton_info.iterations)
    assert max(iterations) <= 6
    # the last step's equation K(u) u + (Q(u) - Q(u_n)) / dt = 0 on the free rows, Q from the law at each state
    ess, _ = system.essential()
    forms = system.forms

    def at(state, form, x):
        system.laws.update(state)
        forms.update()
        return np.array(forms.apply(form, x).GetDataArray())

    q_n = at(tuple(states), "C", states[0])
    current = (system.x, system.v, system.a)
    q, ku = at(current, "C", system.x), at(current, "K", system.x)
    r = ku + (q - q_n) / dt
    r[ess] = 0.0
    secant = ku + at(current, "C", system.v)       # mu_s(H) dH/dt
    secant[ess] = 0.0
    assert _gmax(np.abs(r)) <= 1e-9 * _gmax(np.abs(ku))
    assert _gmax(np.abs(secant)) > 1e-4 * _gmax(np.abs(ku))


def _gmax(a):
    return MPI.COMM_WORLD.allreduce(float(a.max(initial=0.0)), op=MPI.MAX)


def test_no_output_rate_without_a_law_in_c():
    """bh_curve of A_z (AV(dim=2)): nu is in K only - the C form keeps the secant times the rate."""
    assert NonlinearSystem.of(_model()).output_rates.forms == ()


def test_magnet_law_input_is_the_reversible_flux_density():
    """Permanent magnets: B = B_rev(H) + mu0 M (M the remanent magnetization). The scalar potentials: the law on H,
    the constant source mu0 M; the A formulations: H = nu(B - mu0 M) (B - mu0 M), the law's input B - mu0 M where
    the magnetization exists (the output B stays curl A)."""
    from pytec3d import _library
    for name in (TPhi(dim=3), TPhi(dim=2), ReducedPhi()):
        t = _library.Library.element_type(name)
        assert not t.law_inputs and t.expressions["b_m"].text == "mu0 * M"
    for name in (AV(dim=2), AV(dim=2, axisymmetric=True), AV(dim=3)):
        t = _library.Library.element_type(name)
        assert t.expressions["b_r"].text == "mu0 * M" and t.expressions["nu_br"].text == "nu @ b_r"
        magnet = t.law_input("B").terms["HARD_MAGNETIC"]
        assert [(x.sign, x.coeff) for x in magnet if x.operand is None] == [(-1.0, "b_r")]
        assert t.law_input("B").terms["SOFT_MAGNETIC"] == t.output_fields["B"].terms["SOFT_MAGNETIC"]
        assert t.output_fields["B"].terms["HARD_MAGNETIC"] != magnet
