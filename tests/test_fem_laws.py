"""Nonlinear laws (pytec3d.fem.laws): selection from the model data, secant and tangent values, Newton solves."""

import numpy as np
import pytest
from fem_models import cartesian_model, project

from pytec3d.fem._mfem import MPI
from pytec3d.fem.coefficients import Coefficients
from pytec3d.fem.laws import Laws, selections
from pytec3d.fem.model import ModelError
from pytec3d.fem.system import NonlinearSystem

pytest.importorskip("numba")

MU0 = 4e-7 * np.pi
NU0 = 1.0 / MU0
B_TABLE = np.linspace(0.0, 3.0, 301)
H_TABLE = 3e5 * B_TABLE + 2e5 * B_TABLE ** 3      # sampled from a smooth curve: Newton on a fine table


def _model(**kw):
    """Air (x >= 0.5) and a soft magnetic material with a B-H curve (x < 0.5, MATERIAL 2), planar A_z."""
    data = {"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0}},
            "nonlinear_laws": {"2": {"type": "bh_curve", "B": B_TABLE.tolist(), "H": H_TABLE.tolist()}}}
    return cartesian_model(2, 0, domains=("NON_CONDUCTING", "SOFT_MAGNETIC"), data=data, **kw)


def test_selections():
    model = _model()
    (sel,) = selections(model)
    assert sel.name == "bh_curve" and sel.coefficients == {"nu": True}   # Elem0 has no nu_gauge
    assert [r.material for r in sel.regions] == [2] and sel.inputs == ["B"]
    model.data["nonlinear_laws"] = {"2": {"type": "no_such_law"}}
    with pytest.raises(ModelError, match="unknown law"):
        selections(model)
    model.data["nonlinear_laws"] = {"2": {"type": "power_law_jb"}}
    with pytest.raises(ModelError, match="curves with arguments"):
        selections(model)


def test_secant_and_tangent_values():
    """A uniform B = (0, -b, 0) (A_z = b x): nu = H(b) / b I, nu_t = nu + (H'(b) - nu) / b^2 B B^T."""
    model = _model()
    coefficients = Coefficients(model)
    laws = Laws(model, coefficients)
    from pytec3d.fem.forms import Forms
    forms = Forms(model, coefficients)
    b = 1.234
    a = project(forms, {"A": lambda p: np.array([0.0, 0.0, b * p[0]])})
    zero = model.layout.vector()
    laws.update((a, zero, zero))
    q = coefficients.quadrature
    soft = np.isin(model.attributes[q.element], [r.attribute for r in laws.selections[0].regions])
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
    nu = coefficients.value(model.regions[0].element_type, "nu", tuple(model.regions))
    assert nu.level == "point" and np.allclose(nu.points[soft], nu_s * np.eye(3))
    assert np.allclose(nu.points[~soft], NU0 * np.eye(3))


def test_newton_on_two_materials_in_series():
    """A_z = 0 at x = 0, 1 at x = 1, free elsewhere: slopes b1 (law, x < 0.5), b2 (air) with b1 + b2 = 2 and
    H(b1) = nu0 b2; the FE solution is piecewise linear, exact (the curve interpolated as the law does)."""
    model = _model(n=4)
    con = model.constraint("A_z")
    con.fix_boundary([4], 0.0)
    con.fix_boundary([2], 1.0)
    system = NonlinearSystem(model, newton_rel_tol=1e-12)
    system.solve()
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
