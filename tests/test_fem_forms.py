"""The kernels lowered to MFEM forms (pytec3d.fem.forms): assembled energies and couplings of fields the spaces
represent exactly, against their integrals by hand (unit cube / square; the conductor: x < 0.5)."""

import numpy as np
import pytest
from fem_models import cartesian_model, form_value, project, true_dot

from pytec3d.fem._mfem import MPI, mfem
from pytec3d.fem.forms import Forms
from pytec3d.fem.outputs import Outputs

pytest.importorskip("numba")

MU0 = 4e-7 * np.pi
MUR = np.diag([1.0, 2.0, 4.0])
SIGMA = 3.0e7
M_Z = 5.0e4


def _rotation_field(p):
    return np.array([-p[1], p[0], 0.0]) / 2.0   # curl = (0, 0, 1), div = 0


@pytest.mark.parametrize("element_type", [6, 8])   # A: H1 components, ND
def test_3d_magnetodynamics(element_type):
    data = {"materials": {"1": {"mur": MUR.tolist()},
                          "2": {"mur": MUR.tolist(), "rho": (np.eye(3) / SIGMA).tolist(), "M": [0.0, 0.0, M_Z]}}}
    model = cartesian_model(3, element_type, data=data)
    forms = Forms(model)
    xa = project(forms, {"A": _rotation_field})
    xv = project(forms, {"V": lambda p: p[0]})
    K, C = forms.matrix("K"), forms.matrix("C")
    # int curl A . nu . curl A = nu_zz (the div gauge of the H1 type sees div A = 0)
    assert np.isclose(form_value(K, xa, xa), 1.0 / (MU0 * MUR[2, 2]), rtol=1e-10)
    # int_conductor A . sigma grad V, V = x: sigma int -y / 2 = -sigma / 8 (K: test A; C: test grad V)
    assert np.isclose(form_value(K, xv, xa), -SIGMA / 8, rtol=1e-10)
    assert np.isclose(form_value(C, xa, xv), -SIGMA / 8, rtol=1e-10)
    # int_conductor sigma |A|^2 = sigma (1/24 + 1/6) / 4
    assert np.isclose(form_value(C, xa, xa), SIGMA * (1 / 24 + 1 / 6) / 4, rtol=1e-10)
    # F: int_conductor nu b_r . curl A = M_z / 2 (nu b_r = M)
    assert np.isclose(true_dot(forms.vector("F"), xa), M_Z / 2, rtol=1e-10)
    # the operator of the blocks and the merged matrix agree
    op = forms.operator("K")
    y = mfem.Vector(op.Height())
    op.Mult(xa, y)
    assert np.isclose(true_dot(xa, y), form_value(K, xa, xa), rtol=1e-12)
    if element_type == 6:
        # an isotropic conductivity couples no two components: those blocks of C are dropped, curl-curl ones are not
        ax, ay = (forms.layout.block(n).index for n in ("A_x", "A_y"))
        assert (ax, ax) in forms.bilinear["C"] and (ax, ay) not in forms.bilinear["C"]
        assert (ax, ay) in forms.bilinear["K"]


def test_2d_planar_out_of_plane_potential():
    lz = 3.0
    data = {"out_of_plane_length": lz,
            "materials": {"1": {"mur": MUR.tolist()},
                          "2": {"mur": MUR.tolist(), "rho": (np.eye(3) / SIGMA).tolist(), "M": [0.0, M_Z, 0.0]}}}
    forms = Forms(cartesian_model(2, 0, data=data))
    assert [b.name for b in forms.layout.blocks] == ["A_z"]
    xa = project(forms, {"A": lambda p: np.array([0.0, 0.0, p[0]])})   # curl(A_z e_z) = (0, -1, 0)
    assert np.isclose(form_value(forms.matrix("K"), xa, xa), lz / (MU0 * MUR[1, 1]), rtol=1e-10)
    assert np.isclose(form_value(forms.matrix("C"), xa, xa), lz * SIGMA / 24, rtol=1e-10)
    assert np.isclose(true_dot(forms.vector("F"), xa), -lz * M_Z / 2, rtol=1e-10)


def test_2d_planar_t_phi():
    lz, rho = 2.0, 1e-6
    data = {"out_of_plane_length": lz,
            "materials": {"1": {"mur": MUR.tolist()}, "2": {"mur": MUR.tolist(), "rho": (rho * np.eye(3)).tolist()}}}
    forms = Forms(cartesian_model(2, 4, data=data))
    xt = project(forms, {"T": _rotation_field})       # in-plane T, scalar curl 1
    xp = project(forms, {"PHI": lambda p: p[0]})
    K = forms.matrix("K")
    # int_conductor lz rho_zz (curl T)^2 = lz rho / 2
    assert np.isclose(form_value(K, xt, xt), lz * rho / 2, rtol=1e-10)
    # int grad PHI . (-lz mu) T = -lz mu_xx int_conductor -y / 2 = lz mu_xx / 8
    assert np.isclose(form_value(K, xt, xp), lz * MU0 * MUR[0, 0] / 8, rtol=1e-10)
    assert np.isclose(form_value(K, xp, xp), lz * MU0 * MUR[0, 0], rtol=1e-10)


@pytest.mark.parametrize("element_type", [6, 8])
def test_element_coordinate_systems_reach_the_integrators(element_type):
    """mur rotated about x by an angle varying inside the regions: element values on the quadrature points."""
    def rx(t):
        c, s = np.cos(t), np.sin(t)
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])

    data = {"materials": {"1": {"mur": MUR.tolist()}, "2": {"mur": MUR.tolist(), "rho": (np.eye(3) / SIGMA).tolist()}}}
    model = cartesian_model(3, element_type, data=data, rotations=lambda c: np.array([rx(np.pi * y) for y in c[:, 1]]))
    forms = Forms(model)
    assert forms.coefficients.value(model.regions[0].element_type, "nu", model.regions).level == "point"
    xa = project(forms, {"A": _rotation_field})
    theta = np.pi * (np.arange(2) + 0.5) / 2        # the two layers of element centres y = 0.25, 0.75
    nu = 1.0 / (MU0 * np.diag(MUR))
    expected = 0.5 * float(np.sum(nu[1] * np.sin(theta) ** 2 + nu[2] * np.cos(theta) ** 2))
    assert np.isclose(form_value(forms.matrix("K"), xa, xa), expected, rtol=1e-10)


@pytest.mark.parametrize("lz", [1.0, 0.25])   # the fraction of the revolution
def test_2d_axisymmetric_potential(lz):
    """u = r A_z (A_z = r: u = r^2, order 2): B = curl(u e_z) / r = (0, -2, 0) on the volume lz pi of the unit square
    turned about the y axis."""
    data = {"out_of_plane_length": lz, "materials": {"1": {"mur": MUR.tolist()},
                          "2": {"mur": MUR.tolist(), "rho": (np.eye(3) / SIGMA).tolist(), "M": [0.0, M_Z, 0.0]}}}
    forms = Forms(cartesian_model(2, 1, orders=(2, 2), data=data))
    xa = project(forms, {"A": lambda p: np.array([0.0, 0.0, p[0] ** 2])})
    # int nu_yy |B|^2 dV = nu_yy 4 pi
    assert np.isclose(form_value(forms.matrix("K"), xa, xa), lz * 4 * np.pi / (MU0 * MUR[1, 1]), rtol=1e-10)
    # int_conductor sigma A_z^2 dV = 2 pi sigma int_0^0.5 r^3 dr = pi sigma / 32
    assert np.isclose(form_value(forms.matrix("C"), xa, xa), lz * np.pi * SIGMA / 32, rtol=1e-10)
    # int_conductor nu b_r . B dV = M_y (-2) 2 pi int_0^0.5 r dr = -pi M_y / 2
    assert np.isclose(true_dot(forms.vector("F"), xa), -lz * np.pi * M_Z / 2, rtol=1e-10)


def test_2d_axisymmetric_t_phi():
    rho = 1e-6
    data = {"materials": {"1": {"mur": MUR.tolist()}, "2": {"mur": MUR.tolist(), "rho": (rho * np.eye(3)).tolist()}}}
    forms = Forms(cartesian_model(2, 5, data=data))
    xt = project(forms, {"T": _rotation_field})
    xp = project(forms, {"PHI": lambda p: p[0]})
    K = forms.matrix("K")
    # int_conductor rho (curl T)^2 2 pi r dA = pi rho / 4
    assert np.isclose(form_value(K, xt, xt), np.pi * rho / 4, rtol=1e-10)
    # int grad PHI . (-mu) T dV = 2 pi mu_xx int_conductor r y / 2 = pi mu_xx / 16
    assert np.isclose(form_value(K, xt, xp), np.pi * MU0 * MUR[0, 0] / 16, rtol=1e-10)
    assert np.isclose(form_value(K, xp, xp), np.pi * MU0 * MUR[0, 0], rtol=1e-10)


def test_merged_matrices_keep_every_block():
    """A form without kernels in some block row or column (C of A-V: no V trial) is still n x n; a weighted sum of
    forms is the sum of the weighted forms."""
    data = {"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0, "rho": 1e-7}}}
    forms = Forms(cartesian_model(3, 6, data=data))
    n = MPI.COMM_WORLD.allreduce(forms.layout.size)
    C = forms.matrix("C")
    assert C.GetGlobalNumRows() == C.GetGlobalNumCols() == n
    x = forms.layout.vector()
    x.Randomize(3)
    S = forms.combined({"K": 1.0, "C": 2.5})
    assert np.isclose(form_value(S, x, x), form_value(forms.matrix("K"), x, x) + 2.5 * form_value(C, x, x))


def test_tangent_aliases_and_targeted_updates(monkeypatch):
    """Elem0 defines K_t but no C_t: C_t is C (same forms, same matrices). Updating F re-evaluates the values of F only
    (point values here: mur, rho, M in element coordinate systems varying inside the regions)."""
    from pytec3d.fem import coefficients

    def rz(t):
        c, s = np.cos(t), np.sin(t)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    data = {"materials": {"1": {"mur": MUR.tolist(), "rho": 1e-7}, "2": {"mur": MUR.tolist(), "rho": 1e-7,
                                                                         "M": [1.0, 0.0, 0.0]}}}
    model = cartesian_model(2, 0, domains=("SOLID_CONDUCTOR",) * 2, data=data, n=4,
                            rotations=lambda c: np.array([rz(np.pi * y) for y in c[:, 1]]))
    forms = Forms(model)
    assert forms.alias == {"C_t": "C", "M_t": "M"} and not forms.bilinear["C_t"]
    assert forms.matrices("C_t") is forms.matrices("C") and forms.has("C_t")
    updated = []
    original = coefficients.Value.update

    def record(value):
        updated.append(value.text)
        original(value)

    monkeypatch.setattr(coefficients.Value, "update", record)
    forms.update(("F",))
    point_values = {v.text for v in forms.values["F"] if v.level == "point"}
    assert set(updated) == point_values and "lz * sigma" not in updated
    # (a rank count where no rank has varying systems inside a region: region values only, nothing to update)
    assert point_values == {"lz * nu_br"} or forms.coefficients.value(
        model.regions[0].element_type, "lz * sigma", model.regions).level == "region"


def _shift_x(p):
    return p + np.array([1.0, 0.0, 0.0])[: p.shape[1]]


def _cylindrical_field(alpha, beta, gamma):
    """A = alpha e_r + beta e_phi + gamma x e_z: curl A = (0, -gamma, beta / r), div A = alpha / r."""
    def field(p):
        r = np.hypot(p[0], p[1])
        return (alpha * np.array([p[0], p[1], 0.0]) + beta * np.array([-p[1], p[0], 0.0])) / r + [0, 0, gamma * p[0]]
    return field


def test_3d_cyclic_cylindrical_components():
    """Elem7 (A in cylindrical components) on the unit cube shifted to x in [1, 2]: A_r, A_phi constant and A_z = x
    are exact in the spaces; the position-dependent unit vectors bring the 1 / r terms of curl and div."""
    alpha, beta, gamma = 0.7, 1.3, 0.4
    mats = {"mur": MUR.tolist(), "M": [0.0, 0.0, M_Z]}
    model = cartesian_model(3, 7, orders=(2, 2), domains=("HARD_MAGNETIC",) * 2,
                            data={"materials": {"1": mats, "2": mats}}, vertices=_shift_x)
    forms = Forms(model)
    assert [b.name for b in forms.layout.blocks] == ["A_r", "A_phi", "A_z"]
    xa = project(forms, {"A": _cylindrical_field(alpha, beta, gamma)})
    t, w = np.polynomial.legendre.leggauss(40)
    x, y = np.meshgrid(1.5 + t / 2, 0.5 + t / 2, indexing="ij")
    ww = np.outer(w, w) / 4
    inv_r2 = float((ww / (x ** 2 + y ** 2)).sum())
    inv_r = float((ww / np.hypot(x, y)).sum())
    nu = 1.0 / (MU0 * np.diag(MUR))
    nu_gauge = np.cbrt(np.prod(nu))
    energy = nu[1] * gamma ** 2 + nu[2] * beta ** 2 * inv_r2 + nu_gauge * alpha ** 2 * inv_r2
    # MFEM's quadrature of the 1 / r^2 terms: 3e-6 (5e-8 at half the size)
    assert np.isclose(form_value(forms.matrix("K"), xa, xa), energy, rtol=1e-5)
    # F: int nu b_r . curl A = M_z beta int 1 / r (the linear form of a position-dependent operand)
    assert np.isclose(true_dot(forms.vector("F"), xa), M_Z * beta * inv_r, rtol=1e-5)
    # B at the quadrature points, exact
    outputs = Outputs(model.layout, forms.coefficients)
    zero = model.layout.vector()
    B = outputs.field(model.regions[0].element_type, "B", tuple(model.regions), (xa, zero, zero))
    p = outputs.quadrature.coordinates
    expected = np.stack([0.0 * p[:, 0], -gamma + 0.0 * p[:, 0], beta / np.hypot(p[:, 0], p[:, 1])], axis=1)
    assert np.allclose(B, expected, rtol=1e-10, atol=1e-12)
