"""The kernels lowered to MFEM forms (pytec3d._forms): assembled energies and couplings of fields the spaces
represent exactly, against their integrals by hand (unit cube / square; the conductor: x < 0.5)."""

import numpy as np
import pytest
from fem_models import cartesian_model, form_value, project, true_dot

from pytec3d._forms import Forms
from pytec3d._mfem import MPI, mfem
from pytec3d._outputs import Outputs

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
    # F: int_conductor nu b_r . curl A = M_z / (2 mur_zz) (b_r = mu0 M: nu b_r = M / mur)
    assert np.isclose(true_dot(forms.vector("F"), xa), M_Z / (2 * MUR[2, 2]), rtol=1e-10)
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
    data = {"materials": {"1": {"mur": MUR.tolist()},
                          "2": {"mur": MUR.tolist(), "rho": (np.eye(3) / SIGMA).tolist(), "M": [0.0, M_Z, 0.0]}}}
    forms = Forms(cartesian_model(2, 0, data=data, lz=lz))
    assert [b.name for b in forms.layout.blocks] == ["A_z"]
    xa = project(forms, {"A": lambda p: np.array([0.0, 0.0, p[0]])})   # curl(A_z e_z) = (0, -1, 0)
    assert np.isclose(form_value(forms.matrix("K"), xa, xa), lz / (MU0 * MUR[1, 1]), rtol=1e-10)
    assert np.isclose(form_value(forms.matrix("C"), xa, xa), lz * SIGMA / 24, rtol=1e-10)
    assert np.isclose(true_dot(forms.vector("F"), xa), -lz * M_Z / (2 * MUR[1, 1]), rtol=1e-10)


def test_2d_planar_t_phi():
    lz, rho = 2.0, 1e-6
    data = {"materials": {"1": {"mur": MUR.tolist()}, "2": {"mur": MUR.tolist(), "rho": (rho * np.eye(3)).tolist()}}}
    forms = Forms(cartesian_model(2, 4, data=data, lz=lz))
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
    """mur in a cylindrical frame about the x axis (through y = z = -1): one rotation per element, at its centre;
    curl A = e_z: the K energy is the sum over the elements of their volume times the rotated nu_zz."""
    from pytec3d.coordinate_system import CoordinateSystem
    frame = {"type": "x_axis_cylindrical", "origin": [0.0, -1.0, -1.0]}
    data = {"materials": {"1": {"mur": MUR.tolist()}, "2": {"mur": MUR.tolist(), "rho": (np.eye(3) / SIGMA).tolist()}}}
    model = cartesian_model(3, element_type, data=data, frame=frame)
    forms = Forms(model)
    assert forms.coefficients.value(model.element_type, "nu", model._regions).level == "point"
    xa = project(forms, {"A": _rotation_field})
    centres = np.array([[x, y, z] for x in (0.25, 0.75) for y in (0.25, 0.75) for z in (0.25, 0.75)])
    R = CoordinateSystem.from_dict(frame).local_to_global_matrices(centres)
    nu = 1.0 / (MU0 * np.diag(MUR))
    expected = float(np.sum(np.einsum("ek,k,ek->e", R[:, 2, :], nu, R[:, 2, :]))) / 8   # 8 cells of volume 1/8
    assert np.isclose(form_value(forms.matrix("K"), xa, xa), expected, rtol=1e-10)


@pytest.mark.parametrize("lz", [1.0, 0.25])   # the fraction of the revolution
def test_2d_axisymmetric_potential(lz):
    """A_z = r (z = -phi: A_phi = -r): B_axis = -dA_z/dr - A_z / r = -2, B = (0, -2, 0) on the volume lz pi of the
    unit square turned about the y axis (the A_z / r terms of the expanded curl)."""
    data = {"materials": {"1": {"mur": MUR.tolist()},
                          "2": {"mur": MUR.tolist(), "rho": (np.eye(3) / SIGMA).tolist(), "M": [0.0, M_Z, 0.0]}}}
    forms = Forms(cartesian_model(2, 1, order=2, data=data, lz=lz))
    xa = project(forms, {"A": lambda p: np.array([0.0, 0.0, p[0]])})
    # int nu_yy |B|^2 dV = nu_yy 4 pi
    assert np.isclose(form_value(forms.matrix("K"), xa, xa), lz * 4 * np.pi / (MU0 * MUR[1, 1]), rtol=1e-10)
    # int_conductor sigma A_z^2 dV = 2 pi sigma int_0^0.5 r^3 dr = pi sigma / 32
    assert np.isclose(form_value(forms.matrix("C"), xa, xa), lz * np.pi * SIGMA / 32, rtol=1e-10)
    # int_conductor nu b_r . B dV = M_y / mur_yy (-2) 2 pi int_0^0.5 r dr = -pi M_y / (2 mur_yy)
    assert np.isclose(true_dot(forms.vector("F"), xa), -lz * np.pi * M_Z / (2 * MUR[1, 1]), rtol=1e-10)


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
    """Elem0 defines K_t but no C_t: C_t is C (same forms, same matrices). Updating F re-evaluates only the dynamic
    values of F (element loads, laws): the point values of the materials (here mur, rho, M in a cylindrical frame,
    rotated per element) are evaluated once, when they are built."""
    from pytec3d import _coefficients

    data = {"materials": {"1": {"mur": MUR.tolist(), "rho": 1e-7}, "2": {"mur": MUR.tolist(), "rho": 1e-7,
                                                                         "M": [1.0, 0.0, 0.0]}}}
    model = cartesian_model(2, 0, domains=("SOLID_CONDUCTOR",) * 2, data=data, n=4,
                            frame={"type": "z_axis_cylindrical", "origin": [-1.0, -1.0, 0.0]})
    forms = Forms(model)
    assert forms.alias == {"C_t": "C", "M_t": "M"} and not forms.bilinear["C_t"]
    assert forms.matrices("C_t") is forms.matrices("C") and forms.has("C_t")
    updated = []
    original = _coefficients.Value.update

    def record(value):
        updated.append(value.text)
        original(value)

    monkeypatch.setattr(_coefficients.Value, "update", record)
    forms.update(("F",))
    point_values = {v.text for v in forms.values["F"] if v.level == "point"}
    assert updated == [] and not any(v.dynamic for v in forms.values["F"])
    # the point values of F: the remanence term (M in the cylindrical frame)
    assert point_values and all("nu_br" in t for t in point_values)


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
    model = cartesian_model(3, 7, order=2, domains=("HARD_MAGNETIC",) * 2,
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
    # F: int nu b_r . curl A = M_z / mur_zz beta int 1 / r (the linear form of a position-dependent operand)
    assert np.isclose(true_dot(forms.vector("F"), xa), M_Z / MUR[2, 2] * beta * inv_r, rtol=1e-5)
    # B at the quadrature points, exact
    outputs = Outputs(model._layout, forms.coefficients)
    zero = model._layout.vector()
    B = outputs.field(model.element_type, "B", tuple(model._regions), (xa, zero, zero))
    p = outputs.quadrature.coordinates
    expected = np.stack([0.0 * p[:, 0], -gamma + 0.0 * p[:, 0], beta / np.hypot(p[:, 0], p[:, 1])], axis=1)
    assert np.allclose(B, expected, rtol=1e-10, atol=1e-12)


def test_3d_axisymmetric_about_another_axis():
    """The cyclic problem above with the coordinates relabelled (X, Y, Z) = (y, z, x), a rotation: the axis is y
    (YAxisCylindricalCoordinateSystem). The same energy, right-hand side and rotated B."""
    from pytec3d.coordinate_system import YAxisCylindricalCoordinateSystem
    Q = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])   # new = Q old
    alpha, beta, gamma = 0.7, 1.3, 0.4
    mats = {"mur": (Q @ MUR @ Q.T).tolist(), "M": (Q @ [0.0, 0.0, M_Z]).tolist()}
    field = _cylindrical_field(alpha, beta, gamma)
    model = cartesian_model(3, 7, order=2, domains=("HARD_MAGNETIC",) * 2, data={"materials": {"1": mats, "2": mats}},
                            vertices=lambda x: _shift_x(x) @ Q.T, axis=YAxisCylindricalCoordinateSystem())
    forms = Forms(model)
    xa = project(forms, {"A": lambda p: Q @ field(Q.T @ p)})
    reference = Forms(cartesian_model(3, 7, order=2, domains=("HARD_MAGNETIC",) * 2,
                                      data={"materials": {"1": {"mur": MUR.tolist(), "M": [0.0, 0.0, M_Z]},
                                                          "2": {"mur": MUR.tolist(), "M": [0.0, 0.0, M_Z]}}},
                                      vertices=_shift_x))
    xr = project(reference, {"A": field})
    assert np.isclose(form_value(forms.matrix("K"), xa, xa), form_value(reference.matrix("K"), xr, xr), rtol=1e-10)
    assert np.isclose(true_dot(forms.vector("F"), xa), true_dot(reference.vector("F"), xr), rtol=1e-10)
    outputs = Outputs(model._layout, forms.coefficients)
    zero = model._layout.vector()
    B = outputs.field(model.element_type, "B", tuple(model._regions), (xa, zero, zero))
    p = Q.T @ outputs.quadrature.coordinates.T          # the old coordinates of the points
    expected = Q @ np.stack([0.0 * p[0], -gamma + 0.0 * p[0], beta / np.hypot(p[0], p[1])])
    assert np.allclose(B, expected.T, rtol=1e-10, atol=1e-12)


#: Two quadrilaterals ([0, 2] x [0, 1]) and a triangle on top ((0, 1), (1, 1), (0.5, 2)); material 5: a quadrilateral
#: and the triangle.
MIXED_MESH = """MFEM mesh v1.0

dimension
2

elements
3
3 3 0 1 4 3
5 3 1 2 5 4
5 2 3 4 6

boundary
0

vertices
7
2
0 0
1 0
2 0
0 1
1 1
2 1
0.5 2
"""


def test_material_of_mixed_geometries():
    """One material of quadrilaterals and a triangle, one integrator (the rule of each element's geometry) with point
    coefficients (axisymmetric: r): A_z = r gives B = (0, -2), K energy 4 nu_yy 2 pi int r dA = 18 pi nu_yy."""
    import io

    from pytec3d.model import Model
    serial = mfem.Mesh(io.StringIO(MIXED_MESH), 1, 0, True)
    model = Model(serial, {"materials": {"3": {"mur": MUR.tolist()}, "5": {"mur": MUR.tolist()}}})
    model._load(1, 2, 1.0)
    forms = Forms(model)
    xa = project(forms, {"A": lambda p: np.array([0.0, 0.0, p[0]])})
    assert np.isclose(form_value(forms.matrix("K"), xa, xa), 18 * np.pi / (MU0 * MUR[1, 1]), rtol=1e-10)


def test_checked_coefficients_refuse_another_rule():
    """A plain integrator (MFEM's default rule: of order 7 for an order-3 space, the quadrature's is 3) with a
    coefficient of the quadrature: an error, not wrong values; wrapped, it assembles."""
    from pytec3d._native import Native
    from pytec3d.errors import SolveError
    model = cartesian_model(2, 0, domains=("NON_CONDUCTING",) * 2, data={"materials": {"1": {"mur": 1.0},
                                                                                      "2": {"mur": 1.0}}})
    q = Forms(model).coefficients.quadrature
    qf = mfem.QuadratureFunction(q.space, 1)
    qf.Assign(1.0)
    coeff = Native.checked(qf)
    fec = mfem.H1_FECollection(3, 2)
    fes = mfem.ParFiniteElementSpace(model.mesh, fec)
    form = mfem.ParBilinearForm(fes)
    integ = mfem.MassIntegrator(coeff)
    form.AddDomainIntegrator(integ)
    with pytest.raises(SolveError, match="off its quadrature points"), Native.assembling():
        form.Assemble()
    good = mfem.ParBilinearForm(fes)
    inner = mfem.MassIntegrator(coeff)
    good.AddDomainIntegrator(Native.geometry_rule(inner, q.order))
    with Native.assembling():
        good.Assemble()
