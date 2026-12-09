"""The kernels lowered to MFEM forms (pytec3d._forms): assembled energies and couplings of fields the spaces
represent exactly, against their integrals by hand (unit cube / square; the conductor: x < 0.5)."""

import numpy as np
import pytest
from fem_models import cartesian_model, form_value, h1_vector_potential, project, true_dot

from pytec3d._forms import Forms
from pytec3d._mfem import MPI, mfem
from pytec3d.formulations import AV, TPhi

pytest.importorskip("numba")

MU0 = 4e-7 * np.pi
MUR = np.diag([1.0, 2.0, 4.0])
SIGMA = 3.0e7
M_Z = 5.0e4


def _rotation_field(p):
    return np.array([-p[1], p[0], 0.0]) / 2.0   # curl = (0, 0, 1), div = 0


@pytest.mark.parametrize("element_type", ["H1", AV(dim=3)])   # A: H1 components, ND
def test_3d_magnetodynamics(element_type):
    element_type = h1_vector_potential() if element_type == "H1" else element_type
    data = {"materials": {"1": {"mur": MUR.tolist()},
                          "2": {"mur": MUR.tolist(), "rho": (np.eye(3) / SIGMA).tolist(), "M": [0.0, 0.0, M_Z]}}}
    model = cartesian_model(3, element_type, data=data)
    forms = Forms(model)
    xa = project(forms, {"A": _rotation_field})
    xv = project(forms, {"V": lambda p: p[0]})
    K, C = forms.matrix("K"), forms.matrix("C")
    # int curl A . nu . curl A = nu_zz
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
    if model.element_type.name == "AV-H1":
        # an isotropic conductivity couples no two components: those blocks of C are dropped, curl-curl ones are not
        ax, ay = (forms.layout.block(n).index for n in ("A_x", "A_y"))
        assert (ax, ax) in forms.bilinear["C"] and (ax, ay) not in forms.bilinear["C"]
        assert (ax, ay) in forms.bilinear["K"]


def test_2d_planar_out_of_plane_potential():
    lz = 3.0
    data = {"materials": {"1": {"mur": MUR.tolist()},
                          "2": {"mur": MUR.tolist(), "rho": (np.eye(3) / SIGMA).tolist(), "M": [0.0, M_Z, 0.0]}}}
    forms = Forms(cartesian_model(2, AV(dim=2), data=data, lz=lz))
    assert [b.name for b in forms.layout.blocks] == ["A_z"]
    xa = project(forms, {"A": lambda p: np.array([0.0, 0.0, p[0]])})   # curl(A_z e_z) = (0, -1, 0)
    assert np.isclose(form_value(forms.matrix("K"), xa, xa), lz / (MU0 * MUR[1, 1]), rtol=1e-10)
    assert np.isclose(form_value(forms.matrix("C"), xa, xa), lz * SIGMA / 24, rtol=1e-10)
    assert np.isclose(true_dot(forms.vector("F"), xa), -lz * M_Z / (2 * MUR[1, 1]), rtol=1e-10)


def test_2d_planar_t_phi():
    lz, rho = 2.0, 1e-6
    data = {"materials": {"1": {"mur": MUR.tolist()}, "2": {"mur": MUR.tolist(), "rho": (rho * np.eye(3)).tolist()}}}
    forms = Forms(cartesian_model(2, TPhi(dim=2), data=data, lz=lz))
    xt = project(forms, {"T": _rotation_field})       # in-plane T, scalar curl 1
    xp = project(forms, {"PHI": lambda p: p[0]})
    K = forms.matrix("K")
    # int_conductor lz rho_zz (curl T)^2 = lz rho / 2
    assert np.isclose(form_value(K, xt, xt), lz * rho / 2, rtol=1e-10)
    # int grad PHI . (-lz mu) T = -lz mu_xx int_conductor -y / 2 = lz mu_xx / 8
    assert np.isclose(form_value(K, xt, xp), lz * MU0 * MUR[0, 0] / 8, rtol=1e-10)
    assert np.isclose(form_value(K, xp, xp), lz * MU0 * MUR[0, 0], rtol=1e-10)


@pytest.mark.parametrize("element_type", ["H1", AV(dim=3)])
def test_element_coordinate_systems_reach_the_integrators(element_type):
    element_type = h1_vector_potential() if element_type == "H1" else element_type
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
    forms = Forms(cartesian_model(2, AV(dim=2, axisymmetric=True), order=2, data=data, lz=lz))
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
    forms = Forms(cartesian_model(2, TPhi(dim=2, axisymmetric=True), data=data))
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
    forms = Forms(cartesian_model(3, AV(dim=3), data=data))
    n = MPI.COMM_WORLD.allreduce(forms.layout.size)
    C = forms.matrix("C")
    assert C.GetGlobalNumRows() == C.GetGlobalNumCols() == n
    x = forms.layout.vector()
    x.Randomize(3)
    S = forms.combined({"K": 1.0, "C": 2.5})
    assert np.isclose(form_value(S, x, x), form_value(forms.matrix("K"), x, x) + 2.5 * form_value(C, x, x))


def test_tangent_aliases_and_targeted_updates(monkeypatch):
    """AV(dim=2) defines K_t but no C_t: C_t is C (same forms, same matrices). Updating F re-evaluates only the dynamic
    values of F (element loads, laws): the point values of the materials (here mur, rho, M in a cylindrical frame,
    rotated per element) are evaluated once, when they are built."""
    from pytec3d import _coefficients

    data = {"materials": {"1": {"mur": MUR.tolist(), "rho": 1e-7}, "2": {"mur": MUR.tolist(), "rho": 1e-7,
                                                                         "M": [1.0, 0.0, 0.0]}}}
    model = cartesian_model(2, AV(dim=2), domains=("SOLID_CONDUCTOR",) * 2, data=data, n=4,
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
    model._load(AV(dim=2, axisymmetric=True), 2, 1.0)
    forms = Forms(model)
    xa = project(forms, {"A": lambda p: np.array([0.0, 0.0, p[0]])})
    assert np.isclose(form_value(forms.matrix("K"), xa, xa), 18 * np.pi / (MU0 * MUR[1, 1]), rtol=1e-10)


def test_checked_coefficients_refuse_another_rule():
    """A plain integrator (MFEM's default rule: of order 7 for an order-3 space, the quadrature's is 3) with a
    coefficient of the quadrature: an error, not wrong values; wrapped, it assembles."""
    from pytec3d._native import Native
    from pytec3d.errors import SolveError
    model = cartesian_model(2, AV(dim=2), domains=("NON_CONDUCTING",) * 2, data={"materials": {"1": {"mur": 1.0},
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
