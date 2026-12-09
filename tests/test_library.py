"""The element types (pytec3d._library) built from weak forms (pytec3d.weakform): the shipped formulations, the checks
of the builder, the axisymmetric expansion."""

import pytest

from pytec3d import _library as L
from pytec3d.errors import LibraryError
from pytec3d.formulations import AV, Formulation
from pytec3d.weakform import WeakForm, curl, grad


def _wf(geometry="3D", fields=None, kernels=None, axisymmetric=False):
    """A curl-curl formulation of A (H1 by default): fields {name: kwargs of WeakForm.field}, kernels (form, test,
    trial, coeff[, domains])."""
    wf = WeakForm("test", geometry=geometry, axisymmetric=axisymmetric)
    wf.constant("mu0", "4 * pi * 1e-07").parameter("mur", rank=2)
    wf.expression("nu", "np.linalg.inv(mu0 * mur)", rank=2)
    for name, options in (fields or {"A": {"fec": "H1"}}).items():
        wf.field(name, **options)
    for k in ([("K", curl("A"), curl("A"), "nu")] if kernels is None else kernels):
        wf.add(k[0], test=k[1], trial=k[2], coeff=k[3], domains=k[4] if len(k) > 4 else None)
    return wf


def test_shipped_library():
    types = L.Library.element_types()
    assert set(types) == {str(f) for f in Formulation.shipped()}
    assert L.Library.element_type(AV(dim=2)) is types["AV(dim=2)"]
    a2d = types["AV(dim=2)"].dof_fields["A"]
    assert (a2d.fec, a2d.components) == ("H1", ("z",))
    assert types["AV(dim=2)"].dof_fields["V"].scalar and types["AV(dim=2)"].dof_fields["V"].fec == "scalar"
    assert types["AV(dim=3)"].dof_fields["A"].fec == "ND"
    axisym = types["AV(dim=2, axisymmetric=True)"]
    assert (axisym.geometry, axisym.axisymmetric, axisym.dof_fields["A"].components) == ("planar", True, ("z",))
    # the 2D time-integrated A-V has no C_t: its tangent is its secant damping
    ti = types["AV(dim=2, time_integrated=True)"]
    assert ti.form_kernels("C_t") == ti.form_kernels("C")
    with pytest.raises(LibraryError, match="unknown formulation"):
        L.Library.element_type("Elem8")


def test_components():
    assert _wf().element_type().dof_fields["A"].components == ("x", "y", "z")
    s = _wf("planar", {"A": {"fec": "H1", "components": ["z"]}, "S": {"fec": "L2", "rank": 2}}).element_type()
    assert s.dof_fields["S"].components == ("xx", "xy", "yx", "yy")
    with pytest.raises(LibraryError, match="components"):
        _wf(fields={"A": {"fec": "H1", "components": ["xy"]}}).element_type()
    with pytest.raises(LibraryError, match="planar only"):
        _wf(axisymmetric=True).element_type()
    with pytest.raises(LibraryError, match="components are for H1"):
        _wf(fields={"A": {"fec": "ND", "components": ["z"]}}).element_type()


def test_scalar_dofs():
    """scalar=True: one unknown per instance, a scalar field without collection."""
    kernels = [("K", curl("A"), curl("A"), "nu"), ("K", "VOLT", "VOLT", "1")]
    t = _wf(fields={"A": {"fec": "H1"}, "VOLT": {"scalar": True, "rank": 0}}, kernels=kernels).element_type()
    assert t.dof_fields["VOLT"].scalar and not t.dof_fields["A"].scalar
    for spec, message in [({"scalar": True, "fec": "L2", "rank": 0}, "without fec"),
                          ({"fec": "X", "rank": 0}, "or scalar=True")]:
        with pytest.raises(LibraryError, match=message):
            _wf(fields={"A": {"fec": "H1"}, "VOLT": spec}, kernels=kernels).element_type()
    with pytest.raises(LibraryError, match="scalar physical field"):
        _wf(fields={"A": {"fec": "H1"}, "S": {"scalar": True, "rank": 2}}).element_type()
    with pytest.raises(LibraryError, match="give its rank"):
        _wf(fields={"A": {"fec": "H1"}, "NOPE": {"scalar": True}}).element_type()


@pytest.mark.parametrize(("fields", "kernel", "message"), [
    ({"V": {"fec": "ND"}}, None, "vector fields only"),
    ({"A": {"fec": "ND"}}, ("K", "A", grad("A"), "1"), "not defined on ND"),
    ({"A": {"fec": "H1"}}, ("K", "A", curl("A"), "mu0"), None),
    ({"A": {"fec": "H1"}}, ("K", "A", "A", "nu @ nu[0]"), "of rank 1"),
    ({"A": {"fec": "H1"}}, ("K", "A", "A", "lz * nu"), "unknown symbol|lz"),
])
def test_kernel_validation(fields, kernel, message):
    wf = _wf(fields=fields, kernels=[] if kernel is None else [kernel])
    if message is None:
        assert wf.element_type().kernels[0].coeff_rank == 0
        return
    with pytest.raises(LibraryError, match=message):
        wf.element_type()


def test_builder_errors():
    with pytest.raises(LibraryError, match="form"):
        _wf().add("Q", test="A", trial="A")
    with pytest.raises(LibraryError, match="trial"):
        _wf().add("K", test="A")
    with pytest.raises(LibraryError, match="operand"):
        _wf().add("K", test="curl(A)", trial="A")    # (an operator: curl("A"), not a string)
    with pytest.raises(LibraryError, match="unknown domain"):
        _wf().parameter("rho", domains=["NOPE"])
    wf = _wf()
    wf.expression("nu", "mur", rank=2)               # (redefined: replaces)
    assert wf.element_type().expressions["nu"].text == "mur"
    with pytest.raises(LibraryError, match="defined twice"):
        _wf().parameter("nu").element_type()


def test_coefficient_domains():
    def wf(**field):
        w = _wf(fields={"A": {"fec": "H1", **field}},
                kernels=[("K", "A", "A", "sigma", ["SOLID_CONDUCTOR", "NON_CONDUCTING"])])
        return w.expression("sigma", "nu", rank=2, domains=["SOLID_CONDUCTOR"])
    with pytest.raises(LibraryError, match=r"'sigma' is not defined in \['NON_CONDUCTING'\]"):
        wf().element_type()
    # a field absent from a domain restricts its kernels to the domains where it exists
    t = wf(domains=["SOLID_CONDUCTOR"]).element_type()
    assert t.kernels[0].domains == {"SOLID_CONDUCTOR"}


def test_output_terms_of_absent_fields_vanish():
    fields = {"A": {"fec": "H1"}, "V": {"fec": "H1", "domains": ["SOLID_CONDUCTOR"]}}
    t = _wf(fields=fields).output("E", "-dt(A) - grad(V)").element_type()
    assert [x.operand.field for x in t.output_fields["E"].terms["SOLID_CONDUCTOR"]] == ["A", "V"]
    assert [x.operand.field for x in t.output_fields["E"].terms["NON_CONDUCTING"]] == ["A"]
    assert t.output_fields["E"].terms["NON_CONDUCTING"][0].operand == L.Operand("A", "value", 1)
    with pytest.raises(LibraryError, match="rank"):
        _wf().output("E", "nu * A").element_type()


def test_laws_attach_to_formulations():
    from pytec3d.formulations.laws import BH_CURVE, BH_CURVE_H
    assert AV(dim=3).laws[0] is BH_CURVE and BH_CURVE_H not in AV(dim=3).laws
    wf = _wf().output("B", "curl(A)").law(BH_CURVE)
    with pytest.raises(LibraryError, match="tangent expression 'nu_t'"):
        wf.element_type()
    assert wf.expression("nu_t", "nu", rank=2).element_type().laws == (BH_CURVE,)
    with pytest.raises(LibraryError, match="none of"):
        _wf().output("H", "curl(A)").law(BH_CURVE_H).element_type()


def test_axisymmetric_expansion():
    """The axisymmetric types are their planar parents with the flag: the same kernels, expanded on the
    cylindrical frame (the A_z / r, A_r / r terms of the frame's derivatives)."""
    planar, axisym = AV(dim=2).element_type, AV(dim=2, axisymmetric=True).element_type
    assert [k.coeff for k in planar.kernels] == [k.coeff for k in axisym.kernels]
    assert "dl" in axisym.expressions and axisym.expressions["dl"].text == "lz * 2 * pi * r"
    # curl(A_z e_z): planar one gradient part; axisymmetric + the value part (curl(-e_phi) = -e_y / r)
    op = L.Operand("A", "curl")
    assert [(p.quantity.quantity, p.L) for p in planar.parts(op)] == [("g", "_ncross(np.array([0.0, 0.0, 1.0]))")]
    assert [p.quantity.quantity for p in axisym.parts(op)] == ["g", "s"]

    # the curl-curl kernel of A: 1 term planar, 4 axisymmetric (g g, g s, s g, s s)
    def curl_curl(t):
        return [(x.test.quantity, x.trial.quantity) for x in t.form_terms("K")
                if x.test.field == x.trial.field == "A"]
    assert curl_curl(planar) == [("g", "g")] and sorted(curl_curl(axisym)) == [("g", "g"), ("g", "s"), ("s", "g"),
                                                                               ("s", "s")]
