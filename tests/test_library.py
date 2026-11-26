"""The element library parser of the MFEM solver (pytec3d._library)."""

import pytest

from pytec3d import _library as L
from pytec3d.errors import LibraryError


def _type(**sections):
    d = {"geometry": "3D", "time_order": 1, "constants": {"mu0": "4 * pi * 1e-07"}, "parameters": {"mur[][]": {}},
         "expressions": {"nu[][]": "np.linalg.inv(mu0 * mur)"},
         "dof_fields": {"A": {"fec": "H1"}},
         "dof_kernels": {"K": [{"trial": "curl(A)", "coeff": "nu", "test": "curl(A)"}]}}
    d.update(sections)
    return L.Library.parse({"Elem0": d})["Elem0"]


def test_shipped_library():
    types = L.Library.element_types()
    assert L.Library.element_type(0) is types["Elem0"]
    a2d = types["Elem0"].dof_fields["A"]
    assert (a2d.fec, a2d.components) == ("H1", ("z",))
    assert types["Elem0"].dof_fields["V"].scalar and types["Elem0"].dof_fields["V"].fec == "scalar"
    assert types["Elem8"].dof_fields["A"].fec == "ND"
    assert (types["Elem7"].geometry, types["Elem7"].axisymmetric) == ("3D", True)
    assert types["Elem7"].dof_fields["A"].components == ("r", "phi", "z")
    assert (types["Elem1"].geometry, types["Elem1"].axisymmetric) == ("planar", True)
    assert types["Elem1"].dof_fields["A"].components == ("z",)
    # Elem2 has no C_t: its tangent is its secant damping
    assert types["Elem2"].form_kernels("C_t") == types["Elem2"].form_kernels("C")


def test_components(monkeypatch):
    assert _type().dof_fields["A"].components == ("x", "y", "z")
    monkeypatch.setattr(L.Library, "field_ranks", staticmethod(lambda: {"A": 1, "S": 2}))
    s = _type(geometry="planar", dof_fields={"A": {"fec": "H1", "components": ["z"]}, "S": {"fec": "L2"}})
    assert s.dof_fields["S"].components == ("xx", "xy", "yx", "yy")
    with pytest.raises(LibraryError, match="components"):
        _type(dof_fields={"A": {"fec": "H1", "components": ["xy"]}})
    assert _type(axisymmetric=True, dof_fields={"A": {"fec": "H1", "components": ["phi"]}}).dof_fields["A"] \
        .components == ("phi",)
    with pytest.raises(LibraryError, match="cylindrical"):
        _type(axisymmetric=True, dof_fields={"A": {"fec": "H1", "components": ["x"]}})
    with pytest.raises(LibraryError, match="old library format"):
        _type(geometry="cyclic")
    with pytest.raises(LibraryError, match="components are for H1"):
        _type(dof_fields={"A": {"fec": "ND", "components": ["z"]}})


def test_scalar_dofs(monkeypatch):
    """The flag "scalar": true: one unknown per instance, a scalar field without collection."""
    monkeypatch.setattr(L.Library, "field_ranks", staticmethod(lambda: {"A": 1, "VOLT": 0, "S": 2}))
    kernels = {"K": [{"trial": "curl(A)", "coeff": "nu", "test": "curl(A)"},
                     {"trial": "VOLT", "coeff": "1", "test": "VOLT"}]}
    t = _type(dof_fields={"A": {"fec": "H1"}, "VOLT": {"scalar": True}}, dof_kernels=kernels)
    assert t.dof_fields["VOLT"].scalar and not t.dof_fields["A"].scalar
    for spec, message in [({"fec": "global"}, "flag"), ({"scalar": True, "fec": "L2"}, "without fec"),
                          ({"scalar": 1}, "without fec"), ({"fec": "X"}, "or \"scalar\": true")]:
        with pytest.raises(LibraryError, match=message):
            _type(dof_fields={"A": {"fec": "H1"}, "VOLT": spec}, dof_kernels=kernels)
    with pytest.raises(LibraryError, match="scalar field of fields.json"):
        _type(dof_fields={"A": {"fec": "H1"}, "S": {"scalar": True}})


@pytest.mark.parametrize(("fields", "kernel", "message"), [
    ({"V": {"fec": "ND"}}, None, "vector fields only"),
    ({"A": {"fec": "ND"}}, {"trial": "grad(A)", "test": "A"}, "not defined on ND"),
    ({"A": {"fec": "H1"}}, {"trial": "curl(A)", "coeff": "mu0", "test": "A"}, None),
    ({"A": {"fec": "H1"}}, {"trial": "A", "coeff": "nu @ nu[0]", "test": "A"}, "of rank 1"),
    ({"A": {"fec": "H1"}}, {"trial": "A", "coeff": "lz * nu", "test": "A"}, "unknown symbol|lz"),
])
def test_kernel_validation(fields, kernel, message):
    sections = {"dof_fields": fields}
    if kernel is not None:
        sections["dof_kernels"] = {"K": [kernel]}
    else:
        sections["dof_kernels"] = {}
    if message is None:
        assert _type(**sections).kernels[0].coeff_rank == 0
        return
    with pytest.raises(LibraryError, match=message):
        _type(**sections)


def test_coefficient_domains():
    expressions = {"nu[][]": "np.linalg.inv(mu0 * mur)", "sigma[][]": {"value": "nu", "domain": ["SOLID_CONDUCTOR"]}}
    kernel = {"trial": "A", "coeff": "sigma", "test": "A", "domain": ["SOLID_CONDUCTOR", "NON_CONDUCTING"]}
    with pytest.raises(LibraryError, match=r"'sigma' is not defined in \['NON_CONDUCTING'\]"):
        _type(expressions=expressions, dof_kernels={"K": [kernel]})
    # a field absent from a domain restricts its kernels to the domains where it exists
    t = _type(expressions=expressions, dof_fields={"A": {"fec": "H1", "domain": ["SOLID_CONDUCTOR"]}},
              dof_kernels={"K": [kernel]})
    assert t.kernels[0].domains == {"SOLID_CONDUCTOR"}


def test_output_terms_of_absent_fields_vanish():
    t = _type(dof_fields={"A": {"fec": "H1"}, "V": {"fec": "H1", "domain": ["SOLID_CONDUCTOR"]}},
              output_fields={"E": {"value": "-dt(A) - grad(V)"}})
    assert [x.operand.field for x in t.output_fields["E"].terms["SOLID_CONDUCTOR"]] == ["A", "V"]
    assert [x.operand.field for x in t.output_fields["E"].terms["NON_CONDUCTING"]] == ["A"]
    with pytest.raises(LibraryError, match="rank"):
        _type(output_fields={"E": {"value": "nu * A"}})


def test_axisymmetric_expansion():
    """The axisymmetric types are their planar / 3D parents with the flag: the same kernels, expanded on the
    cylindrical frame (the A_z / r, A_r / r terms of the frame's derivatives)."""
    types = L.Library.element_types()
    planar, axisym = types["Elem0"], types["Elem1"]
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
    # 3D: the divergence of A_r e_r has its 1 / r value term
    parts = types["Elem7"].parts(L.Operand("A", "div"))
    assert [(p.quantity.component, p.quantity.quantity) for p in parts] == [("r", "g"), ("r", "s"), ("phi", "g"),
                                                                            ("z", "g")]
