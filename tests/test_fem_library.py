"""The element library parser of the MFEM solver (pytec3d.fem.library)."""

import pytest

from pytec3d.fem import library as L


def _type(**sections):
    d = {"geometry": "3D", "time_order": 1, "constants": {"mu0": "4 * pi * 1e-07"}, "parameters": {"mur[][]": {}},
         "expressions": {"nu[][]": "np.linalg.inv(mu0 * mur)"},
         "dof_fields": {"A": {"fec": "H1"}},
         "dof_kernels": {"K": [{"trial": "curl(A)", "coeff": "nu", "test": "curl(A)"}]}}
    d.update(sections)
    return L.parse({"Elem0": d})["Elem0"]


def test_shipped_library():
    types = L.element_types()
    assert L.element_type(0) is types["Elem0"]
    a2d = types["Elem0"].dof_fields["A"]
    assert (a2d.fec, a2d.components) == ("H1", ("z",))
    assert types["Elem0"].dof_fields["V"].fec == "global"
    assert types["Elem8"].dof_fields["A"].fec == "ND"
    assert types["Elem7"].geometry == "cyclic" and types["Elem7"].dof_fields["A"].components == ("r", "phi", "z")
    assert types["Elem1"].geometry == "axisymmetric" and types["Elem1"].dof_fields["A"].components == ("z",)
    # Elem2 has no C_t: its tangent is its secant damping
    assert types["Elem2"].form_kernels("C_t") == types["Elem2"].form_kernels("C")


def test_components(monkeypatch):
    assert _type().dof_fields["A"].components == ("x", "y", "z")
    monkeypatch.setattr(L, "field_ranks", lambda: {"A": 1, "S": 2})
    s = _type(geometry="planar", dof_fields={"A": {"fec": "H1", "components": ["z"]}, "S": {"fec": "L2"}})
    assert s.dof_fields["S"].components == ("xx", "xy", "yx", "yy")
    with pytest.raises(L.LibraryError, match="components"):
        _type(dof_fields={"A": {"fec": "H1", "components": ["xy"]}})
    assert _type(geometry="cyclic", dof_fields={"A": {"fec": "H1", "components": ["phi"]}}).dof_fields["A"].components \
        == ("phi",)
    with pytest.raises(L.LibraryError, match="cylindrical"):
        _type(geometry="cyclic", dof_fields={"A": {"fec": "H1", "components": ["x"]}})
    with pytest.raises(L.LibraryError, match="components are for H1"):
        _type(dof_fields={"A": {"fec": "ND", "components": ["z"]}})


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
    with pytest.raises(L.LibraryError, match=message):
        _type(**sections)


def test_coefficient_domains():
    expressions = {"nu[][]": "np.linalg.inv(mu0 * mur)", "sigma[][]": {"value": "nu", "domain": ["SOLID_CONDUCTOR"]}}
    kernel = {"trial": "A", "coeff": "sigma", "test": "A", "domain": ["SOLID_CONDUCTOR", "NON_CONDUCTING"]}
    with pytest.raises(L.LibraryError, match=r"'sigma' is not defined in \['NON_CONDUCTING'\]"):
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
    with pytest.raises(L.LibraryError, match="rank"):
        _type(output_fields={"E": {"value": "nu * A"}})
