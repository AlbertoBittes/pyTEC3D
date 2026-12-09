"""The formulations (pytec3d.formulations): their element types, names, laws, validation, the systems built from
them."""

import pytest

from pytec3d import _library
from pytec3d.domains import Domain, Field
from pytec3d.formulations import AV, LAWS, Formulation, ReducedPhi, TPhi


def test_every_shipped_formulation_builds():
    names = set()
    for formulation in Formulation.shipped():
        etype = _library.Library.element_type(formulation)
        assert etype is formulation.element_type   # (built once)
        assert etype.name == str(formulation) and Formulation.of(etype) == formulation
        assert etype.dimension == formulation.dim
        assert etype.axisymmetric == getattr(formulation, "axisymmetric", False)
        assert set(formulation.laws) <= set(LAWS.values()) and formulation.laws
        names.add(etype.name)
    assert len(names) == 10
    assert str(AV(dim=2, axisymmetric=True)) == "AV(dim=2, axisymmetric=True)" and str(ReducedPhi()) == "ReducedPhi()"
    assert _library.Library.element_type(ReducedPhi()).time_order == 0
    assert {AV(), AV(dim=3)} == {AV()}   # (values: hashable, equal by their fields)


def test_weak_form_is_a_copy():
    wf = AV(dim=3).weak_form()
    wf.add("K", test="A", trial="A", coeff="1e-9", domains=[Domain.NON_CONDUCTING])
    assert len(wf.element_type().terms) > len(AV(dim=3).element_type.terms)
    assert wf.element_type().formulation is None


def test_vocabulary():
    assert Domain.of(1) is Domain.SOFT_MAGNETIC and Domain.of("CUT_LAYER") is Domain.CUT_LAYER
    assert Domain.SOLID_CONDUCTOR == "SOLID_CONDUCTOR"
    assert Field.of("Jt").rank == 1 and Field.PHI.rank == 0
    with pytest.raises(ValueError, match="unknown domain"):
        Domain.of("NOPE")
    with pytest.raises(ValueError, match="index"):
        Domain.of(99)


def test_formulation_errors():
    with pytest.raises(ValueError, match="2D"):
        AV(dim=3, axisymmetric=True)
    with pytest.raises(ValueError, match="dim"):
        TPhi(dim=1)
    with pytest.raises(ValueError, match="3D"):
        ReducedPhi(dim=2)
    with pytest.raises(NotImplementedError):
        _ = Formulation().element_type   # (the base: no physics)


def test_a_system_takes_a_formulation():
    pytest.importorskip("numba")
    from pytec3d.system import LinearSystem
    system = LinearSystem(TPhi(dim=2, axisymmetric=True), order=1, log_file=False)
    assert system.element_type.name == "TPhi(dim=2, axisymmetric=True)"
    assert system.formulation == TPhi(dim=2, axisymmetric=True)
    assert LinearSystem(AV(dim=3), log_file=False).formulation == AV(dim=3)
    system.close()
