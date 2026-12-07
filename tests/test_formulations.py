"""Named formulations (pytec3d.formulations): their element types, validation, the systems built from them."""

import pytest

from pytec3d import _library
from pytec3d.errors import LibraryError
from pytec3d.formulations import AV, Formulation, ReducedPhi, TPhi


def test_every_formulation_names_a_library_type():
    types = _library.Library.element_types()
    assert set(Formulation.TYPES.values()) <= set(types)
    for formulation, name in Formulation.TYPES.items():
        etype = _library.Library.element_type(formulation)
        assert etype.name == name and Formulation.of(etype) == formulation and Formulation.of(name) == formulation
        assert etype.dimension == formulation.dim
        assert etype.axisymmetric == getattr(formulation, "axisymmetric", False)
    assert AV(dim=2, axisymmetric=True).element_type == "Elem1"
    assert Formulation.of(11) == AV(time_integrated=True)
    assert _library.Library.element_type(ReducedPhi()).time_order == 0
    assert {AV(), AV(dim=3)} == {AV()}   # (values: hashable, equal by their fields)


def test_formulation_errors():
    with pytest.raises(ValueError, match="2D"):
        AV(dim=3, axisymmetric=True)
    with pytest.raises(ValueError, match="dim"):
        TPhi(dim=1)
    with pytest.raises(ValueError, match="3D"):
        ReducedPhi(dim=2)
    with pytest.raises(LibraryError, match="no element type"):
        _ = Formulation().element_type   # (the base: no physics)
    with pytest.raises(LibraryError, match="no named formulation"):
        Formulation.of("Elem99")


def test_a_system_takes_a_formulation():
    pytest.importorskip("numba")
    from pytec3d.system import LinearSystem
    system = LinearSystem(TPhi(dim=2, axisymmetric=True), order=1, log_file=False)
    assert system.element_type.name == "Elem5" and system.formulation == TPhi(dim=2, axisymmetric=True)
    assert LinearSystem("Elem8", log_file=False).formulation == AV(dim=3)
    system.close()
