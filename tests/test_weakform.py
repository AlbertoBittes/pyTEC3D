"""Formulations written in Python (pytec3d.weakform): a library type rebuilt term by term, a new formulation solved,
a library type changed; serial and parallel."""

import numpy as np
import pytest
from fem_models import cartesian_model

from pytec3d import _library
from pytec3d.errors import LibraryError
from pytec3d.materials import Material
from pytec3d.system import LinearSystem
from pytec3d.transient import Static
from pytec3d.weakform import WeakForm, curl, grad


def _elem13() -> WeakForm:
    """Elem13 (3D magnetostatics: reduced PHI, edge Hs) written in Python."""
    wf = WeakForm("ReducedPhiPy", geometry="3D", time_order=0,
                  domains=["NON_CONDUCTING", "SOFT_MAGNETIC", "HARD_MAGNETIC", "STRANDED_CONDUCTOR"],
                  description="3D magnetostatics: nodal (H1) reduced scalar potential PHI, edge (ND) source field Hs "
                              "of the stranded conductors")
    wf.constant("mu0", "4 * pi * 1e-07")
    wf.parameter("mur", rank=2)
    wf.parameter("M", rank=1, domains=["HARD_MAGNETIC"], default=[0, 0, 0])
    wf.load("Js", domains=["STRANDED_CONDUCTOR"])
    wf.expression("mu", "mu0 * mur", rank=2).expression("mu_t", "mu", rank=2)
    wf.expression("b_m", "mu0 * M", rank=1, domains=["HARD_MAGNETIC"])
    wf.flux("B_in", "PHI", 1, "magnetic flux density entering through the boundary (T): mu (grad PHI - Hs) . n = "
                              "-B . n")
    phi, hs = wf.field("PHI", "H1"), wf.field("Hs", "ND")
    for form, mu in (("K", "mu"), ("K_t", "mu_t")):
        wf.add(form, test=curl(hs), trial=curl(hs))
        wf.add(form, test=grad(phi), trial=hs, coeff=f"-{mu}")
        wf.add(form, test=grad(phi), trial=grad(phi), coeff=mu)
    wf.add("F", test=curl(hs), coeff="Js", domains=["STRANDED_CONDUCTOR"])
    wf.add("F", test=grad(phi), coeff="b_m", domains=["HARD_MAGNETIC"])
    wf.output("B", "mu @ (Hs - grad(PHI))", HARD_MAGNETIC="mu @ (Hs - grad(PHI)) + b_m")
    wf.output("H", "Hs - grad(PHI)").output("Jt", "curl(Hs)")
    return wf


def _canonical(d):
    """A definition with the kernels' keys in one order (the JSON writes trial, coeff, test)."""
    import json
    return json.loads(json.dumps(d, sort_keys=True))


def test_a_library_type_rebuilt_in_python():
    wf = _elem13()
    library = _library.Parser.resolve(_library.Library.json("element_types.json")["element_types"])["Elem13"]
    assert _canonical(wf.definition()) == _canonical(library)
    etype = wf.element_type()
    reference = _library.Library.element_type(13)
    assert etype.name == "ReducedPhiPy" and len(etype.terms) == len(reference.terms)
    assert set(etype.output_fields) == set(reference.output_fields)


def test_a_new_formulation_solves():
    """Electrostatics in V (H1): V = 1 on x = 0, 0 on x = 1 of the unit cube - E = -grad V = (1, 0, 0) everywhere,
    and the field energy 1/2 eps E^2 (the capacitance of the cube)."""
    pytest.importorskip("numba")
    es = WeakForm("Electrostatics", geometry="3D", time_order=0, domains=["NON_CONDUCTING"])
    es.constant("eps0", "8.854e-12").parameter("eps_r", default=1.0).expression("eps", "eps0 * eps_r")
    V = es.field("V", "H1")
    es.add("K", test=grad(V), trial=grad(V), coeff="eps")
    es.output("E", "-grad(V)")
    model = cartesian_model(3, domains=("NON_CONDUCTING",), n=3)
    model.set_materials(np.ones(len(model.elements), dtype=int))
    model.assign({1: Material()})
    system = LinearSystem(es.element_type(), order=2, log_file=False)
    system.load_model(model)
    system.fix("V", 1.0, on=5)    # (x = 0)
    system.fix("V", 0.0, on=3)    # (x = 1)
    system.step(1.0, Static())
    assert np.allclose(system.average("E"), [1.0, 0.0, 0.0], atol=1e-10)
    assert np.allclose(system.probe("E", np.array([[0.3, 0.6, 0.2]]))[0], [1.0, 0.0, 0.0], atol=1e-10)
    assert system.formulation is None and system.element_type.name == "Electrostatics"
    system.close()


def test_changing_a_library_type():
    wf = WeakForm.from_library("Elem8", name="AVExtra")
    before = len(wf.element_type().terms)
    wf.add("K", test="A", trial="A", coeff="1e-9", domains=["NON_CONDUCTING"])   # (a small mass term in the air)
    assert len(wf.element_type().terms) > before
    assert len(_library.Library.element_type(8).terms) == before                  # (the library's type unchanged)
    with pytest.raises(LibraryError, match="form"):
        wf.add("Q", test="A", trial="A")
    with pytest.raises(LibraryError, match="trial"):
        wf.add("K", test="A")
    with pytest.raises(LibraryError, match="name of its own"):
        WeakForm("Elem99")
    wf.add("K", test="A", trial="A", coeff="undefined_symbol")
    with pytest.raises(LibraryError):
        wf.element_type()
