"""The nonlinear laws: coefficients of a formulation replaced by functions of a solution field and of curves.

A law (:class:`NonlinearLaw`) replaces coefficients of the formulations that accept it (each formulation lists its
laws: ``AV(...).laws``): its secant S(x) and its tangent T(x) = d(S(x) x)/dx - NumPy expressions of the input field
x (an output field: B, H, E, Jt), of the law's other inputs, of its named expressions and of its curves
(``curve.value(x)``, ``curve.slope(x)``; ``I`` the identity, ``mu0``). A material gives the law and its curve tables
(pytec3d.materials: ``MagneticMaterial(bh=BHCurve(h, b))``; the model data's ``nonlinear_laws``, by the law's
:attr:`~NonlinearLaw.name`); _laws.py compiles and evaluates it.

The shipped laws, in :data:`LAWS` by name (their order: the index of a law in the model data):

* :data:`BH_CURVE` - the reluctivity nu(B) of the A formulations (curve H(B));
* :data:`BH_CURVE_H` - the permeability mu(H) of the scalar-potential formulations (curve B(H));
* :data:`POWER_LAW_E` - the conductivity sigma(E) of the 3D A-V formulations (curve J(E));
* :data:`POWER_LAW` - the resistivity rho(J) of T-PHI (curve E(J));
* :data:`POWER_LAW_B` - rho(J, B): E(J / jc(B)) with a critical current density curve jc(B);
* :data:`POWER_LAW_JB` - rho(J, B) from a table E(J, Bt).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

__all__ = ["BH_CURVE", "BH_CURVE_H", "LAWS", "POWER_LAW", "POWER_LAW_B", "POWER_LAW_E", "POWER_LAW_JB", "Curve",
           "NonlinearLaw", "Replacement"]


@dataclass(frozen=True)
class Curve:
    """A curve of a law: the keys of its arrays in the material's entry."""

    #: The key of its abscissa (``"B"``).
    x: str
    #: The key of its values (``"H"``).
    y: str
    #: The keys of the arguments of a table (a second axis), e.g. ``("Bt",)``.
    args: tuple[str, ...] = ()


@dataclass(frozen=True)
class Replacement:
    """What a law gives for a coefficient: its secant, and its tangent (None: the secant)."""

    secant: str
    tangent: str | None = None

    def text(self, kind: str) -> str:
        """The expression of a kind ("secant" or "tangent": the secant if there is no tangent)."""
        return (self.tangent if kind == "tangent" else None) or self.secant


@dataclass(frozen=True, eq=False)
class NonlinearLaw:
    """A nonlinear law (see the module documentation)."""

    #: Its name (a material's law ``type``).
    name: str
    #: The output field it reads.
    input: str
    #: Its main curve, written ``curve`` in the expressions.
    curve: Curve
    #: The coefficients it replaces, by name.
    coefficients: Mapping[str, Replacement]
    #: Its named expressions, in order (NumPy, of the inputs, the curves, the earlier expressions).
    expressions: Mapping[str, str] = field(default_factory=dict)
    #: The other output fields it reads.
    inputs: tuple[str, ...] = ()
    #: Its other curves, by name.
    curves: Mapping[str, Curve] = field(default_factory=dict)
    #: One line.
    description: str = ""

    def __post_init__(self) -> None:
        for name in ("coefficients", "expressions", "curves"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))

    @property
    def all_inputs(self) -> tuple[str, ...]:
        """The output fields it reads: its input, then the others."""
        return (self.input, *self.inputs)

    @property
    def all_curves(self) -> dict[str, Curve]:
        """Its curves by name, ``curve`` first."""
        return {"curve": self.curve, **self.curves}

    @property
    def tangents(self) -> dict[str, bool]:
        """The coefficients it replaces -> whether it gives their tangent."""
        return {c: r.tangent is not None for c, r in self.coefficients.items()}

    def __repr__(self) -> str:
        return f"NonlinearLaw({self.name!r})"


def _isotropic(scalar: str, norm: str, vector: str, eps: str) -> Replacement:
    """The secant ``s I`` and tangent ``s I + (slope - s) / |x|^2 x x^T`` of an isotropic law of a curve."""
    return Replacement(f"{scalar} * I",
                       f"{scalar} * I + ((curve.slope({norm}) - {scalar}) / ({norm} * {norm}) if {norm} > {eps} "
                       f"else 0) * np.outer({vector}, {vector})")


BH_CURVE = NonlinearLaw(
    "bh_curve", input="B", curve=Curve("B", "H"),
    expressions={"b": "np.linalg.norm(B)", "nu_s": "curve.value(b) / b if b > 1e-14 else curve.slope(0)"},
    coefficients={"nu": _isotropic("nu_s", "b", "B", "1e-14")},
    description="reluctivity nu(B) from a curve H(B)")

BH_CURVE_H = NonlinearLaw(
    "bh_curve_h", input="H", curve=Curve("H", "B"),
    expressions={"h": "np.linalg.norm(H)", "mu_s": "curve.value(h) / h if h > 1e-14 else curve.slope(0)"},
    coefficients={"mu": _isotropic("mu_s", "h", "H", "1e-14")},
    description="permeability mu(H) from a curve B(H)")

POWER_LAW_E = NonlinearLaw(
    "power_law_e", input="E", curve=Curve("E", "J"),
    expressions={"e": "np.linalg.norm(E)", "s": "curve.value(e) / e if e > 1e-100 else curve.slope(0)"},
    coefficients={"sigma": _isotropic("s", "e", "E", "1e-100")},
    description="conductivity sigma(E) from a curve J(E)")

POWER_LAW = NonlinearLaw(
    "power_law", input="Jt", curve=Curve("J", "E"),
    expressions={"j": "np.linalg.norm(Jt)", "r": "curve.value(j) / j if j > 1e-100 else curve.slope(0)"},
    coefficients={"rho": _isotropic("r", "j", "Jt", "1e-100")},
    description="resistivity rho(J) from a curve E(J)")

POWER_LAW_B = NonlinearLaw(
    "power_law_b", input="Jt", inputs=("H",), curve=Curve("J", "E"), curves={"jc": Curve("Bjc", "jc")},
    expressions={"j": "np.linalg.norm(Jt)", "s": "jc.value(mu0 * np.linalg.norm(H))", "u": "j / s",
                 "r": "curve.value(u) / j if j > 1e-100 else curve.slope(0) / s"},
    coefficients={"rho": Replacement(
        "r * I", "r * I + ((curve.slope(u) / s - r) / (j * j) if j > 1e-100 else 0) * np.outer(Jt, Jt)")},
    description="resistivity rho(J, B): a curve E(J / jc) and a critical current density curve jc(B)")

POWER_LAW_JB = NonlinearLaw(
    "power_law_jb", input="Jt", inputs=("H",), curve=Curve("J", "E", ("Bt",)),
    expressions={"j": "np.linalg.norm(Jt)", "bt": "mu0 * np.linalg.norm(H)",
                 "r": "curve.value(j, bt) / j if j > 1e-100 else curve.slope(0, bt)"},
    coefficients={"rho": Replacement(
        "r * I", "r * I + ((curve.slope(j, bt) - r) / (j * j) if j > 1e-100 else 0) * np.outer(Jt, Jt)")},
    description="resistivity rho(J, B) from a table E(J, Bt)")

#: The shipped laws, by name (the model data's law ``type``: a name, or an index in this order).
LAWS: Mapping[str, NonlinearLaw] = MappingProxyType(
    {law.name: law for law in (BH_CURVE, BH_CURVE_H, POWER_LAW_E, POWER_LAW, POWER_LAW_B, POWER_LAW_JB)})
