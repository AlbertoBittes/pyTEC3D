"""Formulations written in Python: the weak form as objects, parsed by the element library like its JSON types.

A :class:`WeakForm` holds the definition of an element type - its geometry, fields, material parameters, expressions,
kernels by form, output fields - built by method calls instead of written in ``element_types.json``; the terms are
``test . coeff . trial`` of operands (:func:`grad`, :func:`curl`, :func:`div` of a field, or the field itself)::

    from pytec3d.weakform import WeakForm, grad

    es = WeakForm("Electrostatics", geometry="3D", time_order=0, domains=["NON_CONDUCTING"])
    es.constant("eps0", "8.854e-12")
    es.parameter("eps_r", default=1.0)
    es.expression("eps", "eps0 * eps_r")
    V = es.field("V", "H1")
    es.add("K", test=grad(V), trial=grad(V), coeff="eps")    # int eps grad V . grad v
    es.output("E", "-grad(V)")
    system = LinearSystem(es.element_type(), order=2)

:meth:`WeakForm.from_library` starts from a type of the library (its definition, inheritance resolved) to change it:
``WeakForm.from_library("Elem8", name="MyAV").add("K", ...)``; :meth:`WeakForm.definition` gives the JSON definition
(to put in the library once it has settled). The coefficients are NumPy expressions (strings) of the constants,
parameters, element loads, expressions and coordinates, as in the JSON library; a tangent form (``K_t``) falls back to
its secant form (``K``) when not given. Expressions and kernels are checked when the type is parsed
(:meth:`element_type`): unknown symbols, ranks, operands that do not fit the field's space. The nonlinear laws bound
to named library types (nonlinear_laws.json ``element_types``) do not attach to a new formulation; the laws without
that list do (by the coefficients they replace).
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import Any

from . import _library
from .errors import LibraryError

__all__ = ["Operand", "WeakForm", "curl", "div", "grad"]


@dataclass(frozen=True)
class Operand:
    """An operand of a kernel: a field, or an operator of it (``grad``, ``curl``, ``div``)."""

    #: The field's name.
    field: str
    #: The operator: "" (the value), "grad", "curl", "div".
    operator: str = ""

    def __str__(self) -> str:
        return f"{self.operator}({self.field})" if self.operator else self.field


def _field(f: Any) -> str:
    return f.field if isinstance(f, Operand) and not f.operator else str(f)


def grad(f: Any) -> Operand:
    """The gradient of a field (H1)."""
    return Operand(_field(f), "grad")


def curl(f: Any) -> Operand:
    """The curl of a field (ND; H1 vector)."""
    return Operand(_field(f), "curl")


def div(f: Any) -> Operand:
    """The divergence of a field (RT; H1 vector)."""
    return Operand(_field(f), "div")


def _key(name: str, rank: int) -> str:
    return name + "[]" * int(rank)


class WeakForm:
    """The definition of an element type, built in Python (see the module documentation)."""

    #: The forms a kernel may belong to: stiffness, damping (first time derivative), mass (second), right-hand side,
    #: and the tangents of the bilinear ones.
    FORMS = ("K", "C", "M", "F", "K_t", "C_t", "M_t")

    def __init__(self, name: str, *, geometry: str = "3D", time_order: int = 1, domains: Any = (),
                 axisymmetric: bool = False, description: str = "") -> None:
        """Start a formulation.

        Args:
            name: Its name (the run log; not ``Elem<index>``: those are the library's).
            geometry: "3D" or "planar".
            time_order: 0 static, 1 (damping C), 2 (mass M).
            domains: The domains it supports (a material's ``domain``: domains.json).
            axisymmetric: Planar only: the meridian plane.
            description: One line.
        """
        if not name or name.startswith("Elem"):
            raise LibraryError(f"weak form {name!r}: a name of its own (Elem<index> are the library's)")
        #: Its name.
        self.name = str(name)
        #: The definition, as the JSON library writes it.
        self.data: dict[str, Any] = {"description": description or name, "geometry": geometry,
                                     "time_order": int(time_order), "domains": list(domains)}
        if axisymmetric:
            self.data["axisymmetric"] = True

    @classmethod
    def from_library(cls, element_type: str | int, name: str | None = None) -> WeakForm:
        """A copy of a library type's definition (inheritance resolved), to change.

        Args:
            element_type: Its name (``"Elem8"``) or index.
            name: The new formulation's name; default: ``"<type>_custom"``.
        """
        source = f"Elem{element_type}" if isinstance(element_type, int) else str(element_type)
        definitions = _library.Library.json("element_types.json")["element_types"]
        if source not in definitions:
            raise LibraryError(f"unknown element type '{source}'")
        wf = cls(name or f"{source}_custom")
        wf.data = copy.deepcopy(_library.Parser.resolve(definitions)[source])
        return wf

    # ---- the symbols -----------------------------------------------------------------------------------------------

    def constant(self, name: str, value: Any) -> WeakForm:
        """A constant (a number, or an expression of numbers, ``pi``, other constants)."""
        self.data.setdefault("constants", {})[name] = value if isinstance(value, str) else json.loads(
            json.dumps(value))
        return self

    def parameter(self, name: str, rank: int = 0, domains: Any = None, default: Any = None) -> WeakForm:
        """A material property (per region; the model data's materials give it).

        Args:
            name: Its name in the material data.
            rank: 0 a number, 1 a vector, 2 a tensor (a number given for a tensor: times the identity).
            domains: The domains it is defined in; default: all of the formulation's.
            default: Its value when a material does not give it; None: required.
        """
        entry: dict[str, Any] = {}
        if domains is not None:
            entry["domain"] = list(domains)
        if default is not None:
            entry["default"] = default
        self.data.setdefault("parameters", {})[_key(name, rank)] = entry
        return self

    def load(self, name: str, domains: Any = None) -> WeakForm:
        """An element load (``system.load(name, ...)``: an element array, analysis data); its rank is its physical
        field's (fields.json)."""
        self.data.setdefault("element_loads", {})[name] = {} if domains is None else {"domain": list(domains)}
        return self

    def expression(self, name: str, value: str, rank: int = 0, domains: Any = None) -> WeakForm:
        """A named expression of the other symbols (NumPy; ``@``: matrix products; ``x``, ``y``, ``z``: the
        coordinates)."""
        entry: Any = value if domains is None else {"value": value, "domain": list(domains)}
        self.data.setdefault("expressions", {})[_key(name, rank)] = entry
        return self

    # ---- fields and kernels ----------------------------------------------------------------------------------------

    def field(self, name: str, fec: str | None = None, **options: Any) -> Operand:
        """A DOF field: a physical field of fields.json discretized by ``fec`` - "H1", "L2", "ND", "RT" - or a scalar
        unknown per instance (``scalar=True``, no fec); the other options as the JSON library (``domain``,
        ``components``, ``carrier``).

        Returns:
            The field as an operand (its value): ``grad(f)``, ``curl(f)``, ``div(f)`` give the others.
        """
        entry = dict(options)
        if fec is not None:
            entry["fec"] = fec
        if "domains" in entry:
            entry["domain"] = list(entry.pop("domains"))
        self.data.setdefault("dof_fields", {})[name] = entry
        return Operand(name)

    def add(self, form: str, test: Any, trial: Any = None, coeff: str | None = None, domains: Any = None) -> WeakForm:
        """A kernel of a form: ``int test . coeff . trial`` (``int test . coeff`` for F).

        Args:
            form: "K", "C", "M", "F", or a tangent "K_t", "C_t", "M_t".
            test: The test operand.
            trial: The trial operand (None for F).
            coeff: The coefficient expression; default: 1.
            domains: The domains the kernel acts in; default: all.

        Raises:
            LibraryError: If the form is unknown, or F is given a trial operand (or a bilinear form none).
        """
        if form not in self.FORMS:
            raise LibraryError(f"{self.name}: form {form!r} ({', '.join(self.FORMS)})")
        if (form == "F") != (trial is None):
            raise LibraryError(f"{self.name}: {'F has no trial operand' if form == 'F' else f'{form} needs a trial'}")
        kernel: dict[str, Any] = {"test": str(test)}
        if trial is not None:
            kernel["trial"] = str(trial)
        if coeff is not None:
            kernel["coeff"] = str(coeff)
        if domains is not None:
            kernel["domain"] = list(domains)
        self.data.setdefault("dof_kernels", {}).setdefault(form, []).append(kernel)
        return self

    def output(self, name: str, value: str, **per_domain: str) -> WeakForm:
        """An output field (a physical field of fields.json): its expression of operands and coefficients, and its
        expression in some domains (``HARD_MAGNETIC="..."``; "0" where it vanishes)."""
        self.data.setdefault("output_fields", {})[name] = {"value": value, **per_domain}
        return self

    def flux(self, name: str, field: str, sign: int = 1, description: str = "") -> WeakForm:
        """A natural boundary flux the analysis may impose (``system.flux(name, ...)``)."""
        self.data.setdefault("boundary_fluxes", {})[name] = {"field": field, "sign": int(sign),
                                                              "description": description or name}
        return self

    def point_load(self, name: str, field: str, sign: int = 1, description: str = "", **options: Any) -> WeakForm:
        """A load concentrated on DOFs (``system.point_load(name, ...)``)."""
        self.data.setdefault("point_loads", {})[name] = {"field": field, "sign": int(sign),
                                                          "description": description or name, **options}
        return self

    # ---- the result ------------------------------------------------------------------------------------------------

    def definition(self) -> dict[str, Any]:
        """The JSON definition (a copy): what ``element_types.json`` would hold for it."""
        return copy.deepcopy(self.data)

    def element_type(self) -> _library.ElementType:
        """The parsed element type, for ``LinearSystem(...)`` / ``NonlinearSystem(...)`` (checked as the library's,
        laws included).

        Raises:
            LibraryError: If the definition is invalid.
        """
        etype = _library.Parser(self.name, -1, self.definition()).parse()
        _library.Parser.check_laws({**_library.Library.element_types(), self.name: etype})
        return etype
