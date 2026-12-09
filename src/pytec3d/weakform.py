"""Formulations written in Python: the weak form as objects, built into the element type a system solves.

A :class:`WeakForm` holds the definition of a formulation - its geometry, fields, material parameters, expressions,
kernels by form, output fields, the nonlinear laws it accepts - declared by method calls; the kernels are
``test . coeff . trial`` of operands (:func:`grad`, :func:`curl`, :func:`div` of a field, or the field itself)::

    from pytec3d.weakform import WeakForm, grad
    from pytec3d.domains import Domain

    es = WeakForm("Electrostatics", geometry="3D", time_order=0, domains=[Domain.NON_CONDUCTING])
    es.constant("eps0", "8.854e-12")
    es.parameter("eps_r", default=1.0)
    es.expression("eps", "eps0 * eps_r")
    V = es.field("V", "H1")
    es.add("K", test=grad(V), trial=grad(V), coeff="eps")    # int eps grad V . grad v
    es.output("E", "-grad(V)")
    system = LinearSystem(es, order=2)

The shipped formulations are weak forms too (pytec3d.formulations: ``AV(dim=3).weak_form()`` gives a copy to change).
The coefficients are NumPy expressions (strings) of the constants, parameters, element loads, expressions and
coordinates; an output field is a sum of ``coefficient @ operand`` / ``coefficient * operand`` terms (``dt(...)``: a
time derivative). A tangent form (``K_t``) falls back to its secant form (``K``) when not given. Everything is checked
when the element type is built (:meth:`WeakForm.element_type`): unknown symbols, ranks (evaluated on dummy values),
operands that do not fit the field's space, the laws' coefficients.

The element type (pytec3d._library.ElementType) is what the solver reads; the module documentation of _library.py
describes it - the expansion of the operands on the components' frames, the terms, the output fields.
"""

from __future__ import annotations

import ast
import copy
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any, ClassVar

import numpy as np

from ._library import (
    BoundaryFlux,
    DofField,
    ElementType,
    Expression,
    Kernel,
    Library,
    Operand,
    OutputField,
    OutputTerm,
    Parameter,
    Part,
    PointLoad,
    Term,
)
from .domains import Domain, Field
from .errors import LibraryError

__all__ = ["Operand", "WeakForm", "curl", "div", "dt", "grad"]


def _field(f: Any) -> str:
    if isinstance(f, Operand):
        if f.operator != "value" or f.dt:
            raise LibraryError(f"an operator of {f}: of a field")
        return f.field
    return str(f)


def grad(f: Any) -> Operand:
    """The gradient of a field (H1)."""
    return Operand(_field(f), "grad")


def curl(f: Any) -> Operand:
    """The curl of a field (ND; H1 vector)."""
    return Operand(_field(f), "curl")


def div(f: Any) -> Operand:
    """The divergence of a field (RT; H1 vector)."""
    return Operand(_field(f), "div")


def dt(op: Any) -> Operand:
    """The time derivative of an operand (in output fields; a kernel's time derivative is its form, C or M)."""
    op = op if isinstance(op, Operand) else Operand(str(op))
    return replace(op, dt=op.dt + 1)


def _operand(op: Any) -> Operand:
    """An operand, or a field's name as its value."""
    if isinstance(op, Operand):
        return op
    if not isinstance(op, str) or not op.isidentifier():
        raise LibraryError(f"operand {op!r}: a field's name or grad / curl / div of one")
    return Operand(op)


def _rank(name: Any, rank: int | None, where: str) -> int:
    """The rank of a physical field: given (a field of one's own), else its Field's."""
    if rank is not None:
        if int(rank) not in (0, 1, 2):
            raise LibraryError(f"{where} '{name}': rank 0, 1 or 2")
        return int(rank)
    try:
        return Field.of(name).rank
    except ValueError as err:
        raise LibraryError(f"{where}: {err} (or give its rank)") from None


def _domains(domains: Iterable[Any] | None) -> frozenset[str] | None:
    """Domain names, checked (None: none given)."""
    if domains is None:
        return None
    if isinstance(domains, (str, Domain)):
        domains = [domains]
    try:
        return frozenset(str(Domain.of(d)) for d in domains)
    except ValueError as err:
        raise LibraryError(str(err)) from None


# ---- the declarations ------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class ParameterSpec:
    """A declared material property or element load."""

    rank: int
    domains: frozenset[str] | None
    default: Any = None


@dataclass(frozen=True)
class ExpressionSpec:
    """A declared expression."""

    text: str
    rank: int
    domains: frozenset[str] | None


@dataclass(frozen=True)
class FieldSpec:
    """A declared DOF field."""

    fec: str | None
    components: tuple[str, ...] | None
    domains: frozenset[str] | None
    scalar: bool = False
    carrier: str | None = None
    rank: int | None = None


@dataclass(frozen=True)
class KernelSpec:
    """A declared kernel."""

    form: str
    test: Operand
    trial: Operand | None
    coeff: str
    domains: frozenset[str] | None


@dataclass(frozen=True)
class OutputSpec:
    """A declared output field: its expression, and its expressions in some domains."""

    value: str | None
    by_domain: Mapping[str, str]
    domains: frozenset[str] | None
    rank: int | None = None


@dataclass(frozen=True)
class FluxSpec:
    """A declared boundary flux or point load."""

    field: str
    sign: int
    description: str
    quantity: str = "current"


class WeakForm:
    """The definition of a formulation, built in Python (see the module documentation)."""

    #: The forms a kernel may belong to: stiffness, damping (first time derivative), mass (second), right-hand side,
    #: and the tangents of the bilinear ones.
    FORMS: ClassVar[tuple[str, ...]] = Library.FORMS

    def __init__(self, name: str, *, geometry: str = "3D", time_order: int = 1, domains: Iterable[Any] = (),
                 axisymmetric: bool = False, description: str = "") -> None:
        """Start a formulation.

        Args:
            name: Its name (the run log).
            geometry: "3D" or "planar".
            time_order: 0 static, 1 (damping C), 2 (mass M).
            domains: The domains it supports (pytec3d.domains.Domain, or their names); none: all.
            axisymmetric: Planar only: the meridian plane.
            description: One line.
        """
        if not name:
            raise LibraryError("a weak form needs a name")
        #: Its name.
        self.name = str(name)
        #: One line.
        self.description = description or self.name
        #: "3D" or "planar".
        self.geometry = geometry
        #: 0 static, 1 first order, 2 second order.
        self.time_order = int(time_order)
        #: The domains it supports (None: all).
        self.domains = _domains(domains) or None
        #: Planar only: the meridian plane.
        self.axisymmetric = bool(axisymmetric)
        #: The constants (numbers, or expressions of numbers and earlier constants).
        self.constants: dict[str, Any] = {}
        #: The material properties.
        self.parameters: dict[str, ParameterSpec] = {}
        #: The element loads (rank: their physical field's).
        self.loads: dict[str, ParameterSpec] = {}
        #: The expressions.
        self.expressions: dict[str, ExpressionSpec] = {}
        #: The DOF fields.
        self.fields: dict[str, FieldSpec] = {}
        #: The kernels, in order.
        self.kernels: list[KernelSpec] = []
        #: The output fields.
        self.outputs: dict[str, OutputSpec] = {}
        #: The law inputs: an output field redefined, by domain, as the laws read it.
        self.law_inputs: dict[str, dict[str, str]] = {}
        #: The natural boundary fluxes.
        self.fluxes: dict[str, FluxSpec] = {}
        #: The point loads.
        self.point_loads: dict[str, FluxSpec] = {}
        #: The nonlinear laws it accepts (pytec3d.formulations.laws).
        self.laws: list[Any] = []
        #: The named formulation it is (None: a formulation of its own).
        self.formulation: Any = None

    def copy(self, name: str | None = None) -> WeakForm:
        """A copy to change (a formulation of its own: its name ``name``, default ``"<name>_custom"``)."""
        out = copy.copy(self)
        for key in ("constants", "parameters", "loads", "expressions", "fields", "outputs", "law_inputs", "fluxes",
                    "point_loads"):
            setattr(out, key, dict(getattr(self, key)))
        out.kernels, out.laws = list(self.kernels), list(self.laws)
        out.name, out.formulation = name or f"{self.name}_custom", None
        return out

    # ---- the symbols -----------------------------------------------------------------------------------------------

    def constant(self, name: str, value: Any) -> WeakForm:
        """A constant (a number or an array, or an expression of numbers, ``pi``, ``np``)."""
        self.constants[name] = value
        return self

    def parameter(self, name: str, rank: int = 0, domains: Iterable[Any] | None = None,
                  default: Any = None) -> WeakForm:
        """A material property (per region; the materials give it).

        Args:
            name: Its name in the material data.
            rank: 0 a number, 1 a vector, 2 a tensor (a number given for a tensor: times the identity).
            domains: The domains it is defined in; default: all of the formulation's.
            default: Its value when a material does not give it; None: required.
        """
        self.parameters[name] = ParameterSpec(int(rank), _domains(domains), default)
        return self

    def load(self, name: Field | str, domains: Iterable[Any] | None = None, rank: int | None = None) -> WeakForm:
        """An element load (``system.load(name, ...)``: an element array, analysis data); its rank is its physical
        field's (pytec3d.domains.Field; ``rank``: a field of one's own)."""
        self.loads[str(name)] = ParameterSpec(_rank(name, rank, f"{self.name}: element load"), _domains(domains))
        return self

    def expression(self, name: str, value: str, rank: int = 0, domains: Iterable[Any] | None = None) -> WeakForm:
        """A named expression of the other symbols (NumPy; ``@``: matrix products; ``x``, ``y``, ``z``: the
        coordinates); redefining a name replaces it."""
        self.expressions[name] = ExpressionSpec(str(value), int(rank), _domains(domains))
        return self

    # ---- fields and kernels ----------------------------------------------------------------------------------------

    def field(self, name: Field | str, fec: str | None = None, *, components: Iterable[str] | None = None,
              domains: Iterable[Any] | None = None, scalar: bool = False, carrier: str | None = None,
              rank: int | None = None) -> Operand:
        """A DOF field: a physical field (pytec3d.domains.Field) discretized by ``fec`` - "H1", "L2", "ND", "RT" -,
        or a scalar unknown per instance (``scalar=True``, no fec: a coil's current, a conductor's voltage).

        Args:
            name: The physical field.
            fec: The finite element collection.
            components: H1 / L2 vector fields: the active components (``["z"]``); default: all of the dimension.
            domains: The domains it exists in; default: all.
            scalar: One unknown per instance (a material of its domains).
            carrier: A scalar carried by the DOFs of an ND field on its domain (a cut layer's current).
            rank: A physical field of one's own (not of pytec3d.domains.Field): 0 scalar, 1 vector, 2 tensor.

        Returns:
            The field as an operand (its value): ``grad(f)``, ``curl(f)``, ``div(f)`` give the others.
        """
        name = str(name)
        self.fields[name] = FieldSpec(fec, None if components is None else tuple(components), _domains(domains),
                                      bool(scalar), carrier, rank)
        return Operand(name)

    def add(self, form: str, test: Any, trial: Any = None, coeff: str | None = None,
            domains: Iterable[Any] | None = None) -> WeakForm:
        """A kernel of a form: ``int test . coeff . trial`` (``int test . coeff`` for F).

        Args:
            form: "K", "C", "M", "F", or a tangent "K_t", "C_t", "M_t".
            test: The test operand (an Operand, or a field's name: its value).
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
        self.kernels.append(KernelSpec(form, _operand(test), None if trial is None else _operand(trial),
                                       "1" if coeff is None else str(coeff).strip(), _domains(domains)))
        return self

    def remove(self, form: str) -> WeakForm:
        """Remove all the kernels of a form."""
        self.kernels = [k for k in self.kernels if k.form != form]
        return self

    def output(self, name: Field | str, value: str | None, by_domain: Mapping[Any, str] | None = None,
               domains: Iterable[Any] | None = None, rank: int | None = None) -> WeakForm:
        """An output field (a physical field).

        Args:
            name: The physical field.
            value: Its expression of operands and coefficients ("0": zero; None: only where ``by_domain`` gives it).
            by_domain: Its expression in some domains (``{Domain.HARD_MAGNETIC: "..."}``).
            domains: The domains it exists in; default: all.
            rank: A physical field of one's own (not of pytec3d.domains.Field).
        """
        per = {str(Domain.of(d)): str(t) for d, t in (by_domain or {}).items()}
        self.outputs[str(name)] = OutputSpec(value, per, _domains(domains), rank)
        return self

    def law_input(self, name: Field | str, by_domain: Mapping[Any, str]) -> WeakForm:
        """An output field as the nonlinear laws read it, redefined in some domains (the output field elsewhere):
        the reversible flux density B - mu0 M of a magnet."""
        self.law_inputs[str(name)] = {str(Domain.of(d)): str(t) for d, t in by_domain.items()}
        return self

    def flux(self, name: str, field: str, sign: int = 1, description: str = "") -> WeakForm:
        """A natural boundary flux the analysis may impose (``system.flux(name, ...)``)."""
        self.fluxes[name] = FluxSpec(str(field), int(sign), description or name)
        return self

    def point_load(self, name: str, field: str, sign: int = 1, description: str = "",
                   quantity: str = "current") -> WeakForm:
        """A load concentrated on DOFs (``system.point_load(name, ...)``; ``quantity="voltage"``: the voltage of an
        instance's scalar DOF)."""
        self.point_loads[name] = FluxSpec(str(field), int(sign), description or name, quantity)
        return self

    def law(self, *laws: Any) -> WeakForm:
        """Accept nonlinear laws (pytec3d.formulations.laws: ``BH_CURVE``): the materials may give them."""
        self.laws += [law for law in laws if law not in self.laws]
        return self

    # ---- the result ------------------------------------------------------------------------------------------------

    def element_type(self) -> ElementType:
        """The element type, for ``LinearSystem(...)`` / ``NonlinearSystem(...)`` (checked, laws included).

        Raises:
            LibraryError: If the definition is invalid.
        """
        return _Builder(self).build()

    def __repr__(self) -> str:
        return f"WeakForm({self.name!r})"


# ---- the builder -----------------------------------------------------------------------------------------------------

class _Builder:
    """Builds the element type of a weak form, section by section, checking it."""

    #: The values of the rank of the dummy symbols (a generic tensor of any other rank).
    _DUMMY: ClassVar[dict[int, Any]] = {0: 1.25, 1: np.array([0.3, -0.7, 1.1]),
                                        2: np.array([[2.0, 0.1, 0.2], [0.15, 3.0, 0.3], [0.25, 0.35, 4.0]])}
    #: The index picking the value of a (test size, trial size) matrix (sizes 1: a number, a vector).
    _PICK: ClassVar[dict[tuple[int, int], str]] = {(1, 1): "[0, 0]", (1, 3): "[0]", (3, 1): "[:, 0]", (3, 3): ""}

    def __init__(self, wf: WeakForm) -> None:
        name = wf.name
        if wf.geometry not in Library.GEOMETRIES:
            raise LibraryError(f"{name}: geometry '{wf.geometry}' ({', '.join(Library.GEOMETRIES)})")
        if wf.axisymmetric and wf.geometry != "planar":
            raise LibraryError(f"{name}: axisymmetric is planar only (a 3D sector: a rotationally periodic mesh)")
        #: The weak form.
        self.wf = wf
        #: The prefix of the error messages.
        self.where = name
        #: All the domains.
        self.all = frozenset(str(d) for d in Domain)
        #: The element type being built.
        self.t = ElementType(name=name, description=wf.description, geometry=wf.geometry, time_order=wf.time_order,
                             axisymmetric=wf.axisymmetric, supported_domains=wf.domains or self.all,
                             formulation=wf.formulation)
        #: The dummy values of the symbols defined so far.
        self.values: dict[str, Any] = {"np": np, "pi": np.pi, "I": np.eye(3)}

    def build(self) -> ElementType:
        """The element type (checked)."""
        self._constants()
        self._parameters()
        self._expressions()
        self._dof_fields()
        self._boundary_fluxes()
        self._point_loads()
        self._kernels()
        self._terms()
        self._outputs()
        self._laws()
        self.t.samples = {k: v for k, v in self.values.items() if k not in ("np", "pi", "I")}
        return self.t

    def _set(self, d: frozenset[str] | None) -> frozenset[str]:
        return self.all if d is None else d

    # ---- symbols ------------------------------------------------------------------------------------------------

    def _constants(self) -> None:
        """The constants, and the dummy values of the geometry symbols."""
        for cname, value in self.wf.constants.items():
            self._new_symbol(cname)
            v = eval(value, {"np": np, "pi": np.pi}) if isinstance(value, str) else np.asarray(value, dtype=float)
            self.t.constants[cname] = v
            self.values[cname] = v
        for s in Library.geometry_symbols(self.t.geometry, self.t.axisymmetric):
            self.values[s] = 0.7

    def _parameters(self) -> None:
        """The material properties and the element loads."""
        for specs, source in ((self.wf.parameters, "material"), (self.wf.loads, "element")):
            for pname, spec in specs.items():
                self._new_symbol(pname)
                if spec.default is not None and np.ndim(spec.default) != spec.rank:
                    raise LibraryError(f"{self.where}: parameter '{pname}': default of rank {np.ndim(spec.default)}")
                self.t.parameters[pname] = Parameter(pname, spec.rank, source, self._set(spec.domains), spec.default)
                self.values[pname] = (np.copy(self._DUMMY[spec.rank]) if spec.rank in self._DUMMY
                                      else np.full((3,) * spec.rank, 0.5))

    def _new_symbol(self, name: str) -> None:
        """Check that a symbol is new (not reserved, not defined twice)."""
        if name in self.values or name in self.t.parameters or name in self.t.expressions:
            raise LibraryError(f"{self.where}: '{name}' is defined twice (or is a reserved symbol)")

    def _expressions(self) -> None:
        """The expressions (with the built-in ones of the geometry), evaluated in dependency order on the dummy
        values: their ranks checked."""
        builtins = ({"dl": ExpressionSpec("lz * 2 * pi * r" if self.t.axisymmetric else "lz", 0, None)}
                    if self.t.geometry == "planar" else {})
        specs = {}
        for ename, spec in {**builtins, **self.wf.expressions}.items():
            if ename in builtins and ename in self.wf.expressions:
                raise LibraryError(f"{self.where}: '{ename}' is a built-in expression of the geometry")
            self._new_symbol(ename)
            where = f"{self.where}: expression '{ename}'"
            specs[ename] = Expression(ename, spec.text, spec.rank, self._set(spec.domains),
                                      self._names(spec.text, where))
        state: dict[str, int] = {}   # 1: being evaluated, 2: done

        def evaluate(name: str) -> None:
            if state.get(name) == 2:
                return
            if state.get(name) == 1:
                raise LibraryError(f"{self.where}: expression '{name}' depends on itself")
            state[name] = 1
            e = specs[name]
            for s in e.symbols:
                if s in specs:
                    evaluate(s)
                elif s not in self.values and s not in Library.FUNCTIONS:
                    raise LibraryError(f"{self.where}: expression '{name}' = {e.text}: unknown symbol '{s}'")
            value = self._evaluate(e.text, f"expression '{name}'")
            if np.ndim(value) != e.rank:
                raise LibraryError(f"{self.where}: expression '{name}' = {e.text} is of rank {np.ndim(value)}, "
                                   f"declared {e.rank}")
            self.values[name] = value
            self.t.expressions[name] = e
            state[name] = 2

        for name in specs:
            evaluate(name)

    def _evaluate(self, text: str, what: str) -> Any:
        """An expression evaluated on the dummy values of the symbols defined so far."""
        try:
            with np.errstate(all="raise"):
                return eval(text, {"__builtins__": Library.FUNCTIONS}, dict(self.values))
        except Exception as err:  # noqa: BLE001 - any failure of the dummy evaluation is a definition error
            raise LibraryError(f"{self.where}: {what} = {text}: {err}") from None

    def _available(self, name: str, domain: str) -> bool:
        """Whether a symbol is defined in a domain (an expression: also all the symbols it reads)."""
        if name in self.t.parameters:
            return domain in self.t.parameters[name].domains
        if name in self.t.expressions:
            e = self.t.expressions[name]
            return domain in e.domains and all(self._available(s, domain) for s in e.symbols)
        return True

    def _check_available(self, text: str, doms: frozenset[str], what: str) -> None:
        """Check that every symbol of an expression is defined in some domains."""
        for name in sorted(self._names(text, what)):
            missing = sorted(d for d in doms if not self._available(name, d))
            if missing:
                raise LibraryError(f"{self.where}: {what}: '{name}' is not defined in {missing}")

    # ---- fields and loads ---------------------------------------------------------------------------------------

    def _dof_fields(self) -> None:
        """The DOF fields."""
        for fname, spec in self.wf.fields.items():
            where = f"{self.where}: DOF field '{fname}'"
            rank = _rank(fname, spec.rank, where)
            if fname in self.values or fname in self.t.parameters or fname in self.t.expressions:
                raise LibraryError(f"{where}: the name is also a parameter / expression of the formulation")
            fec = spec.fec
            if spec.scalar:
                if fec is not None or spec.components is not None:
                    raise LibraryError(f"{where}: scalar=True, without fec or components")
                if rank != 0:
                    raise LibraryError(f"{where}: a scalar DOF is a scalar physical field")
                fec = "scalar"
            elif fec not in Library.FECS:
                raise LibraryError(f"{where}: fec '{fec}' ({', '.join(Library.FECS)}), or scalar=True")
            if fec in ("ND", "RT") and rank != 1:
                raise LibraryError(f"{where}: {fec} discretizes vector fields only")
            if fec in ("H1", "L2"):
                components = self._components(rank, spec.components, where)
            elif spec.components is not None:
                raise LibraryError(f"{where}: components are for H1 / L2 fields")
            else:
                components = ()
            doms = self._set(spec.domains) & self.t.supported_domains
            if not doms:
                raise LibraryError(f"{where}: no supported domain")
            if spec.carrier is not None:
                if fec != "scalar":
                    raise LibraryError(f"{where}: a carrier carries scalar DOFs only")
                c = self.t.dof_fields.get(spec.carrier)
                if c is None or c.fec != "ND":
                    raise LibraryError(f"{where}: the carrier {spec.carrier!r} is an ND field of the formulation, "
                                       "declared before")
                if not doms <= c.domains:
                    raise LibraryError(f"{where}: its domains are domains of its carrier {spec.carrier}")
            self.t.dof_fields[fname] = DofField(fname, rank, fec, components, doms, spec.carrier)

    def _boundary_fluxes(self) -> None:
        """The natural boundary fluxes: on H1 (scalar or vector), ND or RT DOF fields."""
        for name, spec in self.wf.fluxes.items():
            where = f"{self.where}: boundary flux '{name}'"
            f = self.t.dof_fields.get(spec.field)
            if f is None:
                raise LibraryError(f"{where}: field {spec.field!r} is not a DOF field of the formulation")
            if f.fec not in ("H1", "ND", "RT"):
                raise LibraryError(f"{where}: on H1, ND or RT fields (an {f.fec} field has no boundary trace)")
            if f.fec == "H1" and f.rank > 1:
                raise LibraryError(f"{where}: on scalar or vector H1 fields")
            if spec.sign not in (1, -1):
                raise LibraryError(f"{where}: sign 1 or -1")
            rank = 1 if f.fec == "ND" or (f.fec == "H1" and f.rank == 1) else 0
            self.t.boundary_fluxes[name] = BoundaryFlux(name, f.name, spec.sign, spec.description, rank)

    def _point_loads(self) -> None:
        """The loads concentrated on a DOF: on H1 (scalar or vector) fields or scalar DOFs."""
        for name, spec in self.wf.point_loads.items():
            where = f"{self.where}: point load '{name}'"
            if spec.quantity not in ("current", "voltage"):
                raise LibraryError(f"{where}: quantity 'current' or 'voltage', not {spec.quantity!r}")
            f = self.t.dof_fields.get(spec.field)
            if f is None:
                raise LibraryError(f"{where}: field {spec.field!r} is not a DOF field of the formulation")
            if spec.quantity == "voltage" and not f.scalar:
                raise LibraryError(f"{where}: a voltage loads scalar DOFs (an instance's equation)")
            if not (f.scalar or (f.fec == "H1" and f.rank <= 1)):
                raise LibraryError(f"{where}: on H1 (scalar or vector) fields or scalar DOFs (an {f.fec} field has no "
                                   f"vertex DOFs)")
            if spec.sign not in (1, -1):
                raise LibraryError(f"{where}: sign 1 or -1")
            self.t.point_loads[name] = PointLoad(name, f.name, spec.sign, spec.description,
                                                 1 if f.fec == "H1" and f.rank == 1 else 0, spec.quantity)

    def _components(self, rank: int, given: tuple[str, ...] | None, where: str) -> tuple[str, ...]:
        """The active components of an H1 / L2 field: those given (checked), or all of them by default."""
        dimension, axisymmetric = self.t.dimension, self.t.axisymmetric
        if axisymmetric and rank > 1:
            raise LibraryError(f"{where}: an axisymmetric formulation has scalar or vector H1 / L2 fields only")
        if given is None:
            axes = Library.AXES[:dimension]
            if rank == 0:
                return ()
            if rank == 1:
                return tuple(axes)
            return tuple(a + b for a in axes for b in axes)
        if rank == 0:
            raise LibraryError(f"{where}: a scalar field has no components")
        if (not given or len(set(given)) != len(given)
                or any(len(c) != rank or set(c) - set(Library.AXES) for c in given)):
            raise LibraryError(f"{where}: components {list(given)}: distinct labels of {rank} axes among x, y, z")
        return given

    # ---- kernels ------------------------------------------------------------------------------------------------

    def _operand_rank(self, op: Operand, where: str) -> int:
        """The rank of an operand (its operator checked against its field's collection)."""
        f = self.t.dof_fields.get(op.field)
        if f is None:
            raise LibraryError(f"{where}: '{op.field}' is not a DOF field of the formulation")
        if op.operator not in Library.OPERATORS[f.fec]:
            raise LibraryError(f"{where}: {op.operator}({op.field}) is not defined on {f.fec}")
        if op.operator in ("curl", "div") and f.rank != 1:
            raise LibraryError(f"{where}: {op.operator}({op.field}) of a field of rank {f.rank}")
        return {"value": f.rank, "grad": f.rank + 1, "curl": 1, "div": 0}[op.operator]

    def _kernels(self) -> None:
        """The kernels of each form (their coefficient's rank checked against the operands')."""
        counts: dict[str, int] = {}
        for spec in self.wf.kernels:
            form = spec.form
            i = counts[form] = counts.get(form, -1) + 1
            where = f"{self.where}: {form}[{i}]"
            needed = {"C": 1, "C_t": 1, "M": 2, "M_t": 2}.get(form, 0)
            if self.t.time_order < needed:
                raise LibraryError(f"{self.where}: form {form} in a formulation of time order {self.t.time_order}")
            test, trial, coeff = spec.test, spec.trial, spec.coeff
            if test.dt or (trial is not None and trial.dt):
                raise LibraryError(f"{where}: a time derivative is the form (C, M), not dt()")
            rt = self._operand_rank(test, where)
            ru = self._operand_rank(trial, where) if trial else None
            rc = np.ndim(self._evaluate(coeff, f"{form}[{i}] coefficient"))
            ok = rc == rt if trial is None else (rc == rt + ru or (rc == 0 and rt == ru))
            if not ok:
                raise LibraryError(f"{where}: coefficient '{coeff}' of rank {rc} between a test of rank {rt}"
                                   + (f" and a trial of rank {ru}" if trial else ""))
            doms = self._set(spec.domains) & self.t.supported_domains & self.t.dof_fields[test.field].domains
            if trial is not None:
                doms &= self.t.dof_fields[trial.field].domains
            if not doms:
                raise LibraryError(f"{where}: no domain where the kernel and its fields exist")
            self._check_available(coeff, doms, f"{form}[{i}] coefficient '{coeff}'")
            self.t.kernels.append(Kernel(form, trial, test, coeff, rc, doms))

    # ---- expansion ----------------------------------------------------------------------------------------------

    def _terms(self) -> None:
        """The kernels expanded on the blocks' quantities (_library.py); each coefficient checked by its dummy
        evaluation."""
        for k in self.t.kernels:
            rt = self._operand_rank(k.test, self.where)
            nt = 3 ** rt
            tparts = self.t.parts(k.test)
            if k.trial is None:
                for pt in tparts:
                    self._term(k, pt, None, False, nt, 1, self._linear_text(k.coeff, rt, nt, pt))
                continue
            ru = self._operand_rank(k.trial, self.where)
            scalar = k.coeff_rank == 0 and rt == ru
            for pt in tparts:
                for pu in self.t.parts(k.trial):
                    self._term(k, pt, pu, scalar, nt, 3 ** ru,
                               self._bilinear_text(k.coeff, k.coeff_rank, rt, ru, pt, pu))

    def _term(self, k: Kernel, pt: Part, pu: Part | None, scalar: bool, nt: int, nu: int, text: str) -> None:
        """Add one expanded term of a kernel (its coefficient's shape checked)."""
        test, trial = pt.quantity, (pu.quantity if pu is not None else None)
        rank = Library.QUANTITY_RANK[test.quantity] + (Library.QUANTITY_RANK[trial.quantity] if trial else 0)
        value = self._evaluate(text, f"{k.form} term {text}")
        sizes = ((Library.QUANTITY_SIZE[test.quantity],)
                 + ((Library.QUANTITY_SIZE[trial.quantity],) if trial is not None else ()))
        if np.shape(value) != tuple(n for n in sizes if n > 1):
            raise LibraryError(f"{self.where}: {k.form} term {text}: shape {np.shape(value)}, expected {sizes}")
        self.t.terms.append(Term(k.form, trial, test, k.coeff, scalar, nt, nu, pt.L, pu.L if pu is not None else None,
                                 text, rank, k.domains))

    @classmethod
    def _bilinear_text(cls, coeff: str, rc: int, rt: int, ru: int, pt: Part, pu: Part) -> str:
        """The coefficient ``L_t^T C L_u`` of a bilinear term (C a tensor of rank rt + ru, or a number times the
        identity), as an expression."""
        nt, nu = 3 ** rt, 3 ** ru
        scalar = rc == 0 and rt == ru
        if pt.L is None and pu.L is None:
            return coeff if not scalar or nt == 1 else f"({coeff}) * _eye({nt})"
        cm = (f"_one({coeff})" if nt == 1 else f"({coeff}) * _eye({nt})") if scalar else f"_mat({coeff}, {nt}, {nu})"
        lt = pt.L or f"_eye({nt})"
        lu = pu.L or f"_eye({nu})"
        pick = cls._PICK[(Library.QUANTITY_SIZE[pt.quantity.quantity], Library.QUANTITY_SIZE[pu.quantity.quantity])]
        return f"_tmm({lt}, {cm}, {lu}){pick}"

    @staticmethod
    def _linear_text(coeff: str, rt: int, nt: int, pt: Part) -> str:
        """The coefficient ``L_t^T c`` of a right-hand side term (c of the test operand's rank), as an expression."""
        if pt.L is None:
            return coeff
        cv = f"_s1({coeff})" if rt == 0 else f"_vec({coeff}, {nt})"
        return f"_tv({pt.L}, {cv})" + ("[0]" if Library.QUANTITY_SIZE[pt.quantity.quantity] == 1 else "")

    # ---- output fields ------------------------------------------------------------------------------------------

    def _outputs(self) -> None:
        """The output fields, and the law inputs (an output field redefined on the domains listed)."""
        for fname, spec in self.wf.outputs.items():
            self.t.output_fields[fname] = self._field(fname, spec, f"{self.where}: output field '{fname}'")
        for fname, by_domain in self.wf.law_inputs.items():
            where = f"{self.where}: law input '{fname}'"
            if fname not in self.t.output_fields:
                raise LibraryError(f"{where}: not an output field of the formulation")
            own = self._field(fname, OutputSpec(None, by_domain, None), where)
            base = self.t.output_fields[fname]
            terms = {d: t for d, t in base.terms.items() if d not in by_domain}
            self.t.law_inputs[fname] = OutputField(fname, base.rank, {**terms, **own.terms})

    def _field(self, fname: str, spec: OutputSpec, where: str) -> OutputField:
        """An output field from its declaration (a law input: the output field's rank)."""
        base = self.t.output_fields.get(fname)
        rank = base.rank if base is not None and spec.rank is None else _rank(fname, spec.rank, where)
        field_doms = self._set(spec.domains) & self.t.supported_domains
        explicit = set(spec.by_domain)
        exprs = ({"value": spec.value} if spec.value is not None else {}) | dict(spec.by_domain)
        terms: dict[str, tuple[OutputTerm, ...]] = {}
        for key, text in exprs.items():
            doms = frozenset({key}) & field_doms if key != "value" else field_doms - explicit
            if not doms:
                continue
            parsed = tuple(self._output_terms(str(text), f"{where} = {text}", rank))
            for dom in doms:
                # a field absent from a domain is zero there: its terms drop out
                kept = tuple(t for t in parsed
                             if t.operand is None or dom in self.t.dof_fields[t.operand.field].domains)
                for t in kept:
                    if t.coeff is not None:
                        self._check_available(t.coeff, frozenset({dom}), f"{where} = {text}")
                if kept:
                    terms[dom] = tuple(t if t.operand is None else replace(t, parts=self.t.parts(t.operand))
                                       for t in kept)
        return OutputField(fname, rank, terms)

    def _output_terms(self, text: str, where: str, rank: int) -> list[OutputTerm]:
        """The terms of an output field's expression: a sum of [coefficient @ / *] operand terms (ranks checked)."""
        fields = set(self.t.dof_fields)
        try:
            tree = ast.parse(text, mode="eval").body
        except SyntaxError as err:
            raise LibraryError(f"{where}: {err.msg}") from None

        def operand(node: ast.AST) -> Operand | None:
            if isinstance(node, ast.Name) and node.id in fields:
                return Operand(node.id)
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id in ("curl", "grad", "div", "dt") and len(node.args) == 1
                    and (inner := operand(node.args[0])) is not None):
                if node.func.id == "dt":
                    return replace(inner, dt=inner.dt + 1)
                if inner.operator != "value":
                    raise LibraryError(f"{where}: {ast.unparse(node)}: two operators")
                return replace(inner, operator=node.func.id)
            return None

        def negated(ts: list[OutputTerm]) -> list[OutputTerm]:
            return [OutputTerm(-t.sign, t.coeff, t.product, t.operand) for t in ts]

        def terms(node: ast.AST) -> list[OutputTerm]:
            if isinstance(node, ast.Constant) and node.value == 0:
                return []
            if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
                right = terms(node.right)
                return terms(node.left) + (negated(right) if isinstance(node.op, ast.Sub) else right)
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
                sub = terms(node.operand)
                return negated(sub) if isinstance(node.op, ast.USub) else sub
            if (op := operand(node)) is not None:
                return [OutputTerm(1.0, None, None, op)]
            if isinstance(node, ast.Name):
                if self.t.symbol_rank(node.id) is None:
                    raise LibraryError(f"{where}: unknown name '{node.id}'")
                return [OutputTerm(1.0, node.id, None, None)]
            if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.MatMult)):
                left, sign = node.left, 1.0
                while isinstance(left, ast.UnaryOp) and isinstance(left.op, (ast.USub, ast.UAdd)):
                    sign = -sign if isinstance(left.op, ast.USub) else sign
                    left = left.operand
                if isinstance(left, ast.Name) and left.id not in fields:
                    if self.t.symbol_rank(left.id) is None:
                        raise LibraryError(f"{where}: unknown name '{left.id}'")
                    product = "@" if isinstance(node.op, ast.MatMult) else "*"
                    out = []
                    for t in terms(node.right):
                        if t.coeff is not None or t.operand is None:
                            raise LibraryError(f"{where}: a coefficient times operands only")
                        out.append(OutputTerm(sign * t.sign, left.id, product, t.operand))
                    return out
            raise LibraryError(f"{where}: not a sum of [coefficient @ / *] operand terms")

        out = terms(tree)
        for t in out:
            rc = self.t.symbol_rank(t.coeff) if t.coeff is not None else None
            ro = self._operand_rank(t.operand, where) if t.operand is not None else None
            if t.product == "@":   # a matrix times a vector, or a vector dotted with a vector
                r = 1 if (rc == 2 and ro == 1) else (0 if (rc == 1 and ro == 1) else None)
            elif t.product == "*":
                r = ro if rc == 0 else (rc if ro == 0 else None)
            else:
                r = ro if ro is not None else rc
            if r != rank:
                raise LibraryError(f"{where}: a term of rank {r}, the field is of rank {rank}")
        return out

    # ---- laws ---------------------------------------------------------------------------------------------------

    def _laws(self) -> None:
        """The nonlinear laws it accepts: each replaces a coefficient of the formulation (and its tangent expression
        ``<coefficient>_t`` when the law gives a tangent), its inputs output fields."""
        t = self.t
        for law in self.wf.laws:
            where = f"{self.where}: law '{law.name}'"
            present = [c for c in law.coefficients if c in t.expressions or c in t.parameters]
            if not present:
                raise LibraryError(f"{where}: none of {sorted(law.coefficients)} to replace")
            for c in present:
                if law.coefficients[c].tangent is not None and f"{c}_t" not in t.expressions:
                    raise LibraryError(f"{where}: no tangent expression '{c}_t'")
            for name in law.all_inputs:
                if name not in t.output_fields:
                    raise LibraryError(f"{where}: input '{name}' is not an output field")
        t.laws = tuple(self.wf.laws)

    # ---- helpers ------------------------------------------------------------------------------------------------

    @staticmethod
    def _names(text: str, where: str) -> frozenset[str]:
        """The free names an expression reads (the attributes of np excluded)."""
        try:
            tree = ast.parse(text, mode="eval")
        except SyntaxError as err:
            raise LibraryError(f"{where}: '{text}': {err.msg}") from None
        return frozenset(n.id for n in ast.walk(tree) if isinstance(n, ast.Name))
