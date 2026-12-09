"""The element types: the logical objects the solver reads, built from a formulation (pytec3d.weakform).

An element type (:class:`ElementType`) is a formulation made concrete: what pytec3d.weakform.WeakForm declares,
checked and expanded. The shipped formulations are named (pytec3d.formulations: ``AV(dim=3)``); a weak form of one's
own is built the same way. It holds:

* ``geometry``: ``"3D"`` or ``"planar"`` (2D, the mesh in the x-y plane; ``lz`` the model's out-of-plane length), and
  ``axisymmetric`` (planar only): the meridian plane of a body of revolution - x is the radius ``r``, y the axis,
  z = -phi (the plane phi = 0, where the Cartesian and the cylindrical components agree); ``lz`` the fraction of the
  revolution. Kernels and output fields are written once, in Cartesian components (the material tensors too): the
  builder expands their operands on the components' frame - its derivatives (the 1 / r terms of the hoop component)
  add terms of the components' values - into ``terms`` (below). 3D models are Cartesian: a sector of a body of
  revolution is a rotationally periodic mesh (periodic.py), on which the edge fields need no frame.
  Built-in symbol: ``dl`` (2D: the out-of-plane measure, ``lz`` planar, ``lz * 2 * pi * r`` axisymmetric; the kernels
  write it explicitly);
* ``dof_fields``: physical fields (pytec3d.domains.Field) discretized by a finite element collection ``fec``: ``H1`` /
  ``L2`` (scalar families: one scalar block per active component, ``components`` - all the components of the mesh
  dimension by default), ``ND`` / ``RT`` (vector fields); or ``scalar``: one unknown per instance - a material of its
  domains - not a field on the mesh (a coil's current, a conductor's voltage); with a ``carrier`` (an ND field) the
  scalar is carried by that field's DOFs on its domain (a cut layer's current ICUT: T = I grad(zeta) in the layer,
  _blocks.py);
* ``parameters``: the properties of the materials (per region) and the element loads (element arrays);
* ``constants`` and ``expressions``: NumPy expressions of constants, parameters, loads, other expressions, ``np``,
  ``pi``, ``I`` (3x3 identity) and the coordinates ``x``, ``y``, ``z`` (plus ``lz`` / ``r`` by geometry); their
  declared rank checked by evaluating them on dummy values;
* ``kernels`` by form: ``K``, ``C`` (first time derivative), ``M`` (second), ``F`` (right-hand side) and the tangents
  ``K_t``, ``C_t``, ``M_t`` (the Jacobian of the residual of the form; the form itself when absent). A kernel is
  ``test . coeff . trial`` (``test . coeff`` for ``F``);
* ``output_fields``: per domain, sums of ``coefficient @ operand`` (tensor), ``coefficient * operand``, operands or
  coefficients alone (none where the field vanishes);
* ``boundary_fluxes``: the natural boundary fluxes the analysis may impose (``system.flux``), by physical name - the
  flux g enters the right-hand side of the field's test functions as ``sign * int_boundary g . trace(w)`` (times
  ``dl`` in 2D, as the kernels), the sign making g the physical quantity of the name (a current density entering a
  conductor). By the field's space: H1 scalar (g scalar, ``w``), H1 vector (g a vector, its component per block), ND
  (g a vector, the tangential trace: a surface current), RT (g scalar, the normal trace ``w . n``);
* ``point_loads``: the loads concentrated on a DOF (``system.point_load``) - ``sign * value`` added to the right-hand
  side: on an H1 field at the selected vertices (a vector field takes a vector, its component per block), on scalar
  DOFs at an instance (a material: ``U`` the terminal voltage of a coil, quantity ``"voltage"``);
* ``law_inputs``: an output field as the nonlinear laws read it, redefined on some domains: the reversible flux
  density B - mu0 M of a magnet (B = B_rev(H) + mu0 M), the argument of its reluctivity law, not B itself;
* ``laws``: the nonlinear laws it accepts (pytec3d.formulations.laws).

Expansion. An operand of a field is a sum of ``L @ q`` over the shape quantities q of its blocks (value s, gradient g of
an H1 / L2 component or scalar; vector value v, curl c, divergence d of ND / RT): an H1 / L2 component u of unit vector
e gives value ``e u``, gradient ``e (x) grad u + u grad e``, curl ``grad u x e + u curl e``, divergence ``e . grad u +
u div e`` (the frame terms vanish for Cartesian components); a 2D axisymmetric ND / RT field adds ``v_r / r`` to its
divergence. A kernel ``test . C . trial`` becomes the terms ``q_t . (L_t^T C L_u) . q_u`` over the parts of its two
operands (``terms``, the coefficient an expression with the helpers of _expressions.py); an output field's operands
keep their parts (``OutputTerm.parts``).

Vectors and tensors are always 3D (3, 3x3), also on 2D meshes: a 2D gradient is (d/dx, d/dy, 0), an out-of-plane
component is z, the 2D curl of an ND field is (0, 0, curl).

``Library.element_type(formulation)`` is the entry point of the systems.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np

from ._expressions import KernelHelpers
from .errors import LibraryError


class Library:
    """The vocabulary of the element types, and the element type of a formulation. Never instantiated."""

    #: The finite element collections of the DOF fields (a scalar field has none: its internal collection is
    #: "scalar", one unknown per instance).
    FECS: ClassVar[tuple[str, ...]] = ("H1", "ND", "RT", "L2")
    #: The operators an operand of each collection supports.
    OPERATORS: ClassVar[dict[str, tuple[str, ...]]] = {
        "H1": ("value", "grad", "curl", "div"), "L2": ("value",), "ND": ("value", "curl"), "RT": ("value", "div"),
        "scalar": ("value",)}
    #: The kernel forms: stiffness, damping (first time derivative), mass (second), right-hand side, tangents.
    FORMS: ClassVar[tuple[str, ...]] = ("K", "C", "M", "F", "K_t", "C_t", "M_t")
    #: The geometries and their dimensions.
    GEOMETRIES: ClassVar[dict[str, int]] = {"3D": 3, "planar": 2}
    #: The Cartesian axes.
    AXES: ClassVar[str] = "xyz"
    #: The size of a shape quantity of a block in 3D (s value of a scalar, g gradient, v vector value, c curl,
    #: d divergence).
    QUANTITY_SIZE: ClassVar[dict[str, int]] = {"s": 1, "g": 3, "v": 3, "c": 3, "d": 1}
    #: The rank of a shape quantity (s, d: numbers; g, v, c: 3-vectors).
    QUANTITY_RANK: ClassVar[dict[str, int]] = {"s": 0, "d": 0, "g": 1, "v": 1, "c": 1}
    #: The Python built-ins an expression may call, and the matrix helpers of the expanded kernels.
    FUNCTIONS: ClassVar[dict[str, Any]] = {"abs": abs, "min": min, "max": max, **KernelHelpers.functions()}

    @classmethod
    def element_type(cls, formulation: Any) -> ElementType:
        """The element type of a formulation.

        Args:
            formulation: A named formulation (pytec3d.formulations: ``AV(dim=2, axisymmetric=True)``), a weak form
                (pytec3d.weakform.WeakForm), or an element type as it is.

        Returns:
            The element type (a named formulation's: built once).

        Raises:
            LibraryError: If it is none of these (or its definition is invalid).
        """
        if isinstance(formulation, ElementType):
            return formulation
        from .formulations import Formulation
        from .weakform import WeakForm
        if isinstance(formulation, Formulation):
            return formulation.element_type
        if isinstance(formulation, WeakForm):
            return formulation.element_type()
        raise LibraryError(f"unknown formulation {formulation!r}: a formulation of pytec3d.formulations "
                           "(AV(dim=3), TPhi(...), ReducedPhi()) or a WeakForm")

    @classmethod
    def element_types(cls) -> dict[str, ElementType]:
        """The element types of the shipped formulations, by name (``"AV(dim=3)"``)."""
        from .formulations import Formulation
        return {str(f): f.element_type for f in Formulation.shipped()}

    @classmethod
    def geometry_symbols(cls, geometry: str, axisymmetric: bool) -> tuple[str, ...]:
        """The symbols of a geometry, defined by the model at the quadrature points.

        Returns:
            The coordinates, the out-of-plane length ``lz`` (2D) and the radius ``r`` (axisymmetric: x).
        """
        return ("x", "y", "z") + (("lz",) if geometry == "planar" else ()) + (("r",) if axisymmetric else ())


# ---- the logical objects ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Frame:
    """The unit vector of a component and its derivatives, as expressions."""

    #: The unit vector.
    e: str
    #: Its gradient (None: zero).
    grad: str | None = None
    #: Its curl (None: zero).
    curl: str | None = None
    #: Its divergence (None: zero).
    div: str | None = None

    #: The Cartesian unit vectors.
    _UNITS: ClassVar[dict[str, str]] = {"x": "np.array([1.0, 0.0, 0.0])", "y": "np.array([0.0, 1.0, 0.0])",
                                        "z": "np.array([0.0, 0.0, 1.0])"}

    @classmethod
    def of_component(cls, component: str, axisymmetric: bool) -> Frame:
        """The frame of an H1 / L2 component label.

        Args:
            component: The label (``"z"``, ``"xy"``).
            axisymmetric: Whether the formulation is axisymmetric.

        Returns:
            Cartesian: constant unit vectors and unit tensors; axisymmetric: x = r, y the axis, z = -phi (at
            phi = 0).
        """
        if axisymmetric:
            return {"x": cls(cls._UNITS["x"], "np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]) / r",
                             None, "1 / r"),
                    "y": cls(cls._UNITS["y"]),
                    "z": cls(cls._UNITS["z"], "np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]) / r",
                             "np.array([0.0, -1.0, 0.0]) / r", None)}[component]
        unit = np.ones(1)
        for axis in component:
            e = np.zeros(3)
            e["xyz".index(axis)] = 1.0
            unit = np.kron(unit, e)
        return cls(f"np.array([{', '.join(repr(float(v)) for v in unit)}])")


@dataclass(frozen=True)
class DofField:
    """A physical field discretized by a finite element collection on the domains where it exists."""

    #: The field's name (a physical field: pytec3d.domains.Field).
    name: str
    #: Its rank.
    rank: int
    #: Its collection: H1, ND, RT, L2, or "scalar" (the flag: one unknown per instance).
    fec: str
    #: H1 / L2 vector or tensor: the active components ("z", "xy", ...); else ().
    components: tuple[str, ...]
    #: The domains where it exists.
    domains: frozenset[str]
    #: Scalar DOFs carried by the DOFs of another field on their domains (``"carrier"``: a cut's current, carried by
    #: T); None otherwise.
    carrier: str | None = None

    @property
    def scalar(self) -> bool:
        """A scalar DOF (the library flag ``"scalar": true``): one unknown per instance, a material of its domains."""
        return self.fec == "scalar"


@dataclass(frozen=True)
class Operand:
    """A DOF field under an operator."""

    #: The field.
    field: str
    #: "value", "grad", "curl" or "div".
    operator: str = "value"
    #: The order of its time derivative (output fields only).
    dt: int = 0

    def __str__(self) -> str:
        text = self.field if self.operator == "value" else f"{self.operator}({self.field})"
        for _ in range(self.dt):
            text = f"dt({text})"
        return text


@dataclass(frozen=True)
class Quantity:
    """A shape quantity of one block."""

    #: The field.
    field: str
    #: Its component (H1 / L2; "" otherwise).
    component: str
    #: The quantity: s, g, v, c or d (Library.QUANTITY_SIZE).
    quantity: str
    #: The order of its time derivative (output fields).
    dt: int = 0


@dataclass(frozen=True)
class Part:
    """One term of an expanded operand: ``L @ quantity``."""

    #: The quantity.
    quantity: Quantity
    #: The map: an expression of shape (operand size, quantity size); None: the identity.
    L: str | None


@dataclass(frozen=True)
class Term:
    """An expanded kernel on block quantities: ``test . D . trial`` (``test . d`` for F) with D = L_t^T C L_u
    (d = L_t^T c)."""

    #: The form.
    form: str
    #: The trial quantity (None: F).
    trial: Quantity | None
    #: The test quantity.
    test: Quantity
    #: The kernel's coefficient C: an expression.
    coeff: str
    #: Whether C is a number times the identity (else a tensor of the operands' ranks, as the matrix nt x nu).
    scalar: bool
    #: The size of the test operand.
    nt: int
    #: The size of the trial operand.
    nu: int
    #: The map of the test operand's part (None: the identity).
    lt: str | None
    #: The map of the trial operand's part (None: the identity).
    lu: str | None
    #: D as one expression (checked by its dummy evaluation).
    text: str
    #: The rank of D: the sum of the quantities' ranks.
    rank: int
    #: The domains of the kernel.
    domains: frozenset[str]


@dataclass(frozen=True)
class Kernel:
    """``test . coeff . trial`` integrated over some domains (``test . coeff`` for F)."""

    #: The form.
    form: str
    #: The trial operand (None: F).
    trial: Operand | None
    #: The test operand.
    test: Operand
    #: The coefficient: an expression of the element type.
    coeff: str
    #: Its rank.
    coeff_rank: int
    #: The declared domains, the supported ones and those of the fields.
    domains: frozenset[str]


@dataclass(frozen=True)
class Parameter:
    """A material property or an element load of an element type."""

    #: Its name.
    name: str
    #: Its rank.
    rank: int
    #: "material" (a material property) or "element" (an element load).
    source: str
    #: The domains where it is defined.
    domains: frozenset[str]
    #: Its default value (None: none).
    default: Any = None


@dataclass(frozen=True)
class Expression:
    """An expression of an element type."""

    #: Its name.
    name: str
    #: Its text.
    text: str
    #: Its rank.
    rank: int
    #: The domains where it is defined.
    domains: frozenset[str]
    #: The names it reads directly (constants, parameters, expressions, geometry).
    symbols: frozenset[str]


@dataclass(frozen=True)
class OutputTerm:
    """One term of an output field: ``sign * coeff (@ | *) operand``, an operand or a coefficient alone."""

    #: Its sign.
    sign: float
    #: The coefficient: an expression / parameter / load name (None: none).
    coeff: str | None
    #: "@" (a tensor coefficient), "*" or None.
    product: str | None
    #: The operand (None: none).
    operand: Operand | None
    #: The operand expanded on the blocks' quantities.
    parts: tuple[Part, ...] = ()


@dataclass(frozen=True)
class OutputField:
    """An output field of an element type."""

    #: Its name.
    name: str
    #: Its rank.
    rank: int
    #: domain -> its terms (no entry: the field vanishes there).
    terms: dict[str, tuple[OutputTerm, ...]]


@dataclass(frozen=True)
class BoundaryFlux:
    """A natural boundary flux of a formulation (``boundary_fluxes``): ``sign * int_boundary g . trace(w)`` on a
    field."""

    #: Its physical name (``J_in``).
    name: str
    #: The DOF field whose test functions it loads.
    field: str
    #: +1 or -1: makes g the physical quantity of the name.
    sign: int
    #: What it is (units, direction).
    description: str
    #: The rank of g: 0 (H1 scalar, RT: the normal trace) or 1 (H1 vector, ND: the tangential trace).
    rank: int = 0


@dataclass(frozen=True)
class PointLoad:
    """A load concentrated on a DOF (``point_loads``): ``sign * value`` in the right-hand side of a field."""

    #: Its name (``AMPS``, ``U``).
    name: str
    #: The DOF field it loads: H1 (at vertices) or scalar DOFs (at instances).
    field: str
    #: +1 or -1.
    sign: int
    #: What it is (units, direction).
    description: str
    #: The rank of the value: 0, or 1 for a vector H1 field (a component per block).
    rank: int = 0
    #: What the value is: "current" (into the DOF's row: AMPS, a 2D conductor's net current) or "voltage" (the
    #: right-hand side of an instance's voltage equation: U, a coil's terminal voltage). A circuit connects an instance
    #: through it: a current instance's unknown is its voltage, a voltage instance's unknown its current.
    quantity: str = "current"


@dataclass
class ElementType:
    """A formulation made concrete (see the module documentation)."""

    #: Its name (``"AV(dim=3)"``).
    name: str
    #: Its description.
    description: str
    #: "3D" or "planar".
    geometry: str
    #: Its time order: 0 static, 1 (C), 2 (M).
    time_order: int
    #: The domains it supports.
    supported_domains: frozenset[str]
    #: Whether it is axisymmetric.
    axisymmetric: bool = False
    #: Its constants, by name.
    constants: dict[str, Any] = field(default_factory=dict)
    #: Its material properties and element loads, by name.
    parameters: dict[str, Parameter] = field(default_factory=dict)
    #: Its expressions, by name, in dependency order.
    expressions: dict[str, Expression] = field(default_factory=dict)
    #: Its DOF fields, by name.
    dof_fields: dict[str, DofField] = field(default_factory=dict)
    #: Its kernels.
    kernels: list[Kernel] = field(default_factory=list)
    #: The kernels expanded on the blocks' quantities: what the forms lower to integrators.
    terms: list[Term] = field(default_factory=list)
    #: Its output fields, by name.
    output_fields: dict[str, OutputField] = field(default_factory=dict)
    #: The fields the nonlinear laws read where they differ from the output fields (``law_inputs``).
    law_inputs: dict[str, OutputField] = field(default_factory=dict)
    #: The natural boundary fluxes, by name (``boundary_fluxes``).
    boundary_fluxes: dict[str, BoundaryFlux] = field(default_factory=dict)
    #: The loads concentrated on a DOF, by name (``point_loads``).
    point_loads: dict[str, PointLoad] = field(default_factory=dict)
    #: Dummy values of the symbols (constants, parameters, expressions, geometry): the ranks of new expressions.
    samples: dict[str, Any] = field(default_factory=dict, repr=False)
    #: The nonlinear laws it accepts (pytec3d.formulations.laws.NonlinearLaw).
    laws: tuple[Any, ...] = ()
    #: The named formulation it is (pytec3d.formulations; None: a weak form of its own).
    formulation: Any = None
    #: The expanded operands, by operand (see :meth:`parts`).
    _parts: dict[Operand, tuple[Part, ...]] = field(default_factory=dict, repr=False)

    @property
    def dimension(self) -> int:
        """The dimension of its geometry."""
        return Library.GEOMETRIES[self.geometry]

    def law_input(self, name: str) -> OutputField:
        """The field a nonlinear law reads as its input: the output field, or its ``law_inputs`` redefinition."""
        return self.law_inputs.get(name) or self.output_fields[name]

    def forms(self) -> tuple[str, ...]:
        """The forms it has kernels of."""
        return tuple(f for f in Library.FORMS if any(k.form == f for k in self.kernels))

    def form_terms(self, form: str) -> list[Term]:
        """The expanded terms of a form (a tangent form falls back to its secant form when the type does not define
        it)."""
        if form.endswith("_t") and not any(k.form == form for k in self.kernels):
            form = form[:-2]
        return [t for t in self.terms if t.form == form]

    def form_kernels(self, form: str, domain: str | None = None) -> list[Kernel]:
        """The kernels of a form, in a domain or all (a tangent form falls back to its secant form when the type does
        not define it)."""
        if form.endswith("_t") and not any(k.form == form for k in self.kernels):
            form = form[:-2]
        return [k for k in self.kernels if k.form == form and (domain is None or domain in k.domains)]

    def symbol_rank(self, name: str) -> int | None:
        """The rank of a symbol: a parameter, an expression, a constant or a geometry symbol; None if unknown."""
        if name in self.parameters:
            return self.parameters[name].rank
        if name in self.expressions:
            return self.expressions[name].rank
        if name in self.constants:
            return np.ndim(self.constants[name])
        if name in Library.geometry_symbols(self.geometry, self.axisymmetric):
            return 0
        return None

    def expression_value(self, text: str) -> Any:
        """An expression of the symbols evaluated on their dummy values (its shape).

        Raises:
            LibraryError: If it cannot be evaluated.
        """
        scope = {"np": np, "pi": np.pi, "I": np.eye(3), **self.samples}
        try:
            with np.errstate(all="raise"):
                return eval(text, {"__builtins__": Library.FUNCTIONS}, scope)
        except Exception as err:  # noqa: BLE001
            raise LibraryError(f"{self.name}: '{text}': {err}") from None

    def expression_rank(self, text: str) -> int:
        """The rank of an expression of the symbols (evaluated on their dummy values).

        Raises:
            LibraryError: If it cannot be evaluated.
        """
        return int(np.ndim(self.expression_value(text)))

    def parts(self, op: Operand) -> tuple[Part, ...]:
        """An operand of a field as a sum of ``L @ quantity`` over its blocks' quantities (see the module
        documentation); expanded once.

        Args:
            op: The operand.

        Returns:
            Its parts.
        """
        if op in self._parts:
            return self._parts[op]
        f = self.dof_fields[op.field]
        axisym = self.axisymmetric

        def q(component: str, quantity: str) -> Quantity:
            return Quantity(f.name, component, quantity, op.dt)

        out: list[Part] = []
        if f.scalar:
            out = [Part(q("", "s"), None)]
        elif f.fec in ("ND", "RT"):
            out = [Part(q("", {"value": "v", "curl": "c", "div": "d"}[op.operator]), None)]
            if op.operator == "div" and axisym:   # the rotating in-plane basis: + v_r / r
                out.append(Part(q("", "v"), "_row(np.array([1.0, 0.0, 0.0]) / r)"))
        elif f.rank == 0:
            out = [Part(q("", "s" if op.operator == "value" else "g"), None)]
        else:
            for c in f.components:
                fr = Frame.of_component(c, axisym)
                if op.operator == "value":
                    out.append(Part(q(c, "s"), f"_col({fr.e})"))
                elif op.operator == "grad":
                    out.append(Part(q(c, "g"), f"_kron({fr.e})"))
                    if fr.grad:
                        out.append(Part(q(c, "s"), f"_flat({fr.grad})"))
                elif op.operator == "curl":
                    out.append(Part(q(c, "g"), f"_ncross({fr.e})"))
                    if fr.curl:
                        out.append(Part(q(c, "s"), f"_col({fr.curl})"))
                else:
                    out.append(Part(q(c, "g"), f"_row({fr.e})"))
                    if fr.div:
                        out.append(Part(q(c, "s"), f"_one({fr.div})"))
        self._parts[op] = tuple(out)
        return self._parts[op]
