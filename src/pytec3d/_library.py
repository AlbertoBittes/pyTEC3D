"""The element library (the JSON files of ``element_library/``: domains, fields, element types, nonlinear laws) parsed
into the logical objects of the solver.

An element type - a formulation, chosen when a system is made (``element_types.json``: ``Elem0``, ``Elem1``, ...,
after ``inherits`` is resolved section by section) - declares:

* ``geometry``: ``"3D"`` or ``"planar"`` (2D, the mesh in the x-y plane; ``lz`` the model's out-of-plane length), and
  ``axisymmetric`` (a flag): the fields of a body of revolution in cylindrical components. 3D: the H1 / L2 vector
  fields in components ``r``, ``phi``, ``z`` about the z axis (invariant under rotations about it, for rotational
  periodicity). 2D: x is the radius ``r``, y the axis, z = -phi (the meridian plane phi = 0, where the Cartesian and
  the cylindrical components agree); ``lz`` the fraction of the revolution. Kernels and output fields are written once,
  in Cartesian components (the material tensors too): the parser expands their operands on the components' frame - the
  frame's derivatives (grad e_r = e_phi e_phi^T / r, ...) add terms of the components' values - into ``terms``
  (below). The axis of a 3D axisymmetric formulation is the system's (``axis``: a cylindrical coordinate system,
  default the z axis); the components ``r``, ``phi``, ``z`` are along ``e_r``, ``e_phi`` and the axis ``e_a``.
  Built-in symbols: ``dl`` (2D: the out-of-plane measure, ``lz`` planar, ``lz * 2 * pi * r`` axisymmetric; the
  kernels write it explicitly), ``e_r``, ``e_phi``, ``e_a`` (3D axisymmetric: at the points);
* ``dof_fields``: physical fields of ``fields.json`` (scalar, vector, tensor) discretized by a finite element collection
  ``fec``: ``H1`` / ``L2`` (scalar families: one scalar block per active component, ``components`` - all the
  components of the mesh dimension by default), ``ND`` / ``RT`` (vector fields); or the flag ``"scalar": true`` (no
  ``fec``): one scalar unknown per instance - a material of its domains - not a field on the mesh (a coil's voltage,
  a conductor's potential); with ``"carrier": <an ND field>`` the scalar is carried by that field's DOFs on its
  domain (a cut layer's current ICUT: T = I grad(zeta) in the layer, _blocks.py);
* ``parameters`` (the properties of the materials, per region) and ``element_loads`` (element arrays);
* ``constants`` and ``expressions``: NumPy expressions of constants, parameters, loads, other expressions, ``np``,
  ``pi``, ``I`` (3x3 identity) and the coordinates ``x``, ``y``, ``z`` (plus ``lz`` / ``r`` by geometry). Their rank
  is declared by ``[]`` suffixes and checked by evaluating them on dummy values;
* ``dof_kernels`` by form: ``K``, ``C`` (first time derivative), ``M`` (second), ``F`` (right-hand side) and the
  tangents ``K_t``, ``C_t``, ``M_t`` (the Jacobian of the residual of the form; the form itself when absent). A kernel
  is ``test . coeff . trial`` (``test . coeff`` for ``F``); ``coeff`` is any expression (``"1"`` by default);
* ``output_fields``: per domain, sums of ``coefficient @ operand`` (tensor), ``coefficient * operand``, operands or
  coefficients alone; ``"0"`` where the field vanishes;
* ``boundary_fluxes``: the natural boundary fluxes the analysis may impose (``set_boundary_flux``), by physical name:
  ``{"J_in": {"field": "V", "sign": 1, "description": ...}}`` - the flux g enters the right-hand side of the field's
  test functions as ``sign * int_boundary g . trace(w)`` (times ``dl`` in 2D, as the kernels), the sign making g the
  physical quantity of the name (a current density entering a conductor). By the field's space: H1 scalar (g scalar,
  ``w``), H1 vector (g a vector, its component per block), ND (g a vector, the tangential trace: a surface current),
  RT (g scalar, the normal trace ``w . n``: oriented by the boundary elements);
* ``point_loads``: the loads concentrated on a DOF that the analysis may impose (``set_point_load``), by name:
  ``{"AMPS": {"field": "V", "sign": 1, "description": ...}}`` - ``sign * value`` added to the right-hand side: on an
  H1 field at the selected vertices (the vertex DOF: the H1 bases are nodal; a vector field takes a vector, its
  component per block), on scalar DOFs at an instance (a material: ``CURR`` the current of a coil);
* ``law_inputs``: an output field as the nonlinear laws read it, redefined on some domains (the same syntax, by domain
  only; the output field elsewhere): the reversible flux density B - mu0 M of a magnet (B = B_rev(H) + mu0 M, M the
  remanent magnetization), the argument of its reluctivity law, not B itself.

Expansion. An operand of a field is a sum of ``L @ q`` over the shape quantities q of its blocks (value s, gradient g of
an H1 / L2 component or scalar; vector value v, curl c, divergence d of ND / RT): an H1 / L2 component u of unit vector
e gives value ``e u``, gradient ``e (x) grad u + u grad e``, curl ``grad u x e + u curl e``, divergence ``e . grad u +
u div e`` (the frame terms vanish for Cartesian components); a 2D axisymmetric ND / RT field adds ``v_r / r`` to its
divergence. A kernel ``test . C . trial`` becomes the terms ``q_t . (L_t^T C L_u) . q_u`` over the parts of its two
operands (``terms``, the coefficient an expression with the helpers of _expressions.py); an output field's operands
keep their parts (``OutputTerm.parts``).

Vectors and tensors are always 3D (3, 3x3), also on 2D meshes: a 2D gradient is (d/dx, d/dy, 0), an out-of-plane
component is z, the 2D curl of an ND field is (0, 0, curl).

``Library`` is the entry point: ``Library.element_type("Elem8")``, ``Library.element_types()``, ``Library.parse(...)``.
"""

from __future__ import annotations

import ast
import json
import re
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from functools import cache
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from ._expressions import KernelHelpers
from .errors import LibraryError


class Library:
    """The element library: its vocabulary and its parsed contents. Never instantiated: class attributes and methods.
    """

    #: The finite element collections of the DOF fields (a field with ``"scalar": true`` has none: its internal
    #: collection is "scalar", one unknown per instance).
    FECS: ClassVar[tuple[str, ...]] = ("H1", "ND", "RT", "L2")
    #: The operators an operand of each collection supports.
    OPERATORS: ClassVar[dict[str, tuple[str, ...]]] = {
        "H1": ("value", "grad", "curl", "div"), "L2": ("value",), "ND": ("value", "curl"), "RT": ("value", "div"),
        "scalar": ("value",)}
    #: The kernel forms: stiffness, damping (first time derivative), mass (second), right-hand side, tangents.
    FORMS: ClassVar[tuple[str, ...]] = ("K", "C", "M", "F", "K_t", "C_t", "M_t")
    #: The geometries and their dimensions.
    GEOMETRIES: ClassVar[dict[str, int]] = {"3D": 3, "planar": 2}
    #: The kinds of the fields of fields.json and their ranks.
    RANKS: ClassVar[dict[str, int]] = {"scalar": 0, "vector": 1, "tensor": 2}
    #: The Cartesian axes.
    AXES: ClassVar[str] = "xyz"
    #: The cylindrical components of the H1 / L2 vector fields of a 3D axisymmetric type: A_r, A_phi, A_z.
    CYLINDRICAL: ClassVar[tuple[str, ...]] = ("r", "phi", "z")
    #: The vector symbols of the 3D axisymmetric geometry: the cylindrical frame at the point (about the axis of the
    #: formulation: the radial and azimuthal unit vectors, the axis).
    FRAME_VECTORS: ClassVar[tuple[str, ...]] = ("e_r", "e_phi", "e_a")
    #: The size of a shape quantity of a block in 3D (s value of a scalar, g gradient, v vector value, c curl,
    #: d divergence).
    QUANTITY_SIZE: ClassVar[dict[str, int]] = {"s": 1, "g": 3, "v": 3, "c": 3, "d": 1}
    #: The rank of a shape quantity (s, d: numbers; g, v, c: 3-vectors).
    QUANTITY_RANK: ClassVar[dict[str, int]] = {"s": 0, "d": 0, "g": 1, "v": 1, "c": 1}
    #: The Python built-ins an expression may call, and the matrix helpers of the expanded kernels.
    FUNCTIONS: ClassVar[dict[str, Any]] = {"abs": abs, "min": min, "max": max, **KernelHelpers.functions()}

    @classmethod
    def element_type(cls, name_or_index: str | int) -> ElementType:
        """An element type (a formulation) of the library.

        Args:
            name_or_index: Its name (``"Elem3"``) or its index (3).

        Returns:
            The element type.

        Raises:
            LibraryError: If there is no such type (or the library is invalid).
        """
        name = f"Elem{name_or_index}" if isinstance(name_or_index, int) else name_or_index
        types = cls.element_types()
        if name not in types:
            raise LibraryError(f"unknown element type '{name}'")
        return types[name]

    @classmethod
    @cache
    def element_types(cls) -> dict[str, ElementType]:
        """All the element types of the library, by name: inheritance resolved, validated (with the laws); parsed once.

        Raises:
            LibraryError: If the library is invalid.
        """
        types = cls.parse(cls.json("element_types.json")["element_types"])
        Parser.check_laws(types)
        return types

    @classmethod
    def parse(cls, definitions: dict[str, dict[str, Any]]) -> dict[str, ElementType]:
        """Element types from their JSON definitions.

        Args:
            definitions: The definitions by name (``Elem<index>``), with ``inherits``.

        Returns:
            The element types by name.

        Raises:
            LibraryError: If a name is not ``Elem<index>`` or a definition is invalid.
        """
        out = {}
        for name, d in Parser.resolve(definitions).items():
            m = re.fullmatch(r"Elem(\d+)", name)
            if not m:
                raise LibraryError(f"element type '{name}': the names are Elem<index>")
            out[name] = Parser(name, int(m.group(1)), d).parse()
        return out

    @classmethod
    @cache
    def domains(cls) -> tuple[str, ...]:
        """The domains of the library (domains.json), by index."""
        return tuple(cls.json("domains.json")["domains"])

    @classmethod
    def domain_name(cls, name_or_index: str | int) -> str:
        """A domain's name, from its name or its index in domains.json."""
        return cls.domains()[name_or_index] if isinstance(name_or_index, int) else str(name_or_index)

    @classmethod
    @cache
    def field_ranks(cls) -> dict[str, int]:
        """The physical fields of fields.json and their ranks (0 scalar, 1 vector, 2 tensor).

        Raises:
            LibraryError: If a field has an unknown kind.
        """
        out = {}
        for name, kind in cls.json("fields.json").items():
            if kind not in cls.RANKS:
                raise LibraryError(f"fields.json: '{name}': unknown kind '{kind}' ({', '.join(cls.RANKS)})")
            out[name] = cls.RANKS[kind]
        return out

    @classmethod
    @cache
    def law_bindings(cls) -> dict[str, LawBinding]:
        """The nonlinear laws of the library (nonlinear_laws.json) and the coefficients they replace, by name."""
        out = {}
        for name, d in cls.json("nonlinear_laws.json")["nonlinear_laws"].items():
            coeffs = {cls.key(k)[0]: "tangent" in v for k, v in d["coefficients"].items()}
            types = tuple(d["element_types"]) if "element_types" in d else None
            out[name] = LawBinding(name, types, d["input"], coeffs)
        return out

    @classmethod
    def data_dir(cls) -> Path:
        """The directory of the JSON files of the element library (in the package)."""
        return Path(__file__).resolve().parent / "element_library"

    @classmethod
    @cache
    def json(cls, name: str) -> dict[str, Any]:
        """A JSON file of the element library, read once."""
        return json.loads((cls.data_dir() / name).read_text())

    @staticmethod
    def key(text: str) -> tuple[str, int]:
        """A name with its rank suffix: ``"nu[][]"`` -> ``("nu", 2)``.

        Raises:
            LibraryError: If it is not a name followed by ``[]`` pairs.
        """
        m = re.fullmatch(r"(\w+)((?:\[\])*)", text)
        if not m:
            raise LibraryError(f"bad name '{text}'")
        return m.group(1), len(m.group(2)) // 2

    @classmethod
    def geometry_symbols(cls, geometry: str, axisymmetric: bool) -> tuple[str, ...]:
        """The symbols of a geometry, defined by the model at the quadrature points.

        Returns:
            The coordinates, the out-of-plane length ``lz`` (2D), the radius ``r`` (axisymmetric: the distance to the
            axis in 3D, x in 2D) and, 3D axisymmetric, the frame vectors ``e_r``, ``e_phi``, ``e_a``.
        """
        out = ("x", "y", "z") + (("lz",) if geometry == "planar" else ()) + (("r",) if axisymmetric else ())
        return out + (cls.FRAME_VECTORS if axisymmetric and geometry == "3D" else ())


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
    def of_component(cls, component: str, dimension: int, axisymmetric: bool) -> Frame:
        """The frame of an H1 / L2 component label.

        Args:
            component: The label (``"z"``, ``"xy"``, ``"phi"``).
            dimension: The dimension of the formulation.
            axisymmetric: Whether the formulation is axisymmetric.

        Returns:
            Cartesian: constant unit vectors and unit tensors; 3D axisymmetric: r, phi, z about the axis; 2D
            axisymmetric: x = r, y the axis, z = -phi (at phi = 0).
        """
        if axisymmetric and dimension == 3:   # (the axis of the formulation: e_a)
            return {"r": cls("e_r", "np.outer(e_phi, e_phi) / r", None, "1 / r"),
                    "phi": cls("e_phi", "-np.outer(e_r, e_phi) / r", "e_a / r", None),
                    "z": cls("e_a")}[component]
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

    #: The field's name (fields.json).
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
class LawBinding:
    """The coefficients a nonlinear law replaces (secant: the coefficient, tangent: ``<name>_t``)."""

    #: The law's name.
    name: str
    #: The element types it applies to (None: every type defining its coefficients).
    element_types: tuple[str, ...] | None
    #: The output field the law reads.
    input: str
    #: coefficient -> whether the law gives its tangent.
    coefficients: dict[str, bool]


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

    #: Its name (``AMPS``, ``CURR``).
    name: str
    #: The DOF field it loads: H1 (at vertices) or scalar DOFs (at instances).
    field: str
    #: +1 or -1.
    sign: int
    #: What it is (units, direction).
    description: str
    #: The rank of the value: 0, or 1 for a vector H1 field (a component per block).
    rank: int = 0


@dataclass
class ElementType:
    """A formulation of the library (see the module documentation)."""

    #: Its name (``Elem8``).
    name: str
    #: Its index (8).
    index: int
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
            return 1 if name in Library.FRAME_VECTORS else 0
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
        dim, axisym = self.dimension, self.axisymmetric

        def q(component: str, quantity: str) -> Quantity:
            return Quantity(f.name, component, quantity, op.dt)

        out: list[Part] = []
        if f.scalar:
            out = [Part(q("", "s"), None)]
        elif f.fec in ("ND", "RT"):
            out = [Part(q("", {"value": "v", "curl": "c", "div": "d"}[op.operator]), None)]
            if op.operator == "div" and axisym and dim == 2:   # the rotating in-plane basis: + v_r / r
                out.append(Part(q("", "v"), "_row(np.array([1.0, 0.0, 0.0]) / r)"))
        elif f.rank == 0:
            out = [Part(q("", "s" if op.operator == "value" else "g"), None)]
        else:
            for c in f.components:
                fr = Frame.of_component(c, dim, axisym)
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


# ---- the parser ------------------------------------------------------------------------------------------------------

class Parser:
    """Parses one resolved element type definition (``parse``); its static methods resolve and check the library."""

    #: The values of the rank of the dummy symbols (a generic tensor of any other rank).
    _DUMMY: ClassVar[dict[int, Any]] = {0: 1.25, 1: np.array([0.3, -0.7, 1.1]),
                                        2: np.array([[2.0, 0.1, 0.2], [0.15, 3.0, 0.3], [0.25, 0.35, 4.0]])}
    #: The dummy values of the frame vectors (a unit frame).
    _FRAME_DUMMY: ClassVar[dict[str, np.ndarray]] = {"e_r": np.array([0.6, 0.8, 0.0]),
                                                     "e_phi": np.array([-0.8, 0.6, 0.0]),
                                                     "e_a": np.array([0.0, 0.0, 1.0])}
    #: An operator applied to an operand.
    _OPERAND: ClassVar[re.Pattern] = re.compile(r"^(grad|curl|div|dt)\((.*)\)$")
    #: The index picking the value of a (test size, trial size) matrix (sizes 1: a number, a vector).
    _PICK: ClassVar[dict[tuple[int, int], str]] = {(1, 1): "[0, 0]", (1, 3): "[0]", (3, 1): "[:, 0]", (3, 3): ""}

    def __init__(self, name: str, index: int, d: dict[str, Any]) -> None:
        """Start parsing a definition.

        Args:
            name: The type's name.
            index: Its index.
            d: Its definition, inheritance resolved.

        Raises:
            LibraryError: If its geometry is unknown, or it uses keys of the old library format.
        """
        geometry = d.get("geometry")
        if geometry in ("cyclic", "axisymmetric"):
            raise LibraryError(f"{name}: geometry '{geometry}' of the old library format: geometry 3D / planar with "
                               "axisymmetric: true")
        if geometry not in Library.GEOMETRIES:
            raise LibraryError(f"{name}: geometry '{geometry}' ({', '.join(Library.GEOMETRIES)})")
        axisymmetric = d.get("axisymmetric", False)
        if not isinstance(axisymmetric, bool):
            raise LibraryError(f"{name}: axisymmetric is true or false")
        old = set(d) & {"dimension", "out_of_plane_length", "nodal_loads", "second_order", "dof_loads"}
        if old:
            raise LibraryError(f"{name}: keys of the old library format {sorted(old)}")
        #: The definition.
        self.d = d
        #: The prefix of the error messages.
        self.where = name
        #: All the domains of the library.
        self.all = frozenset(Library.domains())
        #: The element type being built.
        self.t = ElementType(name=name, index=index, description=str(d.get("description", "")), geometry=geometry,
                             time_order=int(d.get("time_order", 1)), axisymmetric=axisymmetric,
                             supported_domains=self._domain_set({"domain": d["domains"]} if "domains" in d else None,
                                                                self.all, name))
        #: The dummy values of the symbols defined so far.
        self.values: dict[str, Any] = {"np": np, "pi": np.pi, "I": np.eye(3)}

    def parse(self) -> ElementType:
        """Parse the definition, section by section.

        Returns:
            The element type.

        Raises:
            LibraryError: If the definition is invalid.
        """
        self._constants()
        self._parameters()
        self._expressions()
        self._dof_fields()
        self._boundary_fluxes()
        self._point_loads()
        self._kernels()
        self._terms()
        self._outputs()
        self.t.samples = {k: v for k, v in self.values.items() if k not in ("np", "pi", "I")}
        return self.t

    @staticmethod
    def resolve(definitions: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        """The definitions with ``inherits`` resolved: each section of a type replaces its parent's entries key by key.

        Raises:
            LibraryError: If a parent is unknown or the inheritance has a cycle.
        """
        resolved: dict[str, dict[str, Any]] = OrderedDict()

        def resolve(name: str, chain: tuple[str, ...]) -> dict[str, Any]:
            if name in resolved:
                return resolved[name]
            if name in chain:
                raise LibraryError(f"element type '{name}': inheritance cycle {' -> '.join(chain + (name,))}")
            definition = definitions[name]
            parent_name = definition.get("inherits")
            if parent_name is None:
                out = dict(definition)
            else:
                if parent_name not in definitions:
                    raise LibraryError(f"element type '{name}' inherits the unknown type '{parent_name}'")
                out = {k: (dict(v) if isinstance(v, dict) else v)
                       for k, v in resolve(parent_name, chain + (name,)).items()}
                for key, value in definition.items():
                    if isinstance(value, dict) and isinstance(out.get(key), dict):
                        out[key] = {**out[key], **value}
                    else:
                        out[key] = value
            out.pop("inherits", None)
            resolved[name] = out
            return out

        for name in definitions:
            resolve(name, ())
        return resolved

    @staticmethod
    def check_laws(types: dict[str, ElementType]) -> None:
        """Check the nonlinear laws against the element types.

        Raises:
            LibraryError: If a law names an unknown type, has nothing to replace on a type it lists, misses a tangent
                expression, or reads an input that is not an output field.
        """
        for law in Library.law_bindings().values():
            for tname in law.element_types or ():
                if tname not in types:
                    raise LibraryError(f"law '{law.name}': unknown element type '{tname}'")
            for t in types.values():
                present = [c for c in law.coefficients if c in t.expressions or c in t.parameters]
                if law.element_types is None:
                    if not present:
                        continue
                elif t.name not in law.element_types:
                    continue
                elif not present:
                    raise LibraryError(f"law '{law.name}' on {t.name}: none of {sorted(law.coefficients)} to replace")
                for c in present:
                    if law.coefficients[c] and f"{c}_t" not in t.expressions:
                        raise LibraryError(f"law '{law.name}' on {t.name}: no tangent expression '{c}_t'")
                if law.input not in t.output_fields:
                    raise LibraryError(f"law '{law.name}' on {t.name}: input '{law.input}' is not an output field")

    # ---- symbols ------------------------------------------------------------------------------------------------

    def _constants(self) -> None:
        """The constants, and the dummy values of the geometry symbols."""
        for key, value in self.d.get("constants", {}).items():
            cname, rank = Library.key(key)
            v = eval(value, {"np": np, "pi": np.pi}) if isinstance(value, str) else np.asarray(value, dtype=float)
            if np.ndim(v) != rank:
                raise LibraryError(f"{self.where}: constant '{key}' is of rank {np.ndim(v)}")
            self.t.constants[cname] = v
            self.values[cname] = v
        for s in Library.geometry_symbols(self.t.geometry, self.t.axisymmetric):
            self.values[s] = self._FRAME_DUMMY[s].copy() if s in self._FRAME_DUMMY else 0.7

    def _parameters(self) -> None:
        """The material properties and the element loads."""
        ranks = Library.field_ranks()
        for section, source in (("parameters", "material"), ("element_loads", "element")):
            for key, spec in self.d.get(section, {}).items():
                if section == "element_loads":
                    if key not in ranks:
                        raise LibraryError(f"{self.where}: element load '{key}' is not a field of fields.json")
                    pname, rank = key, ranks[key]
                else:
                    pname, rank = Library.key(key)
                self._new_symbol(pname)
                default = (spec or {}).get("default")
                if default is not None and np.ndim(default) != rank:
                    raise LibraryError(f"{self.where}: parameter '{key}': default of rank {np.ndim(default)}")
                self.t.parameters[pname] = Parameter(pname, rank, source,
                                                     self._domain_set(spec, self.all, f"{self.where}: {key}"), default)
                self.values[pname] = np.copy(self._DUMMY[rank]) if rank in self._DUMMY else np.full((3,) * rank, 0.5)

    def _new_symbol(self, name: str) -> None:
        """Check that a symbol is new (not reserved, not defined twice)."""
        if name in self.values or name in self.t.parameters or name in self.t.expressions:
            raise LibraryError(f"{self.where}: '{name}' is defined twice (or is a reserved symbol)")

    def _expressions(self) -> None:
        """The expressions (with the built-in ones of the geometry), evaluated in dependency order on the dummy
        values: their ranks checked."""
        builtins = {"dl": "lz * 2 * pi * r" if self.t.axisymmetric else "lz"} if self.t.geometry == "planar" else {}
        specs = {}
        for key, spec in {**builtins, **self.d.get("expressions", {})}.items():
            if key in builtins and key in self.d.get("expressions", {}):
                raise LibraryError(f"{self.where}: '{key}' is a built-in expression of the geometry")
            ename, rank = Library.key(key)
            self._new_symbol(ename)
            text = spec if isinstance(spec, str) else spec["value"]
            where = f"{self.where}: expression '{ename}'"
            specs[ename] = Expression(ename, text, rank, self._domain_set(spec, self.all, where),
                                      self._names(text, where))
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
        except Exception as err:  # noqa: BLE001 - any failure of the dummy evaluation is a library error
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
        ranks = Library.field_ranks()
        for fname, spec in self.d.get("dof_fields", {}).items():
            spec = spec or {}
            where = f"{self.where}: DOF field '{fname}'"
            if fname not in ranks:
                raise LibraryError(f"{where}: not a field of fields.json")
            if fname in self.values or fname in self.t.parameters or fname in self.t.expressions:
                raise LibraryError(f"{where}: the name is also a parameter / expression of the type")
            unknown = set(spec) - {"fec", "components", "domain", "scalar", "carrier"}
            if unknown:
                raise LibraryError(f"{where}: unknown keys {sorted(unknown)}")
            fec, rank = spec.get("fec"), ranks[fname]
            if fec == "global":
                raise LibraryError(f"{where}: fec 'global' is the flag \"scalar\": true now")
            if "scalar" in spec:
                if spec["scalar"] is not True or "fec" in spec or "components" in spec:
                    raise LibraryError(f"{where}: \"scalar\": true, without fec or components")
                if rank != 0:
                    raise LibraryError(f"{where}: a scalar DOF is a scalar field of fields.json")
                fec = "scalar"
            elif fec not in Library.FECS:
                raise LibraryError(f"{where}: fec '{fec}' ({', '.join(Library.FECS)}), or \"scalar\": true")
            if fec in ("ND", "RT") and rank != 1:
                raise LibraryError(f"{where}: {fec} discretizes vector fields only")
            if fec in ("H1", "L2"):
                components = self._components(rank, spec.get("components"), where)
            elif "components" in spec:
                raise LibraryError(f"{where}: components are for H1 / L2 fields")
            else:
                components = ()
            doms = self._domain_set(spec, self.all, where) & self.t.supported_domains
            if not doms:
                raise LibraryError(f"{where}: no supported domain")
            carrier = spec.get("carrier")
            if carrier is not None:
                if fec != "scalar":
                    raise LibraryError(f"{where}: a carrier carries scalar DOFs only")
                c = self.t.dof_fields.get(carrier)
                if c is None or c.fec != "ND":
                    raise LibraryError(f"{where}: the carrier {carrier!r} is an ND field of the type, declared before")
                if not doms <= c.domains:
                    raise LibraryError(f"{where}: its domains are domains of its carrier {carrier}")
            self.t.dof_fields[fname] = DofField(fname, rank, fec, components, doms, carrier)

    def _boundary_fluxes(self) -> None:
        """The natural boundary fluxes: on H1 (scalar or vector), ND or RT DOF fields."""
        for name, spec in self.d.get("boundary_fluxes", {}).items():
            spec = spec or {}
            where = f"{self.where}: boundary flux '{name}'"
            unknown = set(spec) - {"field", "sign", "description"}
            if unknown:
                raise LibraryError(f"{where}: unknown keys {sorted(unknown)}")
            f = self.t.dof_fields.get(spec.get("field"))
            if f is None:
                raise LibraryError(f"{where}: field {spec.get('field')!r} is not a DOF field of the type")
            if f.fec not in ("H1", "ND", "RT"):
                raise LibraryError(f"{where}: on H1, ND or RT fields (an {f.fec} field has no boundary trace)")
            if f.fec == "H1" and f.rank > 1:
                raise LibraryError(f"{where}: on scalar or vector H1 fields")
            sign = spec.get("sign", 1)
            if sign not in (1, -1):
                raise LibraryError(f"{where}: sign 1 or -1")
            rank = 1 if f.fec == "ND" or (f.fec == "H1" and f.rank == 1) else 0
            self.t.boundary_fluxes[name] = BoundaryFlux(name, f.name, int(sign), str(spec.get("description", "")),
                                                        rank)

    def _point_loads(self) -> None:
        """The loads concentrated on a DOF: on H1 (scalar or vector) fields or scalar DOFs."""
        for name, spec in self.d.get("point_loads", {}).items():
            spec = spec or {}
            where = f"{self.where}: point load '{name}'"
            unknown = set(spec) - {"field", "sign", "description"}
            if unknown:
                raise LibraryError(f"{where}: unknown keys {sorted(unknown)}")
            f = self.t.dof_fields.get(spec.get("field"))
            if f is None:
                raise LibraryError(f"{where}: field {spec.get('field')!r} is not a DOF field of the type")
            if not (f.scalar or (f.fec == "H1" and f.rank <= 1)):
                raise LibraryError(f"{where}: on H1 (scalar or vector) fields or scalar DOFs (an {f.fec} field has no "
                                   f"vertex DOFs)")
            sign = spec.get("sign", 1)
            if sign not in (1, -1):
                raise LibraryError(f"{where}: sign 1 or -1")
            self.t.point_loads[name] = PointLoad(name, f.name, int(sign), str(spec.get("description", "")),
                                                 1 if f.fec == "H1" and f.rank == 1 else 0)

    def _components(self, rank: int, given: list[str] | None, where: str) -> tuple[str, ...]:
        """The active components of an H1 / L2 field: those given (checked), or all of them by default."""
        dimension, axisymmetric = self.t.dimension, self.t.axisymmetric
        if axisymmetric and rank > 1:
            raise LibraryError(f"{where}: an axisymmetric type has scalar or vector H1 / L2 fields only")
        if axisymmetric and dimension == 3 and not (rank == 0 and given is None):   # cylindrical components
            out = Library.CYLINDRICAL if given is None else tuple(given)
            if not out or len(set(out)) != len(out) or set(out) - set(Library.CYLINDRICAL):
                raise LibraryError(f"{where}: components {list(out)}: distinct cylindrical components among r, phi, z")
            return out
        if given is None:
            axes = Library.AXES[:dimension]
            if rank == 0:
                return ()
            if rank == 1:
                return tuple(axes)
            return tuple(a + b for a in axes for b in axes)
        if rank == 0:
            raise LibraryError(f"{where}: a scalar field has no components")
        out = tuple(given)
        if not out or len(set(out)) != len(out) or any(len(c) != rank or set(c) - set(Library.AXES) for c in out):
            raise LibraryError(f"{where}: components {list(given)}: distinct labels of {rank} axes among x, y, z")
        return out

    # ---- kernels ------------------------------------------------------------------------------------------------

    def _operand(self, text: str, where: str, allow_dt: bool = False) -> Operand:
        """An operand from its text: ``curl(A)``, ``dt(grad(V))``, ``T``."""
        operator, dt, inner = "value", 0, text.strip()
        while (m := self._OPERAND.match(inner)) is not None:
            if m.group(1) == "dt":
                dt += 1
            else:
                if operator != "value":
                    raise LibraryError(f"{where}: operand '{text}': two operators")
                operator = m.group(1)
            inner = m.group(2).strip()
        if dt and not allow_dt:
            raise LibraryError(f"{where}: operand '{text}': a time derivative is the form (C, M), not dt()")
        return Operand(inner, operator, dt)

    def _operand_rank(self, op: Operand, where: str) -> int:
        """The rank of an operand (its operator checked against its field's collection)."""
        f = self.t.dof_fields.get(op.field)
        if f is None:
            raise LibraryError(f"{where}: '{op.field}' is not a DOF field of the type")
        if op.operator not in Library.OPERATORS[f.fec]:
            raise LibraryError(f"{where}: {op.operator}({op.field}) is not defined on {f.fec}")
        if op.operator in ("curl", "div") and f.rank != 1:
            raise LibraryError(f"{where}: {op.operator}({op.field}) of a field of rank {f.rank}")
        return {"value": f.rank, "grad": f.rank + 1, "curl": 1, "div": 0}[op.operator]

    def _kernels(self) -> None:
        """The kernels of each form (their coefficient's rank checked against the operands')."""
        for form, specs in self.d.get("dof_kernels", {}).items():
            if form not in Library.FORMS:
                raise LibraryError(f"{self.where}: unknown kernel form '{form}' ({', '.join(Library.FORMS)})")
            needed = {"C": 1, "C_t": 1, "M": 2, "M_t": 2}.get(form, 0)
            if self.t.time_order < needed:
                raise LibraryError(f"{self.where}: form {form} in a type of time order {self.t.time_order}")
            for i, spec in enumerate(specs):
                where = f"{self.where}: {form}[{i}]"
                unknown = set(spec) - {"trial", "test", "coeff", "domain"}
                if unknown:
                    raise LibraryError(f"{where}: unknown keys {sorted(unknown)}")
                if "test" not in spec or (form == "F") == ("trial" in spec):
                    raise LibraryError(f"{where}: a test and a trial ({form == 'F' and 'no trial in F' or 'trial'})")
                test = self._operand(spec["test"], where)
                trial = self._operand(spec["trial"], where) if "trial" in spec else None
                coeff = str(spec.get("coeff", "1")).strip()
                rt = self._operand_rank(test, where)
                ru = self._operand_rank(trial, where) if trial else None
                rc = np.ndim(self._evaluate(coeff, f"{form}[{i}] coefficient"))
                ok = rc == rt if trial is None else (rc == rt + ru or (rc == 0 and rt == ru))
                if not ok:
                    raise LibraryError(f"{where}: coefficient '{coeff}' of rank {rc} between a test of rank {rt}"
                                       + (f" and a trial of rank {ru}" if trial else ""))
                doms = (self._domain_set(spec, self.all, where) & self.t.supported_domains
                        & self.t.dof_fields[test.field].domains)
                if trial is not None:
                    doms &= self.t.dof_fields[trial.field].domains
                if not doms:
                    raise LibraryError(f"{where}: no domain where the kernel and its fields exist")
                self._check_available(coeff, doms, f"{form}[{i}] coefficient '{coeff}'")
                self.t.kernels.append(Kernel(form, trial, test, coeff, rc, doms))

    # ---- expansion ----------------------------------------------------------------------------------------------

    def _terms(self) -> None:
        """The kernels expanded on the blocks' quantities (see the module documentation); each coefficient checked by
        its dummy evaluation."""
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
                    self._term(k, pt, pu, scalar, nt, 3 ** ru, self._bilinear_text(k.coeff, k.coeff_rank, rt, ru, pt,
                                                                                    pu))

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
        for fname, spec in self.d.get("output_fields", {}).items():
            self.t.output_fields[fname] = self._field(fname, spec or {}, f"{self.where}: output field '{fname}'")
        for fname, spec in self.d.get("law_inputs", {}).items():
            where = f"{self.where}: law input '{fname}'"
            if fname not in self.t.output_fields:
                raise LibraryError(f"{where}: not an output field of the type")
            if "value" in (spec or {}) or "domain" in (spec or {}):
                raise LibraryError(f"{where}: by domain only (the output field elsewhere)")
            own = self._field(fname, spec or {}, where)
            base = self.t.output_fields[fname]
            terms = {d: t for d, t in base.terms.items() if d not in (spec or {})}
            self.t.law_inputs[fname] = OutputField(fname, base.rank, {**terms, **own.terms})

    def _field(self, fname: str, spec: dict[str, Any], where: str) -> OutputField:
        """An output field from its definition (``value`` and per domain texts)."""
        ranks = Library.field_ranks()
        if fname not in ranks:
            raise LibraryError(f"{where}: not a field of fields.json")
        exprs = {k: v for k, v in spec.items() if k in self.all or k == "value"}
        unknown = set(spec) - set(exprs) - {"domain"}
        if unknown:
            raise LibraryError(f"{where}: unknown keys {sorted(unknown)}")
        field_doms = self._domain_set(spec, self.all, where) & self.t.supported_domains
        explicit = {k for k in exprs if k != "value"}
        terms: dict[str, tuple[OutputTerm, ...]] = {}
        for key, text in exprs.items():
            doms = frozenset({key}) & field_doms if key != "value" else field_doms - explicit
            if not doms:
                continue
            parsed = tuple(self._output_terms(str(text), f"{where} = {text}", ranks[fname]))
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
        return OutputField(fname, ranks[fname], terms)

    def _output_terms(self, text: str, where: str, rank: int) -> list[OutputTerm]:
        """The terms of an output field's text: a sum of [coefficient @ / *] operand terms (ranks checked)."""
        fields = set(self.t.dof_fields)
        tree = ast.parse(text, mode="eval").body

        def operand(node) -> Operand | None:
            if isinstance(node, ast.Name) and node.id in fields:
                return Operand(node.id)
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id in ("curl", "grad", "div", "dt") and len(node.args) == 1
                    and operand(node.args[0]) is not None):
                return self._operand(ast.unparse(node), where, allow_dt=True)
            return None

        def terms(node) -> list[OutputTerm]:
            if isinstance(node, ast.Constant) and node.value == 0:
                return []
            if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
                right = terms(node.right)
                if isinstance(node.op, ast.Sub):
                    right = [OutputTerm(-t.sign, t.coeff, t.product, t.operand) for t in right]
                return terms(node.left) + right
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
                sub = terms(node.operand)
                if isinstance(node.op, ast.USub):
                    sub = [OutputTerm(-t.sign, t.coeff, t.product, t.operand) for t in sub]
                return sub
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
            if t.product == "@":
                r = 1 if (rc == 2 and ro == 1) else None
            elif t.product == "*":
                r = ro if rc == 0 else (rc if ro == 0 else None)
            else:
                r = ro if ro is not None else rc
            if r != rank:
                raise LibraryError(f"{where}: a term of rank {r}, the field is of rank {rank}")
        return out

    # ---- helpers ------------------------------------------------------------------------------------------------

    @staticmethod
    def _domain_set(spec: Any, default: frozenset[str], where: str) -> frozenset[str]:
        """The domains of a definition's ``domain`` key (checked), or a default."""
        if not isinstance(spec, dict) or "domain" not in spec:
            return default
        unknown = set(spec["domain"]) - set(Library.domains())
        if unknown:
            raise LibraryError(f"{where}: unknown domains {sorted(unknown)}")
        return frozenset(spec["domain"])

    @staticmethod
    def _names(text: str, where: str) -> frozenset[str]:
        """The free names an expression reads (the attributes of np excluded)."""
        try:
            tree = ast.parse(text, mode="eval")
        except SyntaxError as err:
            raise LibraryError(f"{where}: '{text}': {err.msg}") from None
        return frozenset(n.id for n in ast.walk(tree) if isinstance(n, ast.Name))
