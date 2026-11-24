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
  components of the mesh dimension by default), ``ND`` / ``RT`` (vector fields), ``global`` (scalar unknowns not
  attached to the mesh: one per instance, e.g. per coil);
* ``parameters`` (the properties of the materials, per region), ``element_loads`` (element arrays) and ``dof_loads``
  (right-hand sides on the DOFs of a field);
* ``constants`` and ``expressions``: NumPy expressions of constants, parameters, loads, other expressions, ``np``,
  ``pi``, ``I`` (3x3 identity) and the coordinates ``x``, ``y``, ``z`` (plus ``lz`` / ``r`` by geometry). Their rank
  is declared by ``[]`` suffixes and checked by evaluating them on dummy values;
* ``dof_kernels`` by form: ``K``, ``C`` (first time derivative), ``M`` (second), ``F`` (right-hand side) and the
  tangents ``K_t``, ``C_t``, ``M_t`` (the Jacobian of the residual of the form; the form itself when absent). A kernel
  is ``test . coeff . trial`` (``test . coeff`` for ``F``); ``coeff`` is any expression (``"1"`` by default);
* ``output_fields``: per domain, sums of ``coefficient @ operand`` (tensor), ``coefficient * operand``, operands or
  coefficients alone; ``"0"`` where the field vanishes;
* ``law_inputs``: an output field as the nonlinear laws read it, redefined on some domains (the same syntax, by domain
  only; the output field elsewhere): the argument of the curve of a hard magnet, H + M (MAPDL's coercive force: the
  B-H curve of the magnet shifted by it), not the field H itself.

Expansion. An operand of a field is a sum of ``L @ q`` over the shape quantities q of its blocks (value s, gradient g of
an H1 / L2 component or scalar; vector value v, curl c, divergence d of ND / RT): an H1 / L2 component u of unit vector
e gives value ``e u``, gradient ``e (x) grad u + u grad e``, curl ``grad u x e + u curl e``, divergence ``e . grad u +
u div e`` (the frame terms vanish for Cartesian components); a 2D axisymmetric ND / RT field adds ``v_r / r`` to its
divergence. A kernel ``test . C . trial`` becomes the terms ``q_t . (L_t^T C L_u) . q_u`` over the parts of its two
operands (``terms``, the coefficient an expression with the helpers of expressions.py); an output field's operands
keep their parts (``OutputTerm.parts``).

Vectors and tensors are always 3D (3, 3x3), also on 2D meshes: a 2D gradient is (d/dx, d/dy, 0), an out-of-plane
component is z, the 2D curl of an ND field is (0, 0, curl).
"""

from __future__ import annotations

import ast
import json
import re
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from .expressions import HELPERS


class LibraryError(ValueError):
    """An element library definition the solver cannot use."""


#: the finite element collections of the DOF fields; "global": scalar unknowns not attached to the mesh
FECS = ("H1", "ND", "RT", "L2", "global")
#: the operators an operand of each collection supports
OPERATORS = {"H1": ("value", "grad", "curl", "div"), "L2": ("value",), "ND": ("value", "curl"),
             "RT": ("value", "div"), "global": ("value",)}
#: the kernel forms: stiffness, damping (first time derivative), mass (second), right-hand side, tangents
FORMS = ("K", "C", "M", "F", "K_t", "C_t", "M_t")
GEOMETRIES = {"3D": 3, "planar": 2}
RANKS = {"scalar": 0, "vector": 1, "tensor": 2}
AXES = "xyz"
#: the cylindrical components of the H1 / L2 vector fields of a 3D axisymmetric type (about the z axis): A_r, A_phi, A_z
CYLINDRICAL = ("r", "phi", "z")


#: the vector symbols of the 3D axisymmetric geometry: the cylindrical frame at the point (about the axis of the
#: formulation: the radial and azimuthal unit vectors, the axis)
FRAME_VECTORS = ("e_r", "e_phi", "e_a")


def geometry_symbols(geometry: str, axisymmetric: bool) -> tuple[str, ...]:
    """The symbols of the geometry, defined by the model at the quadrature points: the coordinates, the out-of-plane
    length ``lz`` (2D), the radius ``r`` (axisymmetric: the distance to the axis in 3D, x in 2D) and, 3D
    axisymmetric, the frame vectors ``e_r``, ``e_phi``, ``e_a``."""
    out = ("x", "y", "z") + (("lz",) if geometry == "planar" else ()) + (("r",) if axisymmetric else ())
    return out + (FRAME_VECTORS if axisymmetric and geometry == "3D" else ())


def builtin_expressions(geometry: str, axisymmetric: bool) -> dict[str, str]:
    """The built-in expressions of a geometry (name with its rank suffix -> text)."""
    if geometry == "planar":
        return {"dl": "lz * 2 * pi * r" if axisymmetric else "lz"}
    return {}


@dataclass(frozen=True)
class Frame:
    """The unit vector of a component (``e``) and its gradient, curl and divergence (None: zero), as expressions."""

    e: str
    grad: str | None = None
    curl: str | None = None
    div: str | None = None


_UNITS = {"x": "np.array([1.0, 0.0, 0.0])", "y": "np.array([0.0, 1.0, 0.0])", "z": "np.array([0.0, 0.0, 1.0])"}


def frame(component: str, dimension: int, axisymmetric: bool) -> Frame:
    """The frame of an H1 / L2 component label: Cartesian (constant unit vectors and unit tensors), 3D axisymmetric
    (r, phi, z about the z axis), 2D axisymmetric (x = r, y the axis, z = -phi, at phi = 0)."""
    if axisymmetric and dimension == 3:   # (the axis of the formulation: e_a)
        return {"r": Frame("e_r", "np.outer(e_phi, e_phi) / r", None, "1 / r"),
                "phi": Frame("e_phi", "-np.outer(e_r, e_phi) / r", "e_a / r", None),
                "z": Frame("e_a")}[component]
    if axisymmetric:
        return {"x": Frame(_UNITS["x"], "np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]) / r", None,
                           "1 / r"),
                "y": Frame(_UNITS["y"]),
                "z": Frame(_UNITS["z"], "np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]) / r",
                           "np.array([0.0, -1.0, 0.0]) / r", None)}[component]
    unit = np.ones(1)
    for axis in component:
        e = np.zeros(3)
        e["xyz".index(axis)] = 1.0
        unit = np.kron(unit, e)
    return Frame(f"np.array([{', '.join(repr(float(v)) for v in unit)}])")


#: the size of a shape quantity of a block in 3D (s value of a scalar, g gradient, v vector value, c curl, d divergence)
QUANTITY_SIZE = {"s": 1, "g": 3, "v": 3, "c": 3, "d": 1}
BUILTINS = ("np", "pi", "I")


def data_dir() -> Path:
    """The directory of the JSON files of the element library (in the package)."""
    return Path(__file__).resolve().parent / "element_library"


@cache
def _json(name: str) -> dict[str, Any]:
    return json.loads((data_dir() / name).read_text())


@cache
def domains() -> tuple[str, ...]:
    return tuple(_json("domains.json")["domains"])


@cache
def field_ranks() -> dict[str, int]:
    """Physical field name -> rank (0 scalar, 1 vector, 2 tensor) (fields.json)."""
    out = {}
    for name, kind in _json("fields.json").items():
        if kind not in RANKS:
            raise LibraryError(f"fields.json: '{name}': unknown kind '{kind}' ({', '.join(RANKS)})")
        out[name] = RANKS[kind]
    return out


def _key(text: str) -> tuple[str, int]:
    """'nu[][]' -> ('nu', 2)."""
    m = re.fullmatch(r"(\w+)((?:\[\])*)", text)
    if not m:
        raise LibraryError(f"bad name '{text}'")
    return m.group(1), len(m.group(2)) // 2


# --------------------------------------------------------------------------------------------------------------------
# logical objects
# --------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class DofField:
    """A physical field discretized by a finite element collection on the domains where it exists."""

    name: str
    rank: int
    fec: str                          # H1 | ND | RT | L2 | global
    components: tuple[str, ...]       # H1 / L2 vector or tensor: the active components ("z", "xy", ...); else ()
    domains: frozenset[str]

    @property
    def scalar_family(self) -> bool:
        """H1 / L2: one scalar block per component (the collection holds scalar functions)."""
        return self.fec in ("H1", "L2")


@dataclass(frozen=True)
class Operand:
    """A DOF field under an operator (value, grad, curl, div); dt: the time derivative order (output fields only)."""

    field: str
    operator: str = "value"
    dt: int = 0


@dataclass(frozen=True)
class Quantity:
    """A shape quantity of one block: the field, its component (H1 / L2; "" otherwise), the quantity (s, g, v, c, d:
    QUANTITY_SIZE) and the time derivative order (output fields)."""

    field: str
    component: str
    quantity: str
    dt: int = 0


@dataclass(frozen=True)
class Part:
    """One term of an expanded operand: ``L @ quantity`` (L: an expression of the operand size x the quantity size;
    None: the identity, the operand is the quantity)."""

    quantity: Quantity
    L: str | None


@dataclass(frozen=True)
class Term:
    """An expanded kernel on block quantities: ``test . D . trial`` (``test . d`` for F) with D = L_t^T C L_u (d =
    L_t^T c): ``coeff`` the kernel's coefficient C (an expression; ``scalar``: a number times the identity, else a
    tensor of the operands' ranks, reshaped to the matrix nt x nu of the operands' sizes), ``lt`` / ``lu`` the maps of
    the operands' parts (expressions of the geometry; None: the identity). ``text``: D as one expression (checked by
    its dummy evaluation), ``rank`` its rank (the sum of the quantities' ranks)."""

    form: str
    trial: Quantity | None
    test: Quantity
    coeff: str
    scalar: bool
    nt: int
    nu: int
    lt: str | None
    lu: str | None
    text: str
    rank: int
    domains: frozenset[str]


@dataclass(frozen=True)
class Kernel:
    """``test . coeff . trial`` integrated over the domains (``test . coeff`` for F)."""

    form: str
    trial: Operand | None
    test: Operand
    coeff: str                        # an expression of the element type
    coeff_rank: int
    domains: frozenset[str]           # the declared domains & the supported ones & those of the fields


@dataclass(frozen=True)
class Parameter:
    name: str
    rank: int
    source: str                       # material (material properties) | element (element loads)
    domains: frozenset[str]
    default: Any = None


@dataclass(frozen=True)
class DofLoad:
    """A right-hand side given on the DOFs of a field (a vertex, an edge, a global instance)."""

    name: str
    field: str
    rank: int


@dataclass(frozen=True)
class Expression:
    name: str
    text: str
    rank: int
    domains: frozenset[str]
    symbols: frozenset[str]           # the names it reads directly (constants, parameters, expressions, geometry)


@dataclass(frozen=True)
class OutputTerm:
    sign: float
    coeff: str | None                 # an expression / parameter / load name
    product: str | None               # "@" (tensor coefficient) | "*" | None
    operand: Operand | None
    parts: tuple[Part, ...] = ()      # the operand expanded on the blocks' quantities


@dataclass(frozen=True)
class OutputField:
    name: str
    rank: int
    terms: dict[str, tuple[OutputTerm, ...]]  # domain -> terms (no entry: the field vanishes)


@dataclass
class ElementType:
    name: str
    index: int
    description: str
    geometry: str
    time_order: int
    supported_domains: frozenset[str]
    axisymmetric: bool = False
    constants: dict[str, Any] = field(default_factory=dict)
    parameters: dict[str, Parameter] = field(default_factory=dict)
    dof_loads: dict[str, DofLoad] = field(default_factory=dict)
    expressions: dict[str, Expression] = field(default_factory=dict)
    dof_fields: dict[str, DofField] = field(default_factory=dict)
    kernels: list[Kernel] = field(default_factory=list)
    #: the kernels expanded on the blocks' quantities: what the forms lower to integrators
    terms: list[Term] = field(default_factory=list)
    output_fields: dict[str, OutputField] = field(default_factory=dict)
    #: the fields the nonlinear laws read where they differ from the output fields (``law_inputs``)
    law_inputs: dict[str, OutputField] = field(default_factory=dict)
    #: dummy values of the symbols (constants, parameters, expressions, geometry): the ranks of new expressions
    samples: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def dimension(self) -> int:
        return GEOMETRIES[self.geometry]

    def law_input(self, name: str) -> OutputField:
        """The field a nonlinear law reads as its input @p name: the output field, or its ``law_inputs`` redefinition."""
        return self.law_inputs.get(name) or self.output_fields[name]

    def fields_in(self, domain: str) -> list[DofField]:
        return [f for f in self.dof_fields.values() if domain in f.domains]

    def forms(self) -> tuple[str, ...]:
        return tuple(f for f in FORMS if any(k.form == f for k in self.kernels))

    def form_terms(self, form: str) -> list[Term]:
        """The expanded terms of a form (a tangent form falls back to its secant form when the type does not define
        it)."""
        if form.endswith("_t") and not any(k.form == form for k in self.kernels):
            form = form[:-2]
        return [t for t in self.terms if t.form == form]

    def parts(self, op: Operand) -> tuple[Part, ...]:
        """An operand expanded on the blocks' quantities (see the module documentation)."""
        return expand(self, op)

    def form_kernels(self, form: str, domain: str | None = None) -> list[Kernel]:
        """The kernels of a form (a tangent form falls back to its secant form when the type does not define it)."""
        if form.endswith("_t") and not any(k.form == form for k in self.kernels):
            form = form[:-2]
        return [k for k in self.kernels if k.form == form and (domain is None or domain in k.domains)]

    def symbol_rank(self, name: str) -> int | None:
        if name in self.parameters:
            return self.parameters[name].rank
        if name in self.expressions:
            return self.expressions[name].rank
        if name in self.constants:
            return np.ndim(self.constants[name])
        if name in geometry_symbols(self.geometry, self.axisymmetric):
            return 1 if name in FRAME_VECTORS else 0
        return None


# --------------------------------------------------------------------------------------------------------------------
# parsing
# --------------------------------------------------------------------------------------------------------------------

def _resolve(definitions: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Each section of a type with "inherits" replaces its parent's entries key by key."""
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
            out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in resolve(parent_name, chain + (name,)).items()}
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


def _domain_set(spec: Any, default: frozenset[str], where: str) -> frozenset[str]:
    if not isinstance(spec, dict) or "domain" not in spec:
        return default
    unknown = set(spec["domain"]) - set(domains())
    if unknown:
        raise LibraryError(f"{where}: unknown domains {sorted(unknown)}")
    return frozenset(spec["domain"])


def _names(text: str, where: str) -> frozenset[str]:
    """The free names an expression reads (attributes of np excluded)."""
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as err:
        raise LibraryError(f"{where}: '{text}': {err.msg}") from None
    return frozenset(n.id for n in ast.walk(tree) if isinstance(n, ast.Name))


_DUMMY = {0: 1.25, 1: np.array([0.3, -0.7, 1.1]),
          2: np.array([[2.0, 0.1, 0.2], [0.15, 3.0, 0.3], [0.25, 0.35, 4.0]])}


def _dummy(rank: int) -> Any:
    if rank in _DUMMY:
        return np.copy(_DUMMY[rank])
    return np.full((3,) * rank, 0.5)


#: the Python built-ins an expression may call, and the matrix helpers of the expanded kernels
_FUNCTIONS = {"abs": abs, "min": min, "max": max, **HELPERS}

_OPERAND = re.compile(r"^(grad|curl|div|dt)\((.*)\)$")


def _operand(text: str, where: str, allow_dt: bool = False) -> Operand:
    operator, dt, inner = "value", 0, text.strip()
    while (m := _OPERAND.match(inner)) is not None:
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


def _components(rank: int, dimension: int, given: list[str] | None, where: str,
                axisymmetric: bool = False) -> tuple[str, ...]:
    if axisymmetric and rank > 1:
        raise LibraryError(f"{where}: an axisymmetric type has scalar or vector H1 / L2 fields only")
    if axisymmetric and dimension == 3 and not (rank == 0 and given is None):   # cylindrical components
        out = CYLINDRICAL if given is None else tuple(given)
        if not out or len(set(out)) != len(out) or set(out) - set(CYLINDRICAL):
            raise LibraryError(f"{where}: components {list(out)}: distinct cylindrical components among r, phi, z")
        return out
    if given is None:
        axes = AXES[:dimension]
        if rank == 0:
            return ()
        if rank == 1:
            return tuple(axes)
        return tuple(a + b for a in axes for b in axes)
    if rank == 0:
        raise LibraryError(f"{where}: a scalar field has no components")
    out = tuple(given)
    if not out or len(set(out)) != len(out) or any(len(c) != rank or set(c) - set(AXES) for c in out):
        raise LibraryError(f"{where}: components {list(given)}: distinct labels of {rank} axes among x, y, z")
    return out


class _Parser:
    """Parses one resolved element type definition."""

    def __init__(self, name: str, index: int, d: dict[str, Any]):
        self.d = d
        self.where = name
        geometry = d.get("geometry")
        if geometry in ("cyclic", "axisymmetric"):
            raise LibraryError(f"{name}: geometry '{geometry}' of the old library format: geometry 3D / planar with "
                               "axisymmetric: true")
        if geometry not in GEOMETRIES:
            raise LibraryError(f"{name}: geometry '{geometry}' ({', '.join(GEOMETRIES)})")
        axisymmetric = d.get("axisymmetric", False)
        if not isinstance(axisymmetric, bool):
            raise LibraryError(f"{name}: axisymmetric is true or false")
        old = set(d) & {"dimension", "out_of_plane_length", "nodal_loads", "second_order"}
        if old:
            raise LibraryError(f"{name}: keys of the old library format {sorted(old)}")
        self.all = frozenset(domains())
        self.t = ElementType(name=name, index=index, description=str(d.get("description", "")), geometry=geometry,
                             time_order=int(d.get("time_order", 1)), axisymmetric=axisymmetric,
                             supported_domains=_domain_set({"domain": d["domains"]} if "domains" in d else None,
                                                           self.all, name))
        self.values: dict[str, Any] = {"np": np, "pi": np.pi, "I": np.eye(3)}

    def parse(self) -> ElementType:
        self._constants()
        self._parameters()
        self._expressions()
        self._dof_fields()
        self._dof_loads()
        self._kernels()
        self._terms()
        self._outputs()
        self.t.samples = {k: v for k, v in self.values.items() if k not in ("np", "pi", "I")}
        return self.t

    # -- symbols --------------------------------------------------------------------------------------------------

    def _constants(self) -> None:
        for key, value in self.d.get("constants", {}).items():
            cname, rank = _key(key)
            v = eval(value, {"np": np, "pi": np.pi}) if isinstance(value, str) else np.asarray(value, dtype=float)
            if np.ndim(v) != rank:
                raise LibraryError(f"{self.where}: constant '{key}' is of rank {np.ndim(v)}")
            self.t.constants[cname] = v
            self.values[cname] = v
        frame = {"e_r": np.array([0.6, 0.8, 0.0]), "e_phi": np.array([-0.8, 0.6, 0.0]),
                 "e_a": np.array([0.0, 0.0, 1.0])}
        for s in geometry_symbols(self.t.geometry, self.t.axisymmetric):
            self.values[s] = frame[s].copy() if s in frame else 0.7

    def _parameters(self) -> None:
        ranks = field_ranks()
        for section, source in (("parameters", "material"), ("element_loads", "element")):
            for key, spec in self.d.get(section, {}).items():
                if section == "element_loads":
                    if key not in ranks:
                        raise LibraryError(f"{self.where}: element load '{key}' is not a field of fields.json")
                    pname, rank = key, ranks[key]
                else:
                    pname, rank = _key(key)
                self._new_symbol(pname)
                default = (spec or {}).get("default")
                if default is not None and np.ndim(default) != rank:
                    raise LibraryError(f"{self.where}: parameter '{key}': default of rank {np.ndim(default)}")
                self.t.parameters[pname] = Parameter(pname, rank, source,
                                                     _domain_set(spec, self.all, f"{self.where}: {key}"), default)
                self.values[pname] = _dummy(rank)

    def _new_symbol(self, name: str) -> None:
        if name in self.values or name in self.t.parameters or name in self.t.expressions:
            raise LibraryError(f"{self.where}: '{name}' is defined twice (or is a reserved symbol)")

    def _expressions(self) -> None:
        specs = {}
        builtins = builtin_expressions(self.t.geometry, self.t.axisymmetric)
        for key, spec in {**builtins, **self.d.get("expressions", {})}.items():
            if key in builtins and key in self.d.get("expressions", {}):
                raise LibraryError(f"{self.where}: '{key}' is a built-in expression of the geometry")
            ename, rank = _key(key)
            self._new_symbol(ename)
            text = spec if isinstance(spec, str) else spec["value"]
            where = f"{self.where}: expression '{ename}'"
            specs[ename] = Expression(ename, text, rank, _domain_set(spec, self.all, where), _names(text, where))
        state: dict[str, int] = {}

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
                elif s not in self.values and s not in _FUNCTIONS:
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
        try:
            with np.errstate(all="raise"):
                return eval(text, {"__builtins__": _FUNCTIONS}, dict(self.values))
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
        for name in sorted(_names(text, what)):
            missing = sorted(d for d in doms if not self._available(name, d))
            if missing:
                raise LibraryError(f"{self.where}: {what}: '{name}' is not defined in {missing}")

    # -- fields and loads -----------------------------------------------------------------------------------------

    def _dof_fields(self) -> None:
        ranks = field_ranks()
        for fname, spec in self.d.get("dof_fields", {}).items():
            spec = spec or {}
            where = f"{self.where}: DOF field '{fname}'"
            if fname not in ranks:
                raise LibraryError(f"{where}: not a field of fields.json")
            if fname in self.values or fname in self.t.parameters or fname in self.t.expressions:
                raise LibraryError(f"{where}: the name is also a parameter / expression of the type")
            unknown = set(spec) - {"fec", "components", "domain"}
            if unknown:
                raise LibraryError(f"{where}: unknown keys {sorted(unknown)}")
            fec, rank = spec.get("fec"), ranks[fname]
            if fec not in FECS:
                raise LibraryError(f"{where}: fec '{fec}' ({', '.join(FECS)})")
            if fec in ("ND", "RT") and rank != 1:
                raise LibraryError(f"{where}: {fec} discretizes vector fields only")
            if fec == "global" and rank != 0:
                raise LibraryError(f"{where}: global DOFs discretize scalar fields only")
            if fec in ("H1", "L2"):
                components = _components(rank, self.t.dimension, spec.get("components"), where,
                                         self.t.axisymmetric)
            elif "components" in spec:
                raise LibraryError(f"{where}: components are for H1 / L2 fields")
            else:
                components = ()
            doms = _domain_set(spec, self.all, where) & self.t.supported_domains
            if not doms:
                raise LibraryError(f"{where}: no supported domain")
            self.t.dof_fields[fname] = DofField(fname, rank, fec, components, doms)

    def _dof_loads(self) -> None:
        ranks = field_ranks()
        for lname, spec in self.d.get("dof_loads", {}).items():
            fname = (spec or {}).get("field")
            if lname not in ranks:
                raise LibraryError(f"{self.where}: DOF load '{lname}' is not a field of fields.json")
            if fname not in self.t.dof_fields:
                raise LibraryError(f"{self.where}: DOF load '{lname}': 'field' must be a DOF field of the type")
            f = self.t.dof_fields[fname]
            # a DOF of ND / RT / global is a scalar (circulation, flux, value); H1 / L2: one value per component
            expected = f.rank if f.scalar_family else 0
            if ranks[lname] != expected:
                raise LibraryError(f"{self.where}: DOF load '{lname}' of rank {ranks[lname]} on the {f.fec} field "
                                   f"'{fname}' (rank {expected} expected)")
            self.t.dof_loads[lname] = DofLoad(lname, fname, ranks[lname])

    # -- kernels --------------------------------------------------------------------------------------------------

    def _operand_rank(self, op: Operand, where: str) -> int:
        f = self.t.dof_fields.get(op.field)
        if f is None:
            raise LibraryError(f"{where}: '{op.field}' is not a DOF field of the type")
        if op.operator not in OPERATORS[f.fec]:
            raise LibraryError(f"{where}: {op.operator}({op.field}) is not defined on {f.fec}")
        if op.operator in ("curl", "div") and f.rank != 1:
            raise LibraryError(f"{where}: {op.operator}({op.field}) of a field of rank {f.rank}")
        return {"value": f.rank, "grad": f.rank + 1, "curl": 1, "div": 0}[op.operator]

    def _kernels(self) -> None:
        for form, specs in self.d.get("dof_kernels", {}).items():
            if form not in FORMS:
                raise LibraryError(f"{self.where}: unknown kernel form '{form}' ({', '.join(FORMS)})")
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
                test = _operand(spec["test"], where)
                trial = _operand(spec["trial"], where) if "trial" in spec else None
                coeff = str(spec.get("coeff", "1")).strip()
                rt = self._operand_rank(test, where)
                ru = self._operand_rank(trial, where) if trial else None
                rc = np.ndim(self._evaluate(coeff, f"{form}[{i}] coefficient"))
                ok = rc == rt if trial is None else (rc == rt + ru or (rc == 0 and rt == ru))
                if not ok:
                    raise LibraryError(f"{where}: coefficient '{coeff}' of rank {rc} between a test of rank {rt}"
                                       + (f" and a trial of rank {ru}" if trial else ""))
                doms = (_domain_set(spec, self.all, where) & self.t.supported_domains
                        & self.t.dof_fields[test.field].domains)
                if trial is not None:
                    doms &= self.t.dof_fields[trial.field].domains
                if not doms:
                    raise LibraryError(f"{where}: no domain where the kernel and its fields exist")
                self._check_available(coeff, doms, f"{form}[{i}] coefficient '{coeff}'")
                self.t.kernels.append(Kernel(form, trial, test, coeff, rc, doms))

    # -- expansion ------------------------------------------------------------------------------------------------

    def _terms(self) -> None:
        """The kernels expanded on the blocks' quantities (see the module documentation); each coefficient checked by
        its dummy evaluation."""
        for k in self.t.kernels:
            rt = self._operand_rank(k.test, self.where)
            nt = 3 ** rt
            tparts = expand(self.t, k.test)
            if k.trial is None:
                for pt in tparts:
                    self._term(k, pt, None, False, nt, 1, _linear_text(k.coeff, rt, nt, pt))
                continue
            ru = self._operand_rank(k.trial, self.where)
            scalar = k.coeff_rank == 0 and rt == ru
            for pt in tparts:
                for pu in expand(self.t, k.trial):
                    text = _bilinear_text(k.coeff, k.coeff_rank, rt, ru, pt, pu)
                    self._term(k, pt, pu, scalar, nt, 3 ** ru, text)

    def _term(self, k: Kernel, pt: Part, pu: Part | None, scalar: bool, nt: int, nu: int, text: str) -> None:
        test, trial = pt.quantity, (pu.quantity if pu is not None else None)
        rank = _QRANK[test.quantity] + (_QRANK[trial.quantity] if trial is not None else 0)
        value = self._evaluate(text, f"{k.form} term {text}")
        sizes = (QUANTITY_SIZE[test.quantity],) + ((QUANTITY_SIZE[trial.quantity],) if trial is not None else ())
        if np.shape(value) != tuple(n for n in sizes if n > 1):
            raise LibraryError(f"{self.where}: {k.form} term {text}: shape {np.shape(value)}, expected {sizes}")
        self.t.terms.append(Term(k.form, trial, test, k.coeff, scalar, nt, nu, pt.L, pu.L if pu is not None else None,
                                 text, rank, k.domains))

    # -- output fields --------------------------------------------------------------------------------------------

    def _outputs(self) -> None:
        for fname, spec in self.d.get("output_fields", {}).items():
            self.t.output_fields[fname] = self._field(fname, spec or {}, f"{self.where}: output field '{fname}'")
        # the inputs of the laws: an output field, redefined on the domains listed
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
        ranks = field_ranks()
        if fname not in ranks:
            raise LibraryError(f"{where}: not a field of fields.json")
        exprs = {k: v for k, v in spec.items() if k in self.all or k == "value"}
        unknown = set(spec) - set(exprs) - {"domain"}
        if unknown:
            raise LibraryError(f"{where}: unknown keys {sorted(unknown)}")
        field_doms = _domain_set(spec, self.all, where) & self.t.supported_domains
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
                    terms[dom] = tuple(t if t.operand is None else replace(t, parts=expand(self.t, t.operand))
                                       for t in kept)
        return OutputField(fname, ranks[fname], terms)

    def _output_terms(self, text: str, where: str, rank: int) -> list[OutputTerm]:
        fields = set(self.t.dof_fields)
        tree = ast.parse(text, mode="eval").body

        def operand(node) -> Operand | None:
            if isinstance(node, ast.Name) and node.id in fields:
                return Operand(node.id)
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                    and node.func.id in ("curl", "grad", "div", "dt") and len(node.args) == 1
                    and operand(node.args[0]) is not None):
                return _operand(ast.unparse(node), where, allow_dt=True)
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


# --------------------------------------------------------------------------------------------------------------------
# expansion of the operands on the blocks' quantities
# --------------------------------------------------------------------------------------------------------------------

#: the rank of a block quantity (s, d: numbers; g, v, c: 3-vectors)
_QRANK = {"s": 0, "d": 0, "g": 1, "v": 1, "c": 1}
#: the index picking the value of a (test size, trial size) matrix (sizes 1: a number, a vector)
_PICK = {(1, 1): "[0, 0]", (1, 3): "[0]", (3, 1): "[:, 0]", (3, 3): ""}


def expand(etype: ElementType, op: Operand) -> tuple[Part, ...]:
    """An operand of a field as a sum of ``L @ quantity`` over its blocks' quantities (see the module
    documentation)."""
    cache_ = etype.__dict__.setdefault("_parts", {})
    if op in cache_:
        return cache_[op]
    f = etype.dof_fields[op.field]
    dim, axisym = etype.dimension, etype.axisymmetric

    def q(component: str, quantity: str) -> Quantity:
        return Quantity(f.name, component, quantity, op.dt)

    out: list[Part] = []
    if f.fec == "global":
        out = [Part(q("", "s"), None)]
    elif f.fec in ("ND", "RT"):
        main = {"value": "v", "curl": "c", "div": "d"}[op.operator]
        out = [Part(q("", main), None)]
        if op.operator == "div" and axisym and dim == 2:   # the rotating in-plane basis: + v_r / r
            out.append(Part(q("", "v"), "_row(np.array([1.0, 0.0, 0.0]) / r)"))
    elif f.rank == 0:
        out = [Part(q("", "s" if op.operator == "value" else "g"), None)]
    else:
        for c in f.components:
            fr = frame(c, dim, axisym)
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
    cache_[op] = tuple(out)
    return cache_[op]


def _bilinear_text(coeff: str, rc: int, rt: int, ru: int, pt: Part, pu: Part) -> str:
    """The coefficient ``L_t^T C L_u`` of a bilinear term (C a tensor of rank rt + ru, or a number times the
    identity)."""
    nt, nu = 3 ** rt, 3 ** ru
    scalar = rc == 0 and rt == ru
    if pt.L is None and pu.L is None:
        return coeff if not scalar or nt == 1 else f"({coeff}) * _eye({nt})"
    cm = (f"_one({coeff})" if nt == 1 else f"({coeff}) * _eye({nt})") if scalar else f"_mat({coeff}, {nt}, {nu})"
    lt = pt.L or f"_eye({nt})"
    lu = pu.L or f"_eye({nu})"
    pick = _PICK[(QUANTITY_SIZE[pt.quantity.quantity], QUANTITY_SIZE[pu.quantity.quantity])]
    return f"_tmm({lt}, {cm}, {lu}){pick}"


def _linear_text(coeff: str, rt: int, nt: int, pt: Part) -> str:
    """The coefficient ``L_t^T c`` of a right-hand side term (c of the test operand's rank)."""
    if pt.L is None:
        return coeff
    cv = f"_s1({coeff})" if rt == 0 else f"_vec({coeff}, {nt})"
    return f"_tv({pt.L}, {cv})" + ("[0]" if QUANTITY_SIZE[pt.quantity.quantity] == 1 else "")


# --------------------------------------------------------------------------------------------------------------------
# nonlinear laws (their binding to the element types)
# --------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class LawBinding:
    """The coefficients a nonlinear law replaces (secant: the coefficient, tangent: ``<name>_t``)."""

    name: str
    element_types: tuple[str, ...] | None   # None: every type defining its coefficients
    input: str                              # the output field the law reads
    coefficients: dict[str, bool]           # coefficient -> has a tangent


@cache
def law_bindings() -> dict[str, LawBinding]:
    out = {}
    for name, d in _json("nonlinear_laws.json")["nonlinear_laws"].items():
        coeffs = {_key(k)[0]: "tangent" in v for k, v in d["coefficients"].items()}
        types = tuple(d["element_types"]) if "element_types" in d else None
        out[name] = LawBinding(name, types, d["input"], coeffs)
    return out


def _check_laws(types: dict[str, ElementType]) -> None:
    for law in law_bindings().values():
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


# --------------------------------------------------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------------------------------------------------

def expression_rank(etype: ElementType, text: str) -> int:
    """The rank of an expression of the symbols of an element type (evaluated on their dummy values)."""
    scope = {"np": np, "pi": np.pi, "I": np.eye(3), **etype.samples}
    try:
        with np.errstate(all="raise"):
            return int(np.ndim(eval(text, {"__builtins__": _FUNCTIONS}, scope)))
    except Exception as err:  # noqa: BLE001
        raise LibraryError(f"{etype.name}: '{text}': {err}") from None


def expression_value(etype: ElementType, text: str) -> Any:
    """An expression of the symbols of an element type evaluated on their dummy values (its shape)."""
    scope = {"np": np, "pi": np.pi, "I": np.eye(3), **etype.samples}
    try:
        with np.errstate(all="raise"):
            return eval(text, {"__builtins__": _FUNCTIONS}, scope)
    except Exception as err:  # noqa: BLE001
        raise LibraryError(f"{etype.name}: '{text}': {err}") from None


def parse(definitions: dict[str, dict[str, Any]]) -> dict[str, ElementType]:
    """Element types from their JSON definitions (named Elem<index>)."""
    out = {}
    for name, d in _resolve(definitions).items():
        m = re.fullmatch(r"Elem(\d+)", name)
        if not m:
            raise LibraryError(f"element type '{name}': the names are Elem<index>")
        out[name] = _Parser(name, int(m.group(1)), d).parse()
    return out


@cache
def element_types() -> dict[str, ElementType]:
    """All the element types of the library, by name (inheritance resolved, validated)."""
    types = parse(_json("element_types.json")["element_types"])
    _check_laws(types)
    return types


def element_type(name_or_index: str | int) -> ElementType:
    """An element type (a formulation) by name (``Elem3``) or by index (3)."""
    name = f"Elem{name_or_index}" if isinstance(name_or_index, int) else name_or_index
    types = element_types()
    if name not in types:
        raise LibraryError(f"unknown element type '{name}'")
    return types[name]


def domain_name(name_or_index: str | int) -> str:
    return domains()[name_or_index] if isinstance(name_or_index, int) else str(name_or_index)
