"""The element library (``pytec3d_element_library``) read into Python objects for the MFEM solver.

An element type (``element_types.json``, after ``inherits`` is resolved) gives:

* its DOF fields (fields.json says scalar or vector) with the domains where each exists, its MFEM space
  (``"space"``: H1 by default, ND, RT, L2; ``"out_of_plane"``: a 2D z-only field) and the nodal load driving it
  (``"load"``);
* its ``parameters`` (values by region: the material of the region, then its real constants), ``element_loads``
  (element arrays) and ``nodal_loads`` (circuit / nodal loads), constants and expressions (expressions.py);
* its ``dof_kernels`` by form - ``K`` stiffness, ``C`` damping (the trial's first time derivative), ``M`` mass (the
  second), ``F`` loads - as :class:`Term` objects (the integrators: integrators.py);
* its ``output_fields``: coefficient expressions of the solution per domain - ``"value"`` for the domains not given
  explicitly, sums of ``coefficient @ operand`` (tensor), ``coefficient * operand`` (scalar / vector), operands
  alone or coefficients alone; ``"0"`` where the field vanishes - read as terms of group ``output:<field>`` (MFEM
  coefficient sums: fields.py).
"""

from __future__ import annotations

import json
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import pytec3d_element_library

COMPONENTS = {"x": 0, "y": 1, "z": 2}


class LibraryError(ValueError):
    """An element library definition the solver cannot use."""


def data_dir() -> Path:
    return Path(pytec3d_element_library.data_dir())


@cache
def _json(name: str) -> dict[str, Any]:
    return json.loads((data_dir() / name).read_text())


@cache
def domains() -> tuple[str, ...]:
    return tuple(_json("domains.json")["domains"])


@cache
def field_kinds() -> dict[str, str]:
    """Field name -> "scalar" | "vector" (fields.json)."""
    return dict(_json("fields.json"))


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
                if key == "inherits":
                    continue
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


@dataclass(frozen=True)
class Operand:
    """A field with an operator: value, grad or curl, and the time derivative order (dt)."""

    field: str
    operator: str = "value"  # value | grad | curl | div
    dt: int = 0


@dataclass(frozen=True)
class Term:
    """One kernel: test^T coeff trial (K, C, M by the dt of the trial), or test^T coeff (F), or a field kernel."""

    group: str                   # "K" | "F" | the nodal / element field it computes
    trial: Operand | None
    test: Operand | None
    coefficient: str | None      # name of a parameter / expression; None = 1
    sign: float
    domains: frozenset[str]

    @property
    def matrix(self) -> str:
        """K, C or M for a DOF kernel of group K (by the dt order of the trial)."""
        return "KCM"[self.trial.dt] if self.trial else "F"


@dataclass(frozen=True)
class Parameter:
    source: str                  # region (a material or real constant value) | element (load) | node (load)
    name: str
    rank: int                    # 0 scalar, 1 vector, 2 tensor
    domains: frozenset[str]
    default: Any = None


@dataclass(frozen=True)
class FieldDef:
    name: str
    kind: str                    # dof | output
    vector: bool
    family: str                  # the MFEM space: H1 | ND | RT | L2 (output fields: L2)
    components: tuple[int, ...]  # components: (2,) a 2D out-of-plane field, () a scalar
    domains: frozenset[str]
    nodal_load: str | None = None    # the nodal load driving the field ("load": CURR of VOLT, AMPS of V)


@dataclass
class ElementTypeDef:
    name: str
    dimension: int
    time_order: int
    supported_domains: frozenset[str]
    out_of_plane_length: str | None
    second_order: bool
    constants: dict[str, Any] = field(default_factory=dict)
    parameters: dict[str, Parameter] = field(default_factory=dict)
    expressions: dict[str, tuple[str, frozenset[str], int]] = field(default_factory=dict)  # name -> (text, domains, rank)
    fields: dict[str, FieldDef] = field(default_factory=dict)
    terms: list[Term] = field(default_factory=list)

    def dof_fields(self, domain: str) -> list[FieldDef]:
        return [f for f in self.fields.values() if f.kind == "dof" and domain in f.domains]

    def dof_terms(self, domain: str) -> list[Term]:
        """The K and F terms of a domain: those of the domain whose trial and test fields exist in it (the domains
        of a kernel are intersected with those of its fields, as in the C++ generator)."""
        present = {f.name for f in self.dof_fields(domain)}
        return [t for t in self.terms if t.group in ("K", "F") and domain in t.domains
                and (t.trial is None or t.trial.field in present) and t.test.field in present]


#: the MFEM space families of the fields (H1_, ND_, RT_, L2_FECollection)
SPACES = ("H1", "ND", "RT", "L2")
#: the forms of the DOF kernels: stiffness, damping (first time derivative), mass (second), loads
FORMS = ("K", "C", "M", "F")


def _key(text: str) -> tuple[str, int]:
    """'nu[][]' -> ('nu', 2)."""
    m = re.fullmatch(r"(\w+)((?:\[\])*)", text)
    if not m:
        raise LibraryError(f"bad name '{text}'")
    return m.group(1), len(m.group(2)) // 2


def _domain_set(spec: dict[str, Any] | None, default: frozenset[str]) -> frozenset[str]:
    if not spec or "domain" not in spec:
        return default
    unknown = set(spec["domain"]) - set(domains())
    if unknown:
        raise LibraryError(f"unknown domains {sorted(unknown)}")
    return frozenset(spec["domain"])


_OPERAND = re.compile(r"^(grad|curl|div|dt)\((.*)\)$")


def _operand(text: str | None) -> Operand | None:
    if text is None:
        return None
    operator, dt, inner = "value", 0, text.strip()
    while True:
        m = _OPERAND.match(inner)
        if not m:
            break
        if m.group(1) == "dt":
            dt += 1
        else:
            if operator != "value":
                raise LibraryError(f"operand '{text}': two operators")
            operator = m.group(1)
        inner = m.group(2).strip()
    return Operand(inner, operator, dt)


def _coefficient(text: str | None) -> tuple[str | None, float]:
    if text is None or text == "":
        return None, 1.0
    text = text.strip()
    sign = 1.0
    if text.startswith("-"):
        sign, text = -1.0, text[1:].strip()
    return (text or None), sign


_OLD_SECTIONS = {"nodal_fields", "element_fields", "nodal_kernels", "element_kernels", "output_kernels"}


def _rank_of(t: "ElementTypeDef", name: str) -> int | None:
    if name in t.parameters:
        return t.parameters[name].rank
    if name in t.expressions:
        return t.expressions[name][2]
    return None


def _expression_terms(text: str, fields: set[str], where: str) -> list[tuple[float, str | None, str | None, str | None]]:
    """An output expression as a sum of terms (sign, coefficient, '@' / '*', operand text): the coefficient and the
    operand are optional (a coefficient alone, an operand alone); a coefficient times a sum of operands is
    distributed; "0" is no term. Operands: a field name, curl / grad / div / dt of one (nested: grad(dt(V)))."""
    import ast
    try:
        tree = ast.parse(text, mode="eval").body
    except SyntaxError as err:
        raise LibraryError(f"{where}: '{text}': {err.msg}") from None

    def operand_text(node) -> str | None:
        if isinstance(node, ast.Name) and node.id in fields:
            return node.id
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("curl", "grad", "div",
                                                                                                "dt") \
                and len(node.args) == 1 and operand_text(node.args[0]) is not None:
            return ast.unparse(node)
        return None

    def terms(node) -> list:
        if isinstance(node, ast.Constant) and node.value == 0:
            return []
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            right = terms(node.right)
            if isinstance(node.op, ast.Sub):
                right = [(-s, c, o, x) for s, c, o, x in right]
            return terms(node.left) + right
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            sub = terms(node.operand)
            return [(-s, c, o, x) for s, c, o, x in sub] if isinstance(node.op, ast.USub) else sub
        x = operand_text(node)
        if x is not None:
            return [(1.0, None, None, x)]
        if isinstance(node, ast.Name):
            return [(1.0, node.id, None, None)]
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.MatMult)):
            # coefficient @ / * operands; "-c @ x" parses as (-c) @ x: the sign of the coefficient
            left, sign = node.left, 1.0
            while isinstance(left, ast.UnaryOp) and isinstance(left.op, (ast.USub, ast.UAdd)):
                sign = -sign if isinstance(left.op, ast.USub) else sign
                left = left.operand
            if isinstance(left, ast.Name) and left.id not in fields:
                op = "@" if isinstance(node.op, ast.MatMult) else "*"
                out = []
                for s, c, o, x in terms(node.right):
                    if c is not None or x is None:
                        raise LibraryError(f"{where}: '{text}': a coefficient times operands only")
                    out.append((sign * s, left.id, op, x))
                return out
        raise LibraryError(f"{where}: '{text}': not a sum of [coefficient @ / *] operand terms")

    return terms(tree)


def _element_type(name: str, d: dict[str, Any]) -> ElementTypeDef:
    all_domains = frozenset(domains())
    t = ElementTypeDef(
        name=name,
        dimension=int(d["dimension"]),
        time_order=int(d.get("time_order", 1)),
        supported_domains=frozenset(d["domains"]) if "domains" in d else all_domains,
        out_of_plane_length=d.get("out_of_plane_length"),
        second_order=bool(d.get("second_order", True)),
    )
    for key, value in d.get("constants", {}).items():
        t.constants[_key(key)[0]] = value
    old = set(d) & _OLD_SECTIONS
    if old:
        raise LibraryError(f"{name}: sections of the old library format {sorted(old)}: convert the library")
    # parameters: values by region (looked up in the material, then the real constants of the region), element loads
    # (element arrays) and nodal loads (circuit / nodal loads)
    for section, source in (("parameters", "region"), ("element_loads", "element"), ("nodal_loads", "node")):
        for key, spec in d.get(section, {}).items():
            if "." in key:
                raise LibraryError(f"{name}: '{key}': parameters have bare names (the old mat. / rc. / me. / mn.)")
            pname, rank = _key(key)
            t.parameters[pname] = Parameter(source, pname, rank, _domain_set(spec, all_domains),
                                            (spec or {}).get("default"))
    for key, spec in d.get("expressions", {}).items():
        ename, rank = _key(key)
        text = spec if isinstance(spec, str) else spec["value"]
        t.expressions[ename] = (text, _domain_set(spec if isinstance(spec, dict) else None, all_domains), rank)

    kinds = field_kinds()
    # the DOF fields (an MFEM space: H1 by default, ND, RT, L2; 2D out of plane: the z component only) and the output
    # fields (coefficient expressions of the solution, per domain; written on L2 spaces)
    for kind, section in (("dof", "dof_fields"), ("output", "output_fields")):
        for fname, spec in d.get(section, {}).items():
            spec = spec or {}
            if fname not in kinds:
                raise LibraryError(f"{name}: unknown field '{fname}'")
            bad = set(spec) & {"finite_elements", "active_components", "nodal_loads"}
            if bad:
                raise LibraryError(f"{name}: field '{fname}': old keys {sorted(bad)} (space, out_of_plane, load)")
            vector = kinds[fname] == "vector"
            comps = (2,) if spec.get("out_of_plane", False) else (tuple(range(t.dimension)) if vector else ())
            family = spec.get("space", "H1" if kind == "dof" else "L2")
            if family not in SPACES:
                raise LibraryError(f"{name}: field '{fname}': unknown space '{family}' ({', '.join(SPACES)})")
            key = fname if kind == "dof" else ("output", fname)
            t.fields[key] = FieldDef(fname, kind, vector, family, comps, _domain_set(spec, all_domains),
                                     spec.get("load"))

    # the DOF kernels by form: K (stiffness), C (damping: the trial's first time derivative), M (mass: the second),
    # F (loads); the operands of C / M are written without dt()
    for group, terms in d.get("dof_kernels", {}).items():
        if group not in FORMS:
            raise LibraryError(f"{name}: unknown kernel form '{group}' ({', '.join(FORMS)})")
        for k in terms:
            coeff, sign = _coefficient(k.get("coeff"))
            trial = _operand(k.get("trial"))
            if trial is not None and trial.dt:
                raise LibraryError(f"{name}: kernel {k}: a time derivative is the form C / M, not dt() in the trial")
            if trial is not None and group in ("C", "M"):
                trial = Operand(trial.field, trial.operator, FORMS.index(group))
            t.terms.append(Term("F" if group == "F" else "K", trial, _operand(k.get("test")), coeff, sign,
                                _domain_set(k, all_domains)))
    # the output fields: their expressions as sums of terms (coefficient [@ *] operand), per domain
    dof_names = {f.name for f in t.fields.values() if f.kind == "dof"}
    for (kind, fname), fdef in [(k, v) for k, v in t.fields.items() if isinstance(k, tuple) and k[0] == "output"]:
        spec = d["output_fields"][fname] or {}
        exprs = {k: v for k, v in spec.items() if k in all_domains or k == "value"}
        explicit = {k for k in exprs if k != "value"}
        unknown = set(spec) - set(exprs) - {"domain", "out_of_plane"}
        if unknown:
            raise LibraryError(f"{name}: output field '{fname}': unknown keys {sorted(unknown)}")
        for key, text in exprs.items():
            doms = frozenset({key}) if key != "value" else frozenset((fdef.domains & t.supported_domains) - explicit)
            if not doms:
                continue
            for sign, coeff, op, operand in _expression_terms(str(text), dof_names, f"{name}: {fname}"):
                if coeff is not None and op is not None:
                    rank = _rank_of(t, coeff)
                    if rank is not None and (op == "@") != (rank == 2):
                        raise LibraryError(f"{name}: {fname} = {text}: '{coeff} {op}': '@' for a tensor coefficient, "
                                           f"'*' for a scalar or vector one")
                t.terms.append(Term(f"output:{fname}", _operand(operand), None, coeff, sign, doms))
    return t


@cache
def element_types() -> dict[str, ElementTypeDef]:
    """All the element types of the library, by name (inheritance resolved)."""
    resolved = _resolve(_json("element_types.json")["element_types"])
    return {name: _element_type(name, d) for name, d in resolved.items()}


def element_type(name_or_index: str | int) -> ElementTypeDef:
    types = element_types()
    if isinstance(name_or_index, int):
        return list(types.values())[name_or_index]
    if name_or_index not in types:
        raise LibraryError(f"unknown element type '{name_or_index}'")
    return types[name_or_index]


def domain_name(name_or_index: str | int) -> str:
    return domains()[name_or_index] if isinstance(name_or_index, int) else str(name_or_index)
