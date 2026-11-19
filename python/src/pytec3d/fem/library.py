"""The element library (``pytec3d_element_library``) read into Python objects for the MFEM solver.

An element type (``element_types.json``, after ``inherits`` is resolved) gives:

* its DOF fields and output fields (fields.json says scalar or vector), each with the domains where it exists, its
  active components and, for DOF fields, its finite element family (``LAGRANGE`` by default, ``NEDELEC_ONE``); the
  output fields are derived (coefficients of the solution, written on L2 spaces);
* its ``parameters`` (values by region: the material of the region, then its real constants), ``element_loads``
  (element arrays) and ``nodal_loads`` (circuit / nodal loads), constants and expressions (expressions.py);
* its kernels as :class:`Term` objects: ``K`` / ``F`` of the DOF system, and ``output_kernels`` of the output fields.

The old format (prefixes ``mat.`` / ``rc.`` / ``me.`` / ``mn.``, ``nodal_fields`` / ``element_fields`` and their
kernels) is still read (the element definition of a field first).
The semantics are those documented in ``solver/tools/generate_registries.py`` (the reference of the library format).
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
    family: str                  # LAGRANGE | NEDELEC_ONE (dof), L2 (output)
    components: tuple[int, ...]  # active components
    domains: frozenset[str]
    nodal_load: str | None = None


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
    # parameters: region values (looked up in the material, then the real constants of the region), element loads
    # (element arrays) and nodal loads (circuit / nodal loads); the old prefixes (mat. rc. me. mn.) still accepted
    legacy = {"mat": "region", "rc": "region", "me": "element", "mn": "node"}
    for section, source in (("parameters", "region"), ("element_loads", "element"), ("nodal_loads", "node")):
        for key, spec in d.get(section, {}).items():
            src = source
            if "." in key:
                prefix, key = key.split(".", 1)
                src = legacy.get(prefix, source)
            pname, rank = _key(key)
            t.parameters[pname] = Parameter(src, pname, rank, _domain_set(spec, all_domains),
                                            (spec or {}).get("default"))
    for key, spec in d.get("expressions", {}).items():
        ename, rank = _key(key)
        text = spec if isinstance(spec, str) else spec["value"]
        t.expressions[ename] = (text, _domain_set(spec if isinstance(spec, dict) else None, all_domains), rank)

    kinds = field_kinds()
    # the DOF fields and the output fields (derived: evaluated as coefficients, written on L2 spaces); the old
    # "element_fields" / "nodal_fields" (and kernels) are read as output fields, the element definition first
    sections = (("dof", "dof_fields"), ("output", "output_fields"), ("output", "element_fields"),
                ("output", "nodal_fields"))
    for kind, section in sections:
        for fname, spec in d.get(section, {}).items():
            spec = spec or {}
            if fname not in kinds:
                raise LibraryError(f"{name}: unknown field '{fname}'")
            key = fname if kind == "dof" else ("output", fname)
            if key in t.fields:
                continue
            vector = kinds[fname] == "vector"
            comps = tuple(COMPONENTS[c] for c in spec.get("active_components", "xyz"[: t.dimension]))
            family = spec.get("finite_elements", "LAGRANGE" if kind == "dof" else "L2")
            t.fields[key] = FieldDef(fname, kind, vector, family, comps if vector or "active_components" in spec else (),
                                     _domain_set(spec, all_domains), spec.get("nodal_loads"))

    for group, terms in d.get("dof_kernels", {}).items():
        for k in terms:
            coeff, sign = _coefficient(k.get("coeff"))
            t.terms.append(Term(group, _operand(k.get("trial")), _operand(k.get("test")), coeff, sign,
                                _domain_set(k, all_domains)))
    done = set()
    for section in ("output_kernels", "element_kernels", "nodal_kernels"):
        for group, terms in d.get(section, {}).items():
            if group in done:
                continue
            done.add(group)
            for k in terms:
                coeff, sign = _coefficient(k.get("coeff"))
                t.terms.append(Term(f"output:{group}", _operand(k.get("trial")), _operand(k.get("test")), coeff, sign,
                                    _domain_set(k, all_domains)))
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
