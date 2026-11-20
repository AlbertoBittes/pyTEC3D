"""Nonlinear laws (``nonlinear_laws.json``) on a model: solution-dependent coefficients at the quadrature points.

A law, selected by the model data (``nonlinear_laws``: per MATERIAL, CONSTANT or TYPE id, by the law's ``source``,
with its curve tables), replaces coefficients of the element types (nu, mu, sigma, rho, ...) on the regions of that
id: its secant S(x) and, when given, its tangent T(x) = d(S(x) x)/dx, functions of an input output field x (B, H, E,
Jt) and of the law's curves, written ``<coefficient>`` and ``<coefficient>_t`` (the tangent kernels use them).

* Selection: the regions of the id whose element type defines a replaced coefficient in the region's domain (and is
  listed by the law, if it lists its element types).
* Registration (``Laws(model, coefficients)``, before the forms are built): every replaced coefficient becomes a point
  override of the coefficients (Coefficients.set_override) on its regions - one array per coefficient, shared by the
  laws replacing it on different regions -, so every coefficient depending on it is a point value.
* Evaluation (``update(vectors)``): the input fields at the points (outputs.py, from the solution and its rates), then
  the law's expressions compiled by numba (``curve.value(x)`` / ``curve.slope(x)``: piecewise linear tables extended
  by their end segments), written in place into the override arrays; the coefficients' update follows.

Not supported yet: curves with arguments (tables on grids, power_law_jb).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import library
from .coefficients import Coefficients
from .model import Model, ModelError, Region
from .outputs import Outputs

#: the region id a law's ``source`` selects by
SOURCE_KEY = {"mat": "material", "rc": "constant", "me": "type_id"}


@dataclass
class LawSelection:
    """A law on the regions of one element type selected by one model data row."""

    name: str
    definition: dict[str, Any]
    entry: dict[str, Any]
    row: int
    etype: library.ElementType
    coefficients: dict[str, bool]                       # replaced coefficient -> has a tangent
    regions: list[Region] = field(default_factory=list)

    @property
    def inputs(self) -> list[str]:
        return [self.definition["input"], *self.definition.get("inputs", [])]

    @property
    def curves(self) -> dict[str, dict[str, Any]]:
        d = self.definition
        return {**({"curve": d["curve"]} if d.get("curve") else {}), **d.get("curves", {})}


def selections(model: Model) -> list[LawSelection]:
    """The laws of the model data on the regions of the model."""
    data = model.data.get("nonlinear_laws") or {}
    definitions = library._json("nonlinear_laws.json")["nonlinear_laws"]
    names = list(definitions)
    bindings = library.law_bindings()
    out: dict[tuple[str, int, str], LawSelection] = {}
    for row, entries in data.items():
        for entry in entries if isinstance(entries, list) else [entries]:
            t = entry["type"]
            name = names[t] if isinstance(t, int) else t
            if name not in definitions:
                raise ModelError(f"nonlinear_laws[{row}]: unknown law {t!r}")
            d, b = definitions[name], bindings[name]
            curves = [d.get("curve") or {}, *d.get("curves", {}).values()]
            if any(c.get("args") for c in curves):
                raise ModelError(f"law {name}: curves with arguments are not supported yet")
            key = SOURCE_KEY[d["source"]]
            for r in model.regions:
                et = r.element_type
                if getattr(r, key) != int(row) or (b.element_types is not None and et.name not in b.element_types):
                    continue
                present = {c: tangent for c, tangent in b.coefficients.items() if _defined(et, c, r.domain)}
                if not present:
                    continue
                sel = out.setdefault((name, int(row), et.name), LawSelection(name, d, entry, int(row), et, present))
                sel.regions.append(r)
    return list(out.values())


def _defined(etype: library.ElementType, name: str, domain: str) -> bool:
    if name in etype.expressions:
        return domain in etype.expressions[name].domains
    return name in etype.parameters and domain in etype.parameters[name].domains


class Laws:
    """The laws of a model registered on its coefficients (before the forms are built) and their evaluation."""

    def __init__(self, model: Model, coefficients: Coefficients):
        self.model = model
        self.coefficients = coefficients
        self.selections = selections(model)
        q = coefficients.quadrature
        #: replaced coefficient (and tangent) -> its values at every quadrature point (the override arrays)
        self.arrays: dict[str, np.ndarray] = {}
        attrs: dict[str, set[int]] = {}
        for sel in self.selections:
            for c, tangent in sel.coefficients.items():
                rank = sel.etype.symbol_rank(c)
                for name in (c, c + "_t") if tangent else (c,):
                    self.arrays.setdefault(name, np.zeros((q.size,) + (3,) * rank))
                    attrs.setdefault(name, set()).update(r.attribute for r in sel.regions)
        for name, values in self.arrays.items():
            coefficients.set_override(name, values, [r for r in model.regions if r.attribute in attrs[name]])
        self.outputs = Outputs(model.layout, coefficients)

    def update(self, vectors: tuple[Any, ...]) -> None:
        """Evaluates the laws at the state @p vectors (the solution and its rates): the override arrays in place."""
        q = self.coefficients.quadrature
        for sel in self.selections:
            regions = tuple(sel.regions)
            idx = q.points([r.attribute for r in regions])
            inputs = [np.ascontiguousarray(self.outputs.field(sel.etype, f, regions, vectors)[idx])
                      for f in sel.inputs]
            curves = []
            for c in sel.curves.values():
                for axis in ("x", "y"):
                    if c[axis] not in sel.entry:
                        raise ModelError(f"law {sel.name} on row {sel.row}: the curve array '{c[axis]}' is missing")
                    curves.append(np.ascontiguousarray(sel.entry[c[axis]], dtype=float))
            constants = [float(v) if np.ndim(v) == 0 else np.ascontiguousarray(v, dtype=float)
                         for v in sel.etype.constants.values()]
            for c, tangent in sel.coefficients.items():
                for kind in ("secant", "tangent") if tangent else ("secant",):
                    run = _compiled(sel, c, kind)
                    out = np.zeros((len(idx),) + self.arrays[c].shape[1:])
                    if len(idx):
                        run(out, *inputs, *curves, *constants)
                    self.arrays[c if kind == "secant" else c + "_t"][idx] = out


# ---- code generation -------------------------------------------------------------------------------------------

_HELPERS = '''
@njit(cache=False)
def _segment(xs, x):
    n = xs.shape[0]
    if x <= xs[0]:
        return 0
    if x >= xs[n - 1]:
        return n - 2
    lo, hi = 0, n - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if xs[mid] <= x:
            lo = mid
        else:
            hi = mid
    return lo

@njit(cache=False)
def _curve_value(xs, ys, x):
    i = _segment(xs, x)
    return ys[i] + (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]) * (x - xs[i])

@njit(cache=False)
def _curve_slope(xs, ys, x):
    i = _segment(xs, x)
    return (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i])
'''

_COMPILED: dict[tuple, Callable] = {}


def _compiled(sel: LawSelection, coefficient: str, kind: str) -> Callable:
    """``run(out, *inputs, *curve arrays, *constants)``: out[i] = the law's @p kind of @p coefficient at point i."""
    d = sel.definition
    spec = {library._key(k)[0]: v for k, v in d["coefficients"].items()}[coefficient]
    text = spec.get(kind) or spec["secant"]
    curves = list(sel.curves)
    constants = list(sel.etype.constants)
    key = (sel.name, coefficient, kind, tuple(constants))
    if key not in _COMPILED:
        from numba import njit

        def code(t: str) -> str:
            for cv in curves:
                t = re.sub(rf"\b{cv}\.(value|slope)\(", rf"_curve_\1({cv}_x, {cv}_y, ", t)
            return t

        args = [*sel.inputs, *(f"{cv}_{a}" for cv in curves for a in ("x", "y")), *constants]
        body = [f"def _f({', '.join(args)}):"]
        body += [f"    {name} = {code(expr)}" for name, expr in d.get("expressions", {}).items()]
        body.append(f"    return {code(text)}")
        namespace: dict[str, Any] = {"np": np, "njit": njit, "pi": float(np.pi), "I": np.eye(3), "abs": abs,
                                     "min": min, "max": max}
        exec(_HELPERS, namespace)  # noqa: S102 - the element library's own law definitions
        exec("\n".join(body), namespace)  # noqa: S102
        namespace["_f"] = njit(namespace["_f"])
        n_in = len(sel.inputs)
        params = [f"a{k}" for k in range(len(args))]
        call = ", ".join(f"a{k}[i]" if k < n_in else f"a{k}" for k in range(len(args)))
        run = [f"def _run(out, {', '.join(params)}):",
               "    for i in range(out.shape[0]):",
               f"        out[i] = _f({call})"]
        exec("\n".join(run), namespace)  # noqa: S102
        _COMPILED[key] = njit(namespace["_run"])
    return _COMPILED[key]
