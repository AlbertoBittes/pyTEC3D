"""Nonlinear laws (``nonlinear_laws.json``) on a model: solution-dependent coefficients at the quadrature points.

A law of a material (model data ``nonlinear_laws``: per MATERIAL id, the law's ``type`` and its curve tables)
replaces coefficients of the formulation (nu, mu, sigma, rho, ...) on the regions of the material: its secant S(x)
and, when given, its tangent T(x) = d(S(x) x)/dx, functions of an input output field x (B, H, E, Jt) and of the law's
curves, written ``<coefficient>`` and ``<coefficient>_t`` (the tangent kernels use them). A nonlinearity always comes
from a material.

* Selection (``LawSelection.of_model``): the regions of the material where the formulation defines a replaced
  coefficient in the material's domain (the formulation listed by the law, if it lists its element types).
* Registration (``Laws(model, coefficients)``, before the forms are built): every replaced coefficient becomes a point
  override of the coefficients (Coefficients.set_override) on its regions - one array per coefficient, shared by the
  laws replacing it on different regions -, so every coefficient depending on it is a point value.
* Evaluation (``update(vectors)``): the input fields at the points (_outputs.py, from the solution and its rates), then
  the law's expressions compiled by numba (``curve.value(x)`` / ``curve.slope(x)``: piecewise linear tables extended
  by their end segments), written in place into the override arrays; the coefficients' update follows.

Curves (the model data entry of a law, by the keys of its curve in nonlinear_laws.json), as on pyTEC3D 0.5:

* points: ``"<x>": [...], "<y>": [...]``, piecewise linear, extended by the end segments;
* a table (a curve with an argument, ``"args"``: ``power_law_jb``'s E(J, Bt)): ``"<x>": [...]``, ``"<arg>": [...]``
  (strictly increasing), ``"<y>": [[...], ...]`` of shape (x, arg): bilinear, extended linearly;
* analytic: ``"<y>": "<expression>"`` of the variables ``<x>`` (and the argument) with ``"d<y>"``, its x derivative
  (``+ - * / ^``, ``sqrt exp log sin cos tan sinh cosh tanh asin acos atan abs min max``, ``pi``, ``e``, ``mu0``).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np

from . import _library
from ._coefficients import Coefficients
from ._jit import JitCache
from ._outputs import Outputs
from .errors import ModelError
from .model import Model, Region


@dataclass
class LawSelection:
    """A law of the model data on the regions of one material."""

    #: The law's name in nonlinear_laws.json (``bh_curve``).
    name: str
    #: Its definition in nonlinear_laws.json (inputs, curves, coefficients, expressions).
    definition: dict[str, Any]
    #: Its entry in the model data (the type and the curve tables).
    entry: dict[str, Any]
    #: The MATERIAL id.
    material: int
    #: The formulation.
    etype: _library.ElementType
    #: The coefficients it replaces -> whether it gives their tangent.
    coefficients: dict[str, bool]
    #: The regions of the material where the formulation defines a replaced coefficient.
    regions: list[Region] = field(default_factory=list)

    @classmethod
    def of_model(cls, model: Model) -> list[LawSelection]:
        """The laws of the materials of the model data on the regions of a loaded model.

        Args:
            model: The loaded model.

        Returns:
            One selection per (law, material) with regions.

        Raises:
            ModelError: If a law is unknown, or a curve has more than one argument.
        """
        data = model.data.get("nonlinear_laws") or {}
        definitions = _library.Library.json("nonlinear_laws.json")["nonlinear_laws"]
        names = list(definitions)
        bindings = _library.Library.law_bindings()
        et = model.element_type
        out: dict[tuple[str, int], LawSelection] = {}
        for mid, entries in data.items():
            for entry in entries if isinstance(entries, (list, tuple)) else [entries]:
                t = entry["type"]
                name = names[t] if isinstance(t, int) else t
                if name not in definitions:
                    raise ModelError(f"nonlinear_laws[{mid}]: unknown law {t!r}")
                d, b = definitions[name], bindings[name]
                for spec in [d.get("curve") or {}, *d.get("curves", {}).values()]:
                    if len(spec.get("args", [])) > 1:
                        raise ModelError(f"law {name}: curves with more than one argument are not supported")
                if b.element_types is not None and et.name not in b.element_types:
                    continue
                for r in model._regions:
                    if r.material != int(mid):
                        continue
                    present = {c: tangent for c, tangent in b.coefficients.items()
                               if (c in et.expressions and r.domain in et.expressions[c].domains)
                               or (c not in et.expressions and c in et.parameters
                                   and r.domain in et.parameters[c].domains)}
                    if present:
                        out.setdefault((name, int(mid)), cls(name, d, entry, int(mid), et, present)).regions.append(r)
        return list(out.values())

    @property
    def inputs(self) -> list[str]:
        """The output fields the law reads: its input, then its other inputs."""
        return [self.definition["input"], *self.definition.get("inputs", [])]

    @property
    def curves(self) -> dict[str, dict[str, Any]]:
        """The curves of the law, by name (``curve`` for its single curve): their keys in the model data entry."""
        d = self.definition
        return {**({"curve": d["curve"]} if d.get("curve") else {}), **d.get("curves", {})}

    def curve(self, name: str) -> tuple[str, list[np.ndarray]]:
        """A curve of the law in its model data entry.

        Args:
            name: The curve's name (see :attr:`curves`).

        Returns:
            Its form - "points", "table" or "analytic" - and its arrays: (x, y), (x, arg, y), none for an analytic
            curve (its expressions are compiled).

        Raises:
            ModelError: If the entry misses an array or a derivative, an axis is not strictly increasing, or y has
                the wrong shape.
        """
        spec = self.curves[name]
        where = f"law {self.name} of MATERIAL {self.material}"
        x_key, y_key, args = spec["x"], spec["y"], list(spec.get("args", []))
        entry = self.entry
        if y_key not in entry:
            raise ModelError(f"{where}: the curve '{y_key}' is missing")
        if isinstance(entry[y_key], str):
            if not isinstance(entry.get("d" + y_key), str):
                raise ModelError(f"{where}: the analytic law '{y_key}' needs its derivative in {x_key}, 'd{y_key}'")
            return "analytic", []
        axes = []
        for key in (x_key, *args):
            if key not in entry:
                raise ModelError(f"{where}: the curve array '{key}' is missing")
            axis = np.ascontiguousarray(entry[key], dtype=float)
            if axis.ndim != 1 or axis.size < 2 or np.any(np.diff(axis) <= 0):
                raise ModelError(f"{where}: '{key}' must be strictly increasing, of at least two values")
            axes.append(axis)
        y = np.ascontiguousarray(entry[y_key], dtype=float)
        if y.shape != tuple(len(a) for a in axes):
            raise ModelError(f"{where}: '{y_key}' has the shape {y.shape}, expected {tuple(len(a) for a in axes)}")
        return ("table" if args else "points"), [*axes, y]


class Laws:
    """The laws of a model registered on its coefficients (before the forms are built), and their evaluation."""

    #: The numba helpers of the curves: segment search, piecewise linear values and slopes, bilinear tables.
    _CURVE_SOURCE: ClassVar[str] = '''
@njit(cache=True)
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

@njit(cache=True)
def _curve_value(xs, ys, x):
    i = _segment(xs, x)
    return ys[i] + (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]) * (x - xs[i])

@njit(cache=True)
def _curve_slope(xs, ys, x):
    i = _segment(xs, x)
    return (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i])

@njit(cache=True)
def _table_value(xs, ps, ys, x, p):
    i = _segment(xs, x)
    j = _segment(ps, p)
    tx = (x - xs[i]) / (xs[i + 1] - xs[i])
    tp = (p - ps[j]) / (ps[j + 1] - ps[j])
    return ((1 - tx) * (1 - tp) * ys[i, j] + tx * (1 - tp) * ys[i + 1, j] + (1 - tx) * tp * ys[i, j + 1]
            + tx * tp * ys[i + 1, j + 1])

@njit(cache=True)
def _table_slope(xs, ps, ys, x, p):
    i = _segment(xs, x)
    j = _segment(ps, p)
    tp = (p - ps[j]) / (ps[j + 1] - ps[j])
    return ((1 - tp) * (ys[i + 1, j] - ys[i, j]) + tp * (ys[i + 1, j + 1] - ys[i, j + 1])) / (xs[i + 1] - xs[i])
'''
    #: The functions of the analytic curves (the expression syntax of pyTEC3D 0.5).
    _ANALYTIC: ClassVar[dict[str, Any]] = {
        "sqrt": np.sqrt, "exp": np.exp, "log": np.log, "sin": np.sin, "cos": np.cos, "tan": np.tan, "sinh": np.sinh,
        "cosh": np.cosh, "tanh": np.tanh, "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan, "abs": abs,
        "min": min, "max": max, "e": float(np.e)}
    #: Their source in a generated numba module: NumPy's functions (Python's abs / min / max as they are).
    _ANALYTIC_SOURCE: ClassVar[dict[str, str]] = {
        n: ("np." + f.__name__ if isinstance(f, np.ufunc) else repr(f) if isinstance(f, float) else n)
        for n, f in _ANALYTIC.items() if n not in ("abs", "min", "max")}
    #: The arrays of each curve form, in the arguments of a compiled law.
    _CURVE_ARRAYS: ClassVar[dict[str, tuple[str, ...]]] = {"points": ("x", "y"), "table": ("x", "p", "y"),
                                                           "analytic": ()}
    #: The compiled laws, by (law, coefficient, kind, constants, curve forms, analytic curves), shared.
    _compiled_runs: ClassVar[dict[tuple, Callable]] = {}

    def __init__(self, model: Model, coefficients: Coefficients) -> None:
        """Register the laws of a loaded model on its coefficients (before its forms are built).

        Args:
            model: The loaded model.
            coefficients: Its coefficients: the replaced coefficients become point overrides.

        Raises:
            ModelError: If a law or a curve of the model data is invalid.
        """
        #: The loaded model.
        self.model = model
        #: Its coefficients.
        self.coefficients = coefficients
        #: The laws on their regions.
        self.selections = LawSelection.of_model(model)
        for sel in self.selections:   # (the curves of the model data checked here: their form, arrays, derivative)
            for name in sel.curves:
                sel.curve(name)
        q = coefficients.quadrature
        #: Each replaced coefficient (and tangent) -> its values at every quadrature point (the override arrays).
        self.arrays: dict[str, np.ndarray] = {}
        attrs: dict[str, set[int]] = {}
        for sel in self.selections:
            for c, tangent in sel.coefficients.items():
                rank = sel.etype.symbol_rank(c)
                for name in (c, c + "_t") if tangent else (c,):
                    self.arrays.setdefault(name, np.zeros((q.size,) + (3,) * rank))
                    attrs.setdefault(name, set()).update(r.attribute for r in sel.regions)
        for name, values in self.arrays.items():
            coefficients.set_override(name, values, [r for r in model._regions if r.attribute in attrs[name]])
        #: The output fields: the inputs of the laws.
        self.outputs = Outputs(model._layout, coefficients)

    def update(self, vectors: tuple[Any, ...]) -> None:
        """Evaluate the laws at a state, into the override arrays. Collective.

        Args:
            vectors: The solution and its rates (u, v, a): block vectors of true DOFs.
        """
        q = self.coefficients.quadrature
        for sel in self.selections:
            regions = tuple(sel.regions)
            idx = q.points([r.attribute for r in regions])
            inputs = [np.ascontiguousarray(self.outputs.field(sel.etype, f, regions, vectors, law=True)[idx])
                      for f in sel.inputs]
            curves = [a for name in sel.curves for a in sel.curve(name)[1]]
            constants = [float(v) if np.ndim(v) == 0 else np.ascontiguousarray(v, dtype=float)
                         for v in sel.etype.constants.values()]
            for c, tangent in sel.coefficients.items():
                for kind in ("secant", "tangent") if tangent else ("secant",):
                    run = self._compiled(sel, c, kind)
                    out = np.zeros((len(idx),) + self.arrays[c].shape[1:])
                    if len(idx):
                        run(out, *inputs, *curves, *constants)
                    self.arrays[c if kind == "secant" else c + "_t"][idx] = out

    @classmethod
    def _compiled(cls, sel: LawSelection, coefficient: str, kind: str) -> Callable:
        """The compiled evaluation of a law's coefficient at a batch of points, built once (numba, cached per machine).

        Args:
            sel: The law on its regions.
            coefficient: The replaced coefficient.
            kind: "secant" or "tangent" (the secant if the law gives no tangent text).

        Returns:
            ``run(out, *inputs, *curve arrays, *constants)``, setting ``out[i]`` to the value at point i.
        """
        d = sel.definition
        spec = {_library.Library.key(k)[0]: v for k, v in d["coefficients"].items()}[coefficient]
        text = spec.get(kind) or spec["secant"]
        forms = {cv: sel.curve(cv)[0] for cv in sel.curves}
        analytic = tuple((cv, sel.entry[s["y"]], sel.entry["d" + s["y"]]) for cv, s in sel.curves.items()
                         if forms[cv] == "analytic")
        constants = list(sel.etype.constants)
        key = (sel.name, coefficient, kind, tuple(constants), tuple(forms.items()), analytic)
        if key in cls._compiled_runs:
            return cls._compiled_runs[key]

        def code(t: str) -> str:   # the curves' calls as calls of the helpers on their arrays
            for cv, form in forms.items():
                if form == "points":
                    t = re.sub(rf"\b{cv}\.(value|slope)\(", rf"_curve_\1({cv}_x, {cv}_y, ", t)
                elif form == "table":
                    t = re.sub(rf"\b{cv}\.(value|slope)\(", rf"_table_\1({cv}_x, {cv}_p, {cv}_y, ", t)
                else:
                    t = re.sub(rf"\b{cv}\.(value|slope)\(", rf"_analytic_{cv}_\1(", t)
            return t

        args = [*sel.inputs, *(f"{cv}_{a}" for cv, form in forms.items() for a in cls._CURVE_ARRAYS[form]),
                *constants]
        mu0 = float(sel.etype.constants.get("mu0", 4e-7 * np.pi))
        source = [f"pi = {float(np.pi)!r}", "I = np.eye(3)", cls._CURVE_SOURCE]
        for cv, value, slope in analytic:   # the analytic curves: functions of the curve's variables
            spec_cv = sel.curves[cv]
            variables = ", ".join([spec_cv["x"], *spec_cv.get("args", [])])
            for part, expression in (("value", value), ("slope", slope)):
                # (the functions of the analytic syntax as locals: the names of the law's module stay free)
                names = "".join(f"    {n} = {cls._ANALYTIC_SOURCE[n]}\n" for n in cls._ANALYTIC_SOURCE
                                if re.search(rf"\b{n}\b", expression))
                python = str(expression).replace("^", "**")
                source.append(f"{JitCache.DECORATOR}\ndef _analytic_{cv}_{part}({variables}):\n"
                              f"    mu0 = {mu0!r}\n{names}    return {python}\n")
        source += [JitCache.DECORATOR, f"def _f({', '.join(args)}):"]
        source += [f"    {name} = {code(expr)}" for name, expr in d.get("expressions", {}).items()]
        source.append(f"    return {code(text)}")
        n_in = len(sel.inputs)
        params = [f"a{k}" for k in range(len(args))]
        call = ", ".join(f"a{k}[i]" if k < n_in else f"a{k}" for k in range(len(args)))
        source += ["", JitCache.DECORATOR, f"def _run(out, {', '.join(params)}):",
                   "    for i in range(out.shape[0]):", f"        out[i] = _f({call})", ""]
        cls._compiled_runs[key] = JitCache.load("\n".join(source))._run
        return cls._compiled_runs[key]
