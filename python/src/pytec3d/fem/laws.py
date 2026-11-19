"""Nonlinear laws (``nonlinear_laws.json``) as numba-compiled MFEM coefficients.

A law, selected by the model data on the cells of a MATERIAL / CONSTANT / TYPE id, replaces coefficients of the
element type (nu, mu, sigma, rho) by a secant S(x) and a tangent T(x) = d(S(x) x)/dx, functions of an input field x
(B, H, E, Jt) at the quadrature points. Here the law's expressions are translated from the expression tree
(expressions.py) into Python source compiled by numba, the input being an MFEM coefficient of the solution
(fields.py): ``mfem.jit.matrix(..., dependency=(x,))`` evaluates the law in compiled code at every quadrature point
of the assembly. No C++ code is generated.

Curves: tables (x strictly increasing) extended by their first and last segments (value, slope), as the C++ solver.
Not supported yet: curves with arguments (tables on grids, power_law_jb), analytic curves.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import cache
from typing import Any

import numpy as np

from . import expressions as ex
from . import library
from ._mfem import mfem
from .model import ModelError, Region


@cache
def definitions() -> dict[str, dict[str, Any]]:
    return dict(json.loads((library.data_dir() / "nonlinear_laws.json").read_text())["nonlinear_laws"])


SOURCE_KEY = {"mat": "material", "rc": "constant", "me": "type_id"}


@dataclass
class LawSelection:
    """A law selected on some regions: its definition, the model data entry (curve arrays), the regions."""

    name: str
    definition: dict[str, Any]
    entry: dict[str, Any]
    row: int
    regions: list[Region] = field(default_factory=list)

    @property
    def replaces(self) -> set[str]:
        return {library._key(k)[0] for k in self.definition["coefficients"]}

    @property
    def input(self) -> str:
        return self.definition["input"]


def selections(model) -> list[LawSelection]:
    """The laws of the model data on the regions of the model (a region gets the laws of its TYPE, MATERIAL and
    CONSTANT ids whose definition applies to its element type)."""
    data = model.data.get("nonlinear_laws", {}) or {}
    names = list(definitions())
    out: dict[tuple[str, int], LawSelection] = {}
    for row, entries in data.items():
        for entry in entries if isinstance(entries, list) else [entries]:
            t = entry["type"]
            name = names[t] if isinstance(t, int) else t
            d = definitions()[name]
            key = SOURCE_KEY[d["source"]]
            for r in model.regions:
                if getattr(r, key) != int(row):
                    continue
                allowed = d.get("element_types")
                replaced = {library._key(k)[0] for k in d["coefficients"]}
                if allowed is not None and r.element_type.name not in allowed:
                    continue
                if not replaced & (set(r.element_type.parameters) | set(r.element_type.expressions)):
                    continue
                out.setdefault((name, int(row)), LawSelection(name, d, entry, int(row))).regions.append(r)
    return list(out.values())


# ---- code generation --------------------------------------------------------------------------------------------

# numba helpers, available to the generated source
_HELPERS = '''
import numpy as np
from numba import njit

_I3 = np.eye(3)
I = _I3

# small fixed-size linear algebra (numba's np.dot / np.linalg need scipy's BLAS / LAPACK)
@njit(cache=False)
def _dot(a, b):
    s = 0.0
    for i in range(a.shape[0]):
        s += a[i] * b[i]
    return s

@njit(cache=False)
def _mv(m, v):
    out = np.zeros(m.shape[0])
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            out[i] += m[i, j] * v[j]
    return out

@njit(cache=False)
def _mm(a, b):
    out = np.zeros((a.shape[0], b.shape[1]))
    for i in range(a.shape[0]):
        for j in range(b.shape[1]):
            for k in range(a.shape[1]):
                out[i, j] += a[i, k] * b[k, j]
    return out

@njit(cache=False)
def _outer(a, b):
    out = np.zeros((a.shape[0], b.shape[0]))
    for i in range(a.shape[0]):
        for j in range(b.shape[0]):
            out[i, j] = a[i] * b[j]
    return out

@njit(cache=False)
def _det3(m):
    return (m[0, 0] * (m[1, 1] * m[2, 2] - m[1, 2] * m[2, 1]) - m[0, 1] * (m[1, 0] * m[2, 2] - m[1, 2] * m[2, 0])
            + m[0, 2] * (m[1, 0] * m[2, 1] - m[1, 1] * m[2, 0]))

@njit(cache=False)
def _inv3(m):
    d = _det3(m)
    out = np.zeros((3, 3))
    out[0, 0] = (m[1, 1] * m[2, 2] - m[1, 2] * m[2, 1]) / d
    out[0, 1] = (m[0, 2] * m[2, 1] - m[0, 1] * m[2, 2]) / d
    out[0, 2] = (m[0, 1] * m[1, 2] - m[0, 2] * m[1, 1]) / d
    out[1, 0] = (m[1, 2] * m[2, 0] - m[1, 0] * m[2, 2]) / d
    out[1, 1] = (m[0, 0] * m[2, 2] - m[0, 2] * m[2, 0]) / d
    out[1, 2] = (m[0, 2] * m[1, 0] - m[0, 0] * m[1, 2]) / d
    out[2, 0] = (m[1, 0] * m[2, 1] - m[1, 1] * m[2, 0]) / d
    out[2, 1] = (m[0, 1] * m[2, 0] - m[0, 0] * m[2, 1]) / d
    out[2, 2] = (m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0]) / d
    return out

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

#: transforms of the 3D law values into what an integrator takes (system.py): numba source of each, by name
TRANSFORMS = {
    None: ("full", None),
    "_first2": ("matrix2", "v[:2, :2].copy()"),
    "_zz": ("scalar", "v[2, 2]"),
    "_c22": ("scalar", "v[1, 1]"),
    "_rt_c_r": ("matrix2", "np.array([[v[1, 1], -v[1, 0]], [-v[0, 1], v[0, 0]]])"),
    # the axisymmetric curl-curl cross terms (system._axi_q1 / _axi_q2): s R^T c^T e_2, s R^T c e_2 (s = -1)
    "_axi_q1": ("vector2", "np.array([v[1, 1], -v[1, 0]])"),
    "_axi_q2": ("vector2", "np.array([v[1, 1], -v[0, 1]])"),
}
#: the same on a scalar law value (c = v I)
SCALAR_TRANSFORMS = {"_axi_q1": "np.array([v, 0.0])", "_axi_q2": "np.array([v, 0.0])"}


def build_coefficient(selection: LawSelection, coefficient: str, kind: str, scope: dict[str, Any], input_coeff: Any,
                      input_dim: int, sign: float, factor: float, transform: str | None, keep: list[Any],
                      pointwise: bool = True) -> tuple[Any, int]:
    """The secant (@p kind "secant") or tangent of @p coefficient of a law, as a numba MFEM coefficient of the input
    coefficient (its value padded to 3 components): sign * factor * transform(value). Returns (coefficient, rank)."""
    d = selection.definition
    coeffs = {library._key(k)[0]: v for k, v in d["coefficients"].items()}
    spec = coeffs[coefficient]
    text = spec.get(kind) or spec["secant"]
    curves = {}
    if d.get("curve"):
        curves["curve"] = (d["curve"]["x"], d["curve"]["y"])
    for cname, c in d.get("curves", {}).items():
        curves[cname] = (c["x"], c["y"])
    inp = selection.input
    if any(c.get("args") for c in [d.get("curve") or {}] + list(d.get("curves", {}).values())):
        raise ModelError(f"law {selection.name}: curves with arguments are not supported yet")
    consts: dict[str, Any] = {}
    for k, v in scope.items():
        if k == inp or k in d.get("expressions", {}):
            continue
        if isinstance(v, (int, float, np.floating)) or (isinstance(v, np.ndarray) and v.ndim in (1, 2)):
            consts[k] = v

    def code(text: str) -> str:
        # the curves: name.value(x) / name.slope(x) -> the table helpers on its arrays
        for cv in curves:
            text = re.sub(rf"\b{cv}\.(value|slope)\(", rf"_curve_\1({cv}_x, {cv}_y, ", text)
        return text

    lines = [f"    {name} = {code(expr)}" for name, expr in d.get("expressions", {}).items()]
    lines.append(f"    v = {code(text)}")
    # the rank of the result: evaluated once on a sample input (numpy, no numba)
    rank = int(np.ndim(_sample(selection, d, text, scope, inp, curves)))
    out_kind, tcode = TRANSFORMS[transform]
    if rank == 0:
        out_kind, tcode = ("vector2", SCALAR_TRANSFORMS[transform]) if transform in SCALAR_TRANSFORMS else ("scalar", None)
    if tcode is not None:
        lines.append(f"    v = {tcode}")
    scale = float(sign) * float(factor)
    # the generated function: (ptx, x) -> value; x the input of dimension input_dim, padded to 3
    body = ["def _law(ptx, x_in):",
            f"    {inp} = np.zeros(3)",
            f"    {inp}[:{input_dim}] = x_in[:{input_dim}]",
            *lines,
            f"    return {scale!r} * v"]
    glb: dict[str, Any] = {}
    exec(_HELPERS, glb)
    glb.update({"pi": float(np.pi)})
    for cname, (x, y) in curves.items():
        if x not in selection.entry or y not in selection.entry:
            raise ModelError(f"law {selection.name} on row {selection.row}: the curve arrays '{x}', '{y}' are missing")
        glb[f"{cname}_x"] = np.ascontiguousarray(selection.entry[x], dtype=float)
        glb[f"{cname}_y"] = np.ascontiguousarray(selection.entry[y], dtype=float)
    for k, v in consts.items():
        glb[k] = float(v) if np.ndim(v) == 0 else np.ascontiguousarray(v, dtype=float)
    from . import jit
    source = "\n".join(body)
    n = 3 if out_kind == "full" and input_dim == 3 else 2
    if out_kind == "full" and n == 2:
        source = "\n".join(body[:-1] + ["    v = v[:2, :2].copy()", body[-1]])
    exec(source, glb)
    fn = glb["_law"]
    # compiled once per generated text and constants (the same law on several regions / steps)
    key = ("law", source, tuple(sorted((k, np.asarray(v).tobytes()) for k, v in consts.items())),
           tuple(sorted((k, glb[f"{k}_x"].tobytes(), glb[f"{k}_y"].tobytes()) for k in curves)))
    rk = 0 if out_kind == "scalar" else (1 if out_kind == "vector2" else 2)
    if not pointwise:   # evaluated at many points at once only (evaluate()): no MFEM coefficient compiled
        c = _PointLaw()
    elif out_kind == "scalar":
        c = jit.coefficient("scalar", fn, (input_coeff,), key=key)
    elif out_kind == "vector2":
        c = jit.coefficient("vector", fn, (input_coeff,), (2,), key=key)
    else:
        c = jit.coefficient("matrix", fn, (input_coeff,), (n, n), key=key)
    keep.extend([c, input_coeff])
    c._law_batch = (fn, rk, n if rk == 2 else (2 if rk == 1 else 1), key)   # for evaluate() (vectorised)
    return c, rk


class _PointLaw:
    """A law for evaluate() only (the vectorised assembly): its generated function, no MFEM coefficient."""


_BATCH: dict[Any, Any] = {}


def evaluate(coefficient: Any, x: np.ndarray, inputs: np.ndarray) -> np.ndarray:
    """The law of a coefficient made by build_coefficient at many points at once: @p x (n, 3) the coordinates,
    @p inputs (n, d) its input there -> (n,) / (n, k) / (n, k, k). One compiled loop per law (numba, cached)."""
    fn, rank, size, key = coefficient._law_batch
    if key not in _BATCH:
        from numba import njit
        f = njit(fn)
        if rank == 0:
            def run(X, Y):
                out = np.empty(X.shape[0])
                for q in range(X.shape[0]):
                    out[q] = f(X[q], Y[q])
                return out
        elif rank == 1:
            def run(X, Y):
                out = np.empty((X.shape[0], size))
                for q in range(X.shape[0]):
                    out[q] = f(X[q], Y[q])
                return out
        else:
            def run(X, Y):
                out = np.empty((X.shape[0], size, size))
                for q in range(X.shape[0]):
                    out[q] = f(X[q], Y[q])
                return out
        _BATCH[key] = njit(run)
    return _BATCH[key](np.ascontiguousarray(x, dtype=float), np.ascontiguousarray(inputs, dtype=float))


class _SampleCurve:
    def __init__(self, x, y):
        self.x, self.y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)

    def value(self, t):
        i = int(np.clip(np.searchsorted(self.x, t) - 1, 0, len(self.x) - 2))
        return float(self.y[i] + (self.y[i + 1] - self.y[i]) / (self.x[i + 1] - self.x[i]) * (t - self.x[i]))

    def slope(self, t):
        i = int(np.clip(np.searchsorted(self.x, t) - 1, 0, len(self.x) - 2))
        return float((self.y[i + 1] - self.y[i]) / (self.x[i + 1] - self.x[i]))


def _sample(selection: LawSelection, d: dict, text: str, scope: dict, inp: str, curves: dict) -> Any:
    """The value of a law expression for a sample input (its rank)."""
    sc = dict(scope)
    sc[inp] = np.array([0.3, 0.2, 0.1])
    for i in d.get("inputs", []):
        sc[i] = np.array([0.3, 0.2, 0.1])
    for cv, (x, y) in curves.items():
        sc[cv] = _SampleCurve(selection.entry[x], selection.entry[y])
    for name, expr in d.get("expressions", {}).items():
        sc[name] = ex.evaluate(expr, sc)
    return ex.evaluate(text, sc)
