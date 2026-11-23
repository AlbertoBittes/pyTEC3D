"""The expressions of the element library and of the nonlinear laws: Python code on numbers and numpy arrays.

Constants, expressions and law coefficients of ``element_types.json`` / ``nonlinear_laws.json`` are Python
expressions: numbers are floats, vectors numpy arrays of shape (3,), tensors (3, 3). ``*`` is elementwise (a number
times anything), ``@`` the matrix / matrix-vector / dot product; numpy functions through ``np`` (``np.linalg.inv``,
``np.outer``, ``np.linalg.norm``); ``a if c else b``. Names: those of the scope (constants, parameters, earlier
expressions), ``pi``, ``I`` (the 3 x 3 identity), ``np``, ``abs``, ``min``, ``max``, and the matrix helpers of the
kernels the library expands (``_col``, ``_kron``, ``_tmm``, ...).

Values constant per region are evaluated here once (:func:`evaluate`); the laws, functions of fields at the
quadrature points, put the same text in numba-compiled functions (laws.py).
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
from functools import cache
from typing import Any

import numpy as np

Value = Any  # float | np.ndarray

# ---- matrix helpers of the expanded kernels (library.py): plain NumPy here, the same code compiled by numba for the
# point values (coefficients.py, NAMESPACE_SOURCE). Shapes: frame vectors (3,), operand maps 2D (operand size x quantity
# size), the kernel coefficient reshaped to a matrix (test operand size x trial operand size).


def _col(v):
    """A vector as a column (n, 1)."""
    out = np.zeros((v.shape[0], 1))
    for i in range(v.shape[0]):
        out[i, 0] = v[i]
    return out


def _row(v):
    """A vector as a row (1, n)."""
    out = np.zeros((1, v.shape[0]))
    for i in range(v.shape[0]):
        out[0, i] = v[i]
    return out


def _one(s):
    """A number as a 1 x 1 matrix."""
    out = np.zeros((1, 1))
    out[0, 0] = s
    return out


def _s1(s):
    """A number as a vector of one entry."""
    out = np.zeros(1)
    out[0] = s
    return out


def _eye(n):
    return np.eye(n)


def _kron(e):
    """e (x) I3, (3 n, 3): the gradient of u e (n entries of e) from the gradient of u."""
    n = e.shape[0]
    out = np.zeros((3 * n, 3))
    for i in range(n):
        for k in range(3):
            out[3 * i + k, k] = e[i]
    return out


def _ncross(e):
    """-[e]x (3, 3): the curl of u e from the gradient of u (curl(u e) = grad u x e)."""
    out = np.zeros((3, 3))
    out[0, 1], out[0, 2] = e[2], -e[1]
    out[1, 0], out[1, 2] = -e[2], e[0]
    out[2, 0], out[2, 1] = e[1], -e[0]
    return out


def _flat(m):
    """A 3 x 3 matrix as a column (9, 1), row major."""
    out = np.zeros((9, 1))
    for i in range(3):
        for j in range(3):
            out[3 * i + j, 0] = m[i, j]
    return out


def _mat(c, nt, nu):
    """A coefficient tensor as the matrix (nt, nu) between the test and the trial operands (row major)."""
    return np.ascontiguousarray(c).reshape((nt, nu))


def _vec(c, n):
    return np.ascontiguousarray(c).reshape(n)


def _tmm(lt, c, lu):
    """lt^T c lu."""
    return np.ascontiguousarray(lt.T) @ np.ascontiguousarray(c) @ np.ascontiguousarray(lu)


def _tv(lt, c):
    """lt^T c."""
    return np.ascontiguousarray(lt.T) @ np.ascontiguousarray(c)


HELPERS: dict[str, Any] = {f.__name__: f for f in (_col, _row, _one, _s1, _eye, _kron, _ncross, _flat, _mat, _vec,
                                                     _tmm, _tv)}

#: the names every expression sees (after its scope)
NAMESPACE: dict[str, Any] = {"np": np, "pi": float(np.pi), "I": np.eye(3), "abs": abs, "min": min, "max": max,
                             **HELPERS}


def _namespace_source() -> str:
    """NAMESPACE as the source of a generated numba module (jit.py): its constants and the helpers."""
    from .jit import function_source
    lines = [f"pi = {float(np.pi)!r}", "I = np.eye(3)", ""]
    return "\n".join(lines) + "\n" + "\n".join(function_source(f) for f in HELPERS.values())


#: the names every compiled expression sees (abs, min, max: Python's, as numba compiles them)
NAMESPACE_SOURCE = _namespace_source()


class ExpressionError(ValueError):
    """An expression that cannot be compiled or evaluated."""


@cache
def compiled(text: str):
    try:
        return compile(text, f"<expression {text!r}>", "eval")
    except SyntaxError as error:
        raise ExpressionError(f"'{text}': {error.msg}") from None


@cache
def names(text: str) -> frozenset[str]:
    """The free names of an expression (attributes of ``np`` and curves excluded)."""
    tree = ast.parse(text, mode="eval")
    return frozenset(n.id for n in ast.walk(tree) if isinstance(n, ast.Name))


def evaluate(text: str | float | int, scope: Mapping[str, Any]) -> Value:
    """Evaluates an expression (or returns a number) with the names of @p scope."""
    if isinstance(text, (int, float)):
        return float(text)
    glb = {"__builtins__": {}, **NAMESPACE}
    try:
        value = eval(compiled(text), glb, dict(scope))
    except ExpressionError:
        raise
    except Exception as error:   # an undefined name, a shape mismatch...
        raise ExpressionError(f"'{text}': {error}") from None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    return np.asarray(value, dtype=float)
