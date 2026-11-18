"""The expressions of the element library and of the nonlinear laws: Python code on numbers and numpy arrays.

Constants, expressions and law coefficients of ``element_types.json`` / ``nonlinear_laws.json`` are Python
expressions: numbers are floats, vectors numpy arrays of shape (3,), tensors (3, 3). ``*`` is elementwise (a number
times anything), ``@`` the matrix / matrix-vector / dot product; numpy functions through ``np`` (``np.linalg.inv``,
``np.outer``, ``np.linalg.norm``); ``a if c else b``. Names: those of the scope (constants, parameters, earlier
expressions), ``pi``, ``I`` (the 3 x 3 identity), ``np``, ``abs``, ``min``, ``max``.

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

#: the names every expression sees (after its scope)
NAMESPACE: dict[str, Any] = {"np": np, "pi": float(np.pi), "I": np.eye(3), "abs": abs, "min": min, "max": max}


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
