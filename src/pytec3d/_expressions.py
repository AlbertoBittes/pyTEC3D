"""The expressions of the formulations and of the nonlinear laws: Python code on numbers and numpy arrays.

Constants, expressions and law coefficients of the formulations (pytec3d.weakform) and the laws
(pytec3d.formulations.laws) are Python expressions: numbers are floats, vectors numpy arrays of shape (3,), tensors (3,
3). ``*`` is elementwise (a number times anything), ``@`` the matrix / matrix-vector / dot product; numpy functions
through ``np`` (``np.linalg.inv``, ``np.outer``, ``np.linalg.norm``); ``a if c else b``. Names: those of the scope
(constants, parameters, earlier expressions), ``pi``, ``I`` (the 3 x 3 identity), ``np``, ``abs``, ``min``, ``max``, and
the matrix helpers of the kernels the library expands (``_col``, ``_kron``, ``_tmm``, ...: :class:`KernelHelpers`).

Values constant per region are evaluated here once (``Expressions.evaluate``); the point values and the laws,
functions of fields at the quadrature points, put the same text in numba-compiled functions (_coefficients.py,
_laws.py: ``Expressions.NAMESPACE_SOURCE``).
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
from functools import cache
from typing import Any, ClassVar

import numpy as np

from ._jit import JitCache
from .errors import ExpressionError


class KernelHelpers:
    """The matrix helpers of the kernels the library expands (_library.py): never instantiated.

    Plain NumPy here, the same code compiled by numba for the point values (its loops are numba's). Shapes: frame
    vectors (3,), operand maps 2D (operand size x quantity size), the kernel coefficient reshaped to a matrix (test
    operand size x trial operand size). The expressions call them by their names (``_col``, ...).
    """

    @staticmethod
    def _col(v):
        """A vector as a column (n, 1)."""
        out = np.zeros((v.shape[0], 1))
        for i in range(v.shape[0]):
            out[i, 0] = v[i]
        return out

    @staticmethod
    def _row(v):
        """A vector as a row (1, n)."""
        out = np.zeros((1, v.shape[0]))
        for i in range(v.shape[0]):
            out[0, i] = v[i]
        return out

    @staticmethod
    def _one(s):
        """A number as a 1 x 1 matrix."""
        out = np.zeros((1, 1))
        out[0, 0] = s
        return out

    @staticmethod
    def _s1(s):
        """A number as a vector of one entry."""
        out = np.zeros(1)
        out[0] = s
        return out

    @staticmethod
    def _eye(n):
        """The n x n identity."""
        return np.eye(n)

    @staticmethod
    def _kron(e):
        """e (x) I3, (3 n, 3): the gradient of u e (n entries of e) from the gradient of u."""
        n = e.shape[0]
        out = np.zeros((3 * n, 3))
        for i in range(n):
            for k in range(3):
                out[3 * i + k, k] = e[i]
        return out

    @staticmethod
    def _ncross(e):
        """-[e]x (3, 3): the curl of u e from the gradient of u (curl(u e) = grad u x e)."""
        out = np.zeros((3, 3))
        out[0, 1], out[0, 2] = e[2], -e[1]
        out[1, 0], out[1, 2] = -e[2], e[0]
        out[2, 0], out[2, 1] = e[1], -e[0]
        return out

    @staticmethod
    def _flat(m):
        """A 3 x 3 matrix as a column (9, 1), row major."""
        out = np.zeros((9, 1))
        for i in range(3):
            for j in range(3):
                out[3 * i + j, 0] = m[i, j]
        return out

    @staticmethod
    def _mat(c, nt, nu):
        """A coefficient tensor as the matrix (nt, nu) between the test and the trial operands (row major)."""
        return np.ascontiguousarray(c).reshape((nt, nu))

    @staticmethod
    def _vec(c, n):
        """A coefficient as a vector of n entries."""
        return np.ascontiguousarray(c).reshape(n)

    @staticmethod
    def _tmm(lt, c, lu):
        """lt^T c lu."""
        return np.ascontiguousarray(lt.T) @ np.ascontiguousarray(c) @ np.ascontiguousarray(lu)

    @staticmethod
    def _tv(lt, c):
        """lt^T c."""
        return np.ascontiguousarray(lt.T) @ np.ascontiguousarray(c)

    @classmethod
    def functions(cls) -> dict[str, Any]:
        """The helpers by name (``_col``, ...)."""
        return {name: getattr(cls, name) for name in ("_col", "_row", "_one", "_s1", "_eye", "_kron", "_ncross",
                                                      "_flat", "_mat", "_vec", "_tmm", "_tv")}


class Expressions:
    """Compiling and evaluating the expressions: never instantiated, its methods are static or class methods."""

    #: The names every expression sees (after its scope).
    NAMESPACE: ClassVar[dict[str, Any]] = {"np": np, "pi": float(np.pi), "I": np.eye(3), "abs": abs, "min": min,
                                           "max": max, **KernelHelpers.functions()}
    #: The same names as the source of a generated numba module (_jit.py): the constants and the helpers (abs, min,
    #: max: Python's, as numba compiles them).
    NAMESPACE_SOURCE: ClassVar[str] = "\n".join(
        [f"pi = {float(np.pi)!r}", "I = np.eye(3)", ""]
        + [JitCache.function_source(f) for f in KernelHelpers.functions().values()])

    @staticmethod
    @cache
    def compiled(text: str) -> Any:
        """The code object of an expression, compiled once.

        Args:
            text: The expression.

        Returns:
            Its code (``eval`` mode).

        Raises:
            ExpressionError: If it is not a valid Python expression.
        """
        try:
            return compile(text, f"<expression {text!r}>", "eval")
        except SyntaxError as error:
            raise ExpressionError(f"'{text}': {error.msg}") from None

    @staticmethod
    @cache
    def names(text: str) -> frozenset[str]:
        """The free names of an expression (the attributes of ``np`` excluded).

        Args:
            text: The expression.

        Returns:
            Its names.
        """
        tree = ast.parse(text, mode="eval")
        return frozenset(n.id for n in ast.walk(tree) if isinstance(n, ast.Name))

    @classmethod
    def evaluate(cls, text: str | float | int, scope: Mapping[str, Any]) -> Any:
        """Evaluate an expression with NumPy.

        Args:
            text: The expression, or a number (returned as a float).
            scope: The values of its names (before :attr:`NAMESPACE`).

        Returns:
            A bool, a float or a float array.

        Raises:
            ExpressionError: If it cannot be compiled or evaluated (an undefined name, a shape mismatch...).
        """
        if isinstance(text, (int, float)):
            return float(text)
        try:
            value = eval(cls.compiled(text), {"__builtins__": {}, **cls.NAMESPACE}, dict(scope))
        except ExpressionError:
            raise
        except Exception as error:
            raise ExpressionError(f"'{text}': {error}") from None
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if isinstance(value, (int, float, np.integer, np.floating)):
            return float(value)
        return np.asarray(value, dtype=float)
