"""The expressions of the element library evaluated with NumPy (pytec3d._expressions)."""

import numpy as np
import pytest

from pytec3d._expressions import Expressions
from pytec3d.errors import ExpressionError


def test_evaluate_and_names():
    scope = {"mur": np.diag([1.0, 2.0, 3.0]), "M": np.array([1.0, 0.0, 0.0]), "mu0": 2.0}
    assert np.allclose(Expressions.evaluate("mu0 * mur @ M", scope), [2.0, 0.0, 0.0])
    assert Expressions.evaluate("abs(-3) if mu0 > 1 else 0", scope) == 3.0
    assert np.allclose(Expressions.evaluate("np.linalg.inv(mur)[2, 2] * I[0]", scope), [1 / 3, 0.0, 0.0])
    assert Expressions.evaluate(4, {}) == 4.0 and isinstance(Expressions.evaluate(4, {}), float)
    assert Expressions.names("np.linalg.inv(mu0 * mur) @ M") == {"np", "mu0", "mur", "M"}
    with pytest.raises(ExpressionError, match="undefined_name"):
        Expressions.evaluate("undefined_name * 2", scope)
