"""The expressions of the element library evaluated with NumPy (pytec3d.fem.expressions)."""

import numpy as np
import pytest

from pytec3d.fem import expressions as ex


def test_evaluate_and_names():
    scope = {"mur": np.diag([1.0, 2.0, 3.0]), "M": np.array([1.0, 0.0, 0.0]), "mu0": 2.0}
    assert np.allclose(ex.evaluate("mu0 * mur @ M", scope), [2.0, 0.0, 0.0])
    assert ex.evaluate("abs(-3) if mu0 > 1 else 0", scope) == 3.0
    assert np.allclose(ex.evaluate("np.linalg.inv(mur)[2, 2] * I[0]", scope), [1 / 3, 0.0, 0.0])
    assert ex.evaluate(4, {}) == 4.0 and isinstance(ex.evaluate(4, {}), float)
    assert ex.names("np.linalg.inv(mu0 * mur) @ M") == {"np", "mu0", "mur", "M"}
    with pytest.raises(ex.ExpressionError, match="undefined_name"):
        ex.evaluate("undefined_name * 2", scope)
