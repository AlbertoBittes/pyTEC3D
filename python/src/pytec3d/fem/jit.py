"""Numba MFEM coefficients compiled once: ``mfem.jit`` compiles a new numba function at every call (about 0.5 s), even
for the same function with other dependencies. Here the compiled C callback of a (function, kind, shape, dependency
layout) is kept: the first coefficient is made by ``mfem.jit`` itself, the next ones by PyMFEM's own constructors
(Generate*NumbaCoefficient) with that callback and their own dependencies.
"""

from __future__ import annotations

from typing import Any, Callable, Hashable

from ._mfem import mfem

_COMPILED: dict[Hashable, Any] = {}


def _module():
    import mfem._par.coefficient as module
    return module


def coefficient(kind: str, func: Callable, dependency: tuple = (), shape: tuple[int, ...] | None = None,
                key: Hashable | None = None) -> Any:
    """A real numba coefficient (@p kind "scalar", "vector" or "matrix", @p shape for the last two) of @p func(ptx,
    *dependency values), as ``mfem.jit.<kind>(func, shape=shape, dependency=dependency)``. @p key identifies the
    function (default: the function object): functions generated from the same text and constants may share it."""
    from mfem.common.numba_coefficient_utils import get_setting
    module = _module()
    setting = get_setting(1 if kind == "scalar" else tuple(shape), False, list(dependency), False)
    ck = (func if key is None else key, kind, None if shape is None else tuple(shape), tuple(setting["kinds"]),
          tuple(map(str, setting["sizes"])))
    if ck not in _COMPILED:
        name = {"scalar": "GenerateScalarNumbaCoefficient", "vector": "GenerateVectorNumbaCoefficient",
                "matrix": "GenerateMatrixNumbaCoefficient"}[kind]
        original = getattr(module, name)
        captured = []

        def capture(ff, *args):
            captured.append(ff)
            return original(ff, *args)

        setattr(module, name, capture)
        try:
            maker = getattr(mfem.jit, kind)
            c = maker(func, dependency=dependency, complex=False) if kind == "scalar" else \
                maker(func, shape=tuple(shape), dependency=dependency, complex=False)
        finally:
            setattr(module, name, original)
        _COMPILED[ck] = captured[0]
        return c
    ff = _COMPILED[ck]
    if kind == "scalar":
        c = module.GenerateScalarNumbaCoefficient(ff, False, 0)
    elif kind == "vector":
        c = module.GenerateVectorNumbaCoefficient(ff, shape[0], False, 0)
    else:
        c = module.GenerateMatrixNumbaCoefficient(ff, shape[0], shape[1], False, 0)
    c.SetOutComplex(False)
    c.SetIsDepComplex(setting["isdepcomplex"])
    c.SetKinds(setting["kinds"])
    module.SetNumbaCoefficientDependency(c, setting["s_coeffs"], setting["v_coeffs"], setting["m_coeffs"],
                                         setting["ns_coeffs"], setting["nv_coeffs"], setting["nm_coeffs"])
    c._dependency_link = dependency
    c._callback = ff
    return c


__all__ = ["coefficient"]
