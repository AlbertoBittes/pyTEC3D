"""Time: the integration schemes of the steps and the time histories of the analysis data.

Schemes - what a transient step integrates with; ``system.step(to=t, scheme=...)``, ``system.march(times, scheme)``:

* :class:`Static` - no time derivative (the step is static, whatever the formulation);
* :class:`Theta` - the theta method of the first order formulations (``BackwardEuler()`` theta = 1,
  ``CrankNicolson()`` theta = 1/2);
* :class:`Newmark` - the second order formulations (beta, gamma).

Histories - values that are functions of time; the commands of the analysis data take them where they take a value
(``system.fix``, ``load``, ``flux``, ``point_load``; ``Circuit.set_current``, ``set_voltage``, ``set_source``), and
the system evaluates them at the end time of every step::

    system.load("Js", Ramp(0.0, 1e-3) * [0.0, 0.0, 1e6], on="coil")
    circuit.set_voltage("supply", Sine(amplitude=325.0, frequency=50.0))
    for t in system.march(np.linspace(0.0, 0.02, 41)[1:], BackwardEuler()):
        ...

* :class:`Ramp` - linear from 0 to 1 between two times (then 1), :class:`Step` - 0 then 1;
* :class:`Table` - piecewise linear through (time, value) points;
* :class:`Sine` - ``amplitude sin(2 pi f t + phase) + offset``;
* :class:`TimeFunction` - any ``f(t)``.

A history times a value (``Ramp(...) * [0, 0, 1e6]``, ``Table(...) * f`` with ``f`` a function of the coordinates)
scales it; histories add and multiply among themselves and by numbers.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["BackwardEuler", "CrankNicolson", "History", "Newmark", "Ramp", "Scheme", "Sine", "Static", "Step",
           "Table", "Theta", "TimeFunction"]


# ---- schemes -----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Scheme:
    """The base of the time schemes: the keys of the system's ``time_step`` it sets."""

    def time_step(self) -> dict[str, Any]:
        """The ``time_step`` entries of the scheme (the system's step record)."""
        raise NotImplementedError


@dataclass(frozen=True)
class Static(Scheme):
    """A static step: no time derivative (the time just moves to the step's end)."""

    def time_step(self) -> dict[str, Any]:
        return {"transient_effects": False}


@dataclass(frozen=True)
class Theta(Scheme):
    """The theta method, v = (u - u_n) / (theta dt) - (1 - theta) / theta v_n, theta in (0, 1].

    Args:
        theta: 1 backward Euler (L-stable, first order), 1/2 Crank-Nicolson (second order, not damped).
    """

    theta: float = 1.0

    def __post_init__(self) -> None:
        if not 0.0 < self.theta <= 1.0:
            raise ValueError(f"theta must be in (0, 1], got {self.theta}")

    def time_step(self) -> dict[str, Any]:
        return {"transient_effects": True, "theta": float(self.theta)}


def BackwardEuler() -> Theta:   # noqa: N802 (a scheme's name)
    """The theta method with theta = 1."""
    return Theta(1.0)


def CrankNicolson() -> Theta:   # noqa: N802
    """The theta method with theta = 1/2."""
    return Theta(0.5)


@dataclass(frozen=True)
class Newmark(Scheme):
    """Newmark's method of the second order formulations (beta = 1/4, gamma = 1/2: the average acceleration)."""

    beta: float = 0.25
    gamma: float = 0.5

    def __post_init__(self) -> None:
        if self.beta <= 0.0 or self.gamma <= 0.0:
            raise ValueError(f"Newmark: beta and gamma must be positive, got {self.beta}, {self.gamma}")

    def time_step(self) -> dict[str, Any]:
        return {"transient_effects": True, "beta": float(self.beta), "gamma": float(self.gamma)}


# ---- histories ---------------------------------------------------------------------------------------------------


class History:
    """A function of time: ``h(t)`` a number, or a value scaled by it (``h * value``). Arithmetic: ``+``, ``-``,
    ``*`` with numbers and histories; ``*`` with an array or a function of the coordinates scales that value."""

    def __call__(self, t: float) -> Any:
        """The value at time t."""
        raise NotImplementedError

    def __mul__(self, other: Any) -> History:
        return _Product(self, other)

    __rmul__ = __mul__

    def __add__(self, other: Any) -> History:
        return _Sum(self, other, 1.0)

    __radd__ = __add__

    def __sub__(self, other: Any) -> History:
        return _Sum(self, other, -1.0)

    def __neg__(self) -> History:
        return _Product(self, -1.0)


def _at(value: Any, t: float) -> Any:
    return value(t) if isinstance(value, History) else value


@dataclass(frozen=True, eq=False)
class _Product(History):
    history: History
    value: Any

    def __call__(self, t: float) -> Any:
        h, v = self.history(t), _at(self.value, t)
        if callable(v):   # a function of the coordinates (n, sdim) -> values
            return lambda p, _h=h, _v=v: _h * np.asarray(_v(p))
        if np.ndim(v) == 0 and np.ndim(h) == 0:
            return float(h) * float(v)
        return np.asarray(h) * np.asarray(v, dtype=float)


@dataclass(frozen=True, eq=False)
class _Sum(History):
    history: History
    other: Any
    sign: float

    def __call__(self, t: float) -> Any:
        a, b = self.history(t), _at(self.other, t)
        out = np.asarray(a, dtype=float) + self.sign * np.asarray(b, dtype=float)
        return float(out) if out.ndim == 0 else out


@dataclass(frozen=True, eq=False)
class TimeFunction(History):
    """Any function of time ``f(t)`` (a number or an array)."""

    function: Callable[[float], Any]

    def __call__(self, t: float) -> Any:
        return self.function(float(t))


@dataclass(frozen=True, eq=False)
class Ramp(History):
    """0 before ``start``, linear to 1 at ``end``, 1 after."""

    start: float = 0.0
    end: float = 1.0

    def __post_init__(self) -> None:
        if not self.end > self.start:
            raise ValueError(f"Ramp: end ({self.end}) must be after start ({self.start})")

    def __call__(self, t: float) -> float:
        return float(np.clip((t - self.start) / (self.end - self.start), 0.0, 1.0))


@dataclass(frozen=True, eq=False)
class Step(History):
    """0 before ``at``, 1 from ``at`` on."""

    at: float = 0.0

    def __call__(self, t: float) -> float:
        return 1.0 if t >= self.at else 0.0


@dataclass(frozen=True, eq=False)
class Table(History):
    """Piecewise linear through the points (``times`` increasing, ``values``: numbers, or arrays along the first axis);
    constant outside them."""

    times: Any
    values: Any
    _t: np.ndarray = field(init=False, repr=False)
    _v: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        t = np.asarray(self.times, dtype=float)
        v = np.asarray(self.values, dtype=float)
        if t.ndim != 1 or t.size < 1 or v.shape[:1] != t.shape:
            raise ValueError("Table: one value per time")
        if np.any(np.diff(t) <= 0.0):
            raise ValueError("Table: the times must be increasing")
        object.__setattr__(self, "_t", t)
        object.__setattr__(self, "_v", v.reshape(t.size, -1))

    def __call__(self, t: float) -> Any:
        out = np.array([np.interp(t, self._t, column) for column in self._v.T])
        shape = np.shape(self.values)[1:]
        return float(out[0]) if not shape else out.reshape(shape)


@dataclass(frozen=True, eq=False)
class Sine(History):
    """``amplitude sin(2 pi frequency t + phase) + offset`` (phase in radians)."""

    amplitude: float = 1.0
    frequency: float = 1.0
    phase: float = 0.0
    offset: float = 0.0

    def __call__(self, t: float) -> float:
        return float(self.amplitude * np.sin(2.0 * np.pi * self.frequency * t + self.phase) + self.offset)


def times(values: Iterable[float]) -> np.ndarray:
    """The step end times as a float array, checked increasing (``march``)."""
    out = np.fromiter(values, dtype=float) if not isinstance(values, np.ndarray) else values.astype(float).ravel()
    if np.any(np.diff(out) <= 0.0):
        raise ValueError("the step times must be increasing")
    return out
