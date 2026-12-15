"""Materials: what a region is made of - its domain, its properties and its nonlinear laws::

    from pytec3d import Curve, Domain, Field, Material, NonlinearLaw, StrandedCoil

    iron = Material(Domain.SOFT_MAGNETIC, {"mur": 1000.0 * np.eye(3)},
                    [NonlinearLaw("nu", [Field.B], Curve(axes=(b,), values=h))])
    tape = Material(Domain.SOLID_CONDUCTOR, {"mur": np.eye(3), "rho": 1e-10 * np.eye(3)},
                    [NonlinearLaw("rho", [Field.JT, Field.B], Curve(lambda j, b: ec * (j / jc(b)) ** n))])
    # cut: a boundary attribute set, model.add_set("coil_cut", faces, boundary=True)
    coil = StrandedCoil(properties={"mur": np.eye(3), "turns": 2000, "cross_section": 0.04, "resistance": 20.0,
                                    "symmetry": 1.0, "volume": 0.01}, cut="coil_cut")
    model.materials = {IRON: iron, COIL: coil}

Plain data, checked when a system is built: every property a coefficient of the formulation reads on the material's
domain must be given (ModelError; no default), except the formulation's ``optional`` ones (the magnetization M of a
conductor: 0).

* ``domain``: a pytec3d.domain.Domain.
* ``properties``: by the name the formulation reads (``mur``, ``rho``, ``M``, ``turns``, ...), a number, a 3-vector or a
  3 x 3 tensor - or a function of the points ``f(x)``, x of shape (n, 3), giving one value per point ((n,), (n, 3),
  (n, 3, 3)): a material in a local frame (laminations along the azimuth, a radially magnetized magnet), a few lines of
  NumPy. Evaluated once at the quadrature points of the material (then cached).
* ``laws``: its nonlinear laws (:class:`NonlinearLaw`: the coefficient replaced, the input fields, a :class:`Curve`),
  used by a NonlinearSystem (a LinearSystem uses the properties);
* a stranded coil's current direction (3D) is computed by the system when it is built: an electrokinetic solve on
  the coil between its electrodes (``entry``, ``exit``) or through its ``cut``: boundary attribute sets (boundary
  elements generated and named by the user: Model.generate_boundary, add_set), any shape of coil; again by a new
  system after a refinement. In 2D it is the out-of-plane direction.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .domain import Domain

__all__ = ["Curve", "CutLayer", "Material", "NonlinearLaw", "StrandedCoil"]


@dataclass
class Curve:
    """A curve y(x1, ..., xn): analytical (``function``, NumPy-vectorized) or by points - ``axes`` (one increasing
    array per input) and ``values`` on their grid (shape: the axes' lengths), interpolated multilinearly and
    extrapolated linearly."""

    function: Callable[..., Any] | None = None
    axes: tuple[np.ndarray, ...] = ()
    values: np.ndarray | None = None

    def _check(self, where: str) -> None:
        """Raise a ModelError for a curve that would give wrong values: no function nor points, an axis not strictly
        increasing or of fewer than 2 points, values not of the axes' lengths or not finite."""
        from .errors import ModelError
        if self.function is not None:
            return
        if not self.axes or self.values is None:
            raise ModelError(f"{where}: a curve is a function or points (axes and values)")
        for axis in self.axes:
            axis = np.asarray(axis, dtype=float)
            if axis.ndim != 1 or len(axis) < 2 or not np.all(np.diff(axis) > 0) or not np.isfinite(axis).all():
                raise ModelError(f"{where}: a curve's axis is a strictly increasing array of 2 points or more")
        shape = tuple(len(axis) for axis in self.axes)
        values = np.asarray(self.values, dtype=float)
        if values.shape != shape or not np.isfinite(values).all():
            raise ModelError(f"{where}: a curve's values are finite, of the axes' lengths {shape}, not "
                             f"{values.shape}")

    def __call__(self, *x: Any) -> Any:
        """The curve at some inputs (numbers or arrays)."""
        if self.function is not None:
            return self.function(*x)
        index, weight = [], []
        for axis, xi in zip(self.axes, x, strict=True):
            axis = np.asarray(axis, dtype=float)
            i = np.clip(np.searchsorted(axis, xi) - 1, 0, len(axis) - 2)
            index.append(i)
            weight.append((np.asarray(xi, dtype=float) - axis[i]) / (axis[i + 1] - axis[i]))
        values = np.asarray(self.values, dtype=float)
        return sum(values[tuple(i + c for i, c in zip(index, corner, strict=True))]
                   * np.prod([w if c else 1.0 - w for w, c in zip(weight, corner, strict=True)], axis=0)
                   for corner in itertools.product((0, 1), repeat=len(index)))


@dataclass
class NonlinearLaw:
    """A nonlinear law, agnostic of the physics: it replaces a coefficient of the formulation at the points by the
    secant ``y / x I`` and its tangent ``coefficient + "_t"`` by ``y / x I + (dy/dx - y / x) / x^2 v v^T``.

    * ``inputs``: what it reads at the points - output fields of the formulation (Field.B: 3 components) and
      properties of the material by name ("M");
    * ``variables``: a NumPy function of the inputs (in their order; a field (n, 3), a property as given or per point)
      giving the list of the curve's variables, vectors (n, 3); None: the inputs themselves;
    * ``curve``: y of the variables' magnitudes; ``x = |v|``, v the first variable (the secant and the tangent along it;
      the tangent takes v as varying like the coefficient's field: the field plus a constant).

    ``("nu", [Field.B])``: ``|H|(|B|)`` in A; a magnet in A: ``("nu", [Field.B, "M"], curve, lambda B, M: [B - MU0 *
    M])``, the reversible ``|H|(|B - mu0 M|)`` (H = nu (B - mu0 M)); ``("mu", [Field.H])``: ``|B|(|H|)`` in the scalar
    potentials (B = mu H + mu0 M); ``("rho", [Field.JT, Field.B])``: ``|E|(|J|, |B|)`` in T-PHI; ``("sigma",
    [Field.E])``: ``|J|(|E|)`` in 3D A-V."""

    coefficient: str
    inputs: list[Any]
    curve: Curve
    variables: Callable[..., list[Any]] | None = None


@dataclass
class Material:
    """A material: its domain, its properties and its nonlinear laws."""

    domain: Domain = Domain.NON_CONDUCTING
    properties: dict[str, Any] = field(default_factory=dict)
    laws: list[NonlinearLaw] = field(default_factory=list)


@dataclass
class StrandedCoil(Material):
    """A stranded coil. Properties: ``turns``, ``cross_section`` (m2), ``resistance`` (Ohm, of the whole coil),
    ``symmetry`` (the whole coil / the modelled part), ``volume`` (3D) or ``radius`` (2D axisymmetric); 2D: ``T``, its
    direction ((0, 0, 1): out of plane; axisymmetric: z is -phi). 3D: the names
    of the boundary attribute sets of its electrodes (``entry``, ``exit``: an open coil) or of its ``cut`` (a closed
    coil), for the solve of its current direction."""

    domain: Domain = Domain.STRANDED_COIL
    entry: str | None = None
    exit: str | None = None
    cut: str | None = None


@dataclass
class CutLayer(Material):
    """The cut layer of a multiply connected conductor (T-PHI): a layer of elements spanning its hole, carrying the
    loop current ICUT (one unknown per cut layer material: layers of one material are in series). ``side``: the name
    of the boundary attribute set of the boundary elements on one face of the layer (generated and named by the
    user); ICUT is positive across the layer towards it (T = ICUT grad zeta in the layer, zeta 1 on the side)."""
    domain: Domain = Domain.CUT_LAYER
    side: str | None = None
