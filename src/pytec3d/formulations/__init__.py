"""The formulations: the physics of a system, by what it solves.

A formulation is a small frozen value object; the systems take it as their first argument::

    from pytec3d.formulations import AV, TPhi, ReducedPhi
    system = LinearSystem(AV(dim=2, axisymmetric=True), order=2)

* :class:`AV` - magnetodynamics in the magnetic vector potential A (edge A in 3D, out-of-plane nodal A_z in 2D), with
  the electric unknowns of the conductors with terminals (V) and of the stranded coils (their current ICOIL);
  ``time_integrated=True``: those unknowns integrated in time (all the coupling kernels in C);
* :class:`TPhi` - eddy currents in the current vector potential T (edge, conductors) and the magnetic scalar potential
  PHI (nodal);
* :class:`ReducedPhi` - 3D magnetostatics in the reduced scalar potential PHI, with the source field Hs of the stranded
  conductors.

Each one is written in Python with the weak form builder (its module: _av.py, _tphi.py, _reduced_phi.py; the
variants are parameters): :meth:`Formulation.weak_form` gives its definition (a copy, to change into a formulation of
one's own), :attr:`Formulation.element_type` the element type the solver reads (built once), :attr:`Formulation.laws`
the nonlinear laws it accepts (pytec3d.formulations.laws). :meth:`Formulation.shipped` lists them all (a GUI's
choices).
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from functools import cache
from typing import TYPE_CHECKING, Any, ClassVar

from . import laws
from .laws import LAWS, NonlinearLaw

if TYPE_CHECKING:
    from .._library import ElementType
    from ..weakform import WeakForm

__all__ = ["AV", "LAWS", "Formulation", "NonlinearLaw", "ReducedPhi", "TPhi", "laws"]


@dataclass(frozen=True)
class Formulation:
    """The base of the formulations: a value (hashable, comparable) that builds its weak form."""

    #: The fields always shown in its name (the others when not their default).
    _SHOWN: ClassVar[tuple[str, ...]] = ()

    def weak_form(self) -> WeakForm:
        """Its weak form (a new object: change it freely)."""
        raise NotImplementedError

    @property
    def element_type(self) -> ElementType:
        """Its element type (built once, shared)."""
        return _element_type(self)

    @property
    def laws(self) -> tuple[NonlinearLaw, ...]:
        """The nonlinear laws it accepts."""
        return self.element_type.laws

    @property
    def description(self) -> str:
        """One line."""
        return self.element_type.description

    def __str__(self) -> str:
        args = [f"{f.name}={getattr(self, f.name)!r}" for f in fields(self)
                if f.name in self._SHOWN or getattr(self, f.name) != f.default]
        return f"{type(self).__name__}({', '.join(args)})"

    @staticmethod
    def shipped() -> tuple[Formulation, ...]:
        """All the shipped formulations (every valid combination of the parameters)."""
        return (AV(2), AV(2, axisymmetric=True), AV(2, time_integrated=True),
                AV(2, axisymmetric=True, time_integrated=True), AV(3), AV(3, time_integrated=True),
                TPhi(2), TPhi(2, axisymmetric=True), TPhi(3), ReducedPhi())

    @staticmethod
    def of(element_type: Any) -> Formulation | None:
        """The formulation of an element type (None: a weak form of its own)."""
        return getattr(element_type, "formulation", None)


@cache
def _element_type(formulation: Formulation) -> ElementType:
    wf = formulation.weak_form()
    wf.formulation = formulation
    return wf.element_type()


def _check_dim(dim: int, axisymmetric: bool) -> None:
    if dim not in (2, 3):
        raise ValueError(f"dim must be 2 or 3, not {dim!r}")
    if axisymmetric and dim != 2:
        raise ValueError("axisymmetric formulations are 2D (dim=2)")


@dataclass(frozen=True)
class AV(Formulation):
    """A-V magnetodynamics.

    Args:
        dim: 3 (edge A) or 2 (out-of-plane A_z, the mesh in the x-y plane).
        axisymmetric: 2D only: the meridian plane, x = r, y the axis.
        time_integrated: The voltages V and the coil currents ICOIL integrated in time.
    """

    _SHOWN: ClassVar[tuple[str, ...]] = ("dim",)

    dim: int = 3
    axisymmetric: bool = False
    time_integrated: bool = False

    def __post_init__(self) -> None:
        _check_dim(self.dim, self.axisymmetric)

    def weak_form(self) -> WeakForm:
        from ._av import av
        return av(self)


@dataclass(frozen=True)
class TPhi(Formulation):
    """T-PHI eddy currents.

    Args:
        dim: 3, or 2 (in-plane edge T, the mesh in the x-y plane).
        axisymmetric: 2D only: the meridian plane (toroidal currents).
    """

    _SHOWN: ClassVar[tuple[str, ...]] = ("dim",)

    dim: int = 3
    axisymmetric: bool = False

    def __post_init__(self) -> None:
        _check_dim(self.dim, self.axisymmetric)

    def weak_form(self) -> WeakForm:
        from ._tphi import tphi
        return tphi(self)


@dataclass(frozen=True)
class ReducedPhi(Formulation):
    """3D magnetostatics in the reduced scalar potential PHI and the source field Hs of the stranded conductors."""

    dim: int = 3

    def __post_init__(self) -> None:
        if self.dim != 3:
            raise ValueError("ReducedPhi is 3D only")

    def weak_form(self) -> WeakForm:
        from ._reduced_phi import reduced_phi
        return reduced_phi(self)
