"""Named formulations: the physics of a system, by what it solves rather than by its element type number.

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

Each one names an element type of the library (``element_types.json``, :attr:`Formulation.element_type`): the systems
still accept the type itself (``"Elem8"`` or 8), and :meth:`Formulation.of` gives the formulation of a type.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from .errors import LibraryError

__all__ = ["AV", "Formulation", "ReducedPhi", "TPhi"]


@dataclass(frozen=True)
class Formulation:
    """The base of the named formulations: a value (hashable, comparable), mapped to an element type."""

    #: The element types of the formulations, by formulation (filled by the subclasses).
    TYPES: ClassVar[dict[Formulation, str]] = {}

    @property
    def element_type(self) -> str:
        """The name of its element type in the library (``"Elem8"``).

        Raises:
            LibraryError: If the library has no type of this formulation.
        """
        name = Formulation.TYPES.get(self)
        if name is None:
            raise LibraryError(f"no element type implements {self}")
        return name

    @staticmethod
    def of(element_type: object) -> Formulation:
        """The formulation of an element type (its name, index or the type).

        Raises:
            LibraryError: If the type has no named formulation.
        """
        name = getattr(element_type, "name", element_type)
        name = f"Elem{name}" if isinstance(name, int) else name
        for formulation, type_name in Formulation.TYPES.items():
            if type_name == name:
                return formulation
        raise LibraryError(f"the element type {name!r} has no named formulation")

    def describe(self) -> str:
        """A one-line description (the run log)."""
        return str(self)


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

    dim: int = 3
    axisymmetric: bool = False
    time_integrated: bool = False

    def __post_init__(self) -> None:
        _check_dim(self.dim, self.axisymmetric)


@dataclass(frozen=True)
class TPhi(Formulation):
    """T-PHI eddy currents.

    Args:
        dim: 3, or 2 (in-plane edge T, the mesh in the x-y plane).
        axisymmetric: 2D only: the meridian plane (toroidal currents).
    """

    dim: int = 3
    axisymmetric: bool = False

    def __post_init__(self) -> None:
        _check_dim(self.dim, self.axisymmetric)


@dataclass(frozen=True)
class ReducedPhi(Formulation):
    """3D magnetostatics in the reduced scalar potential PHI and the source field Hs of the stranded conductors."""

    dim: int = 3

    def __post_init__(self) -> None:
        if self.dim != 3:
            raise ValueError("ReducedPhi is 3D only")


Formulation.TYPES.update({
    AV(2): "Elem0", AV(2, axisymmetric=True): "Elem1",
    AV(2, time_integrated=True): "Elem2", AV(2, axisymmetric=True, time_integrated=True): "Elem3",
    AV(3): "Elem8", AV(3, time_integrated=True): "Elem11",
    TPhi(2): "Elem4", TPhi(2, axisymmetric=True): "Elem5", TPhi(3): "Elem12",
    ReducedPhi(): "Elem13",
})
