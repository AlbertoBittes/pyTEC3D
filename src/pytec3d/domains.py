"""The vocabulary of the formulations: the domains a material belongs to and the physical fields.

* :class:`Domain` - what a region is to the formulations (a material's ``domain``): the formulations declare the
  domains they support, their parameters, kernels and outputs act on some of them;
* :class:`Field` - the physical fields of the DOF fields, element loads and outputs, with their rank (0 scalar, 1
  vector).

Both are string enums: ``Domain.SOFT_MAGNETIC == "SOFT_MAGNETIC"``, so the names are accepted where a member is.
"""

from __future__ import annotations

from enum import StrEnum

__all__ = ["Domain", "Field"]


class Domain(StrEnum):
    """The domains of the formulations (a material's ``domain``)."""

    #: Air and other non-conducting, non-magnetic regions (a relative permeability may still be given).
    NON_CONDUCTING = "NON_CONDUCTING"
    #: Soft magnetic material (a B-H curve).
    SOFT_MAGNETIC = "SOFT_MAGNETIC"
    #: Permanent magnets (a remanent magnetization M).
    HARD_MAGNETIC = "HARD_MAGNETIC"
    #: Conductors with an imposed current density Js (an element load), no eddy currents.
    STRANDED_CONDUCTOR = "STRANDED_CONDUCTOR"
    #: 2D solid conductors with a terminal: their voltage V is an unknown of the circuit.
    CIRCUIT_COUPLED_CONDUCTOR = "CIRCUIT_COUPLED_CONDUCTOR"
    #: Solid conductors (eddy currents).
    SOLID_CONDUCTOR = "SOLID_CONDUCTOR"
    #: Stranded coils: a winding of turns, their current ICOIL an unknown of the circuit.
    STRANDED_COIL = "STRANDED_COIL"
    #: The cut layer of a multiply connected conductor (T-PHI): the loop current ICUT.
    CUT_LAYER = "CUT_LAYER"

    @classmethod
    def of(cls, value: Domain | str | int) -> Domain:
        """A domain from its name or its index (the order above).

        Raises:
            ValueError: If there is no such domain.
        """
        if isinstance(value, int):
            members = list(cls)
            if not 0 <= value < len(members):
                raise ValueError(f"no domain of index {value} (0 to {len(members) - 1})")
            return members[value]
        try:
            return cls(str(value))
        except ValueError:
            raise ValueError(f"unknown domain {value!r} ({', '.join(cls)})") from None


class Field(StrEnum):
    """The physical fields (DOF fields, element loads, outputs); :attr:`rank`: 0 scalar, 1 vector."""

    #: Magnetic vector potential.
    A = "A"
    #: Electric scalar potential (or a 2D conductor's voltage per unit length).
    V = "V"
    #: The current of a stranded coil.
    ICOIL = "ICOIL"
    #: The loop current of a cut layer.
    ICUT = "ICUT"
    #: Magnetic flux density.
    B = "B"
    #: Magnetic field.
    H = "H"
    #: Total current density.
    JT = "Jt"
    #: Source current density (stranded conductors).
    JS = "Js"
    #: Magnetic scalar potential.
    PHI = "PHI"
    #: Current vector potential.
    T = "T"
    #: Electric field.
    E = "E"
    #: Source magnetic field (reduced scalar potential).
    HS = "Hs"
    #: Flux linkage density of a coil.
    PSI_DENSITY = "psi_density"
    #: EMF density of a coil.
    EMF_DENSITY = "emf_density"

    @property
    def rank(self) -> int:
        """0 a scalar, 1 a vector."""
        return 0 if self in _SCALARS else 1

    @classmethod
    def of(cls, value: Field | str) -> Field:
        """A field from its name.

        Raises:
            ValueError: If there is no such field.
        """
        try:
            return cls(str(value))
        except ValueError:
            raise ValueError(f"unknown physical field {value!r} ({', '.join(cls)})") from None


_SCALARS = frozenset({Field.V, Field.ICOIL, Field.ICUT, Field.PHI, Field.PSI_DENSITY, Field.EMF_DENSITY})
