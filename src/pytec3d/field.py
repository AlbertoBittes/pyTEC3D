"""The physical fields of the formulations: the DOF fields, the loads and the outputs."""

from __future__ import annotations

from enum import Enum

__all__ = ["Field"]


class Field(Enum):
    """The physical fields (DOF fields, loads, outputs); the value: the name of an output in the files."""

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
    #: Surface current density on a boundary or an interface (a boundary flux of A).
    K_S = "K_s"
    #: Current density entering a conductor through the boundary (a boundary flux of V).
    J_IN = "J_in"
    #: Magnetic flux density entering through the boundary (a boundary flux of PHI).
    B_IN = "B_in"
    #: Current into a conductor (a vertex load of V).
    AMPS = "AMPS"
    #: Terminal voltage of a stranded coil (a vertex load of ICOIL).
    U = "U"
    #: Voltage around the loop of a cut (a vertex load of ICUT).
    VLTG = "VLTG"
