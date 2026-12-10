"""The domains of the formulations: what a region is to them (a material's ``domain``). The formulations declare the
domains they support; their parameters, kernels and outputs act on some of them.
"""

from __future__ import annotations

from enum import Enum

__all__ = ["Domain"]


class Domain(Enum):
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
