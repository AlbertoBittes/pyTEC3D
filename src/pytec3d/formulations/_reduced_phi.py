"""The reduced scalar potential formulation (pytec3d.formulations.ReducedPhi): 3D magnetostatics, H = Hs - grad PHI.

The source field Hs (edge, everywhere) solves curl curl Hs = curl Js weakly - int curl Hs . curl w = int Js . curl w,
its gauge left to the Krylov solver (the right-hand side is consistent) -, and the nodal reduced potential PHI
div mu (Hs - grad PHI) = - div b_m (magnets).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..domains import Domain as D
from ..weakform import WeakForm, curl, grad
from .laws import BH_CURVE_H

if TYPE_CHECKING:
    from . import ReducedPhi


def reduced_phi(f: ReducedPhi) -> WeakForm:
    """The weak form of the reduced scalar potential formulation."""
    wf = WeakForm(str(f), geometry="3D", time_order=0,
                  domains=[D.NON_CONDUCTING, D.SOFT_MAGNETIC, D.HARD_MAGNETIC, D.STRANDED_CONDUCTOR],
                  description="3D magnetostatics: nodal (H1) reduced scalar potential PHI, edge (ND) source field Hs "
                              "of the stranded conductors")
    wf.constant("mu0", "4 * pi * 1e-07")
    wf.parameter("mur", rank=2)
    wf.parameter("M", rank=1, domains=[D.HARD_MAGNETIC], default=[0, 0, 0])
    wf.load("Js", domains=[D.STRANDED_CONDUCTOR])
    wf.expression("mu", "mu0 * mur", rank=2)
    wf.expression("mu_t", "mu", rank=2)
    wf.expression("b_m", "mu0 * M", rank=1, domains=[D.HARD_MAGNETIC])
    wf.flux("B_in", "PHI", 1, "magnetic flux density entering through the boundary (T): mu (grad PHI - Hs) . n = "
                              "-B . n")
    PHI, Hs = wf.field("PHI", "H1"), wf.field("Hs", "ND")
    for form, mu in (("K", "mu"), ("K_t", "mu_t")):
        wf.add(form, test=curl(Hs), trial=curl(Hs))
        wf.add(form, test=grad(PHI), trial=Hs, coeff=f"-{mu}")
        wf.add(form, test=grad(PHI), trial=grad(PHI), coeff=mu)
    wf.add("F", test=curl(Hs), coeff="Js", domains=[D.STRANDED_CONDUCTOR])
    wf.add("F", test=grad(PHI), coeff="b_m", domains=[D.HARD_MAGNETIC])
    wf.output("B", "mu @ (Hs - grad(PHI))", {D.HARD_MAGNETIC: "mu @ (Hs - grad(PHI)) + b_m"})
    wf.output("H", "Hs - grad(PHI)")
    wf.output("Jt", "curl(Hs)")
    wf.law(BH_CURVE_H)
    return wf
