"""The T-PHI formulations (pytec3d.formulations.TPhi): eddy currents in the current vector potential T (edge, in the
conductors and the cut layers) and the magnetic scalar potential PHI (nodal, everywhere): H = T - grad PHI.

* curl rho curl T + d/dt mu (T - grad PHI) = 0 in the conductors;
* div mu (T - grad PHI) = - div b_m (magnets);
* a cut layer carries the loop current ICUT of a multiply connected conductor on the DOFs of T (VLTG: its voltage).

2D: in-plane edge T (toroidal currents when axisymmetric), the kernels times the out-of-plane measure ``dl``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..domains import Domain as D
from ..weakform import WeakForm, curl, grad
from .laws import BH_CURVE_H, POWER_LAW, POWER_LAW_B, POWER_LAW_JB

if TYPE_CHECKING:
    from . import TPhi


def tphi(f: TPhi) -> WeakForm:
    """The weak form of a T-PHI formulation."""
    planar = f.dim == 2
    if planar:
        what = ("2D axisymmetric T-PHI (x = r, y axial; lz: the fraction of the revolution, dl = lz 2 pi r): in-plane "
                "edge (ND) T in conductors (toroidal current)" if f.axisymmetric
                else "2D planar T-PHI: in-plane edge (ND) T in conductors")
    else:
        what = "3D T-PHI: edge (ND) current vector potential T in conductors"
    wf = WeakForm(str(f), geometry="planar" if planar else "3D", time_order=1, axisymmetric=f.axisymmetric,
                  domains=[D.NON_CONDUCTING, D.SOFT_MAGNETIC, D.HARD_MAGNETIC, D.SOLID_CONDUCTOR, D.CUT_LAYER],
                  description=f"{what}, nodal (H1) magnetic scalar potential PHI")

    def c(text: str) -> str:   # a coefficient times the out-of-plane measure (2D)
        if not planar:
            return text
        return f"-dl * {text[1:]}" if text.startswith("-") else f"dl * {text}"

    wf.constant("mu0", "4 * pi * 1e-07")
    wf.parameter("mur", rank=2)
    wf.parameter("M", rank=1, domains=[D.HARD_MAGNETIC], default=[0, 0, 0])
    wf.parameter("rho", rank=2, domains=[D.SOLID_CONDUCTOR])
    wf.expression("mu", "mu0 * mur", rank=2)
    wf.expression("mu_t", "mu", rank=2)
    wf.expression("rho_t", "rho", rank=2, domains=[D.SOLID_CONDUCTOR])
    wf.expression("b_m", "mu0 * M", rank=1, domains=[D.HARD_MAGNETIC])
    wf.point_load("VLTG", "ICUT", 1, "voltage around the loop of a cut (V, an instance: material=)")
    wf.flux("B_in", "PHI", 1, "magnetic flux density entering through the boundary (T): mu (grad PHI - T) . n = "
                              "-B . n")
    PHI = wf.field("PHI", "H1")
    T = wf.field("T", "ND", domains=[D.SOLID_CONDUCTOR, D.CUT_LAYER])
    wf.field("ICUT", scalar=True, domains=[D.CUT_LAYER], carrier="T")
    for tangent in ("", "_t"):
        wf.add("K" + tangent, test=curl(T), trial=curl(T), coeff=c("rho" + tangent), domains=[D.SOLID_CONDUCTOR])
        wf.add("K" + tangent, test=grad(PHI), trial=T, coeff=c("-mu" + tangent))
        wf.add("K" + tangent, test=grad(PHI), trial=grad(PHI), coeff=c("mu" + tangent))
    for tangent in ("", "_t"):
        wf.add("C" + tangent, test=T, trial=grad(PHI), coeff=c("-mu" + tangent))
        wf.add("C" + tangent, test=T, trial=T, coeff=c("mu" + tangent))
    wf.add("F", test=grad(PHI), coeff=c("b_m"), domains=[D.HARD_MAGNETIC])
    wf.output("E", "rho @ curl(T)", domains=[D.SOLID_CONDUCTOR])
    wf.output("B", "mu @ (T - grad(PHI))", {D.HARD_MAGNETIC: "mu @ (T - grad(PHI)) + b_m"})
    wf.output("H", "T - grad(PHI)")
    wf.output("Jt", "0", {D.SOLID_CONDUCTOR: "curl(T)"})
    wf.law(BH_CURVE_H, POWER_LAW, POWER_LAW_B, POWER_LAW_JB)
    return wf
