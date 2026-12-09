"""The A-V formulations (pytec3d.formulations.AV): magnetodynamics in the magnetic vector potential A.

3D: edge (ND) A, the electric scalar potential V (H1) of the solid conductors. 2D: the out-of-plane component A_z
(H1, z), the voltage V of the circuit-coupled conductors (one unknown per conductor: V / dl is its potential gradient
along z), the kernels times the out-of-plane measure ``dl``; axisymmetric: x = r, y the axis, z = -phi. Both: the
stranded coils and their current ICOIL (one unknown per coil). Time-integrated: V and ICOIL integrated in time, all the
coupling kernels in C.

Equations (3D; 2D the same with V / dl):

* curl nu curl A + sigma (dA/dt + grad V) - n ICOIL = Js + curl (nu b_r)   (conductors, coils, magnets);
* div sigma (dA/dt + grad V) = 0 in the solid conductors;
* R ICOIL + EMF = U per coil, EMF = d/dt int symmetry n . A.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..domains import Domain as D
from ..weakform import WeakForm, curl, grad
from .laws import BH_CURVE, POWER_LAW_E

if TYPE_CHECKING:
    from . import AV


def av(f: AV) -> WeakForm:
    """The weak form of an A-V formulation."""
    planar, ti = f.dim == 2, f.time_integrated
    coil, solid, ccc = D.STRANDED_COIL, D.SOLID_CONDUCTOR, D.CIRCUIT_COUPLED_CONDUCTOR
    conductors = [solid, ccc] if planar else [solid]           # (the domains with eddy currents)
    sources = [D.HARD_MAGNETIC, D.STRANDED_CONDUCTOR, *([ccc] if planar else []), solid, coil]   # (a remanence M)
    domains = [D.NON_CONDUCTING, D.SOFT_MAGNETIC, D.HARD_MAGNETIC, D.STRANDED_CONDUCTOR, *([ccc] if planar else []),
               solid, coil]
    if planar:
        what = ("2D axisymmetric A-V (x = r, y axial, z = -phi; lz: the fraction of the revolution, dl = lz 2 pi r)"
                if f.axisymmetric else "2D planar A-V")
        unknowns = "out-of-plane A (H1, z), voltage V of circuit-coupled conductors"
    else:
        what, unknowns = "3D A-V", "edge (ND) A, V in solid conductors"
    description = (f"{what}: {unknowns}, stranded coils (their current ICOIL)"
                   + ("; V and ICOIL integrated in time" if ti else ""))
    wf = WeakForm(str(f), geometry="planar" if planar else "3D", time_order=1, domains=domains,
                  axisymmetric=f.axisymmetric, description=description)

    def c(text: str) -> str:   # a coefficient times the out-of-plane measure (2D)
        if not planar:
            return text
        return f"-dl * {text[1:]}" if text.startswith("-") else f"dl * {text}"

    # ---- material parameters, loads, expressions
    wf.constant("mu0", "4 * pi * 1e-07")
    wf.parameter("mur", rank=2)
    wf.parameter("rho", rank=2, domains=conductors)
    wf.parameter("M", rank=1, default=[0, 0, 0])
    if not planar:
        wf.parameter("volume", domains=[coil])
    for name in ("cross_section", "turns", "resistance", "symmetry"):
        wf.parameter(name, domains=[coil])
    wf.parameter("T", rank=1, domains=[coil])
    if f.axisymmetric:
        wf.parameter("radius", domains=[coil])
    wf.load("Js", domains=[D.STRANDED_CONDUCTOR])
    wf.expression("nu", "np.linalg.inv(mu0 * mur)", rank=2)
    wf.expression("nu_t", "nu", rank=2)
    wf.expression("b_r", "mu0 * M", rank=1, domains=sources)
    wf.expression("nu_br", "nu @ b_r", rank=1, domains=sources)
    wf.expression("sigma", "np.linalg.inv(rho)", rank=2, domains=conductors)
    if planar:
        wf.expression("e_v", "np.array([0.0, 0.0, 1.0]) / dl", rank=1, domains=[ccc])
        wf.expression("sigma_v", "sigma @ e_v", rank=1, domains=[ccc])
    else:
        wf.expression("sigma_t", "sigma", rank=2, domains=[solid])
    volume = ("lz * 2 * pi * radius * cross_section" if f.axisymmetric else "cross_section * lz") if planar \
        else "volume"
    wf.expression("coil_volume", volume, domains=[coil])
    wf.expression("coil_n", "turns / cross_section * T", rank=1, domains=[coil])
    wf.expression("coil_sn", "symmetry * coil_n", rank=1, domains=[coil])
    wf.expression("coil_r", "symmetry * resistance / coil_volume", domains=[coil])

    # ---- loads of the analysis
    if planar:
        wf.flux("K_s", "A", 1, "surface current density on the boundary or an interface (A/m, a vector: its "
                               "out-of-plane component z): H x n on an outer boundary, n x (H2 - H1) on an interface")
        wf.point_load("AMPS", "V", 1, "current into the terminal of a circuit-coupled conductor (A, an instance: "
                                      "material=), as MAPDL's F,AMPS: its net current flows along -z (+phi of MAPDL's "
                                      "axisymmetric hoop: pyTEC3D's z is -phi)")
    else:
        wf.flux("J_in", "V", 1, "current density entering the conductor through the boundary (A/m^2): sigma (grad V "
                                "+ dA/dt) . n = -J . n")
        wf.flux("K_s", "A", 1, "surface current density on the boundary or an interface (A/m, a vector: its "
                               "tangential part): H x n on an outer boundary, n x (H2 - H1) on an interface")
        wf.point_load("AMPS", "V", 1, "current entering a conductor at the selected vertices (A, each)")
    wf.point_load("U", "ICOIL", -1, "terminal voltage of a stranded coil (V, an instance: material=; of the whole "
                                    "coil): R ICOIL + EMF = U", quantity="voltage")

    # ---- fields
    if planar:
        A = wf.field("A", "H1", components=["z"])
        V = wf.field("V", scalar=True, domains=[ccc])
    else:
        A = wf.field("A", "ND")
        V = wf.field("V", "H1", domains=[solid])
    ICOIL = wf.field("ICOIL", scalar=True, domains=[coil])

    # ---- kernels: (form, test, trial, coefficient, tangent coefficient, domains)
    # the conductor's coupling: planar V is a scalar per conductor (sigma_v = sigma e_v), 3D grad(V) (sigma)
    gv = V if planar else grad(V)
    s_av, s_vv = ("sigma_v", "e_v @ sigma_v") if planar else ("sigma", "sigma")
    s_av_t, s_vv_t = (s_av, s_vv) if planar else ("sigma_t", "sigma_t")
    s_va = "e_v @ sigma" if planar else "sigma"
    s_aa_t, s_va_t = ("sigma", s_va) if planar else ("sigma_t", "sigma_t")
    coupling = "C" if ti else "K"       # (the form of the V and ICOIL columns)
    kernels = [
        ("K", curl(A), curl(A), "nu", "nu_t", None),
        (coupling, A, gv, s_av, s_av_t, [solid] if not planar else [ccc]),
        (coupling, gv, gv, s_vv, s_vv_t, [solid] if not planar else [ccc]),
        ("C", A, A, "sigma", s_aa_t, conductors),
        ("C", gv, A, s_va, s_va_t, [solid] if not planar else [ccc]),
        ("C", ICOIL, A, "-coil_sn", "-coil_sn", [coil]),
        (coupling, A, ICOIL, "-coil_n", "-coil_n", [coil]),
        (coupling, ICOIL, ICOIL, "-coil_r", "-coil_r", [coil]),
    ]
    for form, test, trial, coeff, _, doms in kernels:
        wf.add(form, test=test, trial=trial, coeff=c(coeff), domains=doms)
    for form, test, trial, _, coeff_t, doms in kernels:   # the tangents: K_t; C_t in 3D (2D: none, C is linear)
        if form == "K" or not planar:
            wf.add(form + "_t", test=test, trial=trial, coeff=c(coeff_t), domains=doms)
    wf.add("F", test=A, coeff=c("Js"), domains=[D.STRANDED_CONDUCTOR])
    wf.add("F", test=curl(A), coeff=c("nu_br"), domains=sources)

    # ---- outputs
    v = "dt(V)" if ti else "V"
    i = "dt(ICOIL)" if ti else "ICOIL"
    if planar:
        wf.output("E", "-dt(A)", {ccc: f"-dt(A) - e_v * {v}"}, domains=conductors)
    else:
        wf.output("E", f"-dt(A) - grad({v})", domains=conductors)
    wf.output("B", "curl(A)")
    wf.output("H", "nu @ curl(A) - nu_br", {D.NON_CONDUCTING: "nu @ curl(A)", D.SOFT_MAGNETIC: "nu @ curl(A)"})
    jt = {D.STRANDED_CONDUCTOR: "Js"}
    if planar:
        jt |= {ccc: f"-sigma @ dt(A) - sigma_v * {v}", solid: "-sigma @ dt(A)"}
    else:
        jt |= {solid: f"-sigma @ (dt(A) + grad({v}))"}
    wf.output("Jt", "0", jt | {coil: f"coil_n * {i}"})
    wf.output("psi_density", "0", {coil: "coil_sn @ A"})
    wf.output("emf_density", "0", {coil: "coil_sn @ dt(A)"})
    wf.law_input("B", {d: "curl(A) - b_r" for d in sources})
    wf.law(BH_CURVE)
    if not planar:
        wf.law(POWER_LAW_E)
    return wf
