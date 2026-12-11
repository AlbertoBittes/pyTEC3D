"""The formulations: what a system solves, as data - its fields, its MFEM integrators and their coefficients.

:class:`Formulation` is abstract; :class:`AV`, :class:`AStar` (AV without V), :class:`TPhi`, :class:`ReducedPhi` set its
attributes in their constructors, and so does a formulation of your own: derive :class:`Formulation`, set the
attributes below in ``__init__`` (after ``super().__init__(order)``) and give an instance to the system. Its fields and
domains may be the members of pytec3d.field.Field / pytec3d.domain.Domain or of enums of your own. The system reads
them when it is built on a model: the DOF fields give its blocks, the integrators its forms, the coefficients their
MFEM coefficients (per material, from the properties of the model's materials).

* ``order``: the order of the finite elements (any: MFEM's collections); ``time_order`` (0 static, 1 first order: C,
  2 second order: M and C),
  ``geometry`` (2 or 3), ``axisymmetric`` (2D: x = r, y the axis, z = -phi), ``domains``;
* ``constants``: by name (``mu0``);
* ``boundary_fluxes`` / ``vertex_loads``: by the load's field, the DOF field it loads and its sign;
* ``body_loads``: by the load's field, the DOF field it loads and the MFEM linear form integrator of its value (2D:
  the out-of-plane component, the system multiplies it by ``dl``); with ``t0``, None: the value's source field T0
  carried by the DOF field (its values T0 + its own), an integrator: the value replaced by curl T0;
* ``t0``: the current densities through their source field T0 (curl T0 = J, edge, on the whole mesh, n x T0 = 0 on
  the walls where ``t0_walls`` has boundary conditions, free elsewhere): the coils' direction ``T`` replaced by curl
  T0 of it, a carried scalar of ``density`` carried with P = T0 of it, the body loads as above (3D);
* ``dof_fields``: by field, a :class:`DofField` - the MFEM collection class (None for a scalar), the active components
  (an H1 field of a vector quantity: ``["z"]``), the domains where it is active (None: all), ``scalar``: one unknown
  per instance (a material of its domains), not a field on the mesh; ``carrier``: the edge field that carries a
  scalar (its values x' + P x on the instance), P the gradient of a cut's zeta or, with ``density`` (the
  coefficients of its current density per unit, in its column and in its row), T0 of it;
* ``coefficients``: by name, functions of ``p``: the constants, the material's properties (a tensor: 3 x 3), the
  coil direction ``T``, the points ``x``, ``lz`` and the coefficients before it (evaluated
  in order, each added to ``p``); a leading axis of points when they depend on them. A material's nonlinear law
  replaces the coefficient it names, ``c``, and ``c_t`` (secant, tangent) at the points, reading output fields; the
  coefficients after them are evaluated again;
* ``integrators``: :class:`Integrator` - form (``K``, ``C``, ``M``, ``F``), MFEM integrator class, test and trial
  fields, coefficient and tangent coefficient, domains (None: all), ``transpose`` (MFEM's TransposeIntegrator). With a
  scalar field: a linear form integrator (its row or column); scalar test and trial: the integral of the coefficient;
* ``optional``: by domain, the properties a material there may omit and the value they then take (the magnetization M
  of the conductors: 0); every other property a coefficient reads where it is used must be given (ModelError);
* ``outputs``: by field, by domain (None: the others; absent: undefined there), a sum of :class:`Term` (3
  components; ``scalar_outputs``: the fields of one, the sum of the terms' components).

2D A_z (H1): ``curl(u e_z) = R grad u`` (R: (x, y) -> (y, -x)), plus ``u (0, -1/r)`` axisymmetric, written out as
diffusion, directional derivative and mass integrators, times the out-of-plane measure ``dl``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import mfem.par as mfem
import numpy as np

from .domain import Domain as D
from .field import Field as F

__all__ = ["AV", "AStar", "DofField", "Formulation", "Integrator", "ReducedPhi", "TPhi", "Term"]

MU0 = 4e-7 * np.pi
#: 2D: curl(u e_z) = R grad u.
R = np.array([[0.0, 1.0], [-1.0, 0.0]])


@dataclass
class DofField:
    """A DOF field: its MFEM collection class (None: scalar), active components, domains, scalar flag; a scalar's
    ``carrier``: the edge field that carries it on its instances (ICUT: T = T' + ICUT grad zeta, zeta 1 on the
    side of each CutLayer; with ``density``, column and row coefficients: T = T' + ICOIL T0 of the density)."""

    fec: Any = None
    components: list[str] = field(default_factory=list)
    domains: list[D] | None = None
    scalar: bool = False
    carrier: F | None = None
    density: tuple[str, str] | None = None


@dataclass
class Integrator:
    """An MFEM integrator of a form, between a test and a trial field, with its coefficient, on some domains."""

    form: str
    integrator: Any
    test: F
    trial: F | None = None
    coefficient: str | None = None
    tangent: str | None = None
    domains: list[D] | None = None
    transpose: bool = False


class Term(NamedTuple):
    """A term of an output field: ``coefficient @ operator(field)``; no field: the coefficient alone."""

    coefficient: str | float | None
    operator: str | None = None
    field: F | None = None
    dt: bool = False


class Formulation(ABC):
    """A formulation (see the module documentation): its subclasses set the attributes."""

    order: int
    time_order: int
    geometry: int
    axisymmetric: bool
    domains: list[D]
    constants: dict[str, float]
    boundary_fluxes: dict[F, tuple[F, int]]
    vertex_loads: dict[F, tuple[F, int]]
    body_loads: dict[F, tuple[F, Any]]
    dof_fields: dict[F, DofField]
    coefficients: dict[str, Callable[[dict[str, Any]], Any]]
    optional: dict[D, dict[str, Any]]
    integrators: list[Integrator]
    outputs: dict[F, dict[D | None, list[Term]]]
    scalar_outputs: set[F]
    t0: bool
    t0_walls: F | None

    @abstractmethod
    def __init__(self, order: int = 1) -> None:
        self.order = int(order)
        self.t0, self.t0_walls = False, None
        self.constants = {"mu0": MU0}
        self.boundary_fluxes, self.vertex_loads, self.body_loads, self.dof_fields, self.outputs = {}, {}, {}, {}, {}
        self.coefficients, self.integrators, self.optional, self.scalar_outputs = {}, [], {}, set()


class AV(Formulation):
    """A-V magnetodynamics: edge A (3D) or its out-of-plane component A_z (2D, H1); V of the solid conductors (3D, H1)
    or of the circuit-coupled conductors (2D, one unknown per conductor); the current ICOIL of each stranded coil.
    ``time_integrated``: V and ICOIL integrated in time (their coupling integrators in C). ``t0`` (3D): the coils'
    direction and the loads ``Js`` replaced by curl T0 of them (the solenoidal part, all walls free)."""

    def __init__(self, dim: int = 3, axisymmetric: bool = False, time_integrated: bool = False,
                 order: int = 1, t0: bool = False) -> None:
        super().__init__(order)
        planar, ti = dim == 2, time_integrated
        if t0 and planar:
            raise ValueError("AV: t0 is 3D")
        self.t0 = t0
        coil, solid, ccc = D.STRANDED_COIL, D.SOLID_CONDUCTOR, D.CIRCUIT_COUPLED_CONDUCTOR
        A, V, ICOIL = F.A, F.V, F.ICOIL
        conductors = [solid, ccc] if planar else [solid]
        coupling = "C" if ti else "K"
        magnets = [D.HARD_MAGNETIC, D.STRANDED_CONDUCTOR, *([ccc] if planar else []), solid, coil]   # (M: optional
        self.optional = {d: {"M": np.zeros(3)} for d in magnets[1:]}                                # in conductors)
        self.time_order, self.geometry, self.axisymmetric = 1, dim, axisymmetric
        self.domains = [D.NON_CONDUCTING, D.SOFT_MAGNETIC, D.HARD_MAGNETIC, D.STRANDED_CONDUCTOR,
                        *([ccc] if planar else []), solid, coil]
        self.boundary_fluxes = {F.K_S: (A, 1)} | ({} if planar else {F.J_IN: (V, 1)})
        self.vertex_loads = {F.AMPS: (V, 1), F.U: (ICOIL, -1)}
        self.body_loads = {F.JS: (A, mfem.DomainLFIntegrator if planar else mfem.VectorFEDomainLFIntegrator)}
        self.dof_fields = {
            A: DofField(mfem.H1_FECollection, ["z"]) if planar else DofField(mfem.ND_FECollection),
            V: DofField(None, domains=[ccc], scalar=True) if planar else DofField(mfem.H1_FECollection,
                                                                                  domains=[solid]),
            ICOIL: DofField(None, domains=[coil], scalar=True)}
        c = self.coefficients
        c["nu"] = lambda p: np.linalg.inv(p["mu0"] * np.asarray(p["mur"]))
        c["nu_t"] = lambda p: p["nu"]
        c["b_r"] = lambda p: p["mu0"] * np.asarray(p["M"])
        c["nu_br"] = lambda p: np.einsum("...ij,...j->...i", p["nu"], p["b_r"])
        c["minus_nu_br"] = lambda p: -p["nu_br"]
        c["sigma"] = lambda p: np.linalg.inv(p["rho"])
        c["sigma_t"] = lambda p: p["sigma"]
        c["minus_sigma"] = lambda p: -p["sigma"]
        c["coil_n"] = lambda p: p["turns"] / p["cross_section"] * np.asarray(p["T"])
        c["coil_sn"] = lambda p: p["symmetry"] * p["coil_n"]
        I = Integrator   # noqa: E741
        if not planar:
            c["coil_column"] = lambda p: -p["coil_n"]
            c["coil_row"] = lambda p: -p["coil_sn"]
            c["coil_resistance"] = lambda p: -p["symmetry"] * p["resistance"] / p["volume"]
            self.integrators = [
                I("K", mfem.CurlCurlIntegrator, A, A, "nu", "nu_t"),
                I(coupling, mfem.MixedVectorGradientIntegrator, A, V, "sigma", "sigma_t", [solid]),
                I(coupling, mfem.DiffusionIntegrator, V, V, "sigma", "sigma_t", [solid]),
                I("C", mfem.VectorFEMassIntegrator, A, A, "sigma", "sigma_t", [solid]),
                I("C", mfem.MixedVectorGradientIntegrator, V, A, "sigma", "sigma_t", [solid], transpose=True),
                I("C", mfem.VectorFEDomainLFIntegrator, ICOIL, A, "coil_row", domains=[coil]),
                I(coupling, mfem.VectorFEDomainLFIntegrator, A, ICOIL, "coil_column", domains=[coil]),
                I(coupling, mfem.DomainLFIntegrator, ICOIL, ICOIL, "coil_resistance", domains=[coil]),
                I("F", mfem.VectorFEDomainLFCurlIntegrator, A, None, "nu_br", domains=magnets),
            ]
            self.outputs[F.E] = {solid: [Term(-1.0, "value", A, dt=True), Term(-1.0, "grad", V, dt=ti)]}
            self.outputs[F.JT] = {
                None: [], coil: [Term("coil_n", "value", ICOIL, ti)],
                solid: [Term("minus_sigma", "value", A, dt=True), Term("minus_sigma", "grad", V, dt=ti)]}
        else:
            if axisymmetric:
                c["dl"] = lambda p: p["lz"] * 2.0 * np.pi * p["x"][..., 0]
                c["b0"] = lambda p: np.stack([np.zeros_like(p["x"][..., 0]), -1.0 / p["x"][..., 0]], axis=-1)
            else:
                c["dl"] = lambda p: p["lz"]
            for t in ("", "_t"):
                c["nu_grad" + t] = lambda p, t=t: np.asarray(p["dl"])[..., None, None] * np.einsum(
                    "ji,...jk,kl->...il", R, p["nu" + t][..., :2, :2], R)
                if axisymmetric:
                    c["nu_mixed" + t] = lambda p, t=t: p["dl"][..., None] * np.einsum(
                        "ji,...kj,...k->...i", R, p["nu" + t][..., :2, :2], p["b0"])
                    c["nu_mass" + t] = lambda p, t=t: p["dl"] * np.einsum(
                        "...i,...ij,...j->...", p["b0"], p["nu" + t][..., :2, :2], p["b0"])
            c["nu_br_grad"] = lambda p: np.asarray(p["dl"])[..., None] * np.einsum(
                "ji,...j->...i", R, p["nu_br"][..., :2])
            if axisymmetric:
                c["nu_br_mass"] = lambda p: p["dl"] * np.einsum("...i,...i->...", p["b0"], p["nu_br"][..., :2])
            c["sigma_zz"] = lambda p: p["dl"] * p["sigma"][..., 2, 2]
            c["sigma_v"] = lambda p: p["sigma"][..., 2, 2]                    # (V / dl along z: e_v = e_z / dl)
            c["sigma_vv"] = lambda p: p["sigma"][..., 2, 2] / p["dl"]
            c["minus_e_v"] = lambda p: np.multiply.outer(-1.0 / np.asarray(p["dl"]), [0.0, 0.0, 1.0])
            c["minus_sigma_v"] = lambda p: np.einsum("...ij,...j->...i", p["sigma"], p["minus_e_v"])
            c["coil_volume"] = ((lambda p: p["lz"] * 2.0 * np.pi * p["radius"] * p["cross_section"]) if axisymmetric
                                else (lambda p: p["lz"] * p["cross_section"]))
            c["coil_column"] = lambda p: -p["dl"] * p["coil_n"][..., 2]
            c["coil_row"] = lambda p: -p["dl"] * p["coil_sn"][..., 2]
            c["coil_resistance"] = lambda p: -p["dl"] * p["symmetry"] * p["resistance"] / p["coil_volume"]
            self.integrators = [
                I("K", mfem.DiffusionIntegrator, A, A, "nu_grad", "nu_grad_t"),
                *([I("K", mfem.MixedDirectionalDerivativeIntegrator, A, A, "nu_mixed", "nu_mixed_t"),
                   I("K", mfem.MixedDirectionalDerivativeIntegrator, A, A, "nu_mixed", "nu_mixed_t", transpose=True),
                   I("K", mfem.MassIntegrator, A, A, "nu_mass", "nu_mass_t")] if axisymmetric else []),
                I("C", mfem.MassIntegrator, A, A, "sigma_zz", domains=conductors),
                I(coupling, mfem.DomainLFIntegrator, A, V, "sigma_v", domains=[ccc]),
                I(coupling, mfem.DomainLFIntegrator, V, V, "sigma_vv", domains=[ccc]),
                I("C", mfem.DomainLFIntegrator, V, A, "sigma_v", domains=[ccc]),
                I("C", mfem.DomainLFIntegrator, ICOIL, A, "coil_row", domains=[coil]),
                I(coupling, mfem.DomainLFIntegrator, A, ICOIL, "coil_column", domains=[coil]),
                I(coupling, mfem.DomainLFIntegrator, ICOIL, ICOIL, "coil_resistance", domains=[coil]),
                I("F", mfem.DomainLFGradIntegrator, A, None, "nu_br_grad", domains=magnets),
                *([I("F", mfem.DomainLFIntegrator, A, None, "nu_br_mass", domains=magnets)]
                  if axisymmetric else []),
            ]
            self.outputs[F.E] = {solid: [Term(-1.0, "value", A, dt=True)],
                                 ccc: [Term(-1.0, "value", A, dt=True), Term("minus_e_v", "value", V, dt=ti)]}
            self.outputs[F.JT] = {
                None: [], coil: [Term("coil_n", "value", ICOIL, ti)],
                solid: [Term("minus_sigma", "value", A, dt=True)],
                ccc: [Term("minus_sigma", "value", A, dt=True), Term("minus_sigma_v", "value", V, dt=ti)]}
        self.outputs[F.B] = {None: [Term(None, "curl", A)]}
        self.outputs[F.H] = {None: [Term("nu", "curl", A)]} | {d: [Term("nu", "curl", A), Term("minus_nu_br")]
                                                              for d in magnets}
        self.outputs[F.PSI_DENSITY] = {None: [], coil: [Term("coil_sn", "value", A)]}
        self.outputs[F.EMF_DENSITY] = {None: [], coil: [Term("coil_sn", "value", A, dt=True)]}
        self.scalar_outputs = {F.PSI_DENSITY, F.EMF_DENSITY}


class AStar(AV):
    """A*-A magnetodynamics (3D): the A-V formulation without V - edge A everywhere, E = -dA/dt and J = -sigma dA/dt in
    the solid conductors (A* = A + grad of the time integral of V: the same E, J and B, the gradient in the edge space
    of the order); the current ICOIL of each stranded coil. ``t0``: as AV's."""

    def __init__(self, order: int = 1, t0: bool = False) -> None:
        super().__init__(3, order=order, t0=t0)
        V = F.V
        del self.dof_fields[V]
        self.boundary_fluxes = {k: v for k, v in self.boundary_fluxes.items() if v[0] != V}
        self.vertex_loads = {k: v for k, v in self.vertex_loads.items() if v[0] != V}
        self.integrators = [i for i in self.integrators if V not in (i.test, i.trial)]
        self.outputs = {name: {d: [t for t in terms if t.field != V] for d, terms in by_domain.items()}
                        for name, by_domain in self.outputs.items()}


class TPhi(Formulation):
    """T-PHI eddy currents: edge T in the conductors (2D: in plane, the current out of plane), nodal PHI everywhere,
    the loop current ICUT of each cut layer (carried by T on the layer). 3D: the sources through T0 (``t0``, the walls
    of PHI's boundary conditions fixed) - the current ICOIL of each stranded coil carried by T (T0 of its density;
    its row ``R ICOIL + EMF = U``), the loads ``Js`` of the stranded conductors carried by T."""

    def __init__(self, dim: int = 3, axisymmetric: bool = False, order: int = 1) -> None:
        super().__init__(order)
        planar, solid, coil, stranded = dim == 2, D.SOLID_CONDUCTOR, D.STRANDED_COIL, D.STRANDED_CONDUCTOR
        T, PHI, ICOIL = F.T, F.PHI, F.ICOIL
        sources = [] if planar else [stranded, coil]
        magnets = [D.HARD_MAGNETIC, solid, *sources]
        self.optional = {d: {"M": np.zeros(3)} for d in magnets[1:]}   # (M: optional in the conductors)
        self.time_order, self.geometry, self.axisymmetric = 1, dim, axisymmetric
        self.t0, self.t0_walls = not planar, PHI
        self.domains = [D.NON_CONDUCTING, D.SOFT_MAGNETIC, D.HARD_MAGNETIC, solid, D.CUT_LAYER, *sources]
        self.boundary_fluxes = {F.B_IN: (PHI, 1)}
        self.vertex_loads = {F.VLTG: (F.ICUT, 1)} | ({} if planar else {F.U: (ICOIL, 1)})
        self.body_loads = {} if planar else {F.JS: (T, None)}
        self.dof_fields = {PHI: DofField(mfem.H1_FECollection),
                           T: DofField(mfem.ND_FECollection, domains=[solid]),
                           F.ICUT: DofField(None, domains=[D.CUT_LAYER], scalar=True, carrier=T)}
        if not planar:
            self.dof_fields[ICOIL] = DofField(None, domains=[coil], scalar=True, carrier=T,
                                              density=("coil_n", "coil_sn"))
        c = self.coefficients
        c["mu"] = lambda p: p["mu0"] * np.asarray(p["mur"])
        c["mu_t"] = lambda p: p["mu"]
        c["minus_mu"] = lambda p: -p["mu"]
        c["rho"] = lambda p: p["rho"]
        c["rho_t"] = lambda p: p["rho"]
        c["b_m"] = lambda p: p["mu0"] * np.asarray(p["M"])
        if planar:   # the in-plane mu, the out-of-plane rho (the curl of an in-plane T), times dl
            c["dl"] = ((lambda p: p["lz"] * 2.0 * np.pi * p["x"][..., 0]) if axisymmetric else (lambda p: p["lz"]))
            for t in ("", "_t"):
                c["mu_k" + t] = lambda p, t=t: np.asarray(p["dl"])[..., None, None] * p["mu" + t][..., :2, :2]
                c["minus_mu_k" + t] = lambda p, t=t: -p["mu_k" + t]
                c["rho_k" + t] = lambda p, t=t: p["dl"] * p["rho" + t][..., 2, 2]
            c["b_m_k"] = lambda p: np.asarray(p["dl"])[..., None] * p["b_m"][..., :2]
        else:
            for t in ("", "_t"):
                c["mu_k" + t] = lambda p, t=t: p["mu" + t]
                c["minus_mu_k" + t] = lambda p, t=t: -p["mu" + t]
                c["rho_k" + t] = lambda p, t=t: p["rho" + t]
            c["b_m_k"] = lambda p: p["b_m"]
            c["coil_n"] = lambda p: p["turns"] / p["cross_section"] * np.asarray(p["T"])
            c["coil_sn"] = lambda p: p["symmetry"] * p["coil_n"]
            c["coil_resistance"] = lambda p: p["symmetry"] * p["resistance"] / p["volume"]
        I = Integrator   # noqa: E741
        self.integrators = [
            *([] if planar else [I("K", mfem.DomainLFIntegrator, ICOIL, ICOIL, "coil_resistance", domains=[coil])]),
            I("K", mfem.CurlCurlIntegrator, T, T, "rho_k", "rho_k_t", [solid]),
            I("K", mfem.MixedVectorGradientIntegrator, PHI, T, "minus_mu_k", "minus_mu_k_t", transpose=True),
            I("K", mfem.DiffusionIntegrator, PHI, PHI, "mu_k", "mu_k_t"),
            I("C", mfem.MixedVectorGradientIntegrator, T, PHI, "minus_mu_k", "minus_mu_k_t"),
            I("C", mfem.VectorFEMassIntegrator, T, T, "mu_k", "mu_k_t"),
            I("F", mfem.DomainLFGradIntegrator, PHI, None, "b_m_k", domains=magnets),
        ]
        self.outputs[F.E] = {solid: [Term("rho", "curl", T)]}
        self.outputs[F.B] = {None: [Term("mu", "value", T), Term("minus_mu", "grad", PHI)]} | {
            d: [Term("mu", "value", T), Term("minus_mu", "grad", PHI), Term("b_m")] for d in magnets}
        self.outputs[F.H] = {None: [Term(None, "value", T), Term(-1.0, "grad", PHI)]}
        self.outputs[F.JT] = {None: [], solid: [Term(None, "curl", T)]} | {d: [Term(None, "curl", T)] for d in sources}


class ReducedPhi(Formulation):
    """3D magnetostatics in the reduced scalar potential PHI (H1) and the source field Hs (edge) of the stranded
    conductors: solved with PHI or, ``t0``, T0 of the loads ``Js`` (the walls of PHI's boundary conditions fixed)."""

    def __init__(self, order: int = 1, t0: bool = False) -> None:
        super().__init__(order)
        PHI, HS = F.PHI, F.HS
        self.t0, self.t0_walls = t0, PHI
        magnets = [D.HARD_MAGNETIC, D.STRANDED_CONDUCTOR]
        self.optional = {D.STRANDED_CONDUCTOR: {"M": np.zeros(3)}}   # (M: optional in the conductors)
        self.time_order, self.geometry, self.axisymmetric = 0, 3, False
        self.domains = [D.NON_CONDUCTING, D.SOFT_MAGNETIC, D.HARD_MAGNETIC, D.STRANDED_CONDUCTOR]
        self.boundary_fluxes = {F.B_IN: (PHI, 1)}
        self.dof_fields = {PHI: DofField(mfem.H1_FECollection), HS: DofField(mfem.ND_FECollection, domains=None if
                                                                             not t0 else [])}   # (t0: T0 alone)
        self.body_loads = {F.JS: (HS, None if t0 else mfem.VectorFEDomainLFCurlIntegrator)}
        c = self.coefficients
        c["mu"] = lambda p: p["mu0"] * np.asarray(p["mur"])
        c["mu_t"] = lambda p: p["mu"]
        c["minus_mu"] = lambda p: -p["mu"]
        c["minus_mu_t"] = lambda p: -p["mu_t"]
        c["b_m"] = lambda p: p["mu0"] * np.asarray(p["M"])
        I = Integrator   # noqa: E741
        self.integrators = [
            I("K", mfem.CurlCurlIntegrator, HS, HS),
            I("K", mfem.MixedVectorGradientIntegrator, PHI, HS, "minus_mu", "minus_mu_t", transpose=True),
            I("K", mfem.DiffusionIntegrator, PHI, PHI, "mu", "mu_t"),
            I("F", mfem.DomainLFGradIntegrator, PHI, None, "b_m", domains=magnets),
        ]
        self.outputs[F.B] = {None: [Term("mu", "value", HS), Term("minus_mu", "grad", PHI)]} | {
            d: [Term("mu", "value", HS), Term("minus_mu", "grad", PHI), Term("b_m")] for d in magnets}
        self.outputs[F.H] = {None: [Term(None, "value", HS), Term(-1.0, "grad", PHI)]}
        self.outputs[F.JT] = {None: [Term(None, "curl", HS)]}
