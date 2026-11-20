"""The MFEM integrators of the element library's kernels: a registry from a kernel - (trial space, trial operator,
test space, test operator) with the rank of its coefficient - to the MFEM integrator(s), instead of a chain of
cases in the solver.

A kernel of the library is physics (``curl(A) . nu curl(A)``); the registry is how MFEM assembles it. Each entry
says which coefficient ranks it takes (0 a scalar, 1 a vector, 2 a tensor), builds the integrators from the
coefficient and records what MFEM offers for it (``pa``: partial assembly - matrix free, vectorised kernels).

Space kinds (model.field_kind): ``h1`` scalar H1, ``nd`` Nedelec, ``oop`` a 2D out-of-plane scalar (H1 on the
plane, the z component of a vector: A_z), ``vh1`` vector H1 (assembled by vector_h1.py / the extension's tensor
integrator, not here). The out-of-plane kernels are special builders: the curl of u e_z, the out-of-plane
gradient -u / L e_z and the axisymmetric terms are transforms of the coefficient.

``Builder(C, keep, ctx)``: C(transform=None, r_power=None, factor=None) -> (coefficient, rank) the term's
coefficient (transforms of system.py), keep(obj) keeps an MFEM object alive, ctx the dimension, axisymmetry,
radius power and out-of-plane length of the regions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from ._mfem import mfem


@dataclass(frozen=True)
class Entry:
    ranks: tuple[int, ...]           # the coefficient ranks the integrator takes
    build: Callable[..., list[Any]]  # (C, keep, ctx) -> [integrators]
    pa: bool = False                 # MFEM partial assembly available for these integrators


@dataclass(frozen=True)
class Context:
    dim: int
    axisymmetric: bool
    r_power: int                     # the radius power of the weights (1 axisymmetric)
    length: Callable[[Any], float]   # the out-of-plane length of a region (2D)
    transforms: dict[str, Any]       # the coefficient transforms of system.py (_zz, _rt_c_r, ...)


def _curl_curl(C, keep, ctx):
    return [mfem.CurlCurlIntegrator(C(ctx.transforms["zz"] if ctx.dim == 2 else None)[0])]


def _nd_value_h1_grad(C, keep, ctx):
    coeff, rank = C()
    if rank == 2:
        coeff = keep(mfem.TransposeMatrixCoefficient(coeff))
    return [mfem.TransposeIntegrator(mfem.MixedVectorGradientIntegrator(coeff))]


def _one(cls):
    return lambda C, keep, ctx: [cls(C()[0])]


#: bilinear forms: (trial kind, trial op, test kind, test op) -> Entry
BILINEAR: dict[tuple[str, str, str, str], Entry] = {
    ("nd", "curl", "nd", "curl"): Entry((0, 2), _curl_curl, pa=True),
    ("nd", "value", "nd", "value"): Entry((0, 2), _one(mfem.VectorFEMassIntegrator), pa=True),
    ("h1", "value", "h1", "value"): Entry((0,), _one(mfem.MassIntegrator), pa=True),
    ("h1", "grad", "h1", "grad"): Entry((0, 2), _one(mfem.DiffusionIntegrator), pa=True),
    ("h1", "grad", "nd", "value"): Entry((0, 2), _one(mfem.MixedVectorGradientIntegrator), pa=True),
    ("nd", "value", "h1", "grad"): Entry((0, 2), _nd_value_h1_grad),
    # circuit scalars (VOLT, EMF: H1 fields of shape 1 on a coil) with an edge field, the coefficient a vector
    ("h1", "value", "nd", "value"): Entry((1,), _one(mfem.MixedVectorProductIntegrator)),
    ("nd", "value", "h1", "value"): Entry((1,), _one(mfem.MixedDotProductIntegrator)),
}


def _oop_mass(C, keep, ctx):
    return [mfem.MassIntegrator(C(ctx.transforms["zz"])[0])]


def _oop_grad_value(C, keep, ctx):
    # the gradient of an out-of-plane scalar (2D circuit-coupled V, a voltage drop): -u / L e_z, L the out-of-plane
    # length (2 pi r t axisymmetric): with the weight L, (c grad u, v) = -(c_zz u, v) unweighted
    return [mfem.MassIntegrator(C(ctx.transforms["zz"], 0, lambda r: -1.0)[0])]


def _oop_grad_grad(C, keep, ctx):
    return [mfem.MassIntegrator(C(ctx.transforms["zz"], -ctx.r_power, lambda r: 1.0 / ctx.length(r))[0])]


def _oop_curl_curl(C, keep, ctx):
    # curl(u e_z) = s R grad u + axi (0, u / r), R grad u = (du/dy, -du/dx), s = -1 axisymmetric
    t = ctx.transforms
    out = [mfem.DiffusionIntegrator(C(t["rt_c_r"])[0])]
    if ctx.axisymmetric:
        out.append(mfem.TransposeIntegrator(mfem.MixedDirectionalDerivativeIntegrator(C(t["axi_q1"], 0)[0])))
        out.append(mfem.MixedDirectionalDerivativeIntegrator(C(t["axi_q2"], 0)[0]))
        out.append(mfem.MassIntegrator(C(t["c22"], -1)[0]))
    return out


#: bilinear forms of two out-of-plane fields (2D): (trial op, test op) -> Entry
OUT_OF_PLANE: dict[tuple[str, str], Entry] = {
    ("value", "value"): Entry((0, 1, 2), _oop_mass),
    ("grad", "value"): Entry((0, 1, 2), _oop_grad_value),
    ("value", "grad"): Entry((0, 1, 2), _oop_grad_value),
    ("grad", "grad"): Entry((0, 1, 2), _oop_grad_grad),
    ("curl", "curl"): Entry((0, 1, 2), _oop_curl_curl),
}


#: linear forms: (test kind, test op, coefficient rank) -> (dimensions, integrator class)
LINEAR: dict[tuple[str, str, int], tuple[tuple[int, ...], Any]] = {
    ("nd", "value", 1): ((2, 3), mfem.VectorFEDomainLFIntegrator),
    ("nd", "curl", 1): ((3,), mfem.VectorFEDomainLFCurlIntegrator),
    ("h1", "value", 0): ((2, 3), mfem.DomainLFIntegrator),
    ("h1", "grad", 1): ((2, 3), mfem.DomainLFGradIntegrator),
}


def bilinear(trial_kind: str, trial_op: str, test_kind: str, test_op: str, C, keep, ctx: Context) -> list[Any] | None:
    """The MFEM integrators of a kernel, None if the registry has no entry (the caller reports the term)."""
    if ctx.dim == 3 or "oop" not in (trial_kind, test_kind):
        entry = BILINEAR.get((trial_kind, trial_op, test_kind, test_op))
        if entry is None:
            return None
        coeff, rank = C()   # (built once: the coefficients are cached)
        if rank not in entry.ranks:
            return None
        return entry.build(C, keep, ctx)
    if (trial_kind, test_kind) == ("oop", "oop"):
        entry = OUT_OF_PLANE.get((trial_op, test_op))
        return entry.build(C, keep, ctx) if entry is not None else None
    return None


def linear(test_kind: str, test_op: str, C, ctx: Context) -> list[Any] | None:
    """The MFEM linear form integrators of a load kernel (fields not out of plane), None if none."""
    coeff, rank = C()
    found = LINEAR.get((test_kind, test_op, rank))
    if found is None or ctx.dim not in found[0]:
        return None
    return [found[1](coeff)]


def partial_assembly(trial_kind: str, trial_op: str, test_kind: str, test_op: str) -> bool:
    """MFEM can partially assemble (matrix free) the integrators of this kernel."""
    entry = BILINEAR.get((trial_kind, trial_op, test_kind, test_op))
    return bool(entry and entry.pa)


__all__ = ["BILINEAR", "Context", "Entry", "LINEAR", "OUT_OF_PLANE", "bilinear", "linear", "partial_assembly"]
