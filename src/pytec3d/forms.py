"""The terms of the formulation (its kernels expanded on the blocks' quantities by the library) lowered to MFEM
forms on the blocks of unknowns, and their assembly.

Lowering. A term ``q_t . D . q_u`` (library.Term) is between two shape quantities of blocks - s (value of an H1 / L2
component or scalar), g (its gradient), v (value of an ND / RT field), c (curl), d (divergence) - in 3D sizes (1 or 3),
D = L_t^T C L_u: C the kernel's coefficient (coefficients.py, shared by the terms of the kernel), L the maps of the
library's expansion (the components' frames and their derivatives: constant, or per quadrature point -
Coefficients.matrix). Each quantity is the MFEM quantity of the block's space through a constant map P: the embedding
of the dim-sized gradient / vector value in 3D, the 2D curl of an ND field along z. The quantity pair picks the stock
integrator, of the coefficient P_t^T D P_u:

======  ======  =====================================================================
test    trial   integrator (D)
======  ======  =====================================================================
s       s       MassIntegrator / MixedScalarMassIntegrator (scalar)
g       g       DiffusionIntegrator / MixedGradGradIntegrator (matrix)
s       g       MixedDirectionalDerivativeIntegrator (vector)
g       s       transpose of MixedDirectionalDerivativeIntegrator (vector)
v       v       VectorFEMassIntegrator / MixedVectorMassIntegrator (matrix)
c       c       CurlCurlIntegrator (3D matrix, 2D scalar)
v       g       MixedVectorGradientIntegrator (matrix)
g       v       transpose of MixedVectorGradientIntegrator (D^T)
v       s       MixedVectorProductIntegrator (vector)
s       v       MixedDotProductIntegrator (vector)
d       d       DivDivIntegrator (scalar)
s       d       MixedScalarDivergenceIntegrator (scalar)
d       s       transpose of MixedScalarDivergenceIntegrator (scalar)
======  ======  =====================================================================

A right-hand side term ``d . q_t`` gives P_t^T d: DomainLFIntegrator (s), DomainLFGradIntegrator (g),
VectorFEDomainLFIntegrator (v), VectorFEDomainLFCurlIntegrator (c), VectorFEDomainLFDivIntegrator (d).

The terms falling on the same form, block pair and quantity pair are summed into one coefficient (dropped when it
vanishes). A block pair is a ParBilinearForm when its blocks share a space, else a
ParMixedBilinearForm (trial space, test space); its integrators are restricted to their regions, one per element
geometry with the rule of the coefficients' quadrature.

Assembly. ``matrices(form)``: the HypreParMatrix of each block pair (rows: test true DOFs), assembled once per
``update``; ``operator(form)`` / ``apply(form, x)``: an MFEM BlockOperator of them; ``combined({form: weight})``: a
weighted sum of forms as one new HypreParMatrix (summed block by block, then HypreParMatrixFromBlocks: the effective
matrix K + c_v C + c_a M of a time step); ``matrix(form)``: one form; ``vector(form)``: the right-hand side as a
block vector of true DOFs. The forms are K, C, M, F and the tangents K_t, C_t, M_t (a tangent form the formulation
does not define is an alias of its secant form: nothing lowered or assembled twice). ``update(forms)`` re-evaluates the
coefficients of the
given forms only (a linear transient step: F).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import library
from ._mfem import MPI, hypre_csr, mfem
from .blocks import Block, BlockLayout
from .coefficients import Coefficients, Value
from .model import Model, Region

BILINEAR = ("K", "C", "M", "K_t", "C_t", "M_t")


class LoweringError(ValueError):
    """A kernel without an MFEM integrator for its operands."""


# ---- quantity maps ------------------------------------------------------------------------------------------------

def quantity_map(quantity: str, dim: int) -> np.ndarray:
    """P (3D size x MFEM size): a block's MFEM quantity (the dim-sized gradient / vector value, the 2D scalar curl) to
    the 3D quantity of the terms."""
    if quantity in ("s", "d"):
        return np.ones((1, 1))
    if quantity in ("g", "v"):
        return np.eye(3)[:, :dim]
    if quantity == "c":
        return np.eye(3) if dim == 3 else np.array([[0.0], [0.0], [1.0]])
    raise LoweringError(f"unknown quantity {quantity!r}")


# ---- integrators -------------------------------------------------------------------------------------------------

#: (test, trial) quantities -> (coefficient shape: "scalar" | "test" | "trial" | "matrix" | "matrix_t",
#  integrator on one space, integrator on two spaces)
_BILINEAR = {
    ("s", "s"): ("scalar", "MassIntegrator", "MixedScalarMassIntegrator"),
    ("g", "g"): ("matrix", "DiffusionIntegrator", "MixedGradGradIntegrator"),
    ("s", "g"): ("trial", "MixedDirectionalDerivativeIntegrator", None),
    ("g", "s"): ("test", "T:MixedDirectionalDerivativeIntegrator", None),
    ("v", "v"): ("matrix", "VectorFEMassIntegrator", "MixedVectorMassIntegrator"),
    ("c", "c"): ("matrix", "CurlCurlIntegrator", None),
    ("v", "g"): ("matrix", "MixedVectorGradientIntegrator", None),
    ("g", "v"): ("matrix_t", "T:MixedVectorGradientIntegrator", None),
    ("v", "s"): ("test", "MixedVectorProductIntegrator", None),
    ("s", "v"): ("trial", "MixedDotProductIntegrator", None),
    ("d", "d"): ("scalar", "DivDivIntegrator", None),
    ("s", "d"): ("scalar", "MixedScalarDivergenceIntegrator", None),
    ("d", "s"): ("scalar", "T:MixedScalarDivergenceIntegrator", None),
}
_LINEAR = {"s": ("scalar", "DomainLFIntegrator"), "g": ("vector", "DomainLFGradIntegrator"),
           "v": ("vector", "VectorFEDomainLFIntegrator"), "c": ("vector", "VectorFEDomainLFCurlIntegrator"),
           "d": ("scalar", "VectorFEDomainLFDivIntegrator")}


def _bilinear_transform(Pt: np.ndarray, Pu: np.ndarray, term: library.Term, Lt: np.ndarray | None,
                        Lu: np.ndarray | None, shape: str, scalar_curl: bool) -> Callable[[np.ndarray], np.ndarray]:
    """P_t^T L_t^T C L_u P_u on a batch of kernel coefficients C (term.nt x term.nu, or numbers times the identity):
    the parts' maps L constant (2D) or per quadrature point (3D: then the batch is every point, the transform is
    ``pointwise``); P the quantity maps."""
    nt, nu = term.nt, term.nu

    def transform(C: np.ndarray, idx: np.ndarray | None = None) -> np.ndarray:
        """C at the points @p idx (a pointwise transform: its maps L there; None: every point)."""
        n = C.shape[0]
        Cm = C[:, None, None] * np.eye(nt)[None] if term.scalar else C.reshape(n, nt, nu)
        if Lt is not None:
            L = Lt if Lt.ndim == 2 or idx is None else Lt[idx]
            Cm = (L.T if L.ndim == 2 else np.swapaxes(L, 1, 2)) @ Cm
        if Lu is not None:
            Cm = Cm @ (Lu if Lu.ndim == 2 or idx is None else Lu[idx])
        D = Pt.T @ Cm @ Pu
        if shape == "scalar" or scalar_curl:
            return D[:, 0, 0]
        if shape == "trial":
            return D[:, 0, :]
        if shape == "test":
            return D[:, :, 0]
        if shape == "matrix_t":
            return np.ascontiguousarray(np.swapaxes(D, 1, 2))
        return D

    transform.pointwise = any(L is not None and L.ndim == 3 for L in (Lt, Lu))
    return transform


def _linear_transform(Pt: np.ndarray, term: library.Term, Lt: np.ndarray | None,
                      shape: str) -> Callable[[np.ndarray], np.ndarray]:
    """P_t^T L_t^T c on a batch of kernel coefficients c (term.nt values)."""
    nt = term.nt

    def transform(C: np.ndarray, idx: np.ndarray | None = None) -> np.ndarray:
        c = C.reshape(C.shape[0], nt)
        if Lt is not None:
            c = c @ Lt if Lt.ndim == 2 else np.einsum("nai,na->ni", Lt if idx is None else Lt[idx], c)
        d = c @ Pt
        return d[:, 0] if shape == "scalar" else d

    transform.pointwise = Lt is not None and Lt.ndim == 3
    return transform


def _integrator(name: str, coeff: Any) -> Any:
    if name.startswith("T:"):
        return mfem.TransposeIntegrator(getattr(mfem, name[2:])(coeff))
    return getattr(mfem, name)(coeff)


# ---- forms -------------------------------------------------------------------------------------------------------

def _assembled(bf: Any) -> Any:
    """A bilinear form (re)assembled. Update keeps the matrix of an unchanged space (its values zeroed): Assemble adds
    into its pattern, which must keep the entries that were zero - in the element matrices (Assemble(0)) and at the
    finalization (Finalize(0)); MFEM's defaults drop them, and a coefficient that changes (a law's anisotropic tangent
    after an isotropic start) then fills entries the pattern does not have."""
    bf.Update()
    bf.Assemble(0)
    bf.Finalize(0)
    return bf


@dataclass
class _Group:
    """The kernels of one form on one block pair (or block) and one quantity pair: summed into one integrator."""

    integrator: str
    parts: list[tuple[Value, Callable]] = field(default_factory=list)
    regions: set[int] = field(default_factory=set)


class Forms:
    """The forms of the kernels of a loaded model's formulation on its block layout (built on the coefficients'
    quadrature)."""

    def __init__(self, model: Model, coefficients: Coefficients | None = None):
        self.model = model
        self.layout: BlockLayout = model.layout
        self.coefficients = coefficients or Coefficients(model)
        self.dim = model.mesh.Dimension()
        self.keep: list[Any] = []
        #: form -> (test block, trial block) -> ParBilinearForm / ParMixedBilinearForm: the integrators whose
        #: coefficients do not change (assembled once) and those of the dynamic ones (the nonlinear laws: assembled
        #: again at every update, the static part kept)
        self.bilinear: dict[str, dict[tuple[int, int], Any]] = {f: {} for f in BILINEAR}
        self.dynamic: dict[str, dict[tuple[int, int], Any]] = {f: {} for f in BILINEAR}
        self._static_matrices: dict[str, dict[tuple[int, int], Any]] = {}
        #: F: test block -> ParLinearForm
        self.linear: dict[int, Any] = {}
        self._assembled: dict[str, bool] = {}
        #: form -> (test block, trial block) -> the quantity pairs of its integrators (("v", "v"): a vector mass)
        self.quantities: dict[str, dict[tuple[int, int], set[tuple[str, str]]]] = {}
        self._matrices: dict[str, dict[tuple[int, int], Any]] = {}
        self._zeros: dict[tuple, tuple[Any, Any]] = {}
        etype = model.element_type
        #: a tangent form the formulation does not define is its secant form: the same forms and matrices
        self.alias = {f + "_t": f for f in ("K", "C", "M") if f + "_t" not in etype.forms()}
        #: form -> the coefficient values of its kernels (re-evaluated when the form is updated)
        self.values: dict[str, list[Value]] = {}
        groups = self._groups()
        for key, group in groups.items():
            self._add(key, group)

    # ---- lowering ----------------------------------------------------------------------------------------------

    def _term_regions(self) -> list[tuple[library.ElementType, str, library.Term, tuple[Region, ...]]]:
        """(formulation, form, term, regions) of every term active on the model."""
        out = []
        etype = self.model.element_type
        for form in BILINEAR + ("F",):
            if form in self.alias:
                continue
            for term in etype.form_terms(form):
                regions = tuple(r for r in self.model.regions if r.domain in term.domains)
                if regions:
                    out.append((etype, form, term, regions))
        return out

    def _groups(self) -> dict[tuple, _Group]:
        """The integrators to make: per (form, test block, trial block, quantities, dynamic) the kernels summed. The
        regions of a term are split by whether its coefficient changes after the load there (a law): the static ones
        go into the forms assembled once."""
        groups: dict[tuple, _Group] = {}
        for etype, form, term, regions in self._term_regions():
            bt = self.layout.quantity_block(term.test)
            bu = self.layout.quantity_block(term.trial) if term.trial is not None else None
            if bt is None or (term.trial is not None and bu is None):
                continue   # a field without regions in this model
            split = {False: [], True: []}
            for r in regions:
                split[term.trial is not None and self.coefficients.is_dynamic(etype, term.coeff, r)].append(r)
            for dynamic, subset in split.items():
                if subset:
                    self._group(groups, etype, form, term, tuple(subset), bt, bu, dynamic)
        return groups

    def _group(self, groups: dict[tuple, _Group], etype: library.ElementType, form: str, term: library.Term,
               regions: tuple[Region, ...], bt: Any, bu: Any, dynamic: bool) -> None:
        value = self.coefficients.value(etype, term.coeff, regions)   # C: shared by the terms of its kernel
        if all(v is not value for v in self.values.setdefault(form, [])):
            self.values[form].append(value)
        attrs = {r.attribute for r in regions}
        qt = term.test.quantity
        Pt = quantity_map(qt, self.dim)
        Lt = self.coefficients.matrix(etype, term.lt) if term.lt is not None else None
        if term.trial is None:
            shape, name = _LINEAR[qt]
            group = groups.setdefault((form, bt.index, None, qt, None, False), _Group(name))
            group.parts.append((value, _linear_transform(Pt, term, Lt, shape)))
            group.regions |= attrs
            return
        Lu = self.coefficients.matrix(etype, term.lu) if term.lu is not None else None
        qu = term.trial.quantity
        if (qt, qu) not in _BILINEAR:
            raise LoweringError(f"{etype.name} {form}: no integrator for the quantities {qt} / {qu}")
        shape, same, mixed = _BILINEAR[(qt, qu)]
        name = same if bt.fes is bu.fes or mixed is None else mixed
        group = groups.setdefault((form, bt.index, bu.index, qt, qu, dynamic), _Group(name))
        scalar_curl = (qt, qu) == ("c", "c") and self.dim == 2
        group.parts.append((value, _bilinear_transform(Pt, quantity_map(qu, self.dim), term, Lt, Lu, shape,
                                                       scalar_curl)))
        group.regions |= attrs

    def _add(self, key: tuple, group: _Group) -> None:
        form, i, j, qt, qu, dynamic = key
        self._add_integrators((form, i, j, qt, qu), group.integrator, group.parts, group.regions,
                              self.dynamic if dynamic else self.bilinear)

    def _add_integrators(self, key: tuple, integrator: str, parts: list, regions: set[int], store: Any) -> None:
        form, i, j, qt, qu = key
        coeff = self.coefficients.mfem_sum(parts)
        if coeff is None:
            return   # the kernels cancel (or vanish) on this block
        if j is not None:
            self.quantities.setdefault(form, {}).setdefault((i, j), set()).add((qt, qu))
        blocks = self.layout.blocks
        if j is None:
            target = self.linear.get(i)
            if target is None:
                target = self.linear[i] = mfem.ParLinearForm(blocks[i].fes)
        else:
            target = store[form].get((i, j))
            if target is None:
                fi, fj = blocks[i].fes, blocks[j].fes
                target = mfem.ParBilinearForm(fi) if fi is fj else mfem.ParMixedBilinearForm(fj, fi)
                store[form][(i, j)] = target
        by_geometry: dict[int, list[int]] = {}
        for r in self.model.regions:
            if r.attribute in regions:
                by_geometry.setdefault(r.geometry, []).append(r.attribute)
        for geometry, attrs in sorted(by_geometry.items()):
            integ = _integrator(integrator, coeff)
            integ.SetIntRule(self.coefficients.quadrature.rule(geometry))
            marker = self._keep(self.model.marker(attrs))
            target.AddDomainIntegrator(integ, marker)
            self._keep(integ)

    def _keep(self, obj: Any) -> Any:
        self.keep.append(obj)
        return obj

    # ---- assembly ----------------------------------------------------------------------------------------------

    def resolve(self, form: str) -> str:
        """The form a name stands for (a tangent form without kernels of its own: its secant form)."""
        return self.alias.get(form, form)

    def update(self, forms: tuple[str, ...] | None = None) -> None:
        """Re-evaluates the coefficients of @p forms (default: all; element loads, laws) and marks them for
        reassembly. Collective."""
        if forms is None:
            self.coefficients.update()
            names = set(self._assembled) | set(self._matrices)
        else:
            names = {self.resolve(f) for f in forms}
            self.coefficients.update([v for f in names for v in self.values.get(f, [])])
        for form in names:
            self._assembled.pop(form, None)
            self._matrices.pop(form, None)

    def _assemble(self, form: str) -> None:
        """Assembles a form: F, or the dynamic part of a bilinear form (its static part once)."""
        form = self.resolve(form)
        if self._assembled.get(form):
            return
        if form == "F":
            for lf in self.linear.values():
                lf.Assemble()
        else:
            if form not in self._static_matrices:
                self._static_matrices[form] = {key: _assembled(bf).ParallelAssemble()
                                               for key, bf in self.bilinear[form].items()}
            for bf in self.dynamic[form].values():
                _assembled(bf)
            self._matrices.pop(form, None)
        self._assembled[form] = True

    def has_mass(self, weights: dict[str, float], block: int) -> bool:
        """Whether the forms of nonzero weight have a mass-type (value-value) integrator on a block's diagonal."""
        return any(q[0] == q[1] and q[0] in ("s", "v")
                   for form, w in weights.items() if w
                   for q in self.quantities.get(self.resolve(form), {}).get((block, block), ()))

    def has(self, form: str) -> bool:
        """Whether a form has any kernel on the model."""
        if form == "F":
            return bool(self.linear)
        form = self.resolve(form)
        return bool(self.bilinear[form]) or bool(self.dynamic[form])

    def matrices(self, form: str) -> dict[tuple[int, int], Any]:
        """The HypreParMatrix of each block pair (test, trial) of a bilinear form (not to be modified): its static
        part (assembled once) plus its dynamic part (assembled at every update). Collective."""
        form = self.resolve(form)
        self._assemble(form)
        if form not in self._matrices:
            mats = dict(self._static_matrices[form])
            for key, bf in self.dynamic[form].items():
                D = bf.ParallelAssemble()
                mats[key] = D if key not in mats else mfem.ParAdd(mats[key], D)
            self._matrices[form] = mats
        return self._matrices[form]

    def operator(self, form: str) -> Any:
        """A bilinear form as an MFEM BlockOperator on the layout's true DOFs (its blocks: ``matrices``)."""
        mats = self.matrices(form)
        offsets = self._keep(self.layout.mfem_offsets())
        op = mfem.BlockOperator(offsets)
        for (i, j), A in mats.items():
            op.SetBlock(i, j, A)
        op._blocks = mats   # the operator does not own its blocks
        return op

    def apply(self, form: str, x: Any) -> Any:
        """form x, a block vector of true DOFs (zero when the form has no kernel)."""
        y = self.layout.vector()
        if self.has(form):
            self.operator(form).Mult(x, y)
        return y

    def combined(self, weights: dict[str, float]) -> Any:
        """The sum of the bilinear forms weighted by @p weights (form -> weight; zero weights skipped) as one new
        HypreParMatrix: summed block by block (hypre's general sparse add, ParAdd), then merged
        (HypreParMatrixFromBlocks), zero diagonal blocks where a block row or column has none (MFEM sizes the merged
        matrix by its blocks). Collective."""
        sums: dict[tuple[int, int], Any] = {}
        for form, w in weights.items():
            if w == 0.0:
                continue
            for key, A in self.matrices(form).items():
                S = mfem.HypreParMatrix(A)
                if w != 1.0:
                    S *= w
                # hypre's general sparse add (HypreParMatrix::Add needs the same off-processor columns)
                sums[key] = S if key not in sums else mfem.ParAdd(sums[key], S)
        n = len(self.layout.blocks)
        rows = {i for i, _ in sums}
        cols = {j for _, j in sums}
        for b in self.layout.blocks:
            # inactive DOFs (no element touches them) and block rows / columns without kernel: an explicit diagonal of
            # structural zeros, for MFEM's elimination (it sets the essential diagonals: they must exist) and the
            # merged sizes; the forms' values are unchanged
            if b.index not in rows or b.index not in cols or self._has_inactive(b):
                D = self._diagonal(b)
                sums[(b.index, b.index)] = D if (b.index, b.index) not in sums else \
                    mfem.ParAdd(sums[(b.index, b.index)], D)
        blocks = mfem.HypreParMatrixArray2D(n, n)
        for i in range(n):
            for j in range(n):
                blocks[i, j] = sums.get((i, j))
        A = mfem.HypreParMatrixFromBlocks(blocks)
        A._blocks = sums
        return A

    def _comm(self) -> Any:
        comm = self.model.mesh.GetComm()
        return comm if hasattr(comm, "allreduce") else MPI.COMM_WORLD

    def _has_inactive(self, block: Block) -> bool:
        return bool(self._comm().allreduce(len(block.inactive_tdofs)))

    def _diagonal(self, block: Block) -> Any:
        """The diagonal of a block as structural zeros (one per block)."""
        if block.index not in self._zeros:
            n = block.size
            first = self._comm().scan(n) - n
            self._zeros[block.index] = hypre_csr(self._comm(), np.arange(n + 1), first + np.arange(n), np.zeros(n), n)
        return self._zeros[block.index]

    def matrix(self, form: str) -> Any:
        """A bilinear form as one new HypreParMatrix (n x n: zero blocks where it has no kernel). Collective."""
        return self.combined({form: 1.0})

    def vector(self, form: str = "F") -> Any:
        """The right-hand side as a block vector of true DOFs (zero blocks without a kernel). Collective."""
        self._assemble(form)
        b = self.layout.vector()
        data = b.GetDataArray()
        for i, lf in self.linear.items():
            blk = self.layout.blocks[i]
            data[blk.offset:blk.offset + blk.size] = lf.ParallelAssemble().GetDataArray()
        return b
