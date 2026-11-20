"""The kernels of the element types lowered to MFEM forms on the blocks of unknowns, and their assembly.

Lowering. An operand (value, grad, curl, div of a field) on one block is a constant linear map L of a shape quantity of
the block's space to the 3D operand (3**rank values):

* H1 / L2 component c (unit tensor e_c; a scalar field: 1): value ``s`` -> e_c; gradient ``g`` (dim) -> grad
  e_c (x) g, curl -c x g = -[e_c]x g, div e_c . g (rank 1);
* ND: value ``v`` (dim) -> embedded in 3D, curl ``c`` (3; 2D: the scalar curl along z);
* RT: value ``v`` (dim), div ``d`` (1).

A kernel ``test . C . trial`` gives on the block pair (i, j) the coefficient D = L_test^T C L_trial (C a tensor of rank
rank(test) + rank(trial), or a number times the identity), and the quantity pair picks the stock integrator:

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

A right-hand side kernel ``C . test`` gives d = L_test^T C: DomainLFIntegrator (s), DomainLFGradIntegrator (g),
VectorFEDomainLFIntegrator (v), VectorFEDomainLFCurlIntegrator (c), VectorFEDomainLFDivIntegrator (d).

The kernels of every element type falling on the same form, block pair and quantity pair are summed into one
coefficient (dropped when it vanishes). A block pair is a ParBilinearForm when its blocks share a space, else a
ParMixedBilinearForm (trial space, test space); its integrators are restricted to their regions, one per element
geometry with the rule of the coefficients' quadrature.

Assembly. ``matrices(form)``: the HypreParMatrix of each block pair (rows: test true DOFs), assembled once per
``update``; ``operator(form)`` / ``apply(form, x)``: an MFEM BlockOperator of them; ``combined({form: weight})``: a
weighted sum of forms as one new HypreParMatrix (summed block by block, then HypreParMatrixFromBlocks: the effective
matrix K + c_v C + c_a M of a time step); ``matrix(form)``: one form; ``vector(form)``: the right-hand side as a
block vector of true DOFs. The forms are K, C, M, F and the tangents K_t, C_t, M_t (an element
type without a tangent form contributes its secant form; a tangent form no element type of the model defines is an
alias of its secant form: nothing lowered or assembled twice). ``update(forms)`` re-evaluates the coefficients of the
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


# ---- operand maps ------------------------------------------------------------------------------------------------

def _unit(component: str) -> np.ndarray:
    """The unit tensor of a component label ("" a scalar, "z", "xy"), flattened."""
    out = np.ones(1)
    for axis in component:
        e = np.zeros(3)
        e["xyz".index(axis)] = 1.0
        out = np.kron(out, e)
    return out


def _cross(e: np.ndarray) -> np.ndarray:
    """[e]x: [e]x g = e x g."""
    return np.array([[0.0, -e[2], e[1]], [e[2], 0.0, -e[0]], [-e[1], e[0], 0.0]])


def operand_map(block: Block, operator: str, dim: int) -> tuple[str, np.ndarray]:
    """(shape quantity, L): the operand on the block is L times the quantity (L: 3**rank x quantity size)."""
    P = np.eye(3)[:, :dim]
    fec = block.field.fec
    if fec in ("H1", "L2", "global"):
        e = _unit(block.component)
        if operator == "value":
            return "s", e[:, None]
        if operator == "grad":
            return "g", np.kron(e[:, None], P)
        if operator == "curl":
            return "g", -_cross(e) @ P
        if operator == "div":
            return "g", e[None, :] @ P
    elif fec == "ND":
        if operator == "value":
            return "v", P
        if operator == "curl":
            return "c", np.eye(3) if dim == 3 else np.array([[0.0], [0.0], [1.0]])
    elif fec == "RT":
        if operator == "value":
            return "v", P
        if operator == "div":
            return "d", np.ones((1, 1))
    raise LoweringError(f"{operator}({block.field.name}) on {fec}")


#: the cylindrical components (cyclic types: library.CYLINDRICAL) whose unit vector depends on the position
_CYLINDRICAL = ("r", "phi")


def _cylindrical_frame(coordinates: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(e_r, e_phi, 1 / r) at the points (the z axis: r > 0 expected)."""
    x, y = coordinates[:, 0], coordinates[:, 1]
    r = np.hypot(x, y)
    if (r <= 0.0).any():
        raise LoweringError("a cylindrical component at a point of the z axis (r = 0): mesh the axis out, or fix the "
                            "radial and azimuthal components there")
    c, s = x / r, y / r
    zero = np.zeros_like(r)
    return np.stack([c, s, zero], axis=1), np.stack([-s, c, zero], axis=1), 1.0 / r


def operand_terms(block: Block, operator: str, dim: int,
                  coordinates: np.ndarray | None = None) -> list[tuple[str, np.ndarray]]:
    """The operand on the block as a sum of (shape quantity, L) terms: L constant (3 ** rank x size, operand_map), or
    per point (points x 3 ** rank x size) for the cylindrical components r, phi of a cyclic type, whose unit vector
    e_c(x) depends on the position (@p coordinates: the quadrature points): the operand of phi e_c is L_g(x) grad(phi)
    + L_s(x) phi, with grad e_r = e_phi e_phi^T / r, grad e_phi = -e_r e_phi^T / r, curl e_phi = e_z / r,
    div e_r = 1 / r."""
    if block.component not in _CYLINDRICAL:
        return [operand_map(block, operator, dim)]
    if coordinates is None:
        raise LoweringError(f"{block.name}: a cylindrical component needs the quadrature points")
    e_r, e_phi, inv_r = _cylindrical_frame(coordinates)
    e = e_r if block.component == "r" else e_phi
    n = len(e)
    P = np.eye(3)[:, :dim]
    if operator == "value":
        return [("s", e[:, :, None])]
    if operator == "grad":
        g = np.einsum("ni,jk->nijk", e, P).reshape(n, 9, dim)
        if block.component == "r":
            de = np.einsum("ni,nj->nij", e_phi, e_phi) * inv_r[:, None, None]
        else:
            de = -np.einsum("ni,nj->nij", e_r, e_phi) * inv_r[:, None, None]
        return [("g", g), ("s", de.reshape(n, 9, 1))]
    if operator == "curl":
        cross = np.zeros((n, 3, 3))   # [e]x per point
        cross[:, 0, 1], cross[:, 0, 2], cross[:, 1, 2] = -e[:, 2], e[:, 1], -e[:, 0]
        cross[:, 1, 0], cross[:, 2, 0], cross[:, 2, 1] = e[:, 2], -e[:, 1], e[:, 0]
        terms = [("g", -cross @ P)]
        if block.component == "phi":
            ez = np.zeros((n, 3, 1))
            ez[:, 2, 0] = inv_r
            terms.append(("s", ez))
        return terms
    if operator == "div":
        terms = [("g", e[:, None, :] @ P)]
        if block.component == "r":
            terms.append(("s", inv_r[:, None, None]))
        return terms
    raise LoweringError(f"{operator}({block.field.name}) on a cylindrical component")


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


def _bilinear_transform(Lt: np.ndarray, Lu: np.ndarray, coeff_rank: int, shape: str,
                        scalar_curl: bool) -> Callable[[np.ndarray], np.ndarray]:
    """D = L_test^T C L_trial on a batch of values; L constant, or per point (then the batch is every quadrature point:
    the transform is ``pointwise``)."""
    nt, nu = Lt.shape[-2], Lu.shape[-2]
    Lt3 = Lt if Lt.ndim == 3 else Lt[None]
    Lu3 = Lu if Lu.ndim == 3 else Lu[None]

    def transform(C: np.ndarray) -> np.ndarray:
        n = C.shape[0]
        Cm = C.reshape(n, nt, nu) if coeff_rank else C[:, None, None] * np.eye(nt)[None]
        D = np.einsum("nai,nab,nbj->nij", np.broadcast_to(Lt3, (n,) + Lt3.shape[1:]), Cm,
                      np.broadcast_to(Lu3, (n,) + Lu3.shape[1:]))
        if shape == "scalar" or scalar_curl:
            return D[:, 0, 0]
        if shape == "trial":
            return D[:, 0, :]
        if shape == "test":
            return D[:, :, 0]
        if shape == "matrix_t":
            return np.ascontiguousarray(np.swapaxes(D, 1, 2))
        return D

    transform.pointwise = Lt.ndim == 3 or Lu.ndim == 3
    return transform


def _linear_transform(Lt: np.ndarray, shape: str) -> Callable[[np.ndarray], np.ndarray]:
    nt = Lt.shape[-2]
    Lt3 = Lt if Lt.ndim == 3 else Lt[None]

    def transform(C: np.ndarray) -> np.ndarray:
        n = C.shape[0]
        d = np.einsum("nai,na->ni", np.broadcast_to(Lt3, (n,) + Lt3.shape[1:]), C.reshape(n, nt))
        return d[:, 0] if shape == "scalar" else d

    transform.pointwise = Lt.ndim == 3
    return transform


def _integrator(name: str, coeff: Any) -> Any:
    if name.startswith("T:"):
        return mfem.TransposeIntegrator(getattr(mfem, name[2:])(coeff))
    return getattr(mfem, name)(coeff)


# ---- forms -------------------------------------------------------------------------------------------------------

@dataclass
class _Group:
    """The kernels of one form on one block pair (or block) and one quantity pair: summed into one integrator."""

    integrator: str
    parts: list[tuple[Value, Callable]] = field(default_factory=list)
    regions: set[int] = field(default_factory=set)


class Forms:
    """The forms of a model's kernels on its block layout (built on the coefficients' quadrature)."""

    def __init__(self, model: Model, coefficients: Coefficients | None = None):
        self.model = model
        self.layout: BlockLayout = model.layout
        self.coefficients = coefficients or Coefficients(model)
        self.dim = model.mesh.Dimension()
        self.keep: list[Any] = []
        #: form -> (test block, trial block) -> ParBilinearForm / ParMixedBilinearForm
        self.bilinear: dict[str, dict[tuple[int, int], Any]] = {f: {} for f in BILINEAR}
        #: F: test block -> ParLinearForm
        self.linear: dict[int, Any] = {}
        self._assembled: dict[str, bool] = {}
        #: form -> (test block, trial block) -> the quantity pairs of its integrators (("v", "v"): a vector mass)
        self.quantities: dict[str, dict[tuple[int, int], set[tuple[str, str]]]] = {}
        self._matrices: dict[str, dict[tuple[int, int], Any]] = {}
        self._zeros: dict[tuple, tuple[Any, Any]] = {}
        types = {r.element_type.name: r.element_type for r in model.regions}.values()
        #: a tangent form no element type of the model defines is its secant form: the same forms and matrices
        self.alias = {f + "_t": f for f in ("K", "C", "M") if not any(f + "_t" in t.forms() for t in types)}
        #: form -> the coefficient values of its kernels (re-evaluated when the form is updated)
        self.values: dict[str, list[Value]] = {}
        groups = self._groups()
        for key, group in groups.items():
            self._add(key, group)

    # ---- lowering ----------------------------------------------------------------------------------------------

    def _kernel_regions(self) -> list[tuple[library.ElementType, str, library.Kernel, tuple[Region, ...]]]:
        """(element type, form, kernel, regions) of every kernel active on the model."""
        out = []
        types: dict[str, library.ElementType] = {}
        for r in self.model.regions:
            types.setdefault(r.element_type.name, r.element_type)
        for etype in types.values():
            for form in BILINEAR + ("F",):
                if form in self.alias:
                    continue
                for kernel in etype.form_kernels(form):
                    regions = tuple(r for r in self.model.regions
                                    if r.element_type.name == etype.name and r.domain in kernel.domains)
                    if regions:
                        out.append((etype, form, kernel, regions))
        return out

    def _groups(self) -> dict[tuple, _Group]:
        groups: dict[tuple, _Group] = {}
        for etype, form, kernel, regions in self._kernel_regions():
            value = self.coefficients.value(etype, kernel.coeff, regions)
            if all(v is not value for v in self.values.setdefault(form, [])):
                self.values[form].append(value)
            attrs = {r.attribute for r in regions}
            coords = self.coefficients.quadrature.coordinates
            for bt in self.layout.field_blocks(kernel.test.field):
                for qt, Lt in operand_terms(bt, kernel.test.operator, self.dim, coords):
                    if kernel.trial is None:
                        shape, name = _LINEAR[qt]
                        key = (form, bt.index, None, qt, None)
                        group = groups.setdefault(key, _Group(name))
                        group.parts.append((value, _linear_transform(Lt, shape)))
                        group.regions |= attrs
                        continue
                    for bu in self.layout.field_blocks(kernel.trial.field):
                        for qu, Lu in operand_terms(bu, kernel.trial.operator, self.dim, coords):
                            if (qt, qu) not in _BILINEAR:
                                raise LoweringError(f"{etype.name} {form}: {kernel.test.operator}({kernel.test.field}) "
                                                    f". {kernel.trial.operator}({kernel.trial.field}): no integrator "
                                                    f"for the quantities {qt} / {qu}")
                            shape, same, mixed = _BILINEAR[(qt, qu)]
                            one_space = bt.fes is bu.fes
                            name = same if one_space or mixed is None else mixed
                            key = (form, bt.index, bu.index, qt, qu)
                            group = groups.setdefault(key, _Group(name))
                            scalar_curl = (qt, qu) == ("c", "c") and self.dim == 2
                            group.parts.append((value, _bilinear_transform(Lt, Lu, kernel.coeff_rank, shape,
                                                                           scalar_curl)))
                            group.regions |= attrs
        return groups

    def _add(self, key: tuple, group: _Group) -> None:
        form, i, j, qt, qu = key
        coeff = self.coefficients.mfem_sum(group.parts)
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
            target = self.bilinear[form].get((i, j))
            if target is None:
                fi, fj = blocks[i].fes, blocks[j].fes
                target = mfem.ParBilinearForm(fi) if fi is fj else mfem.ParMixedBilinearForm(fj, fi)
                self.bilinear[form][(i, j)] = target
        by_geometry: dict[int, list[int]] = {}
        for r in self.model.regions:
            if r.attribute in group.regions:
                by_geometry.setdefault(r.geometry, []).append(r.attribute)
        for geometry, attrs in sorted(by_geometry.items()):
            integ = _integrator(group.integrator, coeff)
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
        form = self.resolve(form)
        if self._assembled.get(form):
            return
        if form == "F":
            for lf in self.linear.values():
                lf.Assemble()
        else:
            for bf in self.bilinear[form].values():
                # Update keeps the matrix of an unchanged space (its values zeroed): Assemble adds into its pattern,
                # which must keep the entries that were zero (Finalize(0): MFEM's default drops them)
                bf.Update()
                bf.Assemble()
                bf.Finalize(0)
            self._matrices.pop(form, None)
        self._assembled[form] = True

    def has_mass(self, weights: dict[str, float], block: int) -> bool:
        """Whether the forms of nonzero weight have a mass-type (value-value) integrator on a block's diagonal."""
        return any(q[0] == q[1] and q[0] in ("s", "v")
                   for form, w in weights.items() if w
                   for q in self.quantities.get(self.resolve(form), {}).get((block, block), ()))

    def has(self, form: str) -> bool:
        """Whether a form has any kernel on the model."""
        return bool(self.linear) if form == "F" else bool(self.bilinear[self.resolve(form)])

    def matrices(self, form: str) -> dict[tuple[int, int], Any]:
        """The HypreParMatrix of each block pair (test, trial) of a bilinear form (assembled once per update; not to be
        modified). Collective."""
        form = self.resolve(form)
        self._assemble(form)
        if form not in self._matrices:
            self._matrices[form] = {key: bf.ParallelAssemble() for key, bf in self.bilinear[form].items()}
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
