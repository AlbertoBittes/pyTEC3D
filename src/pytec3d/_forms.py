"""The terms of the formulation (its kernels expanded on the blocks' quantities by the library) lowered to MFEM
forms on the blocks of unknowns, and their assembly.

Lowering. A term ``q_t . D . q_u`` (_library.Term) is between two shape quantities of blocks - s (value of an H1 / L2
component or scalar), g (its gradient), v (value of an ND / RT field), c (curl), d (divergence) - in 3D sizes (1 or 3),
D = L_t^T C L_u: C the kernel's coefficient (_coefficients.py, shared by the terms of the kernel), L the maps of the
library's expansion (the components' frames and their derivatives: constant, or per quadrature point -
Coefficients.matrix). Each quantity is the MFEM quantity of the block's space through a constant map P
(``Forms.quantity_map``): the embedding of the dim-sized gradient / vector value in 3D, the 2D curl of an ND field
along z. The quantity pair picks the stock integrator, of the coefficient P_t^T D P_u:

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
vanishes). A block pair is a ParBilinearForm when its blocks share a space, else a ParMixedBilinearForm (trial space,
test space); one integrator per term group, restricted to its regions, integrated on each element with the rule of
the coefficients' quadrature for its geometry (_native.py: MFEM's integrators hold one rule).

Assembly. ``matrices(form)``: the HypreParMatrix of each block pair (rows: test true DOFs), assembled once per
``update``; ``operator(form)`` / ``apply(form, x)``: an MFEM BlockOperator of them; ``combined({form: weight})``: a
weighted sum of forms as one new HypreParMatrix (summed block by block, then HypreParMatrixFromBlocks: the effective
matrix K + c_v C + c_a M of a time step); ``matrix(form)``: one form; ``vector(form)``: the right-hand side as a
block vector of true DOFs. The forms are K, C, M, F and the tangents K_t, C_t, M_t (a tangent form the formulation
does not define is an alias of its secant form: nothing lowered or assembled twice). ``update(forms)`` re-evaluates the
coefficients of the given forms only (a linear transient step: F).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np

from . import _library
from ._blocks import Block, BlockLayout
from ._coefficients import Coefficients, Value
from ._mfem import MfemHelpers, mfem
from ._native import Native
from .errors import LoweringError, ModelError
from .model import Model, Region


@dataclass
class KernelGroup:
    """The kernels of one form on one block pair (or block) and one quantity pair: summed into one integrator."""

    #: The MFEM integrator (``T:`` prefix: its transpose).
    integrator: str
    #: The coefficient values of the kernels and their transforms to the integrator's coefficient.
    parts: list[tuple[Value, Callable]] = field(default_factory=list)
    #: The regions (attributes) of the kernels.
    regions: set[int] = field(default_factory=set)


class Forms:
    """The forms of the kernels of a loaded model's formulation on its block layout (on the coefficients'
    quadrature)."""

    #: The bilinear forms: the secant forms and their tangents.
    BILINEAR: ClassVar[tuple[str, ...]] = ("K", "C", "M", "K_t", "C_t", "M_t")
    #: (test, trial) quantities -> (coefficient shape: "scalar" | "test" | "trial" | "matrix" | "matrix_t",
    #: integrator on one space, integrator on two spaces; ``T:`` its transpose).
    _BILINEAR_INTEGRATORS: ClassVar[dict[tuple[str, str], tuple[str, str, str | None]]] = {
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
    #: test quantity -> (coefficient shape, linear form integrator).
    _LINEAR_INTEGRATORS: ClassVar[dict[str, tuple[str, str]]] = {
        "s": ("scalar", "DomainLFIntegrator"), "g": ("vector", "DomainLFGradIntegrator"),
        "v": ("vector", "VectorFEDomainLFIntegrator"), "c": ("vector", "VectorFEDomainLFCurlIntegrator"),
        "d": ("scalar", "VectorFEDomainLFDivIntegrator")}

    def __init__(self, model: Model, coefficients: Coefficients | None = None) -> None:
        """Lower the kernels of a loaded model's formulation to MFEM forms (not assembled yet). Collective.

        Args:
            model: The loaded model.
            coefficients: Its coefficients; default: made here.

        Raises:
            LoweringError: If a kernel has no MFEM integrator for its quantities.
        """
        etype = model.element_type
        #: The loaded model.
        self.model = model
        #: Its block layout.
        self.layout: BlockLayout = model._layout
        #: Its coefficients.
        self.coefficients = coefficients or Coefficients(model)
        #: The dimension of the mesh.
        self.dim = model.mesh.Dimension()
        #: The MFEM objects the forms refer to (PyMFEM does not keep them alive).
        self._kept: list[Any] = []
        #: form -> (test block, trial block) -> ParBilinearForm / ParMixedBilinearForm of the integrators whose
        #: coefficients do not change (assembled once).
        self.bilinear: dict[str, dict[tuple[int, int], Any]] = {f: {} for f in self.BILINEAR}
        #: The same for the dynamic integrators (the nonlinear laws: assembled again at every update).
        self.dynamic: dict[str, dict[tuple[int, int], Any]] = {f: {} for f in self.BILINEAR}
        #: F: test block -> ParLinearForm.
        self.linear: dict[int, Any] = {}
        #: form -> (test block, trial block) -> the quantity pairs of its integrators (("v", "v"): a vector mass).
        self.quantities: dict[str, dict[tuple[int, int], set[tuple[str, str]]]] = {}
        #: A tangent form the formulation does not define is its secant form: the same forms and matrices.
        self.alias = {f + "_t": f for f in ("K", "C", "M") if f + "_t" not in etype.forms()}
        #: form -> the coefficient values of its kernels (re-evaluated when the form is updated).
        self.values: dict[str, list[Value]] = {}
        #: The assembled static part of each bilinear form: (test, trial) -> HypreParMatrix.
        self._static_matrices: dict[str, dict[tuple[int, int], Any]] = {}
        #: The forms assembled since their last update.
        self._assembled: dict[str, bool] = {}
        #: The matrices of each bilinear form (static plus dynamic part) since its last update.
        self._matrices: dict[str, dict[tuple[int, int], Any]] = {}
        #: The circuit's stamps as block matrices, by form (made on first use; None: not yet).
        self._circuit_cache: dict[str, dict[tuple[int, int], Any]] | None = None
        #: The diagonal of structural zeros of each block (see :meth:`combined`).
        self._zeros: dict[int, Any] = {}
        for key, group in self._groups().items():
            self._add_integrators(key, group)

    @staticmethod
    def quantity_map(quantity: str, dim: int) -> np.ndarray:
        """The map P of a block's MFEM quantity to the 3D quantity of the terms.

        Args:
            quantity: "s", "g", "v", "c" or "d".
            dim: The dimension of the mesh.

        Returns:
            P, shape (3D size, MFEM size): the dim-sized gradient / vector value embedded in 3D, the 2D scalar curl
            along z.

        Raises:
            LoweringError: If the quantity is unknown.
        """
        if quantity in ("s", "d"):
            return np.ones((1, 1))
        if quantity in ("g", "v"):
            return np.eye(3)[:, :dim]
        if quantity == "c":
            return np.eye(3) if dim == 3 else np.array([[0.0], [0.0], [1.0]])
        raise LoweringError(f"unknown quantity {quantity!r}")

    # ---- assembly ----------------------------------------------------------------------------------------------

    def resolve(self, form: str) -> str:
        """The form a name stands for: a tangent form without kernels of its own is its secant form."""
        return self.alias.get(form, form)

    def update(self, forms: tuple[str, ...] | None = None) -> None:
        """Re-evaluate the coefficients of some forms (element loads, laws) and mark them for reassembly. Collective.

        Args:
            forms: The forms; default: all.
        """
        if forms is None:
            self.coefficients.update()
            names = set(self._assembled) | set(self._matrices)
        else:
            names = {self.resolve(f) for f in forms}
            self.coefficients.update([v for f in names for v in self.values.get(f, [])])
        for form in names:
            self._assembled.pop(form, None)
            self._matrices.pop(form, None)

    def has_mass(self, weights: dict[str, float], block: int) -> bool:
        """Whether some forms have a mass-type (value-value) integrator on a block's diagonal.

        Args:
            weights: The forms and their weights (those of zero weight are skipped).
            block: The block index.

        Returns:
            True if one of them has an s-s or v-v integrator on the block's diagonal.
        """
        return any(q[0] == q[1] and q[0] in ("s", "v")
                   for form, w in weights.items() if w
                   for q in self.quantities.get(self.resolve(form), {}).get((block, block), ()))

    def has(self, form: str) -> bool:
        """Whether a form has any kernel (or circuit stamp) on the model (the carried scalar DOFs: their carrier's)."""
        if form == "F":
            return bool(self.linear) or self.layout.circuit is not None
        form = self.resolve(form)
        return bool(self.bilinear[form]) or bool(self.dynamic[form]) or bool(self._circuit_matrices(form))

    def matrices(self, form: str) -> dict[tuple[int, int], Any]:
        """The matrices of a bilinear form, block pair by block pair. Collective.

        Args:
            form: The bilinear form.

        Returns:
            (test block, trial block) -> HypreParMatrix (not to be modified): the static part (assembled once) plus
            the dynamic part (assembled at every update).
        """
        form = self.resolve(form)
        self._assemble(form)
        if form not in self._matrices:
            mats = dict(self._static_matrices[form])
            for key, bf in self.dynamic[form].items():
                D = self._reduced(key, bf.ParallelAssemble())
                mats[key] = D if key not in mats else mfem.ParAdd(mats[key], D)
            for key, D in self._circuit_matrices(form).items():   # the circuit's stamps (constant)
                mats[key] = D if key not in mats else mfem.ParAdd(mats[key], D)
            for key, D in self._carried_matrices(mats).items():  # the carried scalar DOFs (cut currents)
                mats[key] = D if key not in mats else mfem.ParAdd(mats[key], D)
            self._matrices[form] = mats
        return self._matrices[form]

    def operator(self, form: str) -> Any:
        """A bilinear form as an MFEM BlockOperator on the layout's true DOFs (its blocks: :meth:`matrices`)."""
        mats = self.matrices(form)
        offsets = self.layout.mfem_offsets()
        self._kept.append(offsets)
        op = mfem.BlockOperator(offsets)
        for (i, j), A in mats.items():
            op.SetBlock(i, j, A)
        op._blocks = mats   # (the operator does not own its blocks)
        return op

    def apply(self, form: str, x: Any) -> Any:
        """A bilinear form times a block vector of true DOFs (zero when the form has no kernel). Collective."""
        y = self.layout.vector()
        if self.has(form):
            self.operator(form).Mult(x, y)
        return y

    def combined(self, weights: dict[str, float]) -> Any:
        """A weighted sum of bilinear forms as one new matrix. Collective.

        Summed block by block (hypre's general sparse add, ParAdd), then merged (HypreParMatrixFromBlocks). The blocks
        with inactive DOFs and the block rows / columns without kernel get a diagonal of structural zeros: MFEM's
        elimination sets the essential diagonals (they must exist) and sizes the merged matrix by its blocks; the
        forms' values are unchanged.

        Args:
            weights: form -> weight; zero weights skipped.

        Returns:
            The HypreParMatrix, keeping its blocks alive.
        """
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
        comm = self.model.comm
        for b in self.layout.blocks:
            if b.index not in rows or b.index not in cols or comm.allreduce(len(b.inactive_tdofs)):
                D = self._diagonal(b)
                key = (b.index, b.index)
                sums[key] = D if key not in sums else mfem.ParAdd(sums[key], D)
        blocks = mfem.HypreParMatrixArray2D(n, n)
        for i in range(n):
            for j in range(n):
                blocks[i, j] = sums.get((i, j))
        A = mfem.HypreParMatrixFromBlocks(blocks)
        A._blocks = sums
        return A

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
            t = lf.ParallelAssemble()
            if blk.prolongation is not None:   # scalar DOFs, a reduced field: P^T b
                y = mfem.Vector(blk.size)
                blk.prolongation.MultTranspose(t, y)
                t = y
            data[blk.offset:blk.offset + blk.size] = t.GetDataArray()
        for i, t in [*self.model._boundary_loads.vectors(), *self.model._point_loads.vectors()]:
            blk = self.layout.blocks[i]   # (the boundary fluxes, the point loads: the space's true DOFs)
            data[blk.offset:blk.offset + blk.size] += blk.restrict(t)
        for carrier, scalar, P in self.layout.carried_pairs():   # the carried scalar DOFs: P^T F of the carrier
            c, k = self.layout.blocks[carrier], self.layout.blocks[scalar]
            y = mfem.Vector(k.size)
            P.MultTranspose(mfem.Vector(np.ascontiguousarray(data[c.offset:c.offset + c.size])), y)
            data[k.offset:k.offset + k.size] += y.GetDataArray()
        circuit = self.layout.circuit
        if circuit is not None:   # the circuit's sources (their values now)
            blk = self.layout.block(circuit.NAME)
            if blk.size:
                data[blk.offset:blk.offset + blk.size] += circuit.rhs()
        return b

    def _carried_matrices(self, mats: dict[tuple[int, int], Any]) -> dict[tuple[int, int], Any]:
        """The blocks of the carried scalar DOFs from those of their carrier: x_carrier = x' + P y gives the scalar's
        rows P^T A, its columns A P, its diagonal P^T A P (one carried field per carrier). Collective.

        Args:
            mats: The block matrices of a form.

        Returns:
            The scalar DOFs' blocks to add.
        """
        out: dict[tuple[int, int], Any] = {}

        def add(key: tuple[int, int], D: Any) -> None:
            out[key] = D if key not in out else mfem.ParAdd(out[key], D)
        for carrier, scalar, P in self.layout.carried_pairs():
            Pt = P.Transpose()
            for (i, j), A in mats.items():
                if i == carrier:
                    add((scalar, j), mfem.ParMult(Pt, A, True))
                if j == carrier:
                    add((i, scalar), mfem.ParMult(A, P, True))
                if i == carrier and j == carrier:
                    add((scalar, scalar), mfem.ParMult(mfem.ParMult(Pt, A, True), P, True))
        return out

    def _circuit_matrices(self, form: str) -> dict[tuple[int, int], Any]:
        """The circuit's stamps of a form, by block pair (HypreParMatrix: the rows of the first rank), made once.
        Collective.

        Raises:
            ModelError: If a coil's material is not an instance of a scalar DOF field with a point load (its
                current), or of several.
        """
        circuit = self.layout.circuit
        if circuit is None:
            return {}
        if self._circuit_cache is None:
            self._circuit_cache = self._circuit_stamps(circuit)
        base = form[:-2] if form.endswith("_t") else form   # (linear: the tangent forms take the same stamps)
        return self._circuit_cache.get(base, {})

    def circuit_instance(self, material: int) -> tuple[str, int, int, str, str]:
        """How a circuit connects a coil (a material): its scalar DOF field (the one with a point load that has the
        material as an instance), the instance's index, the point load's sign, the form of the field's own diagonal
        kernel ("C" for a time-integrated unknown, else "K") and the point load's quantity ("current", "voltage").

        Raises:
            ModelError: If the material is an instance of no such field, or of several.
        """
        layout, etype = self.layout, self.model.element_type
        loads = {spec.field: spec for spec in etype.point_loads.values()
                 if spec.field in layout.fields and layout.fields[spec.field].scalar}
        found = [f for f in loads if material in layout.fields[f].instances]
        if len(found) != 1:
            raise ModelError(f"circuit: material {material} is an instance of {len(found)} scalar DOF fields with a "
                             f"point load ({sorted(loads)}): one is needed")
        name = found[0]
        diagonal = {k.form for k in etype.kernels
                    if k.trial is not None and k.test.field == name and k.trial.field == name}
        form = "C" if "C" in diagonal and "K" not in diagonal else "K"   # (time-integrated: the integral)
        spec = loads[name]
        return name, layout.fields[name].instances.index(material), spec.sign, form, spec.quantity

    def _circuit_stamps(self, circuit: Any) -> dict[str, dict[tuple[int, int], Any]]:
        """The circuit's stamps as block matrices, by form. Collective."""
        layout, comm = self.layout, self.model.comm
        out: dict[str, dict[tuple[int, int], Any]] = {}
        for (form, test, trial), entries in circuit.stamps(self.circuit_instance).items():
            bt, bu = layout.block(test), layout.block(trial)
            rows = np.array([e[0] for e in entries], dtype=np.int64)
            cols = np.array([e[1] for e in entries], dtype=np.int64)
            vals = np.array([e[2] for e in entries], dtype=float)
            if bt.size == 0:   # (the other ranks: no rows)
                rows, cols, vals = rows[:0], cols[:0], vals[:0]
            keys, inverse = np.unique(rows * max(bu.size, 1) + cols, return_inverse=True)   # (duplicates summed)
            vals = np.bincount(np.asarray(inverse).reshape(-1), weights=vals, minlength=len(keys))
            rows, cols = keys // max(bu.size, 1), keys % max(bu.size, 1)
            row_ptr = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=bt.size))]).astype(np.int32)
            A = MfemHelpers.hypre_csr(comm, row_ptr, cols, vals, bu.size)
            out.setdefault(form, {})[(bt.index, bu.index)] = A
        # (every rank makes the same matrices: the stamps are known everywhere, the rows on the first rank)
        return out

    def _reduced(self, key: tuple[int, int], A: Any) -> Any:
        """A block matrix on the layout's unknowns: P_t^T A P_u for the blocks with a prolongation (scalar DOFs, reduced
        fields), else A. Collective.

        Args:
            key: (test block, trial block).
            A: The assembled block (rows: the test space's true DOFs).

        Returns:
            The HypreParMatrix.
        """
        Pt, Pu = (self.layout.blocks[k].prolongation for k in key)
        if Pt is not None:
            Ptt = Pt.Transpose()
            A = mfem.ParMult(Ptt, A, True)
        if Pu is not None:
            A = mfem.ParMult(A, Pu, True)
        return A

    # ---- lowering ----------------------------------------------------------------------------------------------

    def _groups(self) -> dict[tuple, KernelGroup]:
        """The integrators to make, from every term active on the model.

        The regions of a term are split by whether its coefficient changes after the load there (a law): the static
        ones go into the forms assembled once.

        Returns:
            (form, test block, trial block, test quantity, trial quantity, dynamic) -> the kernels summed.
        """
        groups: dict[tuple, KernelGroup] = {}
        etype = self.model.element_type
        for form in self.BILINEAR + ("F",):
            if form in self.alias:
                continue
            for term in etype.form_terms(form):
                regions = tuple(r for r in self.model._regions if r.domain in term.domains)
                bt = self.layout.quantity_block(term.test)
                bu = self.layout.quantity_block(term.trial) if term.trial is not None else None
                if not regions or bt is None or (term.trial is not None and bu is None):
                    continue   # (a field without regions in this model)
                split: dict[bool, list[Region]] = {False: [], True: []}
                for r in regions:
                    split[term.trial is not None and self.coefficients.is_dynamic(etype, term.coeff, r)].append(r)
                for dynamic, subset in split.items():
                    if subset:
                        self._group(groups, etype, form, term, tuple(subset), bt, bu, dynamic)
        return groups

    def _group(self, groups: dict[tuple, KernelGroup], etype: _library.ElementType, form: str, term: _library.Term,
               regions: tuple[Region, ...], bt: Block, bu: Block | None, dynamic: bool) -> None:
        """Add a term on some regions to its group.

        Args:
            groups: The groups, extended.
            etype: The formulation.
            form: The term's form.
            term: The term.
            regions: Its regions (all static or all dynamic).
            bt: Its test block.
            bu: Its trial block (None: a right-hand side term).
            dynamic: Whether its coefficient changes after the load on these regions.

        Raises:
            LoweringError: If there is no integrator for its quantities.
        """
        value = self.coefficients.value(etype, term.coeff, regions)   # C: shared by the terms of its kernel
        if all(v is not value for v in self.values.setdefault(form, [])):
            self.values[form].append(value)
        attrs = {r.attribute for r in regions}
        qt = term.test.quantity
        Pt = self.quantity_map(qt, self.dim)
        Lt = self.coefficients.matrix(etype, term.lt) if term.lt is not None else None
        if term.trial is None:
            shape, name = self._LINEAR_INTEGRATORS[qt]
            group = groups.setdefault((form, bt.index, None, qt, None, False), KernelGroup(name))
            group.parts.append((value, self._linear_transform(Pt, term, Lt, shape)))
            group.regions |= attrs
            return
        Lu = self.coefficients.matrix(etype, term.lu) if term.lu is not None else None
        qu = term.trial.quantity
        if (qt, qu) not in self._BILINEAR_INTEGRATORS:
            raise LoweringError(f"{etype.name} {form}: no integrator for the quantities {qt} / {qu}")
        shape, same, mixed = self._BILINEAR_INTEGRATORS[(qt, qu)]
        name = same if bt.fes is bu.fes or mixed is None else mixed
        group = groups.setdefault((form, bt.index, bu.index, qt, qu, dynamic), KernelGroup(name))
        scalar_curl = (qt, qu) == ("c", "c") and self.dim == 2
        Pu = self.quantity_map(qu, self.dim)
        group.parts.append((value, self._bilinear_transform(Pt, Pu, term, Lt, Lu, shape, scalar_curl)))
        group.regions |= attrs

    def _add_integrators(self, key: tuple, group: KernelGroup) -> None:
        """Add the integrator of a group to its form, restricted to its regions, with the rule of the coefficients'
        quadrature on each element (Native.geometry_rule: the rule of its geometry). Nothing if the kernels cancel (or
        vanish). Collective.

        Args:
            key: (form, test block, trial block, test quantity, trial quantity, dynamic); trial block None: F.
            group: The kernels.
        """
        form, i, j, qt, qu, dynamic = key
        coeff = self.coefficients.mfem_sum(group.parts)
        if coeff is None:
            return
        blocks = self.layout.blocks
        if j is None:
            target = self.linear.get(i)
            if target is None:
                target = self.linear[i] = mfem.ParLinearForm(blocks[i].fes)
        else:
            self.quantities.setdefault(form, {}).setdefault((i, j), set()).add((qt, qu))
            store = self.dynamic if dynamic else self.bilinear
            target = store[form].get((i, j))
            if target is None:
                fi, fj = blocks[i].fes, blocks[j].fes
                target = mfem.ParBilinearForm(fi) if fi is fj else mfem.ParMixedBilinearForm(fj, fi)
                store[form][(i, j)] = target
        if group.integrator.startswith("T:"):
            integ = mfem.TransposeIntegrator(getattr(mfem, group.integrator[2:])(coeff))
        else:
            integ = getattr(mfem, group.integrator)(coeff)
        # the rule of each element's geometry: that of the coefficients' QuadratureSpace (one integrator for all)
        wrapped = Native.geometry_rule(integ, self.coefficients.quadrature.order)
        marker = self.model._marker(sorted(group.regions))
        target.AddDomainIntegrator(wrapped, marker)
        self._kept += [marker, integ, wrapped]

    def _assemble(self, form: str) -> None:
        """Assemble a form if needed: F, or the dynamic part of a bilinear form (its static part once). Collective."""
        form = self.resolve(form)
        if self._assembled.get(form):
            return
        with Native.assembling(self.model.comm):   # (an error of a checked coefficient: raised on every rank)
            if form == "F":
                for lf in self.linear.values():
                    lf.Assemble()
            else:
                if form not in self._static_matrices:
                    self._static_matrices[form] = {key: self._reduced(key, self._reassembled(bf).ParallelAssemble())
                                                   for key, bf in self.bilinear[form].items()}
                for bf in self.dynamic[form].values():
                    self._reassembled(bf)
                self._matrices.pop(form, None)
        self._assembled[form] = True

    def _diagonal(self, block: Block) -> Any:
        """The diagonal of a block as structural zeros, made once per block. Collective."""
        if block.index not in self._zeros:
            n = block.size
            comm = self.model.comm
            first = comm.scan(n) - n
            self._zeros[block.index] = MfemHelpers.hypre_csr(comm, np.arange(n + 1), first + np.arange(n),
                                                             np.zeros(n), n)
        return self._zeros[block.index]

    @staticmethod
    def _reassembled(bf: Any) -> Any:
        """A bilinear form (re)assembled, keeping its sparsity pattern.

        Update keeps the matrix of an unchanged space (its values zeroed): Assemble adds into its pattern, which must
        keep the entries that were zero - in the element matrices (Assemble(0)) and at the finalization
        (Finalize(0)); MFEM's defaults drop them, and a coefficient that changes (a law's anisotropic tangent after an
        isotropic start) then fills entries the pattern does not have.
        """
        bf.Update()
        bf.Assemble(0)
        bf.Finalize(0)
        return bf

    @staticmethod
    def _bilinear_transform(Pt: np.ndarray, Pu: np.ndarray, term: _library.Term, Lt: np.ndarray | None,
                            Lu: np.ndarray | None, shape: str, scalar_curl: bool) -> Callable[..., np.ndarray]:
        """The transform of a bilinear term's kernel coefficients to its integrator's coefficient.

        Args:
            Pt: The quantity map of the test quantity.
            Pu: The quantity map of the trial quantity.
            term: The term (its sizes nt, nu; a scalar coefficient times the identity).
            Lt: The test part's map: constant (2D) or per quadrature point (3D); None: the identity.
            Lu: The trial part's map, the same way.
            shape: The integrator's coefficient shape ("scalar", "test", "trial", "matrix", "matrix_t").
            scalar_curl: A 2D curl-curl term (a scalar coefficient).

        Returns:
            ``transform(C, idx=None)``: P_t^T L_t^T C L_u P_u on a batch of kernel coefficients C (nt x nu, or
            numbers), at the points ``idx`` when the maps are per point (the transform is then ``pointwise``; None:
            every point).
        """
        nt, nu = term.nt, term.nu

        def transform(C: np.ndarray, idx: np.ndarray | None = None) -> np.ndarray:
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

    @staticmethod
    def _linear_transform(Pt: np.ndarray, term: _library.Term, Lt: np.ndarray | None,
                          shape: str) -> Callable[..., np.ndarray]:
        """The transform of a right-hand side term's kernel coefficients to its integrator's coefficient.

        Args:
            Pt: The quantity map of the test quantity.
            term: The term (its size nt).
            Lt: The test part's map, constant or per point; None: the identity.
            shape: "scalar" or "vector".

        Returns:
            ``transform(C, idx=None)``: P_t^T L_t^T c on a batch of kernel coefficients c (nt values).
        """
        nt = term.nt

        def transform(C: np.ndarray, idx: np.ndarray | None = None) -> np.ndarray:
            c = C.reshape(C.shape[0], nt)
            if Lt is not None:
                c = c @ Lt if Lt.ndim == 2 else np.einsum("nai,na->ni", Lt if idx is None else Lt[idx], c)
            d = c @ Pt
            return d[:, 0] if shape == "scalar" else d

        transform.pointwise = Lt is not None and Lt.ndim == 3
        return transform
