"""The system's block matrix (the mesh fields' HypreParMatrix blocks, the dense block of the scalars and the
circuit), its products and its Krylov solvers (internal to pytec3d.system)."""

from __future__ import annotations

from typing import Any

import numpy as np

from ._logging import Log
from ._mfem import MPI, mfem, owned
from .circuit import _CircuitBlock
from .selection import _positions

LOGGER = Log.get("pytec3d.system")


class _Blocks:
    """The systems' block matrix, its products and its solvers (a mixin of pytec3d.system.LinearSystem)."""

    def _matrix(self, weights: dict[str, float], kernel: list | None = None,
                dense: bool = True) -> tuple[Any, list[Any], np.ndarray]:
        """A weighted sum of the forms as one HypreParMatrix (hypre's ParAdd per block, MFEM's
        HypreParMatrixFromBlocks), with the circuit's entries; the scalars' rows and columns projected off the
        gradient kernel. Collective.

        Args:
            weights: Form -> weight (a tangent form ``K_t``: the circuit's ``K`` entries with its weight).
            kernel: The gradient kernel (:meth:`_kernel`) the rows and columns are projected off.
            dense: False: the mesh fields only.

        Returns:
            The matrix, its blocks on and below the diagonal (by block row and column: the mesh fields, then the
            dense block), the dense block (on every rank).
        """
        comm, fields = self.model.comm, self._fields
        index = {n: i for i, n in enumerate(fields)}
        nf, nd = len(fields), self._n_dense if dense else 0
        blocks: dict[tuple[int, int], Any] = {}

        def add(i: int, j: int, M: Any) -> None:
            blocks[i, j] = M if (i, j) not in blocks else owned(mfem.ParAdd(blocks[i, j], M))

        for i, n in enumerate(fields):   # (structural zeros on the diagonal: inactive DOFs, the elimination)
            lo, hi, _ = self._range(n)
            add(i, i, _hypre(hi - lo, np.arange(hi - lo + 1), lo + np.arange(hi - lo), np.zeros(hi - lo), (lo, hi)))
        for (form, test, trial), op in self.operators.items():
            w = weights.get(form, 0.0)
            if w and trial is not None and test in index and trial in index:
                M = mfem.HypreParMatrix(op)
                M *= w
                add(index[test], index[trial], M)
        if not dense:
            return _from_blocks(blocks, nf), {k: M for k, M in blocks.items() if k[0] >= k[1]}, np.zeros((0, 0))
        columns, rows, D = self._dense_parts(weights, kernel)
        if nd:
            mine = comm.rank == 0
            span = (0, nd) if mine else (nd, nd)
            k = nd if mine else 0
            blocks[nf, nf] = _hypre(k, np.arange(k + 1) * nd, np.tile(np.arange(nd), k), D.ravel()[:k * nd], span)
            for i, n in enumerate(fields):
                for vectors, transpose in ((columns[n], False), (rows[n], True)):
                    if not comm.allreduce(int(np.any(vectors))):
                        continue
                    M = _hypre_dense(vectors, span)
                    if transpose:
                        blocks[nf, i] = M.Transpose()
                        blocks[nf, i]._kept = M
                    else:
                        blocks[i, nf] = M
        A = _from_blocks(blocks, nf + (1 if nd else 0))
        return A, {k: M for k, M in blocks.items() if k[0] >= k[1]}, D

    def _dense_parts(self, weights: dict[str, float], kernel: list | None) -> tuple[dict, dict, np.ndarray]:
        """The dense columns and rows of a weighted sum of the forms (per mesh field: its true DOFs x the dense
        unknowns; projected off the gradient kernel) and its dense block (on every rank), with the circuit's entries.
        Collective."""
        fields, nd = self._fields, self._n_dense
        D = np.zeros((nd, nd))
        columns = {n: np.zeros((self.spaces[n].GetTrueVSize(), nd)) for n in fields}   # (rows: transposed)
        rows = {n: np.zeros((self.spaces[n].GetTrueVSize(), nd)) for n in fields}
        for (form, test, trial), op in self.operators.items():
            w = weights.get(form, 0.0)
            if not w or trial is None or (test in self.spaces and trial in self.spaces):
                continue
            for m, value in op.items():
                if test in self.spaces:
                    columns[test][:, self._dense[trial, m]] += w * value
                elif trial in self.spaces:
                    rows[trial][:, self._dense[test, m]] += w * value
                else:
                    D[self._dense[test, m], self._dense[trial, m]] += w * value
        for (form, test, trial), entries in self._stamps.items():
            w = weights.get(form, weights.get(form + "_t", 0.0))
            for r, c, value in entries:
                D[self._dense_index(test, r), self._dense_index(trial, c)] += w * value
        for vectors in (columns, rows) if kernel else ():   # (all the fields at once: a kernel vector (G e, alpha e)
            for j in range(nd):                               # couples two)
                v = sum(self._embed(n, vectors[n][:, j]) for n in fields)
                self._project(kernel, v, None)
                for n in fields:
                    vectors[n][:, j] = v[self._slice(n)]
        return columns, rows, D

    def _product(self, weights: dict[str, float], x: np.ndarray, dense: tuple | None = None,
                 kernel: list | None = None) -> np.ndarray:
        """y = A x for the weighted sum A of the forms (as :meth:`_matrix` makes it), from the operators, without
        making A: the mesh fields' blocks by their HypreParMatrix, the dense parts (``dense``: from
        :meth:`_dense_parts`, else made from ``kernel``) by NumPy. Collective."""
        comm, y = self.model.comm, np.zeros(self._offsets[-1])
        for (form, test, trial), op in self.operators.items():
            w = weights.get(form, 0.0)
            if w and trial is not None and test in self.spaces and trial in self.spaces:
                y[self._slice(test)] += w * _mult(op, x[self._slice(trial)])
        if self._n_dense:
            columns, rows, D = dense if dense is not None else self._dense_parts(weights, kernel)
            od = self._offsets[-2]
            xd = comm.bcast(x[od:].copy() if comm.rank == 0 else None, root=0)
            local = np.zeros(self._n_dense)
            for n in self._fields:
                y[self._slice(n)] += columns[n] @ xd
                local += rows[n].T @ x[self._slice(n)]
            yd = D @ xd + comm.allreduce(local)
            if comm.rank == 0:
                y[od:] += yd
        return y

    def _dense_index(self, name: Any, r: int) -> int:
        """The index in the dense block of a circuit's unknown or of an instance (by its index in its field)."""
        if name == _CircuitBlock.NAME:
            return len(self._dense) + r
        return self._dense[name, self.instances[name][r]]

    def _range(self, name: Any) -> tuple[int, int, int]:
        """A mesh field's true DOFs on this rank: first, end, global size."""
        fes = self.spaces[name]
        first = int(fes.GetMyTDofOffset())
        return first, first + fes.GetTrueVSize(), int(fes.GlobalTrueVSize())

    def _slice(self, name: Any) -> slice:
        i = self._fields.index(name)
        return slice(int(self._offsets[i]), int(self._offsets[i + 1]))

    def _embed(self, name: Any, values: np.ndarray) -> np.ndarray:
        """A mesh field's vector in the system's (zero elsewhere)."""
        out = np.zeros(self._offsets[-1])
        out[self._slice(name)] = values
        return out

    def _linear_solver(self, A: Any, blocks: dict[tuple[int, int], Any], D: np.ndarray, weights: dict[str, float],
                       ess: np.ndarray) -> Any:
        """The Krylov solver of an eliminated matrix: one field, no dense block - CG with hypre's AMS (edge) or
        BoomerAMG (H1); else FGMRES with MFEM's block lower-triangular preconditioner by field (each block eliminated
        as the matrix; the diagonal ones: AMS / BoomerAMG, the dense block inverted exactly).
        AMS: singular unless a mass term (C, M) covers the field's whole domain, else on its block with the diagonal
        scaled by 1 + 1e-4. Collective."""
        comm, kept = self.model.comm, []
        groups, singular_any, regularized = [], False, False
        for i, n in enumerate(self._fields):
            lo, hi = self._offsets[i], self._offsets[i + 1]
            B = mfem.HypreParMatrix(blocks[i, i])
            owned(B.EliminateRowsCols(mfem.intArray((ess[(ess >= lo) & (ess < hi)] - lo).tolist())))
            kept.append(B)
            if self.formulation.dof_fields[n].fec is mfem.ND_FECollection:
                # singular (hypre's Poisson correction skipped) unless a mass term covers the field's whole domain:
                # where it has none, AMS's G^T A G has zero rows (MFEM's joule miniapp: the same for its sigma = 0)
                massed = {a for i in self.formulation.integrators
                          if i.form in ("C", "M") and i.test == n and i.trial == n
                          and (weights.get(i.form, 0.0) or weights.get(i.form + "_t", 0.0))   # (Newton: the tangents)
                          for a in self._on(i.domains)}
                singular = not set(self._on(self.formulation.dof_fields[n].domains)) <= massed
                if not singular:   # (the diagonal scaled by 1 + 1e-4: robust on stiff laws - the power law's n = 100)
                    B = mfem.HypreParMatrix(B)
                    local = mfem.SparseMatrix()
                    B.GetDiag(local)   # (a view: the diagonal entries scaled in place)
                    r = np.repeat(np.arange(local.Height()), np.diff(np.asarray(local.GetIArray())))
                    np.asarray(local.GetDataArray())[np.asarray(local.GetJArray()) == r] *= 1.0 + 1e-4
                    kept += [B, local]
                elif self._regularize:   # (AMS broke down on it: on B + eps M, M the edge mass, eps 1e-3 of B's scale)
                    B = self._regularized(B, self.spaces[n], ess[(ess >= lo) & (ess < hi)] - lo)
                    kept.append(B)
                    singular, regularized = False, True
                singular_any |= singular
                active = np.ones(B.Height(), dtype=bool)
                active[self.inactive[n]] = False
                if comm.allreduce(int(not active.all())):   # (a field on part of the mesh: AMS on its own DOFs,
                    ams = self._ams(B, n, active, singular)      # P AMS P^T - zero on the others, eliminated)
                    ams.SetPrintLevel(0)
                    P = ams._kept[1]
                    Pt = P.Transpose()
                    p = mfem.TripleProductOperator(P, ams, Pt, False, False, False)
                    p._kept = (ams, P, Pt)
                else:
                    p = mfem.HypreAMS(B, self.spaces[n])
                    if singular:
                        p.SetSingularProblem()
            elif self.formulation.dof_fields[n].fec is mfem.RT_FECollection:   # (2D RT: a rotated ND)
                p = mfem.HypreADS(B, self.spaces[n]) if self.model.mesh.Dimension() == 3 else \
                    mfem.HypreAMS(B, self.spaces[n])
            else:
                p = mfem.HypreBoomerAMG(B)
                if self._vdim(n) > 1:   # (the components as a system: byVDIM)
                    p.SetSystemsOptions(self._vdim(n), False)
            if hasattr(p, "SetPrintLevel"):
                p.SetPrintLevel(0)
            LOGGER.debug("Preconditioner of %s: %s.", n.name, type(p).__name__)
            groups.append(p)
        if self._n_dense:
            fixed = ess[ess >= self._offsets[-2]] - self._offsets[-2]
            D = D.copy()
            D[fixed, :] = 0.0
            D[:, fixed] = 0.0
            D[fixed, fixed] = 1.0
            if comm.rank == 0:   # (MFEM's dense inverse of the first rank's block; none on the others)
                dm = mfem.DenseMatrix(np.ascontiguousarray(D))
                inverse = mfem.DenseMatrixInverse(dm)
                inverse._dm = dm
            else:
                inverse = mfem.IdentityOperator(0)
            groups.append(inverse)
        if len(groups) == 1:
            solver, prec = mfem.CGSolver(comm), groups[0]
            if not isinstance(prec, mfem.Solver):   # (an operator: as MFEM's one-block preconditioner)
                offsets = mfem.intArray([0, A.Height()])
                prec = mfem.BlockDiagonalPreconditioner(offsets)
                prec.SetDiagonalBlock(0, groups[0])
                kept += [offsets, groups[0]]
        else:
            offsets = mfem.intArray(self._offsets.tolist())
            prec = mfem.BlockLowerTriangularPreconditioner(offsets)
            for k, g in enumerate(groups):
                prec.SetDiagonalBlock(k, g)
            local = [ess[(ess >= lo) & (ess < hi)] - lo for lo, hi in zip(self._offsets[:-1], self._offsets[1:])]
            for (i, j), M in blocks.items():
                if i > j:   # (the couplings to the earlier blocks, eliminated as the matrix)
                    L = mfem.HypreParMatrix(M)
                    L.EliminateRows(mfem.intArray(local[i].tolist()))
                    owned(L.EliminateCols(mfem.intArray(local[j].tolist())))
                    kept.append(L)
                    prec.SetBlock(i, j, L)
            kept += [offsets, *groups]
            solver = mfem.FGMRESSolver(comm)
            solver.SetKDim(100)
        if regularized:   # (the operator first: MFEM's SetOperator sets the preconditioner's too - AMS on A again)
            solver.SetOperator(A)
            solver.SetPreconditioner(prec)
        else:
            solver.SetPreconditioner(prec)
            solver.SetOperator(A)
        solver.SetMaxIter(self.max_iter)
        solver.SetPrintLevel(-1)   # (convergence reported by _krylov)
        solver._prec, solver._kept, solver._singular, solver._op = prec, kept, singular_any, A
        return solver

    @staticmethod
    def _regularized(B: Any, fes: Any, ess: np.ndarray) -> Any:
        """B + eps M: M the edge mass of a space (its rows and columns ess eliminated, as B's), eps 1e-3 of their
        diagonals' ratio - for AMS, broken down on a singular B (also the source field T0's). Collective."""
        m = mfem.ParBilinearForm(fes)
        m.AddDomainIntegrator(mfem.VectorFEMassIntegrator())
        m.Assemble()
        m.Finalize()
        M = m.ParallelAssemble()
        owned(M.EliminateRowsCols(mfem.intArray(ess.tolist())))
        diagonals = [mfem.Vector() for _ in range(2)]
        B.GetDiag(diagonals[0])
        M.GetDiag(diagonals[1])
        sb, sm = (fes.GetComm().allreduce(float(np.asarray(d.GetDataArray()).sum())) for d in diagonals)
        return mfem.Add(1.0, B, 1e-3 * sb / sm, M)

    def _gradient(self, name: Any, order: int) -> tuple[Any, Any, Any]:
        """The discrete gradient from H1 of an order into an edge field's space: the assembled operator (local), the H1
        space and the HypreParMatrix; made once per field and order. Collective."""
        key = (name, order)
        if key not in self._gradients:
            mesh = self.model.mesh
            fec = mfem.H1_FECollection(order, mesh.Dimension())
            h1 = mfem.ParFiniteElementSpace(mesh, fec)
            h1._fec = fec
            grad = mfem.ParDiscreteLinearOperator(h1, self.spaces[name])
            grad.AddDomainInterpolator(mfem.GradientInterpolator())
            grad.Assemble()
            grad.Finalize()
            self._gradients[key] = (grad, h1, grad.ParallelAssemble())
        return self._gradients[key]

    def _ams(self, B: Any, n: Any, active: np.ndarray, singular: bool) -> Any:
        """hypre's AMS on the active true DOFs of an edge field (B restricted to them: P^T B P), from the discrete
        gradient on them and the vertices of their edges (P^T G Q) and those vertices' coordinates: the cost of a
        field on the conductors, not of the whole mesh. Collective."""
        comm, mesh, fes = self.model.comm, self.model.mesh, self.spaces[n]
        grad, h1, G = self._gradient(n, 1)
        # the vertices of the active edges: |G|^T 1_active on the local DOFs, summed on the owners
        edges, ends, touched = mfem.Vector(fes.GetVSize()), mfem.Vector(h1.GetVSize()), mfem.Vector(h1.GetTrueVSize())
        fes.Dof_TrueDof_Matrix().AbsMult(mfem.Vector(active.astype(float)), edges)
        local = mfem.SparseMatrix(grad.SpMat())
        np.abs(np.asarray(local.GetDataArray()), out=np.asarray(local.GetDataArray()))
        local.MultTranspose(edges, ends)
        h1.GetProlongationMatrix().MultTranspose(ends, touched)
        vertices = np.asarray(touched.GetDataArray()) > 0.0
        P, Q = (_selection(mask, comm) for mask in (active, vertices))
        A_sub, G_sub = mfem.RAP(B, P), mfem.RAP(P, G, Q)
        coordinates = mfem.ParGridFunction(h1)
        xyz = _positions(mesh, "vertices")
        parts = []
        for d in range(mesh.SpaceDimension()):
            coordinates.Assign(np.ascontiguousarray(xyz[:, d]))
            c = mfem.HypreParVector(Q)   # (Q's domain: the vertices kept)
            c.GetDataArray()[:] = np.asarray(coordinates.ParallelProject().GetDataArray())[vertices]
            parts.append(c)
        ams = mfem.HypreAMS(A_sub, G_sub, *parts)
        for taken in (G_sub, *parts):   # (AMS owns them)
            taken.thisown = False
        if singular:
            ams.SetSingularProblem()
        ams._kept = (A_sub, P, Q)
        return ams


def _hypre(rows: int, indptr: Any, indices: Any, data: Any, span: tuple[int, int]) -> Any:
    """A HypreParMatrix from this rank's rows (CSR, global column indices) and its range of the columns
    (PyMFEM's ToHypreParCSR; the global sizes from the ranks' rows and ranges). Collective."""
    from mfem.common.parcsr_extra import ToHypreParCSR
    from scipy.sparse import csr_matrix
    columns = MPI.COMM_WORLD.allreduce(span[1] - span[0])
    m = csr_matrix((np.asarray(data, dtype=float), np.asarray(indices, dtype=np.int64), np.asarray(indptr)),
                   shape=(rows, columns))
    dtype = "int64" if mfem.sizeof_HYPRE_Int() == 8 else "int32"
    return ToHypreParCSR(m, col_starts=np.array(span, dtype=dtype), assert_non_square_no_col_starts=False)


def _hypre_dense(values: np.ndarray, span: tuple[int, int]) -> Any:
    """A HypreParMatrix of this rank's rows, a few dense columns (their range: span; zeros dropped). Collective."""
    rows, cols = np.nonzero(values)
    indptr = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=len(values)))])
    return _hypre(len(values), indptr, cols, values[rows, cols], span)


def _selection(mask: np.ndarray, comm: Any) -> Any:
    """The injection P (local rows: the mask's entries; columns: the selected ones, numbered over the ranks) of a
    selection of true DOFs: P^T x picks them. Collective."""
    k = int(mask.sum())
    first = comm.scan(k) - k
    indptr = np.concatenate([[0], np.cumsum(mask)]).astype(np.int64)
    return _hypre(len(mask), indptr, first + np.arange(k), np.ones(k), (first, first + k))


def _injection(n: int, lo: int, hi: int, span: tuple[int, int]) -> Any:
    """The injection of a field's true DOFs (their columns: span) in the rows lo..hi of a system of n local rows."""
    indptr = np.concatenate([np.zeros(lo + 1, dtype=np.int64), np.arange(1, hi - lo + 1), np.full(n - hi, hi - lo)])
    return _hypre(n, indptr, span[0] + np.arange(hi - lo), np.ones(hi - lo), span)


def _from_blocks(blocks: dict[tuple[int, int], Any], n: int) -> Any:
    """One HypreParMatrix of n x n blocks (MFEM's HypreParMatrixFromBlocks: a copy; None: zero)."""
    array = mfem.HypreParMatrixArray2D(n, n)
    for i in range(n):
        for j in range(n):
            array[i, j] = blocks.get((i, j))
    return owned(mfem.HypreParMatrixFromBlocks(array))


def _mult(A: Any, x: np.ndarray) -> np.ndarray:
    """A x, NumPy in and out."""
    y = mfem.Vector(A.Height())
    A.Mult(mfem.Vector(x), y)
    return np.asarray(y.GetDataArray()).copy()
