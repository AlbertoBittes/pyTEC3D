"""The gradient kernel of the step matrix and the projection of the right-hand sides off it (internal to
pytec3d.system)."""

from __future__ import annotations

from typing import Any

import numpy as np

from ._blocks import _hypre, _injection
from ._mfem import MPI, mfem, owned


class _Kernel:
    """The systems' gradient kernel and the projection off it (a mixin of pytec3d.system.LinearSystem)."""

    def _kernel(self, weights: dict[str, float], ess: np.ndarray, each: tuple = ()) -> list[tuple[Any, ...]]:
        """The discrete gradients in the left kernel of the eliminated step matrix (mesh fields), per edge field: the
        ones a curl-curl block without mass term leaves free (||A^T G e_i|| <= 1e-12 ||D G e_i||, D = |diag A|) and,
        with an H1 field V of the same space (A-V), the coupled vectors (G e_i, beta e_i) (<= 1e-6: the forms'
        different rules). ``each``: weights of other matrices that must leave the vectors free too (the time-harmonic
        real form: K' and C apart - T-phi's (G e_i, c e_i), c the weight of C, is not a kernel of either). A potential
        fixed at one vertex (a vertex constraint: a gauge) counts as free: with it eliminated, the gradient of 1 on its
        whole conductor is a kernel vector that no vertex shows, and the projection off the others would load it.
        Kept per (forms, essential DOFs). Collective.

        Returns:
            Per edge field (G_k^T, M G_k, the solver of L = G_k^T M G_k, kept objects): what :meth:`_project` uses.
        """
        comm = self.model.comm
        edges = [n for n in self._fields if self.formulation.dof_fields[n].fec is mfem.ND_FECollection]
        if not edges:
            return []
        pins = [self._offsets[self._fields.index(c.field)] + c.dofs for c in self.vertex_constraints
                if c.field in self._fields and comm.allreduce(len(c.dofs)) == 1]
        fixed = [self._offsets[self._fields.index(c.field)] + c.dofs for c in self.boundary_conditions
                 if c.field in self._fields]
        none = np.zeros(0, dtype=np.int64)
        ess = np.setdiff1d(ess, np.setdiff1d(np.concatenate([none, *pins]), np.concatenate([none, *fixed])))
        key = repr([sorted(f for f, w in v.items() if w) for v in (weights, *each)]).encode() + ess.tobytes()
        if comm.allreduce(int(key in self._kernels), op=MPI.MIN):
            return self._kernels[key]
        A = self._matrix(weights, dense=False)[0]
        n = A.Height()
        mesh_ess = ess[ess < n]
        owned(A.EliminateRowsCols(mfem.intArray(mesh_ess.tolist())))
        A = A.Transpose()
        diag = mfem.Vector(n)
        A.GetDiag(diag)
        first = comm.scan(n) - n
        span = (first, first + n)
        D2 = _hypre(n, np.arange(n + 1), first + np.arange(n), np.asarray(diag.GetDataArray()) ** 2, span)
        others = []
        for w in each:
            B = self._matrix(w, dense=False)[0]
            owned(B.EliminateRowsCols(mfem.intArray(mesh_ess.tolist())))
            others.append(B.Transpose())
        parts = []
        for name in edges:
            i = self._fields.index(name)
            fes, (lo, hi, _) = self.spaces[name], self._range(name)
            _, h1, G = self._gradient(name, self.order)
            S = _injection(n, self._offsets[i], self._offsets[i + 1], (lo, hi))
            Gf = mfem.ParMult(S, G)
            AG = mfem.ParMult(A, Gf)
            uu, refs = mfem.Vector(), mfem.Vector()
            mfem.ParMult(AG.Transpose(), AG).GetDiag(uu)
            mfem.RAP(D2, Gf).GetDiag(refs)
            uu, r = np.asarray(uu.GetDataArray()).copy(), np.asarray(refs.GetDataArray())
            kernel = (r > 0.0) & (uu <= 1e-24 * r)
            coupled = None
            for v_name in self._fields:   # (A-V: V an H1 field of the gradients' space)
                vf = self.spaces[v_name]
                if (self.formulation.dof_fields[v_name].fec is not mfem.H1_FECollection or vf.GetVDim() != 1
                        or vf.GetTrueVSize() != h1.GetTrueVSize()):
                    continue
                j = self._fields.index(v_name)
                SV = _injection(n, self._offsets[j], self._offsets[j + 1], self._range(v_name)[:2])
                AS = mfem.ParMult(A, SV)
                ww, uw = mfem.Vector(), mfem.Vector()
                mfem.ParMult(AS.Transpose(), AS).GetDiag(ww)
                mfem.ParMult(AG.Transpose(), AS).GetDiag(uw)
                w, c = np.asarray(ww.GetDataArray()).copy(), np.asarray(uw.GetDataArray()).copy()
                alpha = np.divide(-c, w, out=np.zeros_like(w), where=w > 0.0)
                mask = ~kernel & (w > 0.0) & (uu > 0.0) & (uu + 2.0 * alpha * c + alpha ** 2 * w <= 1e-12 * uu)
                if comm.allreduce(int(mask.sum())):
                    coupled = (SV, alpha, mask)
                    kernel = kernel | mask
                break
            for B in others:   # (free in each other matrix too)
                BG = mfem.ParMult(B, Gf)
                bb = mfem.Vector()
                mfem.ParMult(BG.Transpose(), BG).GetDiag(bb)
                bb = np.asarray(bb.GetDataArray()).copy()
                if coupled is not None:
                    SV, alpha, mask = coupled
                    BS = mfem.ParMult(B, SV)
                    sw, sc = mfem.Vector(), mfem.Vector()
                    mfem.ParMult(BS.Transpose(), BS).GetDiag(sw)
                    mfem.ParMult(BG.Transpose(), BS).GetDiag(sc)
                    bb = np.where(mask, bb + 2.0 * alpha * np.asarray(sc.GetDataArray())
                                  + alpha ** 2 * np.asarray(sw.GetDataArray()), bb)
                kernel &= bb <= 1e-12 * r
                if coupled is not None:
                    coupled = (coupled[0], coupled[1], coupled[2] & kernel)
            if comm.allreduce(int(kernel.sum())) == h1.GlobalTrueVSize() and comm.rank == 0 and kernel.any():
                kernel[np.argmax(kernel)] = False   # (every gradient: one left out, the same span - L not singular)
            nk = int(kernel.sum())
            if not comm.allreduce(nk):
                continue
            kfirst = comm.scan(nk) - nk
            indptr = np.concatenate([[0], np.cumsum(kernel)])
            Q = _hypre(len(kernel), indptr, kfirst + np.arange(nk), np.ones(nk), (kfirst, kfirst + nk))
            GQ = mfem.ParMult(G, Q)
            Gk = mfem.ParMult(S, GQ)
            if coupled is not None:
                SV, alpha, mask = coupled
                Qa = _hypre(len(kernel), indptr, kfirst + np.arange(nk), np.where(mask, alpha, 0.0)[kernel],
                            (kfirst, kfirst + nk))
                Gk = owned(mfem.ParAdd(Gk, mfem.ParMult(SV, Qa)))
            if name not in self._edge_mass:
                mass = mfem.ParBilinearForm(fes)
                mass.AddDomainIntegrator(mfem.VectorFEMassIntegrator())
                mass.Assemble()
                mass.Finalize()
                self._edge_mass[name] = mass.ParallelAssemble()
            M = self._edge_mass[name]
            L = mfem.RAP(M, GQ)
            MG = mfem.ParMult(S, mfem.ParMult(M, GQ))
            amg = mfem.HypreBoomerAMG(L)
            amg.SetPrintLevel(0)
            cg = mfem.CGSolver(comm)
            cg.SetPreconditioner(amg)
            cg.SetOperator(L)
            cg.SetRelTol(1e-14)
            cg.SetAbsTol(0.0)
            cg.SetMaxIter(1000)
            cg.SetPrintLevel(-1)   # (a consistent source: below round-off at once)
            parts.append((Gk.Transpose(), MG, cg, (L, amg)))   # (the products are copies: the rest released)
        if len(self._kernels) >= 4:   # (boundary conditions changing from step to step: the oldest dropped)
            self._kernels.pop(next(iter(self._kernels)))
        self._kernels[key] = parts
        return parts

    def _project(self, kernel: list, b: np.ndarray, ess: np.ndarray | None) -> np.ndarray:
        """b -= M G_k L^-1 G_k^T b on the mesh fields' rows (not on the essential rows), in place: b orthogonal to the
        gradient kernel (the M-orthogonal projection off it: no gauge). Collective."""
        n = int(self._offsets[len(self._fields)])
        for GkT, MG, cg, _ in kernel:
            y, psi, c = mfem.Vector(GkT.Height()), mfem.Vector(GkT.Height()), mfem.Vector(n)
            GkT.Mult(mfem.Vector(b[:n]), y)
            psi.Assign(0.0)
            cg.Mult(y, psi)
            MG.Mult(psi, c)
            correction = np.asarray(c.GetDataArray())
            if ess is not None:
                correction[ess[ess < n]] = 0.0
            b[:n] -= correction
        return b
