"""The gradient kernel of a step matrix: the discrete gradients a curl-curl block leaves unconstrained, and the
right-hand sides made consistent with them (no gauge). Internal to pyTEC3D: made and kept by
``System.gradient_kernel``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from ._mfem import MfemHelpers, mfem

if TYPE_CHECKING:
    from .system import System


class GradientKernel:
    """The discrete gradients in the kernel of an (eliminated) step matrix A and the consistency of its right-hand
    sides with them.

    A curl-curl block without mass term somewhere (magnetostatics; the air of an eddy-current problem) is singular:
    the gradients G phi of the H1 functions phi living there (their edges free, no mass term on them) are in its
    kernel. Krylov solves of A x = b converge only when b is orthogonal to them, G^T b = 0 - not the case for a source
    that is not discretely solenoidal (cell-wise Js, a Biot-Savart field): CG diverges. No gauge: the right-hand side is
    made consistent, b -= M G_k L^-1 G_k^T b with L = G_k^T M G_k (M the unit mass of the edge space, G_k the
    gradients of the kernel; the L2 projection of the source off them - the gradient part of its Helmholtz
    decomposition, which induces no field).

    With a scalar potential on the conductors (A-V: V an H1 field of the same space as the gradients), the kernel has
    coupled vectors too: A + grad(psi), V - psi / dt leave sigma (dA/dt + grad V) and curl A unchanged - the gauge of
    A in the conductors, which a single fixed V does not remove. b must be orthogonal to the left kernel (of A^T;
    the A-V matrices are not symmetric): y_i = (G e_i, beta e_i), beta = -1 here. A source reaching the conductors'
    gradients (a coil one cell away) is inconsistent with them.

    Per edge (ND) field: G the discrete gradient H1 -> ND of the field's order (MFEM's GradientInterpolator), the
    kernel columns i found from A^T itself: ||A^T G e_i|| ~ 0 (no essential edge, no mass term, no coupling), or
    ||A^T G e_i + beta_i A^T S_V e_i|| ~ 0 with the best beta_i (a scalar H1 field V of the same space); L solved by
    CG + BoomerAMG. The correction acts on the rows of the edge field. Built once per step matrix; nothing when the
    matrix has no such kernel."""

    #: A discrete gradient is in the kernel of a matrix when ||A G e_i|| <= KERNEL_TOL ||D G e_i|| (D: |diag A|).
    KERNEL_TOL: ClassVar[float] = 1e-12
    #: A coupled kernel vector (G e_i, alpha e_i): ||A G e_i + alpha A S_V e_i|| <= COUPLED_TOL ||A G e_i|| (the two
    #: terms come from different forms, integrated by different rules: 1e-8 seen).
    COUPLED_TOL: ClassVar[float] = 1e-6

    def __init__(self, system: System, A: Any) -> None:
        """Find the gradient kernel of an eliminated step matrix. Collective.

        Args:
            system: The system (its layout and model).
            A: The eliminated step matrix.
        """
        #: Per edge field: (G_k^T, M G_k on the system's rows, the solver of L, the objects kept alive).
        self.parts: list[tuple[Any, ...]] = []
        #: The number of discrete gradients in the kernel, over all the ranks and edge fields.
        self.size = 0
        layout, model, comm = system.layout, system.model, system.comm
        n = A.Height()
        # the consistency of A x = b: b orthogonal to the kernel of A^T (the left kernel: the A-V matrices are not
        # symmetric, their V rows carry 1 / dt) - found on A^T
        A = A.Transpose()
        diag = mfem.Vector(n)
        A.GetDiag(diag)
        d2 = np.asarray(diag.GetDataArray()) ** 2
        first = comm.scan(n) - n
        D2 = MfemHelpers.hypre_csr(comm, np.arange(n + 1), first + np.arange(n), d2, n)
        for name, field in layout.fields.items():
            if field.fec != "ND":
                continue
            block = layout.field_blocks(name)[0]
            h1c = mfem.H1_FECollection(model.order, model.mesh.Dimension())
            h1 = mfem.ParFiniteElementSpace(model.mesh, h1c)
            grad = mfem.ParDiscreteLinearOperator(h1, block.fes)
            grad.AddDomainInterpolator(mfem.GradientInterpolator())
            grad.Assemble()
            grad.Finalize()
            G = grad.ParallelAssemble()                     # block true DOFs x H1 true DOFs
            S = MfemHelpers.injection(comm, n, block.offset, block.offset + block.size)
            Gf = mfem.ParMult(S, G)                         # system x H1
            AG = mfem.ParMult(A, Gf)
            norms, refs = mfem.Vector(), mfem.Vector()
            AtA = mfem.ParMult(AG.Transpose(), AG)
            AtA.GetDiag(norms)
            mfem.RAP(D2, Gf).GetDiag(refs)
            a, r = np.asarray(norms.GetDataArray()), np.asarray(refs.GetDataArray())
            kernel = (r > 0.0) & (a <= self.KERNEL_TOL ** 2 * r)
            coupled = self._coupled(system, A, AG, h1, kernel, a, comm, n)
            if coupled is not None:
                kernel = kernel | coupled[2]
            nk = int(kernel.sum())
            total = comm.allreduce(nk)
            if not total:
                continue
            self.size += total
            kfirst = comm.scan(nk) - nk
            columns = kfirst + np.arange(nk)
            Q = MfemHelpers.hypre_csr(comm, np.concatenate([[0], np.cumsum(kernel)]), columns, np.ones(nk), nk)
            GQ = mfem.ParMult(G, Q)                         # block x kernel
            Gk = mfem.ParMult(S, GQ)                        # system x kernel: the gradients
            keep = [Q]
            if coupled is not None:                         # + alpha e_i on the scalar potential's rows
                SV, alpha, mask = coupled
                values = np.where(mask[kernel], alpha[kernel], 0.0)
                rows = np.concatenate([[0], np.cumsum(kernel)])
                Qa = MfemHelpers.hypre_csr(comm, rows, columns, values, nk)
                Gk = mfem.ParAdd(Gk, mfem.ParMult(SV, Qa))
                keep += [Qa, SV]
            mass = mfem.ParBilinearForm(block.fes)
            mass.AddDomainIntegrator(mfem.VectorFEMassIntegrator())
            mass.Assemble()
            mass.Finalize()
            M = mass.ParallelAssemble()
            L = mfem.RAP(M, GQ)
            MG = mfem.ParMult(S, mfem.ParMult(M, GQ))       # system x kernel (the edge field's rows)
            GkT = Gk.Transpose()                            # kernel x system
            amg = mfem.HypreBoomerAMG(L)
            amg.SetPrintLevel(0)
            cg = mfem.CGSolver(comm)
            cg.SetPreconditioner(amg)
            cg.SetOperator(L)
            cg.SetRelTol(1e-14)
            cg.SetAbsTol(0.0)
            cg.SetMaxIter(1000)
            cg.SetPrintLevel(0)
            self.parts.append((GkT, MG, cg, (L, amg, M, mass, grad, h1, h1c, G, S, GQ, Gk, keep)))

    @classmethod
    def _coupled(cls, system: System, A: Any, AG: Any, h1: Any, plain: np.ndarray, uu: np.ndarray, comm: Any,
                 n: int) -> tuple[Any, np.ndarray, np.ndarray] | None:
        """The coupled kernel columns (G e_i, alpha_i e_i) with a scalar H1 field V of the gradients' space.

        Args:
            system: The system.
            A: The transposed step matrix.
            AG: A G.
            h1: The H1 space of the gradients.
            plain: The plain kernel columns (excluded).
            uu: ||A G e_i||^2.
            comm: The communicator.
            n: The local size of the system.

        Returns:
            (S_V, alpha, mask): V's injection, the best alpha_i and the coupled columns; None if there are none.
        """
        layout = system.layout
        for name, field in layout.fields.items():
            blocks = layout.field_blocks(name)
            if field.fec != "H1" or len(blocks) != 1 or blocks[0].fes.GetTrueVSize() != h1.GetTrueVSize():
                continue
            if blocks[0].fes.GetMaxElementOrder() != h1.GetMaxElementOrder():
                continue
            b = blocks[0]
            SV = MfemHelpers.injection(comm, n, b.offset, b.offset + b.size)   # system x V's unknowns
            if b.prolongation is not None:   # (a reduced V: its unknowns from the H1 true DOFs, P^T)
                SV = mfem.ParMult(SV, b.prolongation.Transpose(), True)
            AS = mfem.ParMult(A, SV)
            ww, uw = mfem.Vector(), mfem.Vector()
            mfem.ParMult(AS.Transpose(), AS).GetDiag(ww)
            mfem.ParMult(AG.Transpose(), AS).GetDiag(uw)
            w, c = np.asarray(ww.GetDataArray()).copy(), np.asarray(uw.GetDataArray()).copy()
            alpha = np.divide(-c, w, out=np.zeros_like(w), where=w > 0.0)
            residual = uu + 2.0 * alpha * c + alpha ** 2 * w
            mask = ~plain & (w > 0.0) & (uu > 0.0) & (residual <= cls.COUPLED_TOL ** 2 * uu)
            if comm.allreduce(int(mask.sum())):
                return SV, alpha, mask
        return None

    def clean(self, b: Any, ess_list: Any) -> None:
        """Make a right-hand side orthogonal to the kernel gradients, in place. Collective.

        Args:
            b: The eliminated right-hand side (its essential rows hold the fixed values: kept).
            ess_list: The essential DOFs, as an mfem.intArray.
        """
        if not self.parts:
            return
        ess = np.asarray(ess_list.GetDataArray()) if ess_list.Size() else np.zeros(0, dtype=np.int32)
        for GkT, MG, cg, _ in self.parts:
            y = mfem.Vector(GkT.Height())
            GkT.Mult(b, y)
            psi = mfem.Vector(GkT.Height())
            psi.Assign(0.0)
            cg.Mult(y, psi)
            c = mfem.Vector(b.Size())
            MG.Mult(psi, c)
            correction = np.asarray(c.GetDataArray())
            correction[ess] = 0.0
            b.GetDataArray()[:] -= correction

