"""Essential conditions and DOF loads of one block of unknowns, in the block's space (MFEM's essential path).

A :class:`Constraint` holds the values (a grid function) and the mask (MFEM's local DOF marker) of the fixed / loaded
DOFs of a block: the boundary conditions (``Model.constraints``) and the DOF loads (``Model.loads``) of a loaded model.
The systems take their true DOFs by MFEM's own path (Synchronize, restriction BooleanMult, MarkerToList).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._mfem import MPI, mfem


class Constraint:
    """The essential conditions of one block, in its space @p fes (collection @p fec: H1, L2, ND, RT): ``values``
    (zero-copy view of the grid function ``gf``) on the fixed local DOFs, and ``fixed`` (zero-copy int view of
    ``marker``, MFEM's local DOF marker: nonzero = fixed). The solver fixes the true DOFs of the marker
    (``true_dofs``) to the ``true_values``."""

    def __init__(self, fes: Any, fec: str = "H1"):
        self.fes = fes
        self.fec = fec
        self.gf = mfem.ParGridFunction(fes)
        self.gf.Assign(0.0)
        self.marker = mfem.intArray(fes.GetVSize())
        self.marker.Assign(0)

    @property
    def values(self) -> np.ndarray:
        return self.gf.GetDataArray()

    @property
    def fixed(self) -> np.ndarray:
        return self.marker.GetDataArray()

    def synchronized(self) -> Any:
        """The marker made consistent over the ranks (a shared DOF fixed on one rank is fixed on all: Synchronize, a
        bitwise OR over the copies); a copy."""
        m = mfem.intArray(self.marker)
        self.fes.Synchronize(m)
        return m

    def true_dofs(self) -> np.ndarray:
        """The fixed true DOFs of this rank: MFEM's ldof marker to true DOF list (Synchronize, R.BooleanMult,
        MarkerToList - as ParFiniteElementSpace::GetEssentialTrueDofs)."""
        t = mfem.intArray(self.fes.GetTrueVSize())
        self.fes.GetRestrictionMatrix().BooleanMult(self.synchronized(), t)
        out = mfem.intArray()
        mfem.FiniteElementSpace.MarkerToList(t, out)
        return np.array(out.GetDataArray(), dtype=np.int32)

    def true_values(self) -> np.ndarray:
        """The fixed values on the true DOFs: the mean over the ranks that fixed each shared DOF (ParallelAssemble of
        the values and of the marker)."""
        fixed = self.fixed != 0
        num = mfem.ParGridFunction(self.fes)
        cnt = mfem.ParGridFunction(self.fes)
        num.GetDataArray()[:] = np.where(fixed, self.values, 0.0)
        cnt.GetDataArray()[:] = fixed
        a, c = num.ParallelAssemble(), cnt.ParallelAssemble()
        a, c = a.GetDataArray(), c.GetDataArray()
        return np.divide(a, c, out=np.zeros_like(a), where=c > 0)

    def free(self, ldofs: np.ndarray) -> None:
        self.fixed[ldofs] = 0
        self.values[ldofs] = 0.0

    def fix(self, ldofs: np.ndarray, values: Any) -> None:
        self.fixed[ldofs] = 1
        self.values[ldofs] = values

    def fix_boundary(self, attributes: Any, value: Any = 0.0) -> None:
        """Fixes the DOFs on the boundary elements of the given boundary attributes to @p value: a number or a function
        of the point coordinates (H1 / L2: a number; ND / RT: a vector, of which the tangential / normal trace is
        taken). MFEM's essential boundary DOFs (GetEssentialVDofs) and boundary projections (ProjectBdrCoefficient,
        ...Tangent, ...Normal)."""
        from ._mfem import attribute_marker
        mesh = self.fes.GetParMesh() if hasattr(self.fes, "GetParMesh") else self.fes.GetMesh()
        n = mesh.bdr_attributes.Max() if mesh.bdr_attributes.Size() else 0
        if hasattr(mesh, "GetComm") and hasattr(mesh.GetComm(), "allreduce"):
            n = mesh.GetComm().allreduce(n, op=MPI.MAX)
        marker = attribute_marker(np.atleast_1d(np.asarray(attributes, dtype=np.int64)), n)
        ess = mfem.intArray()
        self.fes.GetEssentialVDofs(marker, ess)
        ldofs = np.nonzero(np.asarray(ess.GetDataArray()) != 0)[0] if ess.Size() else np.zeros(0, dtype=np.int64)
        vector = self.fec in ("ND", "RT")
        dim = mesh.SpaceDimension()
        if callable(value):
            coeff = _VectorFunction(value, dim) if vector else _ScalarFunction(value)
        elif vector:
            constant = np.broadcast_to(np.asarray(value, float), (dim,)).copy()
            coeff = mfem.VectorConstantCoefficient(mfem.Vector(constant))
        else:
            coeff = mfem.ConstantCoefficient(float(value))
        gf = mfem.ParGridFunction(self.fes)
        gf.Assign(0.0)
        if self.fec == "ND":
            gf.ProjectBdrCoefficientTangent(coeff, marker)
        elif self.fec == "RT":
            gf.ProjectBdrCoefficientNormal(coeff, marker)
        else:
            gf.ProjectBdrCoefficient(coeff, marker)
        self.fix(ldofs, np.asarray(gf.GetDataArray())[ldofs])


class _ScalarFunction(mfem.PyCoefficient):
    """A number of the point coordinates (boundary values)."""

    def __init__(self, f: Any):
        super().__init__()
        self.f = f

    def EvalValue(self, x: Any) -> float:
        return float(self.f(np.asarray(x)))


class _VectorFunction(mfem.VectorPyCoefficient):
    """A vector of the point coordinates (boundary values)."""

    def __init__(self, f: Any, dim: int):
        super().__init__(dim)
        self.f = f
        self.dim = dim

    def EvalValue(self, x: Any) -> Any:
        return np.asarray(self.f(np.asarray(x)), dtype=float)[: self.dim]
