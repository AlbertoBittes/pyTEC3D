"""The current direction of a stranded coil computed from its shape (pytec3d.materials.ComputedDirection): an
electrokinetic solve on the coil's elements, as Elmer's CoilSolver or GetDP compute the source of a winding. Internal to
pyTEC3D.

Unit conductivity in the coil, insulated on its surface (natural condition), H1 of order 1 on the loaded model:

* electrodes: ``u = 1`` on the entry faces, ``u = 0`` on the exit faces; the current density ``j = -grad u``;
* a cut (a closed coil): the potential jumps by 1 across the cut faces S. With zeta (H1) = 1 on the vertices of S, 0
  elsewhere, and chi = 1 on the coil's elements touching S on the side its normals point to (0 elsewhere), the
  current density is ``j = -(grad u + chi grad zeta)`` with u the solution of ``int grad v . (grad u + chi grad zeta)
  = 0`` (u fixed at one DOF): divergence free, circulating, crossing S along its normals (the source term of a cut, as
  the T-phi cut layers: _blocks.py).

The direction of each element is ``j`` at its centre, normalised: t (``directions``). A unit direction per element is
not discretely solenoidal, and the edge A formulations have no gauge: the coil's coupling column must be orthogonal to
the discrete gradients (``int T . grad v = 0`` for the H1 functions v of the coil), else the system is inconsistent
(a direction 1e-5 off is enough to stall GMRES). So the coil's T is t made solenoidal, ``T = t - grad psi`` with
``int grad psi . grad v = int t . grad v`` on the coil (psi = 0 on electrodes), integrated with the rules of the
forms (the same points: exact), evaluated at the quadrature points (``point_values``: the override of T on the coil's
regions, in global coordinates; Coefficients).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._mfem import MPI, MfemHelpers, mfem
from .errors import ModelError


class CoilDirection:
    """The computed direction of a coil."""

    def __init__(self, material: int, spec: Any) -> None:
        """
        Args:
            material: The coil's MATERIAL id.
            spec: Its pytec3d.materials.ComputedDirection.
        """
        self.material = int(material)
        self.spec = spec
        #: The directions of the local elements of a model, by id(model) (computed once).
        self._cache: dict[int, np.ndarray] = {}

    def point_values(self, model: Any, quadrature: Any) -> np.ndarray:
        """T at every quadrature point of the model (zero off the coil): the direction made solenoidal, global
        coordinates, shape (points, 3). Collective.
        """
        t = self.directions(model)
        mesh, spaces = model.mesh, model._spaces
        from ._native import Native
        fes = spaces.space("h1", 1)
        coil = model._attributes == self.material
        ltdof = spaces.ldof_to_ltdof(fes)
        in_coil = spaces.element_dofs(fes, coil)
        fixed = np.ones(fes.GetTrueVSize(), dtype=bool)
        fixed[ltdof[in_coil & (ltdof >= 0)]] = False
        if self.spec.cut is None:   # psi = 0 on the electrodes (the current enters and leaves there)
            for attribute in (self.spec.entry, self.spec.exit):
                fixed[self._essential(model, fes, attribute)] = True
        else:                       # psi defined up to a constant: fixed at one coil DOF
            self._fix_one(model, fixed)
        sigma, keep = self._indicator(model)
        tg = spaces.gridfunction(spaces.space("l2", 0, 3))
        tg.GetDataArray()[:] = np.ascontiguousarray(t).reshape(-1)
        tc = mfem.VectorGridFunctionCoefficient(tg)
        keep += [tg, tc]
        b = mfem.ParLinearForm(fes)
        b.AddDomainIntegrator(Native.geometry_rule(mfem.DomainLFGradIntegrator(tc), quadrature.order))
        b.Assemble()
        a = mfem.ParBilinearForm(fes)
        a.AddDomainIntegrator(Native.geometry_rule(mfem.DiffusionIntegrator(sigma), quadrature.order))
        a.Assemble()
        psi = self._solve_poisson(model, fes, a, b, fixed, np.zeros(fes.GetTrueVSize()))
        coeff = mfem.GradientGridFunctionCoefficient(psi)
        kept = [coeff]
        if quadrature.mixed:   # (MFEM's generic projection: its fast ones take one element geometry)
            marker = MfemHelpers.int_array(np.ones(int(mesh.attributes.Max()), dtype=np.int32))
            kept += [marker]
            coeff = mfem.VectorRestrictedCoefficient(coeff, marker)
        qf = mfem.QuadratureFunction(quadrature.space, 3)
        coeff.Project(qf)
        grad = np.asarray(qf.GetDataArray()).reshape(quadrature.size, 3)
        out = t[quadrature.element] - grad
        out[~coil[quadrature.element]] = 0.0
        del keep, kept
        return out

    def directions(self, model: Any) -> np.ndarray:
        """The unit current direction of each local element of the coil (zero elsewhere), shape (elements, 3).
        Collective.

        Raises:
            ModelError: If the model is not 3D, an attribute is missing or the direction vanishes in an element.
        """
        if id(model) not in self._cache:
            self._cache[id(model)] = self._solve(model)
        return self._cache[id(model)]

    # ---- internal --------------------------------------------------------------------------------------------------

    def _boundary_marker(self, model: Any, attributes: list[int]) -> Any:
        mesh = model.mesh
        n = mesh.bdr_attributes.Max() if mesh.bdr_attributes.Size() else 0
        n = model.comm.allreduce(int(n), op=MPI.MAX)
        present = np.isin(np.asarray(attributes), np.arange(1, n + 1))
        if not present.all():
            raise ModelError(f"MATERIAL {self.material}: computed direction: no boundary attribute "
                             f"{np.asarray(attributes)[~present].tolist()}")
        return MfemHelpers.attribute_marker(attributes, n)

    def _essential(self, model: Any, fes: Any, attribute: int) -> np.ndarray:
        """The true DOFs of a boundary attribute. Collective."""
        ess = mfem.intArray()
        fes.GetEssentialTrueDofs(self._boundary_marker(model, [attribute]), ess)
        return np.asarray(ess.GetDataArray(), dtype=np.int64) if ess.Size() else np.zeros(0, np.int64)

    def _fix_one(self, model: Any, fixed: np.ndarray) -> None:
        """Fix the first coil true DOF of the lowest rank holding one (a pure Neumann problem). Collective."""
        comm = model.comm
        free = np.nonzero(~fixed)[0]
        owner = comm.allreduce(comm.rank if len(free) else comm.size, op=MPI.MIN)
        if owner == comm.size:
            raise ModelError(f"MATERIAL {self.material}: no coil elements")
        if comm.rank == owner:
            fixed[free[0]] = True

    def _indicator(self, model: Any) -> tuple[Any, list[Any]]:
        """The unit conductivity of the coil (0 elsewhere), and the objects to keep alive."""
        mesh = model.mesh
        n = max(model._n_attributes, mesh.attributes.Max() if mesh.attributes.Size() else 0)
        values = np.zeros(n)
        values[self.material - 1] = 1.0
        vector = mfem.Vector(values)
        return mfem.PWConstCoefficient(vector), [vector]

    @staticmethod
    def _solve_poisson(model: Any, fes: Any, a: Any, b: Any, fixed: np.ndarray, values: np.ndarray) -> Any:
        """Solve a assembled diffusion problem, the fixed true DOFs at their values (PCG + BoomerAMG). Collective."""
        x = mfem.ParGridFunction(fes)
        x.Distribute(mfem.Vector(np.ascontiguousarray(values, dtype=float)))
        ess = MfemHelpers.int_array(np.nonzero(fixed)[0].astype(np.int32))
        A, X, B = mfem.HypreParMatrix(), mfem.Vector(), mfem.Vector()
        a.FormLinearSystem(ess, x, b, A, X, B)
        amg = mfem.HypreBoomerAMG(A)
        amg.SetPrintLevel(0)
        pcg = mfem.HyprePCG(A)
        pcg.SetTol(1e-13)
        pcg.SetMaxIter(5000)
        pcg.SetPrintLevel(0)
        pcg.SetPreconditioner(amg)
        pcg.Mult(B, X)
        a.RecoverFEMSolution(X, b, x)
        return x

    def _solve(self, model: Any) -> np.ndarray:
        """The unit direction of each local element (the electrokinetic solve)."""
        mesh, spaces, comm = model.mesh, model._spaces, model.comm
        if mesh.Dimension() != 3:
            raise ModelError(f"MATERIAL {self.material}: a computed coil direction is 3D only")
        fes = spaces.space("h1", 1)
        coil = model._attributes == self.material
        ltdof = spaces.ldof_to_ltdof(fes)
        in_coil = spaces.element_dofs(fes, coil)
        fixed = np.ones(fes.GetTrueVSize(), dtype=bool)               # (outside the coil: no equation, u = 0)
        fixed[ltdof[in_coil & (ltdof >= 0)]] = False
        u_true = np.zeros(fes.GetTrueVSize())
        sigma, keep = self._indicator(model)
        b = mfem.ParLinearForm(fes)
        chi_values = np.zeros(mesh.GetNE())
        zeta = None
        if self.spec.cut is None:
            for attribute, value in ((self.spec.entry, 1.0), (self.spec.exit, 0.0)):
                idx = self._essential(model, fes, attribute)
                fixed[idx] = True
                u_true[idx] = value
        else:
            zeta, chi_values = self._cut_source(model, fes, coil)
            chi = spaces.gridfunction(spaces.space("l2", 0))
            chi.GetDataArray()[:] = chi_values
            q = mfem.ScalarVectorProductCoefficient(mfem.GridFunctionCoefficient(chi),
                                                    mfem.GradientGridFunctionCoefficient(zeta))
            keep += [chi, q]
            b.AddDomainIntegrator(mfem.DomainLFGradIntegrator(q))
            self._fix_one(model, fixed)
        b.Assemble()
        if self.spec.cut is not None:
            b.GetDataArray()[:] *= -1.0
        a = mfem.ParBilinearForm(fes)
        a.AddDomainIntegrator(mfem.DiffusionIntegrator(sigma))
        a.Assemble()
        x = self._solve_poisson(model, fes, a, b, fixed, u_true)
        # j = -(grad u + chi grad zeta) at the element centres (L2 of order 0)
        l2 = spaces.space("l2", 0, 3)
        j = spaces.gridfunction(l2)
        j.ProjectCoefficient(mfem.GradientGridFunctionCoefficient(x))
        values = -np.asarray(j.GetDataArray()).reshape(-1, 3).copy()
        if zeta is not None:
            g = spaces.gridfunction(l2)
            g.ProjectCoefficient(mfem.GradientGridFunctionCoefficient(zeta))
            values -= chi_values[:, None] * np.asarray(g.GetDataArray()).reshape(-1, 3)
        del keep
        values[~coil] = 0.0
        norm = np.linalg.norm(values, axis=1)
        scale = comm.allreduce(float(norm[coil].max()) if coil.any() else 0.0, op=MPI.MAX)
        weak = coil & (norm <= 1e-8 * scale)
        if comm.allreduce(int(weak.sum())) or scale == 0.0:
            raise ModelError(f"MATERIAL {self.material}: the computed current direction vanishes in some elements "
                             f"(electrodes or cut not spanning the coil?)")
        values[coil] /= norm[coil, None]
        return values

    def _cut_source(self, model: Any, fes: Any, coil: np.ndarray) -> tuple[Any, np.ndarray]:
        """zeta (1 on the cut's vertices) and chi (1 on the coil's elements touching the cut on its normals' side)."""
        mesh, spaces, comm = model.mesh, model._spaces, model.comm
        ess = mfem.intArray()
        fes.GetEssentialTrueDofs(self._boundary_marker(model, [self.spec.cut]), ess)
        zeta_true = mfem.Vector(fes.GetTrueVSize())
        zeta_true.Assign(0.0)
        if ess.Size():
            zeta_true.GetDataArray()[np.asarray(ess.GetDataArray())] = 1.0
        zeta = spaces.gridfunction(fes)
        zeta.Distribute(zeta_true)
        # the cut's faces (centres, normals; MFEM's orientation of the boundary elements), on every rank
        battr = np.asarray(mesh.GetBdrAttributeArray(), dtype=np.int64).reshape(-1)
        vertices = np.asarray(mesh.GetVertexArray(), dtype=float).reshape(mesh.GetNV(), -1)
        centres, normals = [], []
        for i in np.nonzero(battr == self.spec.cut)[0]:       # (the cut's faces only: a surface)
            v = vertices[np.asarray(mesh.GetBdrElementVertices(int(i)))]
            n = np.cross(v[1] - v[0], v[2] - v[0]) if len(v) == 3 else np.cross(v[2] - v[0], v[3] - v[1])
            centres.append(v.mean(axis=0))
            normals.append(n / np.linalg.norm(n))
        parts = comm.allgather((np.asarray(centres).reshape(-1, 3), np.asarray(normals).reshape(-1, 3)))
        face_c = np.concatenate([c for c, _ in parts])
        face_n = np.concatenate([n for _, n in parts])
        if len(face_c) == 0:
            raise ModelError(f"MATERIAL {self.material}: computed direction: the cut attribute {self.spec.cut} has no "
                             f"faces")
        # the coil's elements touching the cut: zeta > 0 at their centre
        z = spaces.gridfunction(spaces.space("l2", 0))
        z.ProjectCoefficient(mfem.GridFunctionCoefficient(zeta))
        touching = coil & (np.asarray(z.GetDataArray()) > 1e-12)
        centres_e = spaces.element_centres()[touching]
        nearest = np.argmin(((centres_e[:, None, :] - face_c[None, :, :]) ** 2).sum(axis=2), axis=1)
        side = np.einsum("ni,ni->n", centres_e - face_c[nearest], face_n[nearest]) > 0.0
        chi = np.zeros(mesh.GetNE())
        chi[np.nonzero(touching)[0][side]] = 1.0
        return zeta, chi
