"""Derived fields (B, H, E, Jt, ...) as MFEM coefficients, from the nodal / element kernels of the element library.

A field of an element type is a sum of kernels ``coeff * operand`` (a kernel without operand is its coefficient,
e.g. Jt = Js) over the domains where each applies. Here it is an MFEM (vector) coefficient built from the solution
grid functions - no projection, no element loop:

* operands: value (``VectorGridFunctionCoefficient`` / ``GridFunctionCoefficient``), ``curl`` (Curl...), ``grad``
  (Gradient...), ``dt()`` the same on the time derivative (the velocity grid functions of the system); a scalar
  unknown (VOLT) is its carrier grid function (z s: s on its group);
* coefficients: piecewise by region (coefficients.py), so a kernel restricted to some domains is zero elsewhere;
* 2D: the curl of an out-of-plane A is R grad A (+ A / r e_r... axisymmetric: (-dA/dz, dA/dr + A/r)), in-plane fields
  have 2 components, out-of-plane ones (E, Jt of AVA2D) are scalars (their z component).

They feed the nonlinear laws (their inputs at the quadrature points) and the outputs (projected on L2 spaces, or
evaluated directly by MFEM).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import library
from ._mfem import mfem
from .model import ModelError, Region


class FieldCoefficients:
    """Builds the coefficients of the derived fields of a DofSystem (kept alive here)."""

    def __init__(self, system):
        self.system = system
        self.keep: list[Any] = []
        self.dim = system.dim
        self._velocity: dict[str, Any] = {}

    def _k(self, *objects: Any) -> Any:
        self.keep.extend(objects)
        return objects[0]

    # ---- grid functions of the solution and its rate -----------------------------------------------------------

    def velocity(self, name: str) -> Any:
        """The grid function of du/dt of a field (updated by refresh())."""
        if name not in self._velocity:
            gf = mfem.ParGridFunction(self.system.fields[name].fes)
            gf.SetFromTrueDofs(self.system.v[name])
            self._velocity[name] = gf
        return self._velocity[name]

    def set_velocity(self, name: str, values: np.ndarray) -> None:
        """Sets the rate grid function of a field (true DOFs) - the iterate of a Newton step."""
        self.velocity(name).SetFromTrueDofs(mfem.Vector(np.ascontiguousarray(values, dtype=float)))

    def refresh(self) -> None:
        """Copies the current rates into their grid functions (the solution grid functions are the system's)."""
        for name, gf in self._velocity.items():
            gf.SetFromTrueDofs(self.system.v[name])

    # ---- operands --------------------------------------------------------------------------------------------

    def operand(self, op: library.Operand) -> tuple[Any, int]:
        """The MFEM coefficient of an operand: (coefficient, rank 0 | 1); built once (it reads the grid functions in
        place)."""
        cache = self.__dict__.setdefault("_operands", {})
        if op not in cache:
            cache[op] = self._operand(op)
        return cache[op]

    def _operand(self, op: library.Operand) -> tuple[Any, int]:
        f = self.system.fields[op.field]
        if op.dt > 1:
            raise ModelError(f"operand {op}: second time derivatives are not supported in derived fields")
        gf = self.velocity(op.field) if op.dt else self.system.solution[op.field]
        kind, axi = f.kind, self.system.dim == 2 and any(r.axisymmetric for r in f.regions)
        if kind == "vh1" and self.system.rotation_axis is not None:
            # cylindrical components: u = Q u~, from u~ and the gradients of its components (views on the scalar space)
            from . import vector_h1 as vh1
            ns = f.sfes.GetVSize()
            views = [self._k(mfem.ParGridFunction(f.sfes, gf, j * ns)) for j in range(f.ncomp)]
            grads = [self._k(mfem.GradientGridFunctionCoefficient(v)) for v in views]
            value = self._k(mfem.VectorGridFunctionCoefficient(gf))
            return vh1.frame_operand(op.operator, value, grads, *self.system.rotation_axis, self.keep)
        if kind == "vh1":
            if op.operator == "value":
                return self._k(mfem.VectorGridFunctionCoefficient(gf)), 1
            if op.operator == "curl" and self.dim == 3:
                return self._k(mfem.CurlGridFunctionCoefficient(gf)), 1
            if op.operator == "div":
                return self._k(mfem.DivergenceGridFunctionCoefficient(gf)), 0
        if op.operator == "value":
            if kind == "nd":
                return self._k(mfem.VectorGridFunctionCoefficient(gf)), 1
            return self._k(mfem.GridFunctionCoefficient(gf)), 0
        if op.operator == "curl":
            if kind == "nd":
                if self.dim == 3:
                    return self._k(mfem.CurlGridFunctionCoefficient(gf)), 1
                return self._k(mfem.CurlGridFunctionCoefficient(gf)), 0   # 2D: the scalar curl (z)
            if kind == "oop":
                # curl(u e_z) = s R grad u (+ (0, u / r) axisymmetric), R grad u = (du/dy, -du/dx), s = -1 axisymmetric
                g = self._k(mfem.GradientGridFunctionCoefficient(gf))
                s = -1.0 if axi else 1.0
                R = self._k(mfem.DenseMatrix(np.array([[0.0, s], [-s, 0.0]])))
                Rc = self._k(mfem.MatrixConstantCoefficient(R))
                c = self._k(mfem.MatrixVectorProductCoefficient(Rc, g))
                if axi:
                    r_inv = self.system.coefficients.radius_power(-1)
                    u_r = self._k(mfem.ProductCoefficient(self._k(mfem.GridFunctionCoefficient(gf)), r_inv))
                    e1 = self._k(mfem.VectorConstantCoefficient(self._k(mfem.Vector([0.0, 1.0]))))
                    c = self._k(mfem.VectorSumCoefficient(c, self._k(mfem.ScalarVectorProductCoefficient(u_r, e1))))
                return c, 1
        if op.operator == "grad":
            if kind == "h1":
                return self._k(mfem.GradientGridFunctionCoefficient(gf)), 1
            if kind == "oop":
                # the out-of-plane gradient of a 2D potential: -u / L e_z (a scalar here: its z component; the 1 / L
                # with the coefficient, _kernel)
                return self._k(mfem.ProductCoefficient(-1.0, self._k(mfem.GridFunctionCoefficient(gf)))), 0
        raise ModelError(f"operand {op}: no MFEM coefficient for {op.operator} of a {kind} field")

    # ---- fields ----------------------------------------------------------------------------------------------

    def terms(self, name: str, region: Region) -> list[library.Term]:
        """The kernels of the derived field @p name in a region: its element kernels if the element type has an
        element field of that name, else its nodal kernels."""
        etype = region.element_type
        kind = "element" if ("element", name) in etype.fields else "nodal"
        if (kind, name) not in etype.fields:
            raise ModelError(f"{etype.name} has no field {name}")
        fdef = etype.fields[(kind, name)]
        if region.domain not in fdef.domains:
            return []
        return [t for t in etype.terms if t.group == f"{kind}:{name}" and region.domain in t.domains]

    def coefficient(self, name: str, regions: list[Region] | None = None) -> tuple[Any, int]:
        """The field @p name over @p regions (all by default; zero where it does not exist): (coefficient, rank).
        Built once per (field, regions): it reads the solution / rate grid functions and the load arrays in place."""
        system = self.system
        regions = system.model.regions if regions is None else regions
        key = (name, tuple(r.attribute for r in regions))
        cache = self.__dict__.setdefault("_coefficients", {})
        if key not in cache:
            cache[key] = self._build(name, regions)
        return cache[key]

    def _build(self, name: str, regions: list[Region]) -> tuple[Any, int]:
        groups: dict[tuple, list[Region]] = {}
        for r in regions:
            for t in self.terms(name, r):
                groups.setdefault((t.trial, t.coefficient, t.sign), []).append(r)
        # 2D: a field with only its z component (E, Jt of AVA2D) is a scalar
        oop = self.dim == 2 and any(self._definition(name, r).components == (2,) for r in regions
                                    if self._definition(name, r) is not None)
        parts: list[tuple[Any, int]] = []
        for (trial, cname, sign), regs in groups.items():
            parts.append(self._kernel(trial, cname, sign, regs, oop))
        if not parts:
            raise ModelError(f"the field {name} exists in none of the regions")
        rank = max(p[1] for p in parts)
        total = None
        for c, rk in parts:
            if rk != rank:
                raise ModelError(f"the kernels of {name} mix scalars and vectors")
            total = c if total is None else self._k(
                mfem.SumCoefficient(total, c) if rank == 0 else mfem.VectorSumCoefficient(total, c))
        return total, rank

    def _definition(self, name: str, region: Region):
        etype = region.element_type
        return etype.fields.get(("element", name)) or etype.fields.get(("nodal", name))

    def _kernel(self, trial: library.Operand | None, cname: str | None, sign: float, regions: list[Region],
                oop: bool = False) -> tuple[Any, int]:
        from .system import _zz
        coeffs = self.system.coefficients
        dim = self.dim
        if trial is None:
            c, rank = coeffs.build(cname, sign, regions, dim, _zz if oop else None)
            return (c, rank) if rank <= 1 else self._fail(cname)
        op, op_rank = self.operand(trial)
        if dim == 2 and self.system.fields[trial.field].kind == "oop" and trial.operator in ("value", "grad"):
            # an out-of-plane value: the z component of the coefficient times the scalar; the out-of-plane gradient
            # -u / L e_z: also divided by the out-of-plane length L (2 pi r t axisymmetric)
            if trial.operator == "value":
                c, rank = coeffs.build(cname, sign, regions, dim, _zz)
            else:
                axi = regions[0].axisymmetric
                c, rank = coeffs.build(cname, sign, regions, dim, _zz, lambda r: 1.0 / self.system._length(r),
                                       -1 if axi else 0)
            return self._k(mfem.ProductCoefficient(c, op)), 0
        c, rank = coeffs.build(cname, sign, regions, dim)
        if op_rank == 1 and rank == 0:
            return self._k(mfem.ScalarVectorProductCoefficient(c, op)), 1
        if op_rank == 1 and rank == 2:
            return self._k(mfem.MatrixVectorProductCoefficient(c, op)), 1
        if op_rank == 0 and rank == 0:
            return self._k(mfem.ProductCoefficient(c, op)), 0
        if op_rank == 0 and rank == 1:
            return self._k(mfem.ScalarVectorProductCoefficient(op, c)), 1
        return self._fail(cname)

    @staticmethod
    def _fail(cname: str | None):
        raise ModelError(f"derived field kernel with coefficient {cname}: unsupported ranks")

    # ---- outputs ---------------------------------------------------------------------------------------------

    def project(self, name: str, order: int | None = None, regions: list[Region] | None = None) -> Any:
        """The field projected (interpolated) on a discontinuous L2 space, of the solution order by default (it holds
        curl / grad of the solution fields - Raviart-Thomas / Nedelec of one order less - exactly)."""
        c, rank = self.coefficient(name, regions)
        p = max(f.order for f in self.system.fields.values()) if order is None else order
        fec = self._k(mfem.L2_FECollection(p, self.dim))
        vdim = 1 if rank == 0 else self.dim
        fes = self._k(mfem.ParFiniteElementSpace(self.system.mesh, fec, vdim))
        gf = self._k(mfem.ParGridFunction(fes))
        self.refresh()
        if rank == 0:
            gf.ProjectCoefficient(c)
        else:
            gf.ProjectCoefficient(c)
        return gf
