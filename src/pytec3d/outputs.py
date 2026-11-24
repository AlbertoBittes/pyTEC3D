"""The output fields of the element types (B, H, E, Jt, ...) evaluated at the quadrature points from a solution.

An output field of the formulation (library.OutputField) is, per domain, a sum of terms ``coefficient @ operand``
(tensor coefficient), ``coefficient * operand``, an operand alone or a coefficient alone (e.g. Jt = Js). Here, at every
point of the model's quadrature (coefficients.Quadrature), as a (points, 3 ** rank) array, zero outside the requested
regions:

* operands: the parts of the operand expanded by the library (library.Part: ``L @ q``) - each block quantity q
  (value, gradient, curl, divergence) projected on the quadrature points by MFEM (``GridFunctionCoefficient``,
  ``GradientGridFunctionCoefficient``, ``VectorGridFunctionCoefficient``, ``CurlGridFunctionCoefficient``,
  ``DivergenceGridFunctionCoefficient`` ``.Project(QuadratureFunction)``: C++ loops), made 3D (forms.quantity_map)
  and mapped by its L (the components' frame, at the points: Coefficients.matrix); ``dt(.)`` / ``dt(dt(.))`` read the
  rates (``v``, ``a``);
* coefficients: the values of the coefficients (coefficients.Value, region or point values).

They are the inputs of the nonlinear laws (laws.py), the fields written by the results (output.py) and read on the
selections (selection.py): ``model_field`` evaluates a field on every region; ``Projection`` makes point values element
means or L2 grid functions (element by element, no averaging).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import library
from ._mfem import mfem
from .blocks import Block, BlockLayout
from .coefficients import Coefficients
from .forms import quantity_map
from .model import Region


class Outputs:
    """Evaluates the output fields of a model's element types at the quadrature points (see the module)."""

    def __init__(self, layout: BlockLayout, coefficients: Coefficients):
        self.layout = layout
        self.coefficients = coefficients
        self.quadrature = coefficients.quadrature
        self.dim = coefficients.model.mesh.Dimension()

    def quantity(self, block: Block, quantity: str, vector: Any) -> np.ndarray:
        """A shape quantity ("s" value, "g" gradient, "v" vector value, "c" curl, "d" divergence) of one block of a
        block vector of true DOFs, at every quadrature point: (points, size)."""
        data = np.asarray(vector.GetDataArray())
        gf = mfem.ParGridFunction(block.fes)
        gf.SetFromTrueDofs(mfem.Vector(np.ascontiguousarray(data[block.offset:block.offset + block.size])))
        if quantity == "s":
            coeff, size = mfem.GridFunctionCoefficient(gf), 1
        elif quantity == "g":
            coeff, size = mfem.GradientGridFunctionCoefficient(gf), self.dim
        elif quantity == "v":
            coeff, size = mfem.VectorGridFunctionCoefficient(gf), self.dim
        elif quantity == "c":
            coeff, size = mfem.CurlGridFunctionCoefficient(gf), 3 if self.dim == 3 else 1
        elif quantity == "d":
            coeff, size = mfem.DivergenceGridFunctionCoefficient(gf), 1
        else:
            raise ValueError(f"unknown quantity {quantity!r}")
        if self.quadrature.mixed:   # MFEM's generic projection (its fast ones take one element geometry)
            marker = mfem.intArray([1] * int(self.layout.model.mesh.attributes.Max()))
            restricted = (mfem.RestrictedCoefficient(coeff, marker) if quantity in ("s", "d")
                          else mfem.VectorRestrictedCoefficient(coeff, marker))
            coeff, keep = restricted, (coeff, marker)   # noqa: F841  (alive while projecting)
        qf = mfem.QuadratureFunction(self.quadrature.space, size)
        coeff.Project(qf)
        return np.asarray(qf.GetDataArray()).reshape(self.quadrature.size, size).copy()

    def operand(self, op: library.Operand, vectors: tuple[Any, ...]) -> np.ndarray:
        """An operand (field, operator, time derivative order) at every quadrature point, (points, 3 ** rank): the
        sum of its parts (library expansion); the field is zero where it does not exist. @p vectors: the solution
        and its rates (u, v, a)."""
        etype = self.layout.model.element_type
        out = None
        for part in etype.parts(op):
            b = self.layout.quantity_block(part.quantity)
            if b is None:
                continue
            q = part.quantity.quantity
            values = self.quantity(b, q, vectors[part.quantity.dt]) @ quantity_map(q, self.dim).T
            if part.L is not None:
                L = self.coefficients.matrix(etype, part.L)
                values = values @ L.T if L.ndim == 2 else np.einsum("nab,nb->na", L, values)
            out = values if out is None else out + values
        if out is None:
            raise ValueError(f"no block of the field {op.field}")
        return out

    def field(self, etype: library.ElementType, name: str, regions: tuple[Region, ...],
              vectors: tuple[Any, ...], operands: dict | None = None, law: bool = False) -> np.ndarray:
        """The output field @p name of @p etype on @p regions at every quadrature point (zero elsewhere), 3D:
        (points, 3 ** rank). @p vectors: the solution and its rates (u, v, a); @p operands: the operands at the
        points already computed for these vectors (shared by the fields of one output, filled here); @p law: the
        field as the nonlinear laws read it (ElementType.law_input)."""
        of = etype.law_input(name) if law else etype.output_fields[name]
        q = self.quadrature
        out = np.zeros((q.size, 3 ** of.rank))
        operands = {} if operands is None else operands
        for region in regions:
            terms = of.terms.get(region.domain, ())
            if not terms:
                continue
            idx = q.points([region.attribute])
            for t in terms:
                if t.operand is not None and t.operand not in operands:
                    operands[t.operand] = self.operand(t.operand, vectors)
                x = operands[t.operand][idx] if t.operand is not None else None
                c = self._coefficient(etype, t.coeff, region, idx) if t.coeff is not None else None
                # (n, size): explicit shapes, a rank may have no point of the region (n = 0)
                c2 = None if c is None else c.reshape(len(idx), int(np.prod(c.shape[1:], dtype=int)))
                if c2 is None:
                    value = x
                elif x is None:
                    value = c2
                elif t.product == "@":
                    value = np.einsum("nij,nj->ni", c2.reshape(len(idx), 3, 3), x)
                else:   # a scalar times a field, or a vector times a scalar: (n, 1) * (n, k), (n, 3) * (n, 1)
                    value = c2 * x
                out[idx] += t.sign * value
        return out

    def _coefficient(self, etype: library.ElementType, name: str, region: Region, idx: np.ndarray) -> np.ndarray:
        """The values of a coefficient on the points @p idx of a region: (points, ...) (a scalar: (points,))."""
        value = self.coefficients.value(etype, name, (region,))
        value.update()   # a dynamic value (element loads, laws): as the model holds them now
        if value.level == "point":
            return value.points[idx]
        return np.broadcast_to(value.region_values[region.attribute], (len(idx),) + (3,) * value.rank).copy()

    def model_field(self, model: Any, name: str, vectors: tuple[Any, ...],
                    operands: dict | None = None) -> np.ndarray | None:
        """An output field of the model's formulation on every region at every quadrature point, (points,
        3 ** rank); None if the formulation has no such field."""
        etype = model.element_type
        if name not in etype.output_fields:
            return None
        return self.field(etype, name, tuple(model.regions), vectors, operands)


class Projection:
    """Point values (of the coefficients' quadrature) as element means or L2 projections (element by element)."""

    def __init__(self, model: Any, coefficients: Coefficients, order: int | None = None):
        self.model = model
        self.quadrature = coefficients.quadrature
        mesh = model.mesh
        self._fec = mfem.L2_FECollection(model.order if order is None else order, mesh.Dimension())
        #: the discontinuous L2 space of the projections
        self.l2 = mfem.ParFiniteElementSpace(mesh, self._fec)
        q = self.quadrature
        self.weights = q.weights()   # physical: ip weight * |J|
        self.starts = q.offsets[:-1]
        self.volumes = np.add.reduceat(self.weights, self.starts) if q.size else np.zeros(0)
        self._l2_starts = model.topology.layout(self.l2)["elem"][:-1].astype(np.int64)
        #: per element geometry: its elements, their point and DOF indices, the projectors (element by element,
        #: from the basis table at the rule's points: one matrix for the affine elements, inverse masses otherwise)
        self._plans: list[tuple[np.ndarray, np.ndarray, np.ndarray, Any, np.ndarray, Any]] = []
        for g in np.unique(q._geometry).tolist():
            elems = np.nonzero(q._geometry == g)[0]
            rule = q.rule(g)
            fe = self._fec.FiniteElementForGeometry(g)
            nq, nd = rule.GetNPoints(), fe.GetDof()
            phi = np.zeros((nq, nd))
            shape = mfem.Vector(nd)
            for k in range(nq):
                fe.CalcShape(rule.IntPoint(k), shape)
                phi[k] = shape.GetDataArray()
            w_ref = np.array([rule.IntPoint(k).weight for k in range(nq)])
            points = self.starts[elems][:, None] + np.arange(nq)
            dofs = self._l2_starts[elems][:, None] + np.arange(nd)
            W = self.weights[points]                                   # (elements, nq): w |J|
            ratio = W / w_ref
            affine = np.all(np.abs(ratio - ratio[:, :1]) <= 1e-12 * np.abs(ratio[:, :1]), axis=1)
            # affine: x = M_ref^-1 phi^T diag(w_ref) q (|J| cancels); else x = M_e^-1 phi^T diag(W_e) q
            shared = np.linalg.solve(phi.T @ (w_ref[:, None] * phi), phi.T * w_ref)       # (nd, nq)
            curved = np.nonzero(~affine)[0]
            inverse = np.linalg.inv(np.einsum("qi,nq,qj->nij", phi, W[curved], phi)) if curved.size else None
            self._plans.append((points, dofs, affine, shared, curved, (phi, W[curved], inverse)))

    def means(self, values: np.ndarray) -> np.ndarray:
        """The element means of point values (points, k) -> (elements, k)."""
        if not len(values):
            return np.zeros((0,) + values.shape[1:])
        trailing = (1,) * (values.ndim - 1)
        w = self.weights.reshape((-1,) + trailing)
        return np.add.reduceat(values * w, self.starts, axis=0) / self.volumes.reshape((-1,) + trailing)

    def project(self, values: np.ndarray) -> np.ndarray:
        """The L2 projection of point values (points, k): the L2 DOFs, (k, DOFs), element by element - the integrals
        against the L2 basis with the quadrature's rules, the inverse of the element mass (NumPy, batched per element
        geometry)."""
        n = self.l2.GetVSize()
        values = np.asarray(values, dtype=float).reshape(len(values), -1)
        out = np.zeros((values.shape[1], n))
        for points, dofs, affine, shared, curved, (phi, W, inverse) in self._plans:
            V = values[points]                                          # (elements, nq, k)
            x = np.einsum("iq,nqk->nik", shared, V)                     # (the affine elements' projection)
            if curved.size:
                b = np.einsum("qi,nq,nqk->nik", phi, W, V[curved])
                x[curved] = np.einsum("nij,njk->nik", inverse, b)
            out[:, dofs.reshape(-1)] = x.transpose(2, 0, 1).reshape(values.shape[1], -1)
        return out
