"""The output fields of the element types (B, H, E, Jt, ...) evaluated at the quadrature points from a solution.

An output field of the formulation (_library.OutputField) is, per domain, a sum of terms ``coefficient @ operand``
(tensor coefficient), ``coefficient * operand``, an operand alone or a coefficient alone (e.g. Jt = Js). Here, at every
point of the model's quadrature (_quadrature.Quadrature), as a (points, 3 ** rank) array, zero outside the requested
regions:

* operands: the parts of the operand expanded by the library (_library.Part: ``L @ q``) - each block quantity q
  (value, gradient, curl, divergence) projected on the quadrature points by MFEM (``GridFunctionCoefficient``,
  ``GradientGridFunctionCoefficient``, ``VectorGridFunctionCoefficient``, ``CurlGridFunctionCoefficient``,
  ``DivergenceGridFunctionCoefficient`` ``.Project(QuadratureFunction)``: C++ loops), made 3D (Forms.quantity_map)
  and mapped by its L (the components' frame, at the points: Coefficients.matrix); ``dt(.)`` / ``dt(dt(.))`` read the
  rates (``v``, ``a``);
* coefficients: the values of the coefficients (_coefficients.Value, region or point values).

They are the inputs of the nonlinear laws (_laws.py), the fields written by the results (_output.py) and read on the
selections (selection.py): ``model_field`` evaluates a field on every region; ``Projection`` makes point values element
means or L2 grid functions (element by element, no averaging).
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np

from . import _library
from ._blocks import Block, BlockLayout
from ._coefficients import Coefficients
from ._forms import Forms
from ._mfem import MfemHelpers, mfem
from ._spaces import CSR
from .model import Region


class Outputs:
    """Evaluates the output fields of a model's element types at the quadrature points (see the module)."""

    #: The MFEM coefficient of each quantity of a grid function: "s" value, "g" gradient, "v" vector value, "c" curl,
    #: "d" divergence.
    QUANTITIES: ClassVar[dict[str, str]] = {"s": "GridFunctionCoefficient", "g": "GradientGridFunctionCoefficient",
                                            "v": "VectorGridFunctionCoefficient", "c": "CurlGridFunctionCoefficient",
                                            "d": "DivergenceGridFunctionCoefficient"}

    def __init__(self, layout: BlockLayout, coefficients: Coefficients) -> None:
        """Create the evaluation of the output fields of a loaded model.

        Args:
            layout: The block layout of the model.
            coefficients: Its coefficients (their quadrature: the points of the fields).
        """
        #: The block layout of the model.
        self.layout = layout
        #: The coefficients of the model.
        self.coefficients = coefficients
        #: The quadrature points of the fields.
        self.quadrature = coefficients.quadrature
        #: The dimension of the mesh.
        self.dim = coefficients.model.mesh.Dimension()

    def quantity(self, block: Block, quantity: str, vector: Any) -> np.ndarray:
        """A quantity of one block of a block vector at every quadrature point.

        Args:
            block: The block.
            quantity: "s" value, "g" gradient, "v" vector value, "c" curl or "d" divergence.
            vector: A block vector of true DOFs (the solution or a rate).

        Returns:
            Shape (points, size): the quantity in the dimension of the mesh (a 2D curl: one component).

        Raises:
            ValueError: If the quantity is unknown.
        """
        if quantity not in self.QUANTITIES:
            raise ValueError(f"unknown quantity {quantity!r}")
        data = np.asarray(vector.GetDataArray())
        gf = mfem.ParGridFunction(block.fes)
        gf.SetFromTrueDofs(mfem.Vector(np.ascontiguousarray(data[block.offset:block.offset + block.size])))
        coeff = getattr(mfem, self.QUANTITIES[quantity])(gf)
        size = 1 if quantity in ("s", "d") else (3 if self.dim == 3 else 1) if quantity == "c" else self.dim
        kept = []
        if self.quadrature.mixed:   # MFEM's generic projection (its fast ones take one element geometry)
            marker = MfemHelpers.int_array(np.ones(int(self.layout.model.mesh.attributes.Max()), dtype=np.int32))
            kept = [coeff, marker]   # (alive while projecting)
            coeff = (mfem.RestrictedCoefficient(coeff, marker) if quantity in ("s", "d")
                     else mfem.VectorRestrictedCoefficient(coeff, marker))
        qf = mfem.QuadratureFunction(self.quadrature.space, size)
        coeff.Project(qf)
        del kept
        return np.asarray(qf.GetDataArray()).reshape(self.quadrature.size, size).copy()

    def operand(self, op: _library.Operand, vectors: tuple[Any, ...]) -> np.ndarray:
        """An operand at every quadrature point: the sum of its parts (the library's expansion).

        Args:
            op: The operand (field, operator, time derivative order).
            vectors: The solution and its rates (u, v, a): block vectors of true DOFs.

        Returns:
            Shape (points, 3 ** rank); zero where the field does not exist.

        Raises:
            ValueError: If the field has no block.
        """
        etype = self.layout.model.element_type
        out = None
        for part in etype.parts(op):
            b = self.layout.quantity_block(part.quantity)
            if b is None:
                continue
            q = part.quantity.quantity
            values = self.quantity(b, q, vectors[part.quantity.dt]) @ Forms.quantity_map(q, self.dim).T
            if part.L is not None:
                L = self.coefficients.matrix(etype, part.L)
                values = values @ L.T if L.ndim == 2 else np.einsum("nab,nb->na", L, values)
            out = values if out is None else out + values
        if out is None:
            raise ValueError(f"no block of the field {op.field}")
        return out

    def field(self, etype: _library.ElementType, name: str, regions: tuple[Region, ...],
              vectors: tuple[Any, ...], operands: dict | None = None, law: bool = False) -> np.ndarray:
        """An output field on some regions at every quadrature point.

        Args:
            etype: The element type defining the field.
            name: The field.
            regions: The regions where it is evaluated (zero elsewhere).
            vectors: The solution and its rates (u, v, a).
            operands: The operands at the points already computed for these vectors, by operand: shared by the fields
                of one output, filled here.
            law: The field as the nonlinear laws read it (ElementType.law_input).

        Returns:
            Shape (points, 3 ** rank), in 3D components.
        """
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
                c = None
                if t.coeff is not None:   # the coefficient on the points, (n, size): a rank may have none (n = 0)
                    value = self.coefficients.value(etype, t.coeff, (region,))
                    value.update()   # a dynamic value (element loads, laws): as the model holds them now
                    c = (value.points[idx] if value.level == "point"
                         else np.broadcast_to(value.region_values[region.attribute], (len(idx),) + (3,) * value.rank))
                    c = c.reshape(len(idx), int(np.prod(c.shape[1:], dtype=int)))
                if c is None:
                    term = x
                elif x is None:
                    term = c
                elif t.product == "@":
                    term = np.einsum("nij,nj->ni", c.reshape(len(idx), 3, 3), x)
                else:   # a scalar times a field, or a vector times a scalar: (n, 1) * (n, k), (n, 3) * (n, 1)
                    term = c * x
                out[idx] += t.sign * term
        return out

    def model_field(self, model: Any, name: str, vectors: tuple[Any, ...],
                    operands: dict | None = None) -> np.ndarray | None:
        """An output field of the model's formulation on every region at every quadrature point.

        Args:
            model: The loaded model.
            name: The field.
            vectors: The solution and its rates (u, v, a).
            operands: The operands already computed (see :meth:`field`).

        Returns:
            Shape (points, 3 ** rank), or None if the formulation has no such field.
        """
        etype = model.element_type
        if name not in etype.output_fields:
            return None
        return self.field(etype, name, tuple(model._regions), vectors, operands)


class Projection:
    """Point values (of the coefficients' quadrature) as element means or L2 projections, element by element."""

    def __init__(self, model: Any, coefficients: Coefficients, order: int | None = None) -> None:
        """Create the projections on the discontinuous L2 space of an order. Collective.

        Args:
            model: The loaded model.
            coefficients: Its coefficients (their quadrature: the points projected).
            order: The order of the L2 space; default: the model order.
        """
        mesh = model.mesh
        q = coefficients.quadrature
        #: The loaded model.
        self.model = model
        #: The quadrature of the point values.
        self.quadrature = q
        #: The L2 collection of the projections.
        self._fec = mfem.L2_FECollection(model.order if order is None else order, mesh.Dimension())
        #: The discontinuous L2 space of the projections.
        self.l2 = mfem.ParFiniteElementSpace(mesh, self._fec)
        #: The physical weight of each point (rule weight times |J|).
        self.weights = q.weights()
        #: The first point of each element.
        self.starts = q.offsets[:-1]
        #: The volume of each element.
        self.volumes = np.add.reduceat(self.weights, self.starts) if q.size else np.zeros(0)
        l2_dofs = CSR.of_table(self.l2.GetElementToDofTable())   # (L2: the DOFs of an element are contiguous)
        l2_starts = np.minimum.reduceat(l2_dofs.indices, l2_dofs.indptr[:-1]) if l2_dofs.n else np.zeros(0, int)
        #: Per element geometry: the points and the L2 DOFs of its elements, the projector of the affine elements
        #: (M_ref^-1 phi^T diag(w_ref): |J| cancels), the curved elements (indices) and, for them, the basis table,
        #: their weights and the inverses of their masses (x = M_e^-1 phi^T diag(W_e) q).
        self._plans: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None,
                                np.ndarray | None]] = []
        for g in np.unique(q.geometry).tolist():
            elems = np.nonzero(q.geometry == g)[0]
            rule = q.rule(g)
            fe = self._fec.FiniteElementForGeometry(g)
            nq, nd = rule.GetNPoints(), fe.GetDof()
            phi = np.zeros((nq, nd))   # the basis at the rule's points
            shape = mfem.Vector(nd)
            for k in range(nq):
                fe.CalcShape(rule.IntPoint(k), shape)
                phi[k] = shape.GetDataArray()
            w_ref = np.array([rule.IntPoint(k).weight for k in range(nq)])
            points = self.starts[elems][:, None] + np.arange(nq)
            dofs = l2_starts[elems][:, None] + np.arange(nd)
            W = self.weights[points]                                   # (elements, nq): w |J|
            ratio = W / w_ref
            affine = np.all(np.abs(ratio - ratio[:, :1]) <= 1e-12 * np.abs(ratio[:, :1]), axis=1)
            shared = np.linalg.solve(phi.T @ (w_ref[:, None] * phi), phi.T * w_ref)       # (nd, nq)
            curved = np.nonzero(~affine)[0]
            inverse = np.linalg.inv(np.einsum("qi,nq,qj->nij", phi, W[curved], phi)) if curved.size else None
            self._plans.append((points, dofs, shared, curved, phi, W[curved], inverse))

    def means(self, values: np.ndarray) -> np.ndarray:
        """The element means of point values.

        Args:
            values: Shape (points, ...).

        Returns:
            Shape (elements, ...).
        """
        if not len(values):
            return np.zeros((0,) + values.shape[1:])
        trailing = (1,) * (values.ndim - 1)
        w = self.weights.reshape((-1,) + trailing)
        return np.add.reduceat(values * w, self.starts, axis=0) / self.volumes.reshape((-1,) + trailing)

    def project(self, values: np.ndarray) -> np.ndarray:
        """The L2 projection of point values, element by element.

        The integrals against the L2 basis with the quadrature's rules, times the inverse of the element mass (NumPy,
        batched per element geometry).

        Args:
            values: Shape (points, k), or (points,) for k = 1.

        Returns:
            Shape (k, L2 DOFs): the DOFs of each component.
        """
        n = self.l2.GetVSize()
        values = np.asarray(values, dtype=float).reshape(len(values), -1)
        out = np.zeros((values.shape[1], n))
        for points, dofs, shared, curved, phi, W, inverse in self._plans:
            V = values[points]                                          # (elements, nq, k)
            x = np.einsum("iq,nqk->nik", shared, V)                     # (the affine elements' projection)
            if curved.size:
                b = np.einsum("qi,nq,nqk->nik", phi, W, V[curved])
                x[curved] = np.einsum("nij,njk->nik", inverse, b)
            out[:, dofs.reshape(-1)] = x.transpose(2, 0, 1).reshape(values.shape[1], -1)
        return out
