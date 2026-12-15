"""The values at the system's quadrature points: the point coefficients, the laws' inputs, the output
fields (internal to pytec3d.system)."""

from __future__ import annotations

import contextlib
from typing import Any

import numpy as np

from ._mfem import MPI, mfem
from ._native import Native
from .domain import Domain
from .errors import ModelError
from .field import Field as F
from .formulation import R


class _Points:
    """The systems' values at the quadrature points (a mixin of pytec3d.system.LinearSystem)."""

    def _quadrature(self) -> None:
        """The quadrature points: MFEM's QuadratureSpace of order 2 order + mesh order (+ 1 with pyramids; one rule per
        geometry, for every integrator: the A-V gauge pair exact), the
        element of each point, the points of each attribute, their coordinates."""
        mesh = self.model.mesh
        nodes = mesh.GetNodes()
        self._mixed = self.model.comm.allreduce(mesh.GetNumGeometries(mesh.Dimension()), op=MPI.MAX) > 1
        self._qorder = 2 * self.order + (nodes.FESpace().GetMaxElementOrder() if nodes is not None else 1)
        geometries = mfem.GeometryTypeArray()
        mesh.GetGeometries(mesh.Dimension(), geometries)
        if self.model.comm.allreduce(int(mfem.Geometry.PYRAMID in geometries.ToList()), op=MPI.MAX):
            self._qorder += 1   # (the rational pyramid bases: order 2 order + 1 leaves the edge forms singular)
        self._qs = mfem.QuadratureSpace(mesh, self._qorder)
        ne = mesh.GetNE()
        count = {g: mfem.IntRules.Get(g, self._qorder).GetNPoints() for g in geometries.ToList()}
        counts = (np.full(ne, next(iter(count.values()), 0)) if len(count) <= 1 else
                  np.fromiter((count[mesh.GetElementGeometry(e)] for e in range(ne)), np.int64, ne))
        self._point_element = np.repeat(np.arange(ne), counts)
        attribute = self.model._attributes[self._point_element]
        self._points_of = {a: np.flatnonzero(attribute == a) for a in self._attributes}
        if nodes is None:   # (the coordinates as an order-1 H1 grid function: the vertex positions)
            fec = mfem.H1_FECollection(1, mesh.Dimension())
            fes = mfem.ParFiniteElementSpace(mesh, fec, mesh.SpaceDimension(), mfem.Ordering.byVDIM)
            nodes = mfem.ParGridFunction(fes)
            nodes.Assign(np.asarray(mesh.GetVertexArray(), dtype=float).ravel())
            self._kept += [fec, fes, nodes]
        self._coordinates = nodes
        self._X = self._qf(mfem.VectorGridFunctionCoefficient(nodes), mesh.SpaceDimension())
        self._operators: dict[tuple, Any] = {}   # (a field's value / gradient / curl at the points: _point_operator)
        self._jacobians: dict[int, tuple] = {}   # (per element geometry: J, det J, J^-1 at the points)
        self._geometry = np.fromiter((mesh.GetElementGeometry(e) for e in range(ne)), np.int64, ne)
        self._points: dict[str, tuple] = {}
        self._at: dict[tuple, np.ndarray] = {}

    def _qf(self, coefficient: Any, vdim: int) -> np.ndarray:
        """A coefficient at the quadrature points (MFEM's Coefficient::Project; a gradient on a mesh of several element
        geometries - on any rank: MFEM's crashes on the ranks of one geometry too -, the generic projection, point by
        point): shape (points, vdim)."""
        qf = mfem.QuadratureFunction(self._qs, vdim)
        if isinstance(coefficient, mfem.GradientGridFunctionCoefficient) and self._mixed:
            Native.project(coefficient, qf)
        else:
            coefficient.Project(qf)
        return np.asarray(qf.GetDataArray()).reshape(-1, vdim).copy()

    def _at_points(self, a: int, idx: np.ndarray) -> tuple[int, dict[str, Any]]:
        """The formulation's coefficients at some points of an attribute (vectorized: a leading axis of points where
        they vary), with the points ``x``, the coil direction ``T``, the laws' values. Fewer than 4 points are padded
        to 4 (the last repeated): a value is per point exactly when its first axis is the number of points.

        Returns:
            The number of points evaluated (>= 4) and the values.
        """
        idx = np.concatenate([idx, np.repeat(idx[-1:], 4 - len(idx))]) if len(idx) < 4 else idx
        p = {**self._properties(a), "x": self._X[idx]}
        for name, fn in p.items():   # (a property f(x): at all the attribute's points, once)
            if callable(fn):
                key = (a, name)
                if key not in self._at_x:
                    at = self._points_of[a]
                    try:
                        values = np.asarray(fn(self._X[at].copy()), dtype=float)
                    except Exception as error:
                        raise ModelError(f"MATERIAL {a}: the function of {name!r}: {type(error).__name__}: "
                                         f"{error}") from error
                    if values.shape[1:] not in ((), (3,), (3, 3)) or values.shape[:1] != (len(at),):
                        raise ModelError(f"MATERIAL {a}: the function of {name!r} gives (n,), (n, 3) or (n, 3, 3) for "
                                         f"n = {len(at)} points, not {values.shape}")
                    self._at_x[key] = np.zeros((len(self._X), *values.shape[1:]))
                    self._at_x[key][at] = values
                p[name] = self._at_x[key][idx]
        if a in self._directed:
            p["T"] = self._direction[idx]
        laws = self._laws.get(a, [])
        replaced = {n for law in laws for n in (law.coefficient, law.coefficient + "_t")}
        for name in replaced:
            p.pop(name, None)   # (replaced by the laws: the coefficients made from them wait for them)
        coefficients = self.formulation.coefficients.items()
        for name, fn in coefficients if laws else ():   # (those the laws' inputs read: B reads mu in T-PHI)
            if name not in replaced:
                with contextlib.suppress(KeyError):
                    p[name] = self._evaluate(a, name, fn, p)
        for law in laws:   # the secant c = y / s I, tangent c + (dy/ds - y / s) / s^2 v v^T
            c, curve = law.coefficient, law.curve
            inputs = [self._law_input(i, p, a, idx) for i in law.inputs]
            v, *rest = [np.broadcast_to(np.asarray(x, dtype=float), (len(idx), 3))
                        for x in (law.variables(*inputs) if law.variables else inputs)]
            s = np.linalg.norm(v, axis=1)
            more = [np.linalg.norm(x, axis=1) for x in rest]
            h = np.where(s > 0.0, 1e-6 * s, 1e-9)
            y = np.asarray(curve(s, *more), dtype=float)
            slope = (np.asarray(curve(s + h, *more), dtype=float) - y) / h
            positive = np.where(s > 0.0, s, 1.0)
            secant = np.where(s > 0.0, y / positive, slope)
            p[c] = secant[:, None, None] * np.eye(3)
            p[c + "_t"] = p[c] + (np.where(s > 0.0, (slope - secant) / positive ** 2, 0.0)[:, None, None]
                                  * v[:, :, None] * v[:, None, :])
        for name, fn in coefficients:
            if name not in p:
                with contextlib.suppress(KeyError):
                    p[name] = self._evaluate(a, name, fn, p)
        return len(idx), p

    def _evaluate(self, a: int, name: str, fn: Any, p: dict[str, Any]) -> Any:
        """A coefficient of the formulation from the values of an attribute: a value missing (KeyError) passed on,
        another error a ModelError naming the material and the shapes of its values."""
        try:
            return fn(p)
        except KeyError:
            raise
        except Exception as error:
            shapes = ", ".join(f"{k} {np.shape(v)}" for k, v in p.items() if k != "x" and not callable(v))
            raise ModelError(f"MATERIAL {a}: the coefficient {name!r} of {type(self.formulation).__name__} from the "
                             f"values {shapes}: {type(error).__name__}: {error}") from error

    def _needs(self, a: int, name: str, p: dict[str, Any]) -> str:
        """The message of a coefficient missing a value."""
        missing = self._missing(name, p)
        if a not in self.model.materials:
            return (f"attribute {a} has no material (model.materials[{a}] = Material(...)): taken as NON_CONDUCTING, "
                    f"the coefficient {name!r} needs {missing!r}")
        return f"MATERIAL {a}: the coefficient {name!r} needs {missing!r}"

    def _law_input(self, name: Any, p: dict[str, Any], a: int, idx: np.ndarray) -> Any:
        """An input of a law at points of an attribute: an output field (points, 3), or a property of the material.

        Raises:
            ModelError: If the material lacks the property.
        """
        if name in self.formulation.outputs:
            return self._output_points(name, p, a, idx)
        if name not in p:
            raise ModelError(f"MATERIAL {a}: a law reads {name!r}, not a property of the material")
        return p[name]

    def _field_at(self, field: Any, operator: str, dt: bool) -> np.ndarray:
        """value / grad / curl of a mesh field's solution (dt: its rate) at all the quadrature points, 3 components
        (2D: a scalar value or curl along z; the curl of A_z: R grad, plus u (0, -1/r) axisymmetric); kept until the
        next update."""
        key = (field, operator, dt)
        if not len(self._point_element):   # (a rank without elements)
            return np.zeros((0, 3))
        if key not in self._at:
            gf = (self.rate if dt else self.solution)[field]
            scalar, sdim = gf.VectorDim() == 1, self.model.mesh.SpaceDimension()
            u = np.asarray(gf.GetDataArray())

            def at(kind: str) -> np.ndarray:   # (the operator made once, then a product)
                if (field, kind) not in self._operators:
                    self._operators[field, kind] = self._point_operator(field, kind)
                return self._operators[field, kind](u)

            if operator == "value":
                v = at("value")
                v = np.pad(v, ((0, 0), (2, 0))) if scalar else v
            elif operator == "grad" or scalar:
                v = at("grad")
                if operator == "curl":
                    v = v[:, :2] @ R.T
                    if self.formulation.axisymmetric:
                        v[:, 1] -= at("value")[:, 0] / self._X[:, 0]
            else:
                v = at("curl")
                v = v if sdim == 3 else np.pad(v, ((0, 0), (2, 0)))
            self._at[key] = np.pad(v, ((0, 0), (0, 3 - v.shape[1])))
        return self._at[key]

    def _output_points(self, field: Any, p: dict[str, Any], a: int, idx: np.ndarray) -> np.ndarray:
        """An output field of the formulation at points of an attribute: the sum of its terms (``coefficient @
        operator(field)``; a scalar unknown: the coefficient times its value), shape (points, 3) (a scalar field:
        (points,))."""
        n = len(idx)
        terms = self.formulation.outputs[field]
        out = np.zeros((n, 3))
        for term in terms.get(self._domain[a], terms.get(None, [])):
            c = term.coefficient
            k = np.asarray(1.0 if c is None else p[c] if isinstance(c, str) else float(c), dtype=float)
            per = k.shape[:1] == (n,)   # (a value per point; else one for all: broadcast)
            rank = k.ndim - per
            if rank:   # (vectors, matrices: 3 components)
                k = np.pad(k, [(0, 0)] * (k.ndim - rank) + [(0, 3 - d) for d in k.shape[k.ndim - rank:]])
            if term.field is None:
                out += k
                continue
            if term.field in self.instances:   # (a scalar unknown: its value on its materials, times the coefficient)
                if a in self.instances[term.field]:
                    state = self.rate if term.dt else self.solution
                    out += k * state[term.field][self.instances[term.field].index(a)]
                continue
            value = self._field_at(term.field, term.operator, term.dt)[idx]
            if rank == 2:
                out += np.einsum("nij,nj->ni" if per else "ij,nj->ni", k, value)
            else:
                out += (k[:, None] if per and rank == 0 else k) * value
        return out.sum(axis=1) if field in self.formulation.scalar_outputs else out

    def _prefetch(self, fields: Any) -> None:
        """The solution's values at the points that some output fields read: collective (MFEM's projections), so on
        every rank, also one without points where they are read. Collective."""
        for term in (t for f in fields for terms in self.formulation.outputs[f].values() for t in terms):
            if term.field is not None and term.field not in self.instances:
                self._field_at(term.field, term.operator, term.dt)

    def _update_points(self) -> None:
        """Set the point coefficients' values from the materials, the points and the solution (the laws); the names of
        those whose values changed (on any rank) in _changed. Collective."""
        self._at, changed = {}, set()
        if not self._points:
            self._changed = set()
            return
        self._prefetch({i for laws in self._laws.values() for law in laws for i in law.inputs
                        if not isinstance(i, str)})
        for a in sorted(set().union(*(entry[2] for entry in self._points.values()))):
            idx = self._points_of[a]
            if not len(idx):
                continue
            n, p = self._at_points(a, idx)
            for name, (shape, qfs, attributes, _) in self._points.items():
                if a not in attributes:
                    continue
                if name not in p:
                    raise ModelError(self._needs(a, name, p))
                v = np.asarray(p[name], dtype=float)
                v = v[:len(idx)] if v.shape[:1] == (n,) else v
                if len(shape) < 2:
                    data = np.asarray(qfs[0].GetDataArray()).reshape(-1, max(1, int(np.prod(shape))))
                    new = np.broadcast_to(v.reshape(-1, max(1, int(np.prod(shape)))), data[idx].shape)
                    if not np.array_equal(data[idx], new):
                        data[idx] = new
                        changed.add(name)
                else:
                    for k, qf in enumerate(qfs):
                        data = np.asarray(qf.GetDataArray())
                        new = np.broadcast_to(v[..., k // shape[0], k % shape[0]], data[idx].shape)
                        if not np.array_equal(data[idx], new):
                            data[idx] = new
                            changed.add(name)
        self._changed = set().union(*self.model.comm.allgather(changed))

    def _outputs(self) -> None:
        """The output fields of the formulation in their L2 grid functions: per attribute its domain's terms at the
        quadrature points, L2-projected element by element. Collective.
        """
        self._at = {}   # (the solution changed)
        self._prefetch(self.formulation.outputs)
        points = {a: (idx, self._at_points(a, idx)[1]) for a, idx in self._points_of.items() if len(idx)}
        for field, qf in self._output_parts.items():
            gf = self.outputs[field]
            data = np.asarray(qf.GetDataArray()).reshape(-1, qf.GetVDim())
            data[:] = 0.0
            for a, (idx, p) in points.items():
                data[idx] = self._output_points(field, p, a, idx)[:len(idx)].reshape(len(idx), -1)
            terms = self.formulation.outputs[field]
            for load in self.body_loads if field == F.JT and not terms.get(None) else ():   # (Jt = Js: stranded)
                values = self._qf(load.coefficient, self._vdim(self.formulation.body_loads[load.field][0]))
                for a in self._set(load.on):
                    if self._domain[a] == Domain.STRANDED_CONDUCTOR and self._domain[a] not in terms and a in points:
                        idx = points[a][0]
                        data[idx, -values.shape[1]:] += values[idx]   # (2D: the out-of-plane component)
            lf, inverse_mass = self._output_forms[field]
            lf.Assemble()
            inverse_mass.Mult(lf, gf)

    def _point_operator(self, field: Any, kind: str) -> Any:
        """value / grad / curl of a mesh field at the quadrature points as a function of its local DOFs, giving (points,
        components): per element geometry the DOFs of each element (a sparse matrix: the signs, MFEM's DOF
        transformations of tetrahedra, wedges, pyramids from order 2), times the reference shapes at the rule's points,
        mapped by the Jacobians there - H1 values as they are, gradients and edge values by J^-T, face values by
        J / det J, 3D curls by J / det J, 2D curls by 1 / det J -: GridFunction::GetValue / GetGradient / GetCurl."""
        from scipy.sparse import csr_matrix
        mesh, fes = self.model.mesh, self.spaces[field]
        start = np.concatenate([[0], np.cumsum(np.bincount(self._point_element, minlength=mesh.GetNE()))])
        array, transform, parts = mfem.intArray(), mfem.DofTransformation(), []
        for g in np.unique(self._geometry).tolist():
            elems = np.flatnonzero(self._geometry == g)
            rule, fe = mfem.IntRules.Get(g, self._qorder), fes.GetFE(int(elems[0]))
            nq, nd, dim = rule.GetNPoints(), fe.GetDof(), fe.GetDim()
            copies, mapping = 1, "covariant"
            if fe.GetRangeType() == mfem.FiniteElement.SCALAR and kind == "value":
                shape, shapes, copies, mapping = mfem.Vector(nd), np.zeros((nq, nd, 1)), fes.GetVDim(), "none"
                for k in range(nq):
                    fe.CalcShape(rule.IntPoint(k), shape)
                    shapes[k, :, 0] = shape.GetDataArray()
            elif kind == "grad":
                shapes = _table(rule, nd, dim, fe.CalcDShape)
            elif kind == "value":
                shapes = _table(rule, nd, dim, fe.CalcVShape)
                mapping = "covariant" if fe.GetMapType() == mfem.FiniteElement.H_CURL else "contravariant"
            else:
                shapes = _table(rule, nd, 3 if dim == 3 else 1, fe.CalcCurlShape)
                mapping = "contravariant" if dim == 3 else "density"
            dofs, local = np.empty((len(elems), copies * nd), dtype=np.int32), None
            for i, e in enumerate(elems.tolist()):
                fes.GetElementVDofs(e, array, transform)
                dofs[i] = array.ToList()
                if not transform.IsIdentity():   # (the element's DOFs: T^-1 u)
                    if local is None:
                        local = np.broadcast_to(np.eye(nd), (len(elems), nd, nd)).copy()
                    d = mfem.DenseMatrix(nd, nd)
                    d.GetDataArray()[:] = np.eye(nd)
                    transform.TransformDualCols(d)
                    local[i] = d.GetDataArray().T
            sign, dofs = np.where(dofs < 0, -1.0, 1.0), np.where(dofs < 0, -1 - dofs, dofs)
            if local is None:
                entries = (sign.ravel(), dofs.ravel(), np.arange(dofs.size + 1))
            else:
                local *= sign[:, None, :]
                kept = local != 0.0
                entries = (local[kept], np.broadcast_to(dofs[:, None, :], local.shape)[kept],
                           np.concatenate([[0], np.cumsum(kept.sum(axis=2).ravel())]))
            gather = csr_matrix(entries, shape=(dofs.size, fes.GetVSize()))
            parts.append((g, start[elems][:, None] + np.arange(nq), gather, shapes.transpose(1, 0, 2).reshape(nd, -1),
                          copies, mapping))

        def evaluate(u: np.ndarray) -> np.ndarray:
            out = None
            for g, points, gather, shapes, copies, mapping in parts:
                n, nq = points.shape
                v = (gather @ u).reshape(n * copies, -1) @ shapes
                if mapping == "none":
                    v = v.reshape(n, copies, nq).transpose(0, 2, 1)
                else:
                    v, (J, det, inv) = v.reshape(n, nq, -1), self._jacobian(g)
                    if mapping == "covariant":
                        v = np.einsum("epd,epdx->epx", v, inv)
                    elif mapping == "contravariant":
                        v = np.einsum("epxd,epd->epx", J, v) / det[..., None]
                    else:
                        v = v / det[..., None]
                if len(parts) == 1:   # (every point, in order)
                    return np.ascontiguousarray(v).reshape(-1, v.shape[2])
                if out is None:
                    out = np.empty((len(self._point_element), v.shape[2]))
                out[points] = v
            return out

        return evaluate

    def _jacobian(self, g: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The Jacobians at the quadrature points of the elements of a geometry (element, point, x, d) from the mesh
        nodes, their determinants and inverses; made once."""
        if g not in self._jacobians:
            mesh = self.model.mesh   # (a curved mesh's nodes taken again: PyMFEM's proxy of them loses its space
            nodes = mesh.GetNodes()                         # when a space is made on the mesh)
            nodes = self._coordinates if nodes is None else nodes
            gfes, x, sdim = nodes.FESpace(), np.asarray(nodes.GetDataArray()), mesh.SpaceDimension()
            elems = np.flatnonzero(self._geometry == g)
            rule, ge = mfem.IntRules.Get(g, self._qorder), gfes.GetFE(int(elems[0]))
            gdofs, array = np.empty((len(elems), sdim * ge.GetDof()), dtype=np.int64), mfem.intArray()
            for i, e in enumerate(elems.tolist()):
                gfes.GetElementVDofs(e, array)
                gdofs[i] = array.ToList()
            X = x[gdofs].reshape(len(elems), 1, sdim, ge.GetDof())                  # (element, -, x, node)
            J = X @ _table(rule, ge.GetDof(), ge.GetDim(), ge.CalcDShape)           # (element, point, x, d)
            self._jacobians[g] = (J, np.linalg.det(J), np.linalg.inv(J))
        return self._jacobians[g]

    def _weights(self) -> np.ndarray:
        """The weights of the quadrature points times |det J| (MFEM's QuadratureSpace::GetWeights crashes on a mesh of
        several element geometries)."""
        w = np.zeros(len(self._point_element))
        start = np.concatenate([[0], np.cumsum(np.bincount(self._point_element, minlength=self.model.mesh.GetNE()))])
        for g in np.unique(self._geometry).tolist():
            rule, elems = mfem.IntRules.Get(g, self._qorder), np.flatnonzero(self._geometry == g)
            points = start[elems][:, None] + np.arange(rule.GetNPoints())
            w[points] = np.array([rule.IntPoint(k).weight for k in range(rule.GetNPoints())]) * \
                np.abs(self._jacobian(g)[1])
        return w


def _table(rule: Any, n: int, m: int, fill: Any) -> np.ndarray:
    """A reference table at a rule's points, (points, n, m): fill(point, DenseMatrix(n, m)), e.g. CalcDShape."""
    out = np.zeros((rule.GetNPoints(), n, m))
    for k in range(rule.GetNPoints()):
        d = mfem.DenseMatrix(n, m)
        fill(rule.IntPoint(k), d)
        out[k] = d.GetDataArray()
    return out
