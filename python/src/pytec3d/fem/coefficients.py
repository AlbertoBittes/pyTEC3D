"""MFEM coefficients of the term coefficients: piecewise by region, or per element for the element loads.

A term of the element library names a coefficient (parameter or expression) with a sign. Over the regions where
the term is active, the coefficient is a constant of each region (a material property, an expression of them), in
the element coordinate system: rotated to global with the region's rotation (tensor R T R^T, vector R v). Element
loads (``element_loads``) are values per element (an L2 order-0 grid function).

PyMFEM does not keep the objects a coefficient refers to alive: the :class:`Coefficients` holder keeps them.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ._mfem import mfem
from .model import Model, ModelError, Region


class Coefficients:
    """Builds and keeps alive the coefficients of a model."""

    def __init__(self, model: Model):
        self.model = model
        self.keep: list[Any] = []
        self.scopes = {r.attribute: model.region_scope(r) for r in model.regions}
        self._element_loads: list[tuple] = []   # (grid function, name, weight per element, transform)
        self._radius: dict[int, Any] = {}

    def _keep(self, *objects: Any) -> Any:
        self.keep.extend(objects)
        return objects[0]

    def value(self, region: Region, name: str) -> Any:
        scope = self.scopes[region.attribute]
        if name not in scope:
            raise ModelError(f"TYPE {region.type_id} (MATERIAL {region.material}, CONSTANT {region.constant}): "
                             f"'{name}' is undefined, a term of the {region.domain} domain needs it")
        value = scope[name]
        rotation = self.model.rotation(region)
        if rotation is None and np.ndim(value) > 0 and self.model.element_rotations is not None:
            raise ModelError(f"'{name}' in TYPE {region.type_id}: element coordinate systems vary inside the region "
                             "(per-element coefficient expected)")
        if rotation is not None and np.ndim(value) == 2:
            value = rotation @ value @ rotation.T
        elif rotation is not None and np.ndim(value) == 1:
            value = rotation @ value
        return value

    def is_element_load(self, name: str, regions: list[Region]) -> bool:
        p = regions[0].element_type.parameters.get(name)
        return p is not None and p.source == "element"

    def build(self, name: str | None, sign: float, regions: list[Region], dim: int,
              transform: Callable[[Any, int], Any] | None = None, factor: Callable[[Region], float] | None = None,
              r_power: int = 0) -> tuple[Any, int]:
        """The coefficient ``sign * factor(region) * transform(name) * r^r_power`` over @p regions (zero elsewhere):
        (MFEM coefficient, rank).

        @p transform(value, rank) maps the global value of tensor rank 0, 1, 2 (a number, a 3-vector, a 3 x 3 tensor;
        for element loads with a leading axis over the elements) to what the integrator takes (2D: in-plane parts, rotated, a component); by default the
        first @p dim components. @p factor is a constant of each region (2D: the out-of-plane length); r^r_power
        the power of the radius (axisymmetric weights), an MFEM coefficient of the mesh nodes.

        Built once per (name, sign, regions, transform, factor values, radius power): a coefficient reads its data
        in place (element loads are refreshed), so a repeated request returns the same MFEM objects - none created
        per call (temporary parallel objects freed by the garbage collector at different times on the ranks stall
        the collectives)."""
        key = (name, float(sign), tuple(r.attribute for r in regions), dim, transform,
               tuple(round(float(factor(r)), 15) for r in regions) if factor is not None else None, r_power)
        cache = self.__dict__.setdefault("_built", {})
        if key not in cache:
            cache[key] = self._build(name, sign, regions, dim, transform, factor, r_power)
        return cache[key]

    def _build(self, name: str | None, sign: float, regions: list[Region], dim: int,
               transform: Callable[[Any, int], Any] | None, factor: Callable[[Region], float] | None,
               r_power: int) -> tuple[Any, int]:
        transform = transform or (lambda v, rank: _first(v, rank, dim))
        factor = factor or (lambda r: 1.0)
        if name is None:
            values = {r.attribute: sign * factor(r) * np.asarray(transform(1.0, 0), dtype=float) for r in regions}
        elif self.is_element_load(name, regions):
            return self._weighted(self._element_load(name, sign, regions, transform, factor), r_power)
        elif self._varying(name, regions):
            return self._weighted(self._per_element(name, sign, regions, transform, factor), r_power)
        else:
            values = {}
            for r in regions:
                v = self.value(r, name)
                values[r.attribute] = sign * factor(r) * np.asarray(transform(v, int(np.ndim(v))), dtype=float)
        return self._weighted(self._piecewise(values), r_power)

    def _varying(self, name: str, regions: list[Region]) -> bool:
        """A vector / tensor parameter in element coordinate systems that differ inside one of the regions."""
        if self.model.element_rotations is None:
            return False
        local = any(np.ndim(self.scopes[r.attribute].get(name, 0.0)) > 0 and self.model.rotation(r) is None
                    for r in regions)
        # the same decision on every rank: the per-element coefficient builds a (collective) parallel space
        comm = self.model.mesh.GetComm()
        return bool(comm.allreduce(int(local), op=_mpi_max())) if hasattr(comm, "allreduce") else local

    def _per_element(self, name: str, sign: float, regions: list[Region], transform: Callable[[Any, int], Any],
                     factor: Callable[[Region], float]) -> tuple[Any, int]:
        """A vector / tensor parameter rotated by each element's coordinate system (R v, R T R^T), as an L2 order-0
        grid function (tensors: a matrix of its component coefficients)."""
        mesh = self.model.mesh
        ne = mesh.GetNE()
        rot = self.model.element_rotations.reshape(-1, 3, 3)
        rank = None
        out = None
        for r in regions:
            mask = self.model.attributes == r.attribute
            raw = np.asarray(self.scopes[r.attribute][name], dtype=float)
            rank = raw.ndim
            local = np.einsum("eij,j->ei", rot[mask], raw) if rank == 1 else np.einsum("eij,jk,elk->eil", rot[mask], raw, rot[mask])
            v = sign * factor(r) * np.asarray(transform(local, rank), dtype=float)
            if out is None:
                out = np.zeros((ne,) + v.shape[1:])
            out[mask] = v
        if out is None:  # no local element of these regions
            sample = np.asarray(transform(np.zeros((1, 3) if rank in (None, 1) else (1, 3, 3)), rank or 1))
            out = np.zeros((ne,) + sample.shape[1:])
        shape = out.shape[1:]
        width = int(np.prod(shape)) if shape else 1
        fec = self._keep(mfem.L2_FECollection(0, mesh.Dimension()))
        fes = self._keep(mfem.ParFiniteElementSpace(mesh, fec, width, mfem.Ordering.byVDIM))
        gf = self._keep(mfem.ParGridFunction(fes))
        gf.GetDataArray()[:] = out.reshape(ne, width).reshape(-1)
        if len(shape) == 0:
            return self._keep(mfem.GridFunctionCoefficient(gf)), 0
        if len(shape) == 1:
            return self._keep(mfem.VectorGridFunctionCoefficient(gf)), 1
        m = self._keep(mfem.MatrixArrayCoefficient(shape[0]))
        for i in range(shape[0]):
            for j in range(shape[1]):
                c = self._keep(mfem.GridFunctionCoefficient(gf, i * shape[1] + j + 1))
                m.Set(i, j, c, False)
        return m, 2

    def _piecewise(self, values: dict[int, Any]) -> tuple[Any, int]:
        rank = int(np.ndim(next(iter(values.values()))))
        n_attr = len(self.model.regions)
        if rank == 0:
            v = np.zeros(n_attr)
            for a, x in values.items():
                v[a - 1] = float(x)
            return self._keep(mfem.PWConstCoefficient(mfem.Vector(v)), v), 0
        if rank == 1:
            pw = mfem.PWVectorCoefficient(len(next(iter(values.values()))))
            for a, x in values.items():
                vec = mfem.Vector(np.array(x, dtype=float))
                c = mfem.VectorConstantCoefficient(vec)
                self._keep(vec, c)
                pw.UpdateCoefficient(a, c)
            return self._keep(pw), 1
        pw = mfem.PWMatrixCoefficient(len(next(iter(values.values()))))
        for a, x in values.items():
            m = mfem.DenseMatrix(np.ascontiguousarray(x, dtype=float))
            c = mfem.MatrixConstantCoefficient(m)
            self._keep(m, c)
            pw.UpdateCoefficient(a, c)
        return self._keep(pw), 2

    def _weighted(self, coeff_rank: tuple[Any, int], r_power: int) -> tuple[Any, int]:
        coeff, rank = coeff_rank
        if r_power == 0:
            return coeff, rank
        w = self.radius_power(r_power)
        if rank == 0:
            return self._keep(mfem.ProductCoefficient(w, coeff)), 0
        if rank == 1:
            return self._keep(mfem.ScalarVectorProductCoefficient(w, coeff)), 1
        return self._keep(mfem.ScalarMatrixProductCoefficient(w, coeff)), 2

    def radius_power(self, p: int) -> Any:
        """r^p, r = |x| (axisymmetric, (x, y) = (r, z)): the x component of the mesh nodes (MFEM coefficients)."""
        if p not in self._radius:
            if 1 not in self._radius:
                mesh = self.model.mesh
                mesh.EnsureNodes()
                x = self._keep(mfem.GridFunctionCoefficient(mesh.GetNodes(), 1))
                self._radius[1] = x
            r = self._radius[1]
            self._radius[p] = r if p == 1 else self._keep(mfem.PowerCoefficient(r, float(p)))
        return self._radius[p]

    def _element_load(self, name: str, sign: float, regions: list[Region], transform: Callable[[Any, int], Any],
                      factor: Callable[[Region], float]) -> tuple[Any, int]:
        """An element load: one value per element, rotated to global and transformed, as an L2 order-0 grid
        function (refreshed from ``model.element_loads`` at every assembly of the loads)."""
        mesh = self.model.mesh
        per_attribute = np.zeros(len(self.model.regions) + 1)
        for r in regions:
            per_attribute[r.attribute] = sign * factor(r)
        weights = per_attribute[self.model.attributes]
        raw = self._rotated(name)
        sample = np.asarray(transform(raw[:1], raw.ndim - 1))
        vdim = 1 if sample.ndim == 1 else sample.shape[1]
        fec = self._keep(mfem.L2_FECollection(0, mesh.Dimension()))
        fes = self._keep(mfem.ParFiniteElementSpace(mesh, fec, vdim, mfem.Ordering.byVDIM))
        gf = self._keep(mfem.ParGridFunction(fes))
        entry = (gf, name, weights, transform)
        self._element_loads.append(entry)
        self._fill(*entry)
        if sample.ndim == 2:
            return self._keep(mfem.VectorGridFunctionCoefficient(gf)), 1
        return self._keep(mfem.GridFunctionCoefficient(gf)), 0

    def refresh_element_loads(self) -> None:
        """Copies the current element load arrays of the model into their grid functions."""
        for entry in self._element_loads:
            self._fill(*entry)

    def _rotated(self, name: str) -> np.ndarray:
        values = np.asarray(self.model.element_loads[name], dtype=float)
        if values.shape[0] != self.model.mesh.GetNE():
            raise ModelError(f"the element load {name} has {values.shape[0]} rows, the mesh {self.model.mesh.GetNE()} "
                             "elements")
        if values.ndim == 2 and self.model.element_rotations is not None:
            values = np.einsum("eij,ej->ei", self.model.element_rotations.reshape(-1, 3, 3), values)
        return values

    def _fill(self, gf: Any, name: str, weights: np.ndarray, transform: Callable[[Any, int], Any]) -> None:
        raw = self._rotated(name)
        values = np.asarray(transform(raw, raw.ndim - 1), dtype=float)
        values = values * (weights[:, None] if values.ndim == 2 else weights)
        gf.GetDataArray()[:] = values.reshape(-1)


def _first(value: Any, rank: int, dim: int) -> Any:
    """The first @p dim components of a vector / tensor of tensor rank @p rank (leading axes: a batch)."""
    a = np.asarray(value, dtype=float)
    if rank == 0:
        return a if a.ndim else float(a)
    if rank == 1:
        return a[..., :dim]
    return a[..., :dim, :dim]


def _mpi_max():
    from ._mfem import MPI
    return MPI.MAX
