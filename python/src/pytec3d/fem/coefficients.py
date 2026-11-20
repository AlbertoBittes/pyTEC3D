"""The coefficients of the kernels: expressions of the element types evaluated on the model, as MFEM coefficients.

A kernel coefficient is an expression of its element type (``"lz * nu"``). On a set of regions it is a :class:`Value`,
always the full 3D value (a number, a 3-vector, a 3 x 3 tensor) in global coordinates, at one of two levels:

* ``region``: one value per region, evaluated once with NumPy - constants, region parameters (material, real constants)
  and expressions of them;
* ``point``: one value per quadrature point, evaluated by numba-compiled code (the expressions translated as they are:
  ``@``, ``np.linalg``, ``a if c else b``) - needed as soon as the value reads an element load, a vector / tensor
  parameter whose element coordinate systems vary inside a region, the coordinates ``x``, ``y``, ``z``, ``r`` or a
  point override (the secant / tangent of a nonlinear law). Per region, the compiled code runs once per element when
  only element values vary (loads, rotated parameters: broadcast to the element's points), else once per point.

The level is decided over all the ranks (``value`` is collective).

Parameters are given in the element coordinate system and rotated to global before the expressions are evaluated
(vector R v, tensor R T R^T): ``sigma[:, 2]`` is the global z column. Element loads likewise, per element.

``Coefficients.mfem(value, transform)`` makes the MFEM coefficient of a linear ``transform`` of the 3D value (the
projection of the kernel lowering, a batched NumPy function; identity by default): region values become piecewise
constant coefficients (PWConst / PWVector / PWMatrixCoefficient), point values QuadratureFunction coefficients on the
model's :class:`Quadrature` (a matrix: a MatrixArrayCoefficient of scalar ones). The integrators using point
coefficients must integrate with ``Quadrature.rule(geometry)``: a QuadratureFunction coefficient reads its values by
point index. ``Coefficients.update()`` re-evaluates the point values in place (element loads, law overrides).

PyMFEM does not keep the objects a coefficient refers to alive: the :class:`Coefficients` holder keeps them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import expressions as ex
from . import library
from ._mfem import MPI, mfem
from .model import Model, ModelError, Region

#: the symbols of the quadrature point coordinates (r: the radius x of an axisymmetric model)
POINT_SYMBOLS = ("x", "y", "z", "r")
_BUILTINS = frozenset(ex.NAMESPACE)


class Quadrature:
    """The quadrature of a model: one rule per element geometry of one order, its QuadratureSpace, and per point its
    element and its coordinates (3D: zero beyond the space dimension)."""

    def __init__(self, model: Model, order: int | None = None):
        self.model = model
        mesh = model.mesh
        q = order if order is not None else model.data.get("quadrature_order")
        self.order = int(q) if q is not None else 2 * model.order + model.topology.mesh_order
        self.space = mfem.QuadratureSpace(mesh, self.order)
        ne = mesh.GetNE()
        geometries = model.topology._geometries("elem") if ne else np.zeros(0, dtype=np.int64)
        counts = np.zeros(ne, dtype=np.int64)
        for g in np.unique(geometries):
            counts[geometries == g] = self.rule(int(g)).GetNPoints()
        self.offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        self.size = int(self.offsets[-1])
        if self.size != self.space.GetSize():
            raise ModelError(f"quadrature: {self.size} points counted, {self.space.GetSize()} in the QuadratureSpace")
        #: the local element of each point
        self.element = np.repeat(np.arange(ne), counts)
        sdim = mesh.SpaceDimension()
        qf = mfem.QuadratureFunction(self.space, sdim)
        position = mfem.PositionVectorCoefficient(sdim)
        position.Project(qf)
        self.coordinates = np.zeros((self.size, 3))
        self.coordinates[:, :sdim] = np.asarray(qf.GetDataArray()).reshape(self.size, sdim)

    def rule(self, geometry: int) -> Any:
        """The integration rule of an element geometry (the one of the QuadratureSpace)."""
        return mfem.IntRules.Get(int(geometry), self.order)

    def points(self, attributes: Iterable[int]) -> np.ndarray:
        """The points of the local elements of the given attributes."""
        elems = np.isin(self.model.attributes, np.fromiter(attributes, dtype=np.int64))
        return np.nonzero(elems[self.element])[0]


@dataclass
class Value:
    """An expression of an element type on some regions: its 3D value per region or per quadrature point."""

    etype: library.ElementType
    text: str
    rank: int
    regions: tuple[Region, ...]
    level: str                                                # "region" | "point"
    region_values: dict[int, np.ndarray] = field(default_factory=dict)
    points: np.ndarray | None = None                          # (N, 3 ...): every point of the model, zero elsewhere
    _evaluators: list[tuple[np.ndarray, Callable[[], np.ndarray]]] = field(default_factory=list, repr=False)

    def update(self) -> None:
        for idx, evaluate in self._evaluators:
            self.points[idx] = evaluate()


class Coefficients:
    """Evaluates the expressions of the element types on a model and makes their MFEM coefficients (kept alive)."""

    def __init__(self, model: Model, quadrature: Quadrature | None = None):
        self.model = model
        self.quadrature = quadrature or Quadrature(model)
        self.keep: list[Any] = []
        #: point overrides: name -> (values on every point, attributes where they replace the expression)
        self.overrides: dict[str, tuple[np.ndarray, frozenset[int]]] = {}
        self._parameters = {r.attribute: model.region_parameters(r) for r in model.regions}
        self._values: dict[tuple, Value] = {}
        #: (the ids of the values a point coefficient is made of, its refresh)
        self._refreshers: list[tuple[frozenset[int], Callable[[], None]]] = []

    def _keep(self, *objects: Any) -> Any:
        self.keep.extend(objects)
        return objects[0]

    # ---- evaluation --------------------------------------------------------------------------------------------------

    def set_override(self, name: str, values: np.ndarray, regions: Iterable[Region]) -> None:
        """Point values (every point of the model) replacing the expression or parameter @p name on @p regions (a
        nonlinear law). Values already built keep their level: set the overrides first."""
        self.overrides[name] = (values, frozenset(r.attribute for r in regions))

    def value(self, etype: library.ElementType, text: str, regions: Iterable[Region]) -> Value:
        """The value of the expression @p text of @p etype on @p regions (built once per (type, text, regions))."""
        regions = tuple(sorted(regions, key=lambda r: r.attribute))
        key = (etype.name, text, tuple(r.attribute for r in regions))
        if key not in self._values:
            self._values[key] = self._value(etype, text, regions)
        return self._values[key]

    def _closure(self, etype: library.ElementType, text: str, region: Region) -> tuple[list[str], list[str]]:
        """The expressions the text needs (dependency order) and the leaf symbols it reads, in a region."""
        overridden = {n for n, (_, attrs) in self.overrides.items() if region.attribute in attrs}
        chain: list[str] = []
        leaves: set[str] = set()
        seen: set[str] = set()

        def visit(name: str) -> None:
            if name in seen or name in _BUILTINS:
                return
            seen.add(name)
            e = etype.expressions.get(name)
            if e is not None and name not in overridden:
                if region.domain not in e.domains:
                    raise ModelError(f"TYPE {region.type_id}: '{name}' is not defined in the {region.domain} domain")
                for s in sorted(e.symbols):
                    visit(s)
                chain.append(name)
            else:
                leaves.add(name)

        for n in sorted(ex.names(text)):
            visit(n)
        return chain, sorted(leaves)

    def _varying(self, etype: library.ElementType, region: Region, leaf: str) -> bool:
        """Whether a leaf symbol varies inside the region (a point value)."""
        if leaf in POINT_SYMBOLS:
            return True
        if leaf in self.overrides and region.attribute in self.overrides[leaf][1]:
            return True
        p = etype.parameters.get(leaf)
        if p is None:
            return False
        return p.source == "element" or (p.rank > 0 and self.model.rotation(region) is None)

    def _uniform(self, etype: library.ElementType, region: Region, leaf: str) -> Any:
        """The value of a leaf constant in the region (parameters rotated to global)."""
        if leaf in etype.constants:
            return etype.constants[leaf]
        if leaf == "lz" and etype.geometry in ("planar", "axisymmetric"):
            return self.model.lz
        p = etype.parameters.get(leaf)
        if p is None:
            raise ModelError(f"TYPE {region.type_id}: unknown symbol '{leaf}' of {etype.name}")
        params = self._parameters[region.attribute]
        if leaf not in params:
            raise ModelError(f"TYPE {region.type_id} (MATERIAL {region.material}, CONSTANT {region.constant}): "
                             f"the parameter '{leaf}' is undefined, a kernel of the {region.domain} domain needs it")
        return _rotate(np.asarray(params[leaf], dtype=float), self.model.rotation(region))

    def _point_input(self, etype: library.ElementType, region: Region, leaf: str, idx: np.ndarray | None,
                     elems: np.ndarray) -> Callable[[], np.ndarray]:
        """A function giving the values of a varying leaf (re-read at every update) on the points @p idx and their
        elements @p elems, or per element (@p idx None: @p elems the elements)."""
        q = self.quadrature
        if leaf in POINT_SYMBOLS:
            k = 0 if leaf == "r" else "xyz".index(leaf)
            return lambda: np.ascontiguousarray(q.coordinates[idx, k])
        if leaf in self.overrides and region.attribute in self.overrides[leaf][1]:
            return lambda: np.ascontiguousarray(self.overrides[leaf][0][idx], dtype=float)
        p = etype.parameters[leaf]
        rotations = self.model.element_rotations
        if p.source == "element":
            def element_load() -> np.ndarray:
                values = np.asarray(self.model.element_loads[leaf], dtype=float)[elems]
                if p.rank and rotations is not None:
                    values = _rotate_many(values, np.asarray(rotations).reshape(-1, 3, 3)[elems])
                return np.ascontiguousarray(values)
            return element_load
        raw = np.asarray(self._parameters[region.attribute][leaf], dtype=float) if leaf in \
            self._parameters[region.attribute] else self._uniform(etype, region, leaf)
        values = np.ascontiguousarray(_rotate_many(np.broadcast_to(raw, (len(elems),) + raw.shape),
                                                   np.asarray(rotations).reshape(-1, 3, 3)[elems]))
        return lambda: values

    def _value(self, etype: library.ElementType, text: str, regions: tuple[Region, ...]) -> Value:
        plans = []
        for region in regions:
            chain, leaves = self._closure(etype, text, region)
            varying = tuple(self._varying(etype, region, leaf) for leaf in leaves)
            plans.append((region, chain, leaves, varying))
        # the same level on every rank (a rank may see constant coordinate systems where another does not)
        local = int(any(any(v) for *_, v in plans))
        comm = self.model.mesh.GetComm()
        if not (comm.allreduce(local, op=MPI.MAX) if hasattr(comm, "allreduce") else local):
            values = {r.attribute: self._evaluate_region(etype, text, r, chain, leaves)
                      for r, chain, leaves, _ in plans}
            rank = int(np.ndim(next(iter(values.values())))) if values else _rank(etype, text)
            return Value(etype, text, rank, regions, "region", region_values=values)
        rank = _rank(etype, text)
        q = self.quadrature
        value = Value(etype, text, rank, regions, "point", points=np.zeros((q.size,) + (3,) * rank))
        for region, chain, leaves, varying in plans:
            idx = q.points([region.attribute])
            per_point = any(v and (leaf in POINT_SYMBOLS or (leaf in self.overrides
                                                             and region.attribute in self.overrides[leaf][1]))
                            for leaf, v in zip(leaves, varying))
            point_elems = q.element[idx]
            if per_point:
                elems, expand = point_elems, None
            else:   # element values only: one evaluation per element, broadcast to its points
                elems, expand = np.unique(point_elems, return_inverse=True)
            inputs = [self._point_input(etype, region, leaf, idx if per_point else None, elems) if v
                      else self._uniform(etype, region, leaf) for leaf, v in zip(leaves, varying)]
            run = _compiled(etype, text, tuple(chain), tuple(leaves), varying)
            shape = (len(elems),) + (3,) * rank

            def evaluate(run=run, inputs=inputs, varying=varying, shape=shape, expand=expand) -> np.ndarray:
                out = np.zeros(shape)
                if shape[0]:
                    run(out, *[x() if v else x for x, v in zip(inputs, varying)])
                return out if expand is None else out[expand]

            value._evaluators.append((idx, evaluate))
        value.update()
        return value

    def _evaluate_region(self, etype: library.ElementType, text: str, region: Region, chain: list[str],
                         leaves: list[str]) -> np.ndarray:
        scope = {leaf: self._uniform(etype, region, leaf) for leaf in leaves}
        try:
            for name in chain:
                scope[name] = ex.evaluate(etype.expressions[name].text, scope)
            return np.asarray(ex.evaluate(text, scope), dtype=float)
        except ex.ExpressionError as err:
            raise ModelError(f"TYPE {region.type_id}: {text}: {err}") from None

    def update(self, values: Iterable[Value] | None = None) -> None:
        """Re-evaluates the point values (element loads, overrides) - all, or @p values - and refreshes the MFEM
        coefficients made of them."""
        chosen = list(self._values.values()) if values is None else list(values)
        for value in chosen:
            if value.level == "point":
                value.update()
        ids = {id(v) for v in chosen}
        for deps, refresh in self._refreshers:
            if values is None or deps & ids:
                refresh()

    # ---- MFEM coefficients --------------------------------------------------------------------------------------

    def mfem(self, value: Value, transform: Callable[[np.ndarray], np.ndarray] | None = None) -> Any:
        """The MFEM coefficient of ``transform(value)``: @p transform maps 3D values with a leading batch axis to
        what the integrator takes (scalars, vectors, square matrices); linear (zero outside the regions stays zero)."""
        return self.mfem_sum([(value, transform)], drop_zero=False)

    def mfem_sum(self, parts: list[tuple[Value, Callable[[np.ndarray], np.ndarray] | None]],
                 drop_zero: bool = True) -> Any | None:
        """The MFEM coefficient of the sum of ``transform(value)`` over @p parts (the kernels of one block of one
        form); None when the sum vanishes everywhere (@p drop_zero: relative to its terms, over all the ranks).
        Collective."""
        parts = [(v, t or (lambda a: a)) for v, t in parts]
        comm = self.model.mesh.GetComm()

        def global_max(x: float) -> float:
            return comm.allreduce(x, op=MPI.MAX) if hasattr(comm, "allreduce") else x

        # region values (one per region) unless a part is a point value or its transform depends on the point
        if all(v.level == "region" and not getattr(t, "pointwise", False) for v, t in parts):
            data: dict[int, np.ndarray] = {}
            scale = 0.0
            for v, t in parts:
                attrs = [r.attribute for r in v.regions]
                values = np.asarray(t(np.stack([v.region_values[a] for a in attrs])), dtype=float)
                for a, x in zip(attrs, values):
                    data[a] = data.get(a, 0.0) + x
                scale = max(scale, float(np.abs(values).max(initial=0.0)))
            size = max((float(np.abs(x).max(initial=0.0)) for x in data.values()), default=0.0)
            if drop_zero and global_max(size) <= 1e-12 * global_max(scale):
                return None
            return self._piecewise(data, np.shape(next(iter(data.values()))))

        def compute() -> tuple[np.ndarray, float]:
            total, scale = None, 0.0
            for v, t in parts:
                x = np.asarray(t(v.points if v.level == "point" else self._region_points(v)), dtype=float)
                scale = max(scale, float(np.abs(x).max(initial=0.0)))
                total = x if total is None else total + x
            return total, scale

        data, scale = compute()
        if drop_zero and global_max(float(np.abs(data).max(initial=0.0))) <= 1e-12 * global_max(scale):
            return None
        shape = data.shape[1:]
        if len(shape) == 2 and shape[0] != shape[1]:
            raise ModelError(f"a {shape[0]} x {shape[1]} matrix coefficient (square only)")
        space = self.quadrature.space
        if len(shape) <= 1:
            qf = self._keep(mfem.QuadratureFunction(space, shape[0] if shape else 1))
            qfs = [(qf, (slice(None),) + (() if not shape else (slice(None),)))]
            coeff = (mfem.QuadratureFunctionCoefficient(qf) if not shape
                     else mfem.VectorQuadratureFunctionCoefficient(qf))
        else:
            n = shape[0]
            coeff = mfem.MatrixArrayCoefficient(n)
            qfs = []
            for i in range(n):
                for j in range(n):
                    qf = self._keep(mfem.QuadratureFunction(space, 1))
                    coeff.Set(i, j, self._keep(mfem.QuadratureFunctionCoefficient(qf)), False)
                    qfs.append((qf, (slice(None), i, j)))

        def refresh(d: np.ndarray | None = None) -> None:
            d = compute()[0] if d is None else d
            for qf, index in qfs:
                qf.GetDataArray()[:] = d[index].reshape(-1)

        refresh(data)
        self._refreshers.append((frozenset(id(v) for v, _ in parts), refresh))
        return self._keep(coeff)

    def _region_points(self, value: Value) -> np.ndarray:
        """The region values of a value spread on the quadrature points (zero outside its regions)."""
        q = self.quadrature
        out = np.zeros((q.size,) + (3,) * value.rank)
        for r in value.regions:
            out[q.points([r.attribute])] = value.region_values[r.attribute]
        return out

    def _piecewise(self, values: dict[int, np.ndarray], shape: tuple[int, ...]) -> Any:
        n_attr = max([len(self.model.regions), *values]) if values else len(self.model.regions)
        if not shape:
            v = np.zeros(n_attr)
            for a, x in values.items():
                v[a - 1] = float(x)
            vec = self._keep(mfem.Vector(v))
            return self._keep(mfem.PWConstCoefficient(vec))
        if len(shape) == 1:
            pw = mfem.PWVectorCoefficient(shape[0])
            for a, x in values.items():
                c = mfem.VectorConstantCoefficient(self._keep(mfem.Vector(np.array(x, dtype=float))))
                pw.UpdateCoefficient(a, self._keep(c))
            return self._keep(pw)
        if shape[0] != shape[1]:
            raise ModelError(f"a {shape[0]} x {shape[1]} matrix coefficient (square only)")
        pw = mfem.PWMatrixCoefficient(shape[0])
        for a, x in values.items():
            m = self._keep(mfem.DenseMatrix(np.ascontiguousarray(x, dtype=float)))
            pw.UpdateCoefficient(a, self._keep(mfem.MatrixConstantCoefficient(m)))
        return self._keep(pw)


# --------------------------------------------------------------------------------------------------------------------

def _rotate(value: np.ndarray, rotation: np.ndarray | None) -> Any:
    """A parameter of the element coordinate system in global coordinates (R v, R T R^T)."""
    if value.ndim == 0:
        return float(value)
    if rotation is None:
        raise ModelError("a region parameter with varying element coordinate systems taken as a region value")
    return rotation @ value if value.ndim == 1 else rotation @ value @ rotation.T


def _rotate_many(values: np.ndarray, rotations: np.ndarray) -> np.ndarray:
    """Per row: R v (vectors) or R T R^T (tensors); scalars unchanged."""
    if values.ndim == 1:
        return values
    if values.ndim == 2:
        return np.einsum("nij,nj->ni", rotations, values)
    return np.einsum("nij,njk,nlk->nil", rotations, values, rotations)


def _rank(etype: library.ElementType, text: str) -> int:
    """The rank of an expression (declared for a name, else its dummy evaluation by the library)."""
    name = text.strip()
    if name in etype.expressions:
        return etype.expressions[name].rank
    if name in etype.parameters:
        return etype.parameters[name].rank
    return library.expression_rank(etype, text)


_COMPILED: dict[tuple, Callable] = {}


def _compiled(etype: library.ElementType, text: str, chain: tuple[str, ...], leaves: tuple[str, ...],
              varying: tuple[bool, ...]) -> Callable:
    """``run(out, *inputs)``: out[i] = text at point i, the varying inputs indexed per point (numba, cached)."""
    key = (etype.name, text, chain, leaves, varying)
    if key not in _COMPILED:
        from numba import njit
        namespace: dict[str, Any] = dict(ex.NAMESPACE)
        body = [f"def _f({', '.join(leaves)}):"]
        body += [f"    {name} = {etype.expressions[name].text}" for name in chain]
        body.append(f"    return {text}")
        exec("\n".join(body), namespace)  # noqa: S102 - the element library's own expressions
        namespace["_f"] = njit(namespace["_f"])
        args = [f"a{k}" for k in range(len(leaves))]
        call = ", ".join(f"a{k}[i]" if v else f"a{k}" for k, v in enumerate(varying))
        run = [f"def _run(out, {', '.join(args)}):",
               "    for i in range(out.shape[0]):",
               f"        out[i] = _f({call})"]
        exec("\n".join(run), namespace)  # noqa: S102
        _COMPILED[key] = njit(namespace["_run"])
    return _COMPILED[key]
