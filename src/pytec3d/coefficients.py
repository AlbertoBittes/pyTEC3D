"""The coefficients of the kernels: expressions of the element types evaluated on the model, as MFEM coefficients.

A kernel coefficient is an expression of the formulation (the model's element type, ``"lz * nu"``). On a set of
regions it is a :class:`Value`, always the full 3D value (a number, a 3-vector, a 3 x 3 tensor) in global coordinates,
at one of two levels:

* ``region``: one value per region, evaluated once with NumPy - constants, material properties and expressions of
  them;
* ``point``: one value per quadrature point, evaluated by numba-compiled code (the expressions translated as they are:
  ``@``, ``np.linalg``, ``a if c else b``) - needed as soon as the value reads an element load, a vector / tensor
  material property in a curvilinear frame (its rotation varies per element), the coordinates ``x``, ``y``, ``z``,
  ``r`` or a
  point override (the secant / tangent of a nonlinear law). Per region, the compiled code runs once per element when
  only element values vary (loads, rotated parameters: broadcast to the element's points), else once per point.

The level is decided over all the ranks (``value`` is collective). The values are evaluated when they are built (the
model is loaded: its materials are fixed); a point value is *dynamic* when it reads an element load or a point override
(a law): only those are re-evaluated by ``update`` - the coefficients of linear materials are computed once.

Material properties are given in the material's frame (Model.frame: its ``coordinate_system``) and rotated to global
before the expressions are evaluated (vector R v, tensor R T R^T): ``sigma[:, 2]`` is the global z column. A Cartesian
frame is one rotation (region values stay region values), a curvilinear one a rotation per element at its centre
(evaluated once). The element loads (Js, ...) of a material's elements are in its frame too: rotated the same way at
every update (a coil current in cylindrical components).

``Coefficients.mfem(value, transform)`` makes the MFEM coefficient of a linear ``transform`` of the 3D value (the
projection of the kernel lowering, a batched NumPy function; identity by default): region values become piecewise
constant coefficients (PWConst / PWVector / PWMatrixCoefficient), point values QuadratureFunction coefficients on the
model's :class:`Quadrature` (a matrix: a MatrixArrayCoefficient of scalar ones). The integrators using point
coefficients must integrate with ``Quadrature.rule(geometry)``: a QuadratureFunction coefficient reads its values by
point index. ``Coefficients.update()`` re-evaluates the dynamic point values in place (element loads, law
overrides).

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
from .quadrature import Quadrature

#: the symbols of the quadrature points (r: the radius of an axisymmetric model, the distance to the axis in 3D, x in
#: 2D; e_r, e_phi, e_a: the cylindrical frame of a 3D axisymmetric one)
POINT_SYMBOLS = ("x", "y", "z", "r", *library.FRAME_VECTORS)
_BUILTINS = frozenset(ex.NAMESPACE)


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
    dynamic: bool = False                                     # reads element loads / point overrides (laws)
    _evaluators: list[tuple[np.ndarray, Callable[[], np.ndarray]]] = field(default_factory=list, repr=False)

    def update(self) -> None:
        if not self.dynamic:
            return
        for idx, evaluate in self._evaluators:
            self.points[idx] = evaluate()


class Coefficients:
    """Evaluates the expressions of the element types on a model and makes their MFEM coefficients (kept alive)."""

    def __init__(self, model: Model, quadrature: Quadrature | None = None):
        self.etype = model.element_type   # (the model is loaded)
        self.model = model
        self.quadrature = quadrature or Quadrature(model)
        self.keep: list[Any] = []
        #: point overrides: name -> (values on every point, attributes where they replace the expression)
        self.overrides: dict[str, tuple[np.ndarray, frozenset[int]]] = {}
        self._parameters = {r.attribute: model.region_parameters(r) for r in model.regions}
        #: the frame of each region's material (_frame)
        self._frames: dict[int, tuple[str, Any]] = {}
        self._values: dict[tuple, Value] = {}
        self._matrices: dict[tuple, np.ndarray] = {}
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
                    raise ModelError(f"MATERIAL {region.material}: '{name}' is not defined in the {region.domain} "
                                     "domain")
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
        return p.source == "element" or (p.rank > 0 and self._frame(region)[0] == "elements")

    def _uniform(self, etype: library.ElementType, region: Region, leaf: str) -> Any:
        """The value of a leaf constant in the region (parameters rotated to global)."""
        if leaf in etype.constants:
            return etype.constants[leaf]
        if leaf == "lz" and etype.geometry == "planar":
            return self.model.lz
        p = etype.parameters.get(leaf)
        if p is None:
            raise ModelError(f"MATERIAL {region.material}: unknown symbol '{leaf}' of {etype.name}")
        params = self._parameters[region.attribute]
        if leaf not in params:
            raise ModelError(f"MATERIAL {region.material} ({region.domain}): the property '{leaf}' is undefined, "
                             f"{etype.name} needs it in the {region.domain} domain")
        if p.rank == 0:   # (a number: the same in every frame)
            return np.asarray(params[leaf], dtype=float)
        kind, rotation = self._frame(region)
        if kind == "elements":
            raise ModelError(f"MATERIAL {region.material}: '{leaf}' in a curvilinear frame taken as a region value")
        return _rotate(np.asarray(params[leaf], dtype=float), rotation)

    def _frame(self, region: Region) -> tuple[str, Any]:
        """The frame of a region's material: ("constant", R) - the global system (R None) or a Cartesian one - or
        ("elements", R) - a curvilinear one, one rotation per element at its centre (R: every local element, 3, 3,
        the identity outside the region; local to global, evaluated once)."""
        if region.attribute not in self._frames:
            from pytec3d.coordinate_system import CartesianCoordinateSystem
            cs = self.model.frame(region)
            if cs is None:
                self._frames[region.attribute] = ("constant", None)
            elif isinstance(cs, CartesianCoordinateSystem):
                self._frames[region.attribute] = ("constant", np.asarray(cs.local_to_global_cart, dtype=float))
            else:
                ne = self.model.mesh.GetNE()
                rotations = np.tile(np.eye(3), (ne, 1, 1))
                rows = np.nonzero(self.model.attributes == region.attribute)[0]
                if rows.size:
                    centres = self.model.topology.centres("elem")[rows]
                    centres = np.hstack([centres, np.zeros((rows.size, 3 - centres.shape[1]))])
                    rotations[rows] = cs.local_to_global_matrices(centres)
                self._frames[region.attribute] = ("elements", rotations)
        return self._frames[region.attribute]

    def _point_input(self, etype: library.ElementType, region: Region, leaf: str, idx: np.ndarray | None,
                     elems: np.ndarray) -> Callable[[], np.ndarray]:
        """A function giving the values of a varying leaf (re-read at every update) on the points @p idx and their
        elements @p elems, or per element (@p idx None: @p elems the elements)."""
        q = self.quadrature
        if leaf in POINT_SYMBOLS:
            values = q.symbol(leaf)
            return lambda: np.ascontiguousarray(values[idx])
        if leaf in self.overrides and region.attribute in self.overrides[leaf][1]:
            return lambda: np.ascontiguousarray(self.overrides[leaf][0][idx], dtype=float)
        p = etype.parameters[leaf]
        if p.source == "element":   # element loads: in the material's frame too, rotated at every update
            kind, rotation = self._frame(region)

            def element_load() -> np.ndarray:
                values = np.asarray(self.model.element_loads[leaf], dtype=float)[elems]
                if p.rank and rotation is not None:
                    values = _rotate_many(values, rotation[elems] if kind == "elements"
                                          else np.broadcast_to(rotation, (len(elems), 3, 3)))
                return np.ascontiguousarray(values)
            return element_load
        if leaf not in self._parameters[region.attribute]:
            self._uniform(etype, region, leaf)   # (raises: undefined)
        raw = np.asarray(self._parameters[region.attribute][leaf], dtype=float)
        rotations = self._frame(region)[1][elems]   # the rotation of each element (of each point's element)
        values = np.ascontiguousarray(_rotate_many(np.broadcast_to(raw, (len(elems),) + raw.shape), rotations))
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
            value.dynamic |= any(self._dynamic(etype, region, leaf) for leaf, v in zip(leaves, varying) if v)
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
        dynamic, value.dynamic = value.dynamic, True
        value.update()   # (once, then only if dynamic)
        value.dynamic = dynamic
        return value

    def is_dynamic(self, etype: library.ElementType, text: str, region: Region) -> bool:
        """Whether an expression changes after the model is loaded in a region (it reads an element load or a point
        override: a nonlinear law)."""
        _, leaves = self._closure(etype, text, region)
        return any(self._dynamic(etype, region, leaf) for leaf in leaves)

    def _dynamic(self, etype: library.ElementType, region: Region, leaf: str) -> bool:
        """Whether a leaf symbol changes after the model is loaded: an element load or a point override."""
        if leaf in self.overrides and region.attribute in self.overrides[leaf][1]:
            return True
        p = etype.parameters.get(leaf)
        return p is not None and p.source == "element"

    def _evaluate_region(self, etype: library.ElementType, text: str, region: Region, chain: list[str],
                         leaves: list[str]) -> np.ndarray:
        scope = {leaf: self._uniform(etype, region, leaf) for leaf in leaves}
        try:
            for name in chain:
                scope[name] = ex.evaluate(etype.expressions[name].text, scope)
            return np.asarray(ex.evaluate(text, scope), dtype=float)
        except ex.ExpressionError as err:
            raise ModelError(f"MATERIAL {region.material}: {text}: {err}") from None

    def matrix(self, etype: library.ElementType, text: str) -> np.ndarray:
        """A matrix expression of the geometry (the map L of an expanded operand: library.Part): one matrix (rows,
        columns) when it is constant, else its value at every quadrature point (points, rows, columns); evaluated
        once."""
        key = ("matrix", etype.name, text)
        if key not in self._matrices:
            chain: list[str] = []
            leaves: set[str] = set()

            def visit(name: str) -> None:
                if name in _BUILTINS or name in chain or name in leaves:
                    return
                e = etype.expressions.get(name)
                if e is None:
                    leaves.add(name)
                    return
                for s in sorted(e.symbols):
                    visit(s)
                chain.append(name)

            for n in sorted(ex.names(text)):
                visit(n)
            ordered = sorted(leaves)
            q = self.quadrature

            def constant(leaf: str) -> Any:
                if leaf in etype.constants:
                    return etype.constants[leaf]
                if leaf == "lz":
                    return self.model.lz
                raise ModelError(f"{etype.name}: the map {text} reads '{leaf}' (geometry symbols and constants only)")

            if not set(ordered) & set(POINT_SYMBOLS):
                scope = {leaf: constant(leaf) for leaf in ordered}
                for name in chain:
                    scope[name] = ex.evaluate(etype.expressions[name].text, scope)
                out = np.asarray(ex.evaluate(text, scope), dtype=float)
            else:
                inputs = [q.symbol(leaf) if leaf in POINT_SYMBOLS else constant(leaf) for leaf in ordered]
                varying = tuple(leaf in POINT_SYMBOLS for leaf in ordered)
                shape = np.shape(library.expression_value(etype, text))
                out = np.zeros((q.size,) + shape)
                if q.size:
                    run = _compiled(etype, text, tuple(chain), tuple(ordered), varying)
                    run(out, *[np.ascontiguousarray(x) if v else x for x, v in zip(inputs, varying)])
            self._matrices[key] = out
        return self._matrices[key]

    def update(self, values: Iterable[Value] | None = None) -> None:
        """Re-evaluates the dynamic point values (element loads, overrides) - all, or those of @p values - and
        refreshes the MFEM coefficients made of them."""
        chosen = [v for v in (self._values.values() if values is None else values) if v.dynamic]
        for value in chosen:
            value.update()
        ids = {id(v) for v in chosen}
        for deps, refresh in self._refreshers:
            if deps & ids:
                refresh()

    # ---- MFEM coefficients --------------------------------------------------------------------------------------

    def mfem(self, value: Value, transform: Callable[[np.ndarray], np.ndarray] | None = None) -> Any:
        """The MFEM coefficient of ``transform(value)``: @p transform maps 3D values with a leading batch axis to
        what the integrator takes (scalars, vectors, square matrices); linear (zero outside the regions stays zero)."""
        return self.mfem_sum([(value, transform)], drop_zero=False)

    def mfem_sum(self, parts: list[tuple[Value, Callable[[np.ndarray], np.ndarray] | None]],
                 drop_zero: bool = True) -> Any | None:
        """The MFEM coefficient of the sum of ``transform(value)`` over @p parts (the kernels of one block of one
        form); None when the sum vanishes everywhere (@p drop_zero: relative to its terms, over all the ranks) - never
        when a part is dynamic (an element load, a law: zero when the forms are built, set after the model is
        loaded). Collective."""
        drop_zero = drop_zero and not any(v.dynamic for v, _ in parts)
        parts = [(v, t or (lambda a, idx=None: a)) for v, t in parts]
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

        q = self.quadrature
        # the points of each part's regions: a value is zero elsewhere (its transform evaluated there only)
        where = [q.points([r.attribute for r in v.regions]) for v, _ in parts]

        def compute() -> tuple[np.ndarray, float]:
            total, scale = None, 0.0
            for (v, t), idx in zip(parts, where):
                values = v.points[idx] if v.level == "point" else self._region_points(v)[idx]
                x = np.asarray(t(values, idx), dtype=float)
                scale = max(scale, float(np.abs(x).max(initial=0.0)))
                if total is None:
                    total = np.zeros((q.size,) + x.shape[1:])
                total[idx] += x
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
    """A material property of the material's frame in global coordinates (R v, R T R^T; R None: global)."""
    if value.ndim == 0:
        return float(value)
    if rotation is None:
        return value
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
    """``run(out, *inputs)``: out[i] = text at point i, the varying inputs indexed per point (numba: compiled once
    per machine, jit.py)."""
    key = (etype.name, text, chain, leaves, varying)
    if key not in _COMPILED:
        from . import jit
        args = [f"a{k}" for k in range(len(leaves))]
        call = ", ".join(f"a{k}[i]" if v else f"a{k}" for k, v in enumerate(varying))
        source = [ex.NAMESPACE_SOURCE, jit.JIT, f"def _f({', '.join(leaves)}):"]
        source += [f"    {name} = {etype.expressions[name].text}" for name in chain]
        source += [f"    return {text}", "", jit.JIT, f"def _run(out, {', '.join(args)}):",
                   "    for i in range(out.shape[0]):", f"        out[i] = _f({call})", ""]
        _COMPILED[key] = jit.load("\n".join(source))._run
    return _COMPILED[key]
