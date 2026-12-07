"""The coefficients of the kernels: expressions of the element types evaluated on the model, as MFEM coefficients.
Internal to pyTEC3D.

A kernel coefficient is an expression of the formulation (the model's element type, ``"lz * nu"``). On a set of
regions it is a :class:`Value`, always the full 3D value (a number, a 3-vector, a 3 x 3 tensor) in global
coordinates, at one of two levels:

* ``region``: one value per region, evaluated once with NumPy - constants, material properties and expressions of
  them;
* ``point``: one value per quadrature point, evaluated by numba-compiled code (the expressions translated as they are:
  ``@``, ``np.linalg``, ``a if c else b``) - needed as soon as the value reads an element load, a vector / tensor
  material property in a curvilinear frame (its rotation varies per element), the coordinates ``x``, ``y``, ``z``,
  ``r`` or a point override (the secant / tangent of a nonlinear law). Per region, the compiled code runs once per
  element when only element values vary (loads, rotated parameters: broadcast to the element's points), else once per
  point.

The level is decided over all the ranks (``value`` is collective). The values are evaluated when they are built (the
model is loaded: its materials are fixed); a point value is *dynamic* when it reads an element load or a point override
(a law): only those are re-evaluated by ``update`` - the coefficients of linear materials are computed once.

Material properties are given in the elements' frame (the material's orientation) and rotated to global before
the expressions are evaluated (vector R v, tensor R T R^T): ``sigma[:, 2]`` is the global z column. A region in one
Cartesian frame has one rotation (region values stay region values); a curvilinear frame, or several frames in a region,
a rotation per element at its centre (evaluated once). The element loads (Js, ...) are in the elements' frame too:
rotated the same way at every update (a coil current in cylindrical components).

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
from typing import Any, ClassVar, NamedTuple

import numpy as np

from . import _library
from ._expressions import Expressions
from ._jit import JitCache
from ._mfem import MPI, mfem
from ._native import Native
from ._quadrature import Quadrature
from .coordinate_system import CartesianCoordinateSystem
from .errors import ExpressionError, ModelError
from .model import Model, Region

#: A function of a batch of 3D values (leading axis: the batch), giving what an integrator takes.
_Transform = Callable[[np.ndarray], np.ndarray]


@dataclass
class Value:
    """An expression of an element type on some regions: its 3D value per region or per quadrature point."""

    #: The element type defining the expression.
    etype: _library.ElementType
    #: The expression.
    text: str
    #: Its rank: 0 a number, 1 a 3-vector, 2 a 3 x 3 tensor.
    rank: int
    #: The regions it is evaluated on, by attribute.
    regions: tuple[Region, ...]
    #: "region" (one value per region, in ``region_values``) or "point" (one per quadrature point, in ``points``).
    level: str
    #: Region level: the value of each region, by attribute.
    region_values: dict[int, np.ndarray] = field(default_factory=dict)
    #: Point level: shape (points, 3, ...), the value at every quadrature point of the model, zero outside the regions.
    points: np.ndarray | None = None
    #: Whether it reads element loads or point overrides (laws): re-evaluated by :meth:`update`.
    dynamic: bool = False
    #: Point level: per region, its points and the function evaluating the value on them.
    _evaluators: list[tuple[np.ndarray, Callable[[], np.ndarray]]] = field(default_factory=list, repr=False)

    def update(self) -> None:
        """Re-evaluate the point values of a dynamic value, from the element loads and overrides as they are now."""
        if not self.dynamic:
            return
        for idx, evaluate in self._evaluators:
            self.points[idx] = evaluate()


class LeafKind(NamedTuple):
    """How a leaf symbol of an expression (a symbol that is not an expression) varies in a region."""

    #: It varies inside the region: the value is a point value.
    varying: bool
    #: It varies per quadrature point (coordinates, overrides), not only per element.
    per_point: bool
    #: It changes after the model is loaded (element loads, overrides).
    dynamic: bool


class Coefficients:
    """The expressions of the element types evaluated on a loaded model, and their MFEM coefficients (kept alive)."""

    #: The symbols of the quadrature points (r: the radius of an axisymmetric model, x).
    _POINT_SYMBOLS: ClassVar[tuple[str, ...]] = ("x", "y", "z", "r")
    #: The names every expression sees: never symbols of the element type.
    _BUILTINS: ClassVar[frozenset[str]] = frozenset(Expressions.NAMESPACE)
    #: The compiled point evaluations, by (element type, text, chain, leaves, varying), shared by all the instances.
    _compiled_runs: ClassVar[dict[tuple, Callable]] = {}

    def __init__(self, model: Model, quadrature: Quadrature | None = None) -> None:
        """Create the coefficients of a model.

        Args:
            model: The loaded model.
            quadrature: The quadrature points of the point values; default: that of the model's order.

        Raises:
            ModelError: If the model is not loaded.
        """
        if model.loaded is None:
            raise ModelError("the model is not loaded: System.load_model(model) first")
        #: The loaded model.
        self.model = model
        #: The quadrature points of the point values.
        self.quadrature = quadrature or Quadrature(model)
        #: The MFEM objects the coefficients refer to (PyMFEM does not keep them alive).
        self._kept: list[Any] = []
        #: The point overrides: name -> (values at every point, the attributes where they replace the expression).
        self._overrides: dict[str, tuple[np.ndarray, frozenset[int]]] = {}
        #: The material properties of each region, by attribute (in the elements' frame).
        self._parameters = {r.attribute: model._region_parameters(r) for r in model._regions}
        #: The frame of each region's elements, by attribute (see :meth:`_frame`).
        self._frames: dict[int, tuple[str, Any]] = self._region_frames()
        self._coil_directions()
        #: The values built, by (element type, text, attributes).
        self._values: dict[tuple, Value] = {}
        #: The matrices of the geometry built, by (element type, text).
        self._matrices: dict[tuple, np.ndarray] = {}
        #: The point coefficients: the ids of the values each one is made of, and its refresh.
        self._refreshers: list[tuple[frozenset[int], Callable[[], None]]] = []

    # ---- evaluation --------------------------------------------------------------------------------------------------

    def set_override(self, name: str, values: np.ndarray, regions: Iterable[Region]) -> None:
        """Replace an expression or a parameter by point values on some regions (the secant / tangent of a law).

        Values already built keep their level: set the overrides first.

        Args:
            name: The expression or parameter replaced.
            values: Shape (points, 3, ...): its value at every quadrature point of the model. Kept (not copied): the
                law writes into it, :meth:`update` reads it.
            regions: The regions where it is replaced.
        """
        self._overrides[name] = (values, frozenset(r.attribute for r in regions))

    def value(self, etype: _library.ElementType, text: str, regions: Iterable[Region]) -> Value:
        """The value of an expression on some regions, built once. Collective.

        Args:
            etype: The element type defining the expression.
            text: The expression.
            regions: The regions it is evaluated on.

        Returns:
            The value: at the region level unless a symbol it reads varies inside a region, on any rank.

        Raises:
            ModelError: If a symbol is not defined in a region's domain or a material property is missing.
        """
        regions = tuple(sorted(regions, key=lambda r: r.attribute))
        key = (etype.name, text, tuple(r.attribute for r in regions))
        if key not in self._values:
            self._values[key] = self._value(etype, text, regions)
        return self._values[key]

    def closure(self, etype: _library.ElementType, text: str, region: Region) -> tuple[list[str], list[str]]:
        """The symbols an expression reads in a region.

        Args:
            etype: The element type defining the expression.
            text: The expression.
            region: The region: its domain and overrides decide which expressions are expanded.

        Returns:
            The expressions it needs, in dependency order, and the leaf symbols (parameters, constants, coordinates,
            overridden expressions) it reads, sorted.

        Raises:
            ModelError: If an expression it needs is not defined in the region's domain.
        """
        overridden = {n for n, (_, attrs) in self._overrides.items() if region.attribute in attrs}
        chain: list[str] = []
        leaves: set[str] = set()
        seen: set[str] = set()

        def visit(name: str) -> None:
            if name in seen or name in self._BUILTINS:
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

        for n in sorted(Expressions.names(text)):
            visit(n)
        return chain, sorted(leaves)

    def is_dynamic(self, etype: _library.ElementType, text: str, region: Region) -> bool:
        """Whether an expression changes after the model is loaded, in a region.

        Args:
            etype: The element type defining the expression.
            text: The expression.
            region: The region.

        Returns:
            True if it reads an element load or a point override (a nonlinear law).
        """
        _, leaves = self.closure(etype, text, region)
        return any(self._leaf_kind(etype, region, leaf).dynamic for leaf in leaves)

    def matrix(self, etype: _library.ElementType, text: str) -> np.ndarray:
        """A matrix expression of the geometry (the map L of an expanded operand: _library.Part), built once.

        Args:
            etype: The element type defining the expression.
            text: The expression: of the geometry symbols and the constants only.

        Returns:
            Shape (rows, columns) when it is constant, else (points, rows, columns): its value at every quadrature
            point.

        Raises:
            ModelError: If it reads a symbol other than the geometry symbols and the constants.
        """
        key = (etype.name, text)
        if key in self._matrices:
            return self._matrices[key]
        chain: list[str] = []
        leaves: set[str] = set()

        def visit(name: str) -> None:
            if name in self._BUILTINS or name in chain or name in leaves:
                return
            e = etype.expressions.get(name)
            if e is None:
                leaves.add(name)
                return
            for s in sorted(e.symbols):
                visit(s)
            chain.append(name)

        for n in sorted(Expressions.names(text)):
            visit(n)
        ordered = sorted(leaves)

        def constant(leaf: str) -> Any:
            if leaf in etype.constants:
                return etype.constants[leaf]
            if leaf == "lz":
                return self.model.lz
            raise ModelError(f"{etype.name}: the map {text} reads '{leaf}' (geometry symbols and constants only)")

        q = self.quadrature
        if not set(ordered) & set(self._POINT_SYMBOLS):
            scope = {leaf: constant(leaf) for leaf in ordered}
            for name in chain:
                scope[name] = Expressions.evaluate(etype.expressions[name].text, scope)
            out = np.asarray(Expressions.evaluate(text, scope), dtype=float)
        else:
            inputs = [q.symbol(leaf) if leaf in self._POINT_SYMBOLS else constant(leaf) for leaf in ordered]
            varying = tuple(leaf in self._POINT_SYMBOLS for leaf in ordered)
            out = np.zeros((q.size,) + np.shape(etype.expression_value(text)))
            if q.size:
                run = self._compiled(etype, text, tuple(chain), tuple(ordered), varying)
                run(out, *[np.ascontiguousarray(x) if v else x for x, v in zip(inputs, varying)])
        self._matrices[key] = out
        return out

    def point_values(self, value: Value) -> np.ndarray:
        """A value at every quadrature point of the model, whatever its level.

        Args:
            value: A value of these coefficients.

        Returns:
            Shape (points, 3, ...): its values (a point value: its own array, not a copy), zero outside its regions.
        """
        if value.level == "point":
            return value.points
        q = self.quadrature
        out = np.zeros((q.size,) + (3,) * value.rank)
        for r in value.regions:
            out[q.points([r.attribute])] = value.region_values[r.attribute]
        return out

    def update(self, values: Iterable[Value] | None = None) -> None:
        """Re-evaluate the dynamic point values and refresh the MFEM coefficients made of them.

        Args:
            values: The values to update; default: all. Those that are not dynamic are skipped.
        """
        chosen = [v for v in (self._values.values() if values is None else values) if v.dynamic]
        for value in chosen:
            value.update()
        ids = {id(v) for v in chosen}
        for deps, refresh in self._refreshers:
            if deps & ids:
                refresh()

    # ---- MFEM coefficients --------------------------------------------------------------------------------------

    def mfem(self, value: Value, transform: _Transform | None = None) -> Any:
        """The MFEM coefficient of a transform of a value. Collective.

        Args:
            value: A value of these coefficients.
            transform: A linear map of batches of 3D values to what the integrator takes (scalars, vectors, square
                matrices); default: the identity.

        Returns:
            The coefficient: piecewise constant for a region value, a QuadratureFunction coefficient for a point value.

        Raises:
            ModelError: If the transform gives matrices that are not square.
        """
        return self.mfem_sum([(value, transform)], drop_zero=False)

    def mfem_sum(self, parts: list[tuple[Value, _Transform | None]], drop_zero: bool = True) -> Any | None:
        """The MFEM coefficient of a sum of transforms of values (the kernels of one block of one form). Collective.

        Args:
            parts: The values and their transforms (see :meth:`mfem`). A transform with a true ``pointwise``
                attribute depends on the point: it is called with the values and the point indices.
            drop_zero: Give None when the sum vanishes everywhere, relative to its terms and over all the ranks. Never
                done when a part is dynamic (an element load, a law: zero when the forms are built, set later).

        Returns:
            The coefficient (piecewise constant if every part is a region value with a transform independent of the
            point, else a QuadratureFunction coefficient refreshed by :meth:`update`), or None.

        Raises:
            ModelError: If the transforms give matrices that are not square.
        """
        drop_zero = drop_zero and not any(v.dynamic for v, _ in parts)
        parts = [(v, t or (lambda a, idx=None: a)) for v, t in parts]   # (default: the identity)
        comm = self.model.comm

        # region values: the sum per attribute, a piecewise constant coefficient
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
            if drop_zero and comm.allreduce(size, op=MPI.MAX) <= 1e-12 * comm.allreduce(scale, op=MPI.MAX):
                return None
            return self._piecewise(data, np.shape(next(iter(data.values()))))

        # point values: the sum at every quadrature point, QuadratureFunction coefficients refreshed by update
        q = self.quadrature
        # the points of each part's regions: a value is zero elsewhere (its transform evaluated there only)
        where = [q.points([r.attribute for r in v.regions]) for v, _ in parts]

        def compute() -> tuple[np.ndarray, float]:
            total, scale = None, 0.0
            for (v, t), idx in zip(parts, where):
                x = np.asarray(t(self.point_values(v)[idx], idx), dtype=float)
                scale = max(scale, float(np.abs(x).max(initial=0.0)))
                if total is None:
                    total = np.zeros((q.size,) + x.shape[1:])
                total[idx] += x
            return total, scale

        data, scale = compute()
        size = float(np.abs(data).max(initial=0.0))
        if drop_zero and comm.allreduce(size, op=MPI.MAX) <= 1e-12 * comm.allreduce(scale, op=MPI.MAX):
            return None
        shape = data.shape[1:]
        if len(shape) == 2 and shape[0] != shape[1]:
            raise ModelError(f"a {shape[0]} x {shape[1]} matrix coefficient (square only)")
        if len(shape) <= 1:   # a number or a vector: one QuadratureFunction
            qf = self._keep(mfem.QuadratureFunction(q.space, shape[0] if shape else 1))
            qfs = [(qf, (slice(None),) + (() if not shape else (slice(None),)))]
            coeff = Native.checked(qf)   # (raises when evaluated off the quadrature points)
        else:   # a matrix: a MatrixArrayCoefficient of one scalar QuadratureFunction per entry
            n = shape[0]
            coeff = mfem.MatrixArrayCoefficient(n)
            qfs = []
            for i in range(n):
                for j in range(n):
                    qf = self._keep(mfem.QuadratureFunction(q.space, 1))
                    coeff.Set(i, j, self._keep(Native.checked(qf)), False)
                    qfs.append((qf, (slice(None), i, j)))

        def refresh(d: np.ndarray | None = None) -> None:
            d = compute()[0] if d is None else d
            for qf, index in qfs:
                qf.GetDataArray()[:] = d[index].reshape(-1)

        refresh(data)
        self._refreshers.append((frozenset(id(v) for v, _ in parts), refresh))
        return self._keep(coeff)

    # ---- internals ---------------------------------------------------------------------------------------------------

    def _keep(self, *objects: Any) -> Any:
        """Keep MFEM objects alive as long as the coefficients (PyMFEM does not keep what a coefficient refers to).

        Args:
            *objects: The objects.

        Returns:
            The first one, so that a call can wrap the creation of an object.
        """
        self._kept.extend(objects)
        return objects[0]

    def _leaf_kind(self, etype: _library.ElementType, region: Region, leaf: str) -> LeafKind:
        """How a leaf symbol varies in a region.

        Args:
            etype: The element type defining the symbol.
            region: The region.
            leaf: The symbol: a coordinate, an overridden expression, a parameter (a material property or an element
                load) or a constant.

        Returns:
            Coordinates and overrides vary per point, element loads per element (and change after loading), vector and
            tensor material properties per element in a curvilinear frame; anything else is uniform in the region.
        """
        if leaf in self._POINT_SYMBOLS:
            return LeafKind(varying=True, per_point=True, dynamic=False)
        if leaf in self._overrides and region.attribute in self._overrides[leaf][1]:
            return LeafKind(varying=True, per_point=True, dynamic=True)
        p = etype.parameters.get(leaf)
        if p is not None and p.source == "element":
            return LeafKind(varying=True, per_point=False, dynamic=True)
        rotated = p is not None and p.rank > 0 and self._frame(region)[0] == "elements"
        return LeafKind(varying=rotated, per_point=False, dynamic=False)

    def _uniform(self, etype: _library.ElementType, region: Region, leaf: str) -> Any:
        """The value of a uniform leaf symbol in a region.

        Args:
            etype: The element type defining the symbol.
            region: The region.
            leaf: A constant of the element type, ``lz`` (planar), or a material property.

        Returns:
            The value; a material property rotated from the elements' frame to global.

        Raises:
            ModelError: If the symbol is unknown, the material does not define the property, or a vector / tensor
                property in a curvilinear frame is taken as uniform.
        """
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
        raw = np.asarray(params[leaf], dtype=float)
        if p.rank == 0:   # (a number: the same in every frame)
            return raw
        kind, rotation = self._frame(region)
        if kind == "elements":
            raise ModelError(f"MATERIAL {region.material}: '{leaf}' in a curvilinear frame taken as a region value")
        return raw if rotation is None else self._rotated(raw[None], rotation[None])[0]

    def _frame(self, region: Region) -> tuple[str, Any]:
        """The frame of a region's elements (see :meth:`_region_frames`)."""
        return self._frames[region.attribute]

    def _region_frames(self) -> dict[int, tuple[str, Any]]:
        """The frame of each region's elements (their coordinate systems: Model._frames). Collective.

        Returns:
            By attribute, the kind and the local-to-global rotation: ("constant", None) if every element of the region
            (over the ranks) is in the global system, ("constant", R) with R of shape (3, 3) if all are in one
            Cartesian system, else ("elements", R) with R of shape (local elements, 3, 3): the rotation of each
            element's system at its centre (the identity outside the region).
        """
        model = self.model
        frames, attributes = model._frames, model._attributes
        local = {r.attribute: np.unique(frames[attributes == r.attribute]).tolist() for r in model._regions}
        used = {a: sorted(set().union(*(d[a] for d in model.comm.allgather(local)))) for a in local}
        systems = model._coordinate_systems
        out: dict[int, tuple[str, Any]] = {}
        for a, ids in used.items():
            if ids in ([], [0]):
                out[a] = ("constant", None)
            elif len(ids) == 1 and self._constant_rotation(systems[ids[0]]) is not None:
                out[a] = ("constant", self._constant_rotation(systems[ids[0]]))
            else:
                rotations = np.tile(np.eye(3), (model.mesh.GetNE(), 1, 1))
                centres = model._spaces.element_centres()
                for k in ids:   # (every frame used over the ranks: a computed one solves collectively)
                    if k == 0:
                        continue
                    cs, rows = systems[k], np.nonzero((attributes == a) & (frames == k))[0]
                    constant = self._constant_rotation(cs)
                    if hasattr(cs, "element_matrices") and constant is None:   # (an orientation, a coil direction)
                        rotations[rows] = cs.element_matrices(model, rows)
                    elif len(rows) == 0:
                        continue
                    elif constant is not None:
                        rotations[rows] = constant
                    else:
                        c = np.hstack([centres[rows], np.zeros((len(rows), 3 - centres.shape[1]))])
                        rotations[rows] = cs.local_to_global_matrices(c)
                out[a] = ("elements", rotations)
        return out

    def _coil_directions(self) -> None:
        """The current directions of the stranded coils of a 3D formulation, made discretely solenoidal
        (_solenoidal.py): T replaced by its point values on their regions (global coordinates). A computed direction
        (a material with a ``direction``: _coil_direction.py) is solved first; a given one (a vector, Azimuthal: T in
        the elements' frame) is rotated to global coordinates. Collective."""
        from ._coil_direction import CoilDirection
        from ._solenoidal import solenoidal
        from .materials import ComputedDirection
        model = self.model
        if model.mesh.Dimension() != 3 or "T" not in model.element_type.parameters:
            return
        materials = model.data.get("materials", {})
        local = {(r.material, r.attribute) for r in model._regions if r.domain == "STRANDED_COIL"}
        pairs = sorted(set().union(*model.comm.allgather(local)))   # (every rank solves every coil: collective)
        coils = sorted({m for m, _ in pairs})
        if not coils:
            return
        q = self.quadrature
        values = np.zeros((q.size, 3))
        regions = [r for r in model._regions if r.material in coils]
        for mid in coils:
            spec = materials.get(str(mid), {}).get("direction")
            if spec is not None:
                values += CoilDirection(mid, ComputedDirection(**dict(spec))).point_values(model, q)
                continue
            t = np.zeros((model.mesh.GetNE(), 3))
            for r in (r for r in regions if r.material == mid):
                local = np.asarray(self._parameters[r.attribute].get("T", np.zeros(3)), dtype=float).reshape(3)
                kind, R = self._frame(r)
                rows = model._attributes == r.attribute
                if R is None:
                    t[rows] = local
                elif kind == "constant":
                    t[rows] = R @ local
                else:
                    t[rows] = R[rows] @ local
            values += solenoidal(model, q, t[q.element], [a for m, a in pairs if m == mid])
        self.set_override("T", values, regions)

    @staticmethod
    def _constant_rotation(frame: Any) -> np.ndarray | None:
        """The rotation of a frame that is the same everywhere (a Cartesian coordinate system, a Rotation), else
        None."""
        if isinstance(frame, CartesianCoordinateSystem):
            return np.asarray(frame.local_to_global_cart, dtype=float)
        constant = getattr(frame, "constant", None)
        return None if constant is None else np.asarray(constant, dtype=float)

    def _point_input(self, etype: _library.ElementType, region: Region, leaf: str, idx: np.ndarray | None,
                     elems: np.ndarray) -> Callable[[], np.ndarray]:
        """The function giving the values of a varying leaf symbol in a region, called at every update.

        Args:
            etype: The element type defining the symbol.
            region: The region.
            leaf: The symbol (varying: see :meth:`_leaf_kind`).
            idx: The quadrature points of the region, or None for values per element.
            elems: The element of each point of ``idx``, or (``idx`` None) the elements of the region.

        Returns:
            A function without arguments giving the contiguous values, one row per point or per element: coordinates
            and overrides read now, element loads read and rotated at each call, rotated material properties computed
            once.
        """
        if leaf in self._POINT_SYMBOLS:
            values = self.quadrature.symbol(leaf)
            return lambda: np.ascontiguousarray(values[idx])
        if leaf in self._overrides and region.attribute in self._overrides[leaf][1]:
            return lambda: np.ascontiguousarray(self._overrides[leaf][0][idx], dtype=float)
        p = etype.parameters[leaf]
        kind, rotation = self._frame(region)
        if p.source == "element":   # element loads: in the elements' frame too, rotated at every update

            def element_load() -> np.ndarray:
                values = np.asarray(self.model._element_loads[leaf], dtype=float)[elems]
                if p.rank and rotation is not None:
                    values = self._rotated(values, rotation[elems] if kind == "elements"
                                           else np.broadcast_to(rotation, (len(elems), 3, 3)))
                return np.ascontiguousarray(values)
            return element_load
        if leaf not in self._parameters[region.attribute]:
            self._uniform(etype, region, leaf)   # (raises: undefined)
        raw = np.asarray(self._parameters[region.attribute][leaf], dtype=float)
        values = np.ascontiguousarray(self._rotated(np.broadcast_to(raw, (len(elems),) + raw.shape), rotation[elems]))
        return lambda: values

    def _value(self, etype: _library.ElementType, text: str, regions: tuple[Region, ...]) -> Value:
        """Build the value of an expression on some regions. Collective.

        Args:
            etype: The element type defining the expression.
            text: The expression.
            regions: The regions, sorted by attribute.

        Returns:
            The value (see :meth:`value`), evaluated.
        """
        # per region: the expressions needed, the leaf symbols read and how each one varies
        plans = []
        for region in regions:
            chain, leaves = self.closure(etype, text, region)
            plans.append((region, chain, leaves, [self._leaf_kind(etype, region, leaf) for leaf in leaves]))
        # the same level on every rank (a rank may see constant coordinate systems where another does not)
        local = int(any(k.varying for *_, kinds in plans for k in kinds))
        if not self.model.comm.allreduce(local, op=MPI.MAX):   # region level: NumPy, once per region
            values = {r.attribute: self._evaluate_region(etype, text, r, chain, leaves)
                      for r, chain, leaves, _ in plans}
            rank = int(np.ndim(next(iter(values.values())))) if values else self._rank(etype, text)
            return Value(etype, text, rank, regions, "region", region_values=values)
        # point level: per region, a compiled evaluation on its points (or its elements, broadcast to their points)
        rank = self._rank(etype, text)
        q = self.quadrature
        value = Value(etype, text, rank, regions, "point", points=np.zeros((q.size,) + (3,) * rank))
        for region, chain, leaves, kinds in plans:
            value.dynamic |= any(k.dynamic for k in kinds)
            idx = q.points([region.attribute])
            per_point = any(k.per_point for k in kinds)
            point_elems = q.element[idx]
            if per_point:
                elems, expand = point_elems, None
            else:   # element values only: one evaluation per element, broadcast to its points
                elems, expand = np.unique(point_elems, return_inverse=True)
            varying = tuple(k.varying for k in kinds)
            inputs = [self._point_input(etype, region, leaf, idx if per_point else None, elems) if v
                      else self._uniform(etype, region, leaf) for leaf, v in zip(leaves, varying)]
            run = self._compiled(etype, text, tuple(chain), tuple(leaves), varying)
            shape = (len(elems),) + (3,) * rank

            def evaluate(run=run, inputs=inputs, varying=varying, shape=shape, expand=expand) -> np.ndarray:
                out = np.zeros(shape)
                if shape[0]:
                    run(out, *[x() if v else x for x, v in zip(inputs, varying)])
                return out if expand is None else out[expand]

            value._evaluators.append((idx, evaluate))
        # evaluated once now (update skips a value that is not dynamic), then by update only if dynamic
        dynamic, value.dynamic = value.dynamic, True
        value.update()
        value.dynamic = dynamic
        return value

    def _evaluate_region(self, etype: _library.ElementType, text: str, region: Region, chain: list[str],
                         leaves: list[str]) -> np.ndarray:
        """The value of an expression in a region where it is uniform, evaluated with NumPy.

        Args:
            etype: The element type defining the expression.
            text: The expression.
            region: The region.
            chain: The expressions it needs, in dependency order (see :meth:`closure`).
            leaves: The leaf symbols it reads, all uniform in the region.

        Returns:
            Its 3D value.

        Raises:
            ModelError: If an expression cannot be evaluated or a symbol is undefined in the region.
        """
        scope = {leaf: self._uniform(etype, region, leaf) for leaf in leaves}
        try:
            for name in chain:
                scope[name] = Expressions.evaluate(etype.expressions[name].text, scope)
            return np.asarray(Expressions.evaluate(text, scope), dtype=float)
        except ExpressionError as err:
            raise ModelError(f"MATERIAL {region.material}: {text}: {err}") from None

    def _piecewise(self, values: dict[int, np.ndarray], shape: tuple[int, ...]) -> Any:
        """The piecewise constant MFEM coefficient of region values.

        Args:
            values: The value of each region, by attribute; zero in the attributes not given.
            shape: The shape of the values: () a number, (n,) a vector, (n, n) a matrix.

        Returns:
            A PWConstCoefficient, PWVectorCoefficient or PWMatrixCoefficient.

        Raises:
            ModelError: If the matrices are not square.
        """
        if not shape:
            n_attr = max([len(self.model._regions), *values])
            v = np.zeros(n_attr)
            for a, x in values.items():
                v[a - 1] = float(x)
            return self._keep(mfem.PWConstCoefficient(self._keep(mfem.Vector(v))))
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

    @staticmethod
    def _rotated(values: np.ndarray, rotations: np.ndarray) -> np.ndarray:
        """Material properties rotated from their frame to global coordinates, one rotation per row.

        Args:
            values: Shape (n,) numbers, (n, 3) vectors or (n, 3, 3) tensors.
            rotations: Shape (n, 3, 3): the local-to-global rotation R of each row.

        Returns:
            Numbers unchanged, R v for vectors, R T R^T for tensors.
        """
        if values.ndim == 1:
            return values
        if values.ndim == 2:
            return np.einsum("nij,nj->ni", rotations, values)
        return np.einsum("nij,njk,nlk->nil", rotations, values, rotations)

    @staticmethod
    def _rank(etype: _library.ElementType, text: str) -> int:
        """The rank of an expression.

        Args:
            etype: The element type defining the expression.
            text: The expression.

        Returns:
            The declared rank of a symbol, else the rank of the expression evaluated on the samples of the library.
        """
        rank = etype.symbol_rank(text.strip())
        return etype.expression_rank(text) if rank is None else rank

    @classmethod
    def _compiled(cls, etype: _library.ElementType, text: str, chain: tuple[str, ...], leaves: tuple[str, ...],
                  varying: tuple[bool, ...]) -> Callable:
        """The compiled evaluation of an expression at a batch of points, built once (numba, cached per machine).

        Args:
            etype: The element type defining the expression.
            text: The expression.
            chain: The expressions it needs, in dependency order (see :meth:`closure`).
            leaves: The leaf symbols it reads: the inputs of the evaluation, in this order.
            varying: For each leaf, whether its input is an array indexed per point (else one value for all).

        Returns:
            ``run(out, *inputs)``, setting ``out[i]`` to the expression at point i.
        """
        key = (etype.name, text, chain, leaves, varying)
        if key not in cls._compiled_runs:
            args = [f"a{k}" for k in range(len(leaves))]
            call = ", ".join(f"a{k}[i]" if v else f"a{k}" for k, v in enumerate(varying))
            source = [Expressions.NAMESPACE_SOURCE, JitCache.DECORATOR, f"def _f({', '.join(leaves)}):"]
            source += [f"    {name} = {etype.expressions[name].text}" for name in chain]
            source += [f"    return {text}", "", JitCache.DECORATOR, f"def _run(out, {', '.join(args)}):",
                       "    for i in range(out.shape[0]):", f"        out[i] = _f({call})", ""]
            cls._compiled_runs[key] = JitCache.load("\n".join(source))._run
        return cls._compiled_runs[key]
