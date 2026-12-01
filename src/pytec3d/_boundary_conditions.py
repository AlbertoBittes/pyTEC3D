"""Essential boundary conditions of a loaded model, the MFEM way (level 2 of the analysis setup,
docs/design_pymfem_api.md): a field (or one component block) fixed on **boundary attributes** - named boundary attribute
sets or attribute numbers - never on individual DOFs.

Each condition is an entry (block, boundary attributes, value), in the order they are set: a DOF fixed by two entries
takes the later one's value; setting None frees the attributes of a block. The system reads them per step
(``essential``): the essential true DOFs of each entry are MFEM's (``ParFiniteElementSpace::GetEssentialTrueDofs`` of
the attribute marker), its values MFEM's boundary projections (``ProjectBdrCoefficient`` for H1, ``...Tangent`` for ND,
``...Normal`` for RT) restricted to the true DOFs - evaluated once per layout (again after a refinement).

The values are numbers, 3D vectors (a component block of a vector H1 field takes its component; ND / RT fields the
tangential / normal trace) or functions of the coordinates (one vectorized call: :class:`Recorder`). The natural
conditions are _boundary_loads.py's, the loads and values on DOFs (vertices, instances, elements) _dof_loads.py's.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np

from ._logging import Log
from ._mfem import MPI, MfemHelpers, mfem
from ._spaces import CSR
from .errors import ModelError

#: The log of the boundary conditions.
LOGGER = Log.get("pytec3d.selection")


@dataclass
class Condition:
    """One boundary condition: a block fixed on boundary attributes."""

    #: The block (``A``, ``A_z``).
    block: str
    #: The boundary attributes, increasing.
    attributes: tuple[int, ...]
    #: The value: a number, a 3D vector or a function of the coordinates.
    value: Any
    #: The layout it was evaluated for, its essential true DOFs (of the block) and their values; None: not yet.
    evaluated: tuple[Any, np.ndarray, np.ndarray] | None = None


class BoundaryConditions:
    """The essential boundary conditions of a loaded model (see the module documentation)."""

    #: The cylindrical component labels (the vector H1 fields of axisymmetric 3D formulations).
    CYLINDRICAL: ClassVar[tuple[str, ...]] = ("r", "phi", "z")

    def __init__(self, model: Any) -> None:
        """Create the boundary conditions of a model, none set.

        Args:
            model: The loaded model.
        """
        #: The model.
        self.model = model
        #: The conditions, in the order they were set.
        self.conditions: list[Condition] = []

    def set(self, field: str, value: Any, boundary: Any, component: int | str | None = None) -> None:
        """Fix a field (all its blocks, or one component) on boundary attributes, or free it there (None).

        Args:
            field: A DOF field (``A``) or one of its blocks (``A_z``).
            value: A number, a 3D vector, a function of the coordinates (n, sdim) -> n values or (n, 3) vectors, or
                None (free).
            boundary: A boundary attribute set name, a boundary attribute, or a list of either.
            component: An index of a vector field (0, 1, 2) or a label (``"z"``, ``"phi"``); None: every block.

        Raises:
            ModelError: If the model is not loaded, the field, component, set or attribute is unknown, or the field
                is an L2 field or scalar DOFs (no boundary DOFs).
        """
        attributes = self.attributes(boundary)
        for block in self.blocks(field, component):
            if block.field.fec in ("L2", "scalar", "circuit"):
                what = {"scalar": "scalar DOFs", "circuit": "the circuit"}.get(block.field.fec, "an L2 field")
                raise ModelError(f"{block.name} is {what}: no boundary DOFs (conditions in regions and on scalar DOFs: "
                                 f"pending)")
            kept = []
            for c in self.conditions:   # the attributes freed (or set again) leave the earlier conditions
                if c.block == block.name:
                    rest = tuple(a for a in c.attributes if a not in attributes)
                    if not rest:
                        continue
                    if rest != c.attributes:
                        c = Condition(c.block, rest, c.value)
                kept.append(c)
            if value is not None:
                kept.append(Condition(block.name, attributes, value))
            self.conditions = kept
            LOGGER.debug("Boundary condition %s on boundary attributes %s: %s.", block.name, list(attributes),
                         "freed" if value is None else "fixed")

    def essential(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """The essential true DOFs of the block vector and their values, one array each per condition in order (a
        DOF in several: the last one's value). Collective.

        Returns:
            The DOFs (block offsets added) and the values of each condition.
        """
        layout = self.model._layout
        dofs, values = [], []
        for c in self.conditions:
            if c.evaluated is None or c.evaluated[0] is not layout:
                c.evaluated = (layout, *self.evaluate(c, layout))
            block = layout.block(c.block)
            tdofs, vals = block.restrict_dofs(c.evaluated[1], c.evaluated[2])   # (a reduced field: its unknowns)
            dofs.append(block.offset + tdofs.astype(np.int64))
            values.append(vals)
        return dofs, values

    def evaluate(self, condition: Condition, layout: Any) -> tuple[np.ndarray, np.ndarray]:
        """The essential true DOFs of a condition's block on its attributes (MFEM's) and their values. Collective.

        Args:
            condition: The condition.
            layout: The block layout.

        Returns:
            The true DOFs of the block (increasing) and their values.
        """
        block = layout.block(condition.block)
        fes = block.fes
        marker = self.marker(condition.attributes)
        ess = mfem.intArray()
        fes.GetEssentialTrueDofs(marker, ess)
        tdofs = np.array(ess.GetDataArray(), dtype=np.int64) if ess.Size() else np.zeros(0, dtype=np.int64)
        value = condition.value
        fixed = None if callable(value) else np.asarray(value, dtype=float)
        if fixed is not None and fixed.ndim == 0 and float(fixed) == 0.0:
            return tdofs, np.zeros(tdofs.size)
        fec = block.field.fec
        vector = fec in ("ND", "RT")
        sdim = self.model.mesh.SpaceDimension()
        k = None if vector or not block.component else self.component_index(block.component)
        keep: list[Any] = []    # (the MFEM objects of the coefficient, alive while it is projected)
        recorder = None
        if fixed is None:
            recorder = Recorder(value, sdim, sdim if vector else 0, k)
            coefficient = recorder.coefficient
        elif vector:
            if fixed.ndim != 1:
                raise ModelError(f"{block.name}: an {fec} field takes a vector (its tangential / normal trace)")
            v = np.zeros(sdim)
            v[: min(sdim, fixed.size)] = fixed[:sdim]
            keep.append(mfem.Vector(v))
            coefficient = mfem.VectorConstantCoefficient(keep[-1])
        else:
            number = float(fixed) if fixed.ndim == 0 else float(fixed.reshape(-1)[k or 0])
            coefficient = mfem.ConstantCoefficient(number)
        gf = mfem.ParGridFunction(fes)
        for replay in (False, True) if recorder is not None else (True,):
            if recorder is not None:
                recorder.start(replay)
            gf.Assign(0.0)
            if fec == "ND":
                gf.ProjectBdrCoefficientTangent(coefficient, marker)
            elif fec == "RT":
                gf.ProjectBdrCoefficientNormal(coefficient, marker)
            else:
                gf.ProjectBdrCoefficient(coefficient, marker)
        if fec == "RT":   # (MFEM's normal projection is local: the mean over the ranks that projected a DOF)
            true = self.ranks_mean(gf, condition.attributes)
        else:             # (H1, ND: MFEM's parallel projections are consistent over the ranks)
            t = mfem.Vector(fes.GetTrueVSize())
            gf.GetTrueDofs(t)
            true = np.asarray(t.GetDataArray())
        return tdofs, np.asarray(true)[tdofs].copy()

    def ranks_mean(self, gf: Any, attributes: tuple[int, ...]) -> np.ndarray:
        """The true-DOF values of a locally projected boundary grid function: per DOF, the mean over the ranks whose
        boundary elements of the attributes hold it. Collective.

        Args:
            gf: The ParGridFunction projected on the local boundary elements.
            attributes: The boundary attributes.

        Returns:
            One value per local true DOF.
        """
        fes = gf.ParFESpace()
        mesh = self.model.mesh
        touched = np.zeros(fes.GetVSize())
        if mesh.GetNBE():
            mine = np.isin(np.asarray(mesh.GetBdrAttributeArray(), dtype=np.int64).reshape(-1), attributes)
            touched[CSR.of_table(fes.GetBdrElementToDofTable()).entries(mine)] = 1.0
        num, cnt = mfem.ParGridFunction(fes), mfem.ParGridFunction(fes)
        num.GetDataArray()[:] = np.where(touched > 0, gf.GetDataArray(), 0.0)
        cnt.GetDataArray()[:] = touched
        a, c = num.ParallelAssemble().GetDataArray(), cnt.ParallelAssemble().GetDataArray()
        return np.divide(a, c, out=np.zeros_like(a), where=c > 0)

    def attributes(self, boundary: Any) -> tuple[int, ...]:
        """The boundary attributes of set names and attribute numbers.

        Args:
            boundary: A boundary attribute set name, a boundary attribute, or a list of either.

        Returns:
            The attributes, increasing.

        Raises:
            ModelError: If a set or an attribute is unknown, or none is given.
        """
        mesh = self.model.mesh
        known = set(mesh.bdr_attributes.ToList())   # (a ParMesh's: over all the ranks)
        sets = mesh.bdr_attribute_sets
        items = [boundary] if isinstance(boundary, (str, int, np.integer)) else list(boundary)
        out: set[int] = set()
        for item in items:
            if isinstance(item, str):
                if not sets.AttributeSetExists(item):
                    raise ModelError(f"no boundary attribute set {item!r}: the sets are "
                                     f"{sorted(sets.GetAttributeSetNames()) or 'none'}")
                out.update(int(a) for a in sets.GetAttributeSet(item).ToList())
            else:
                if int(item) not in known:
                    raise ModelError(f"no boundary attribute {item!r}: the boundary attributes are {sorted(known)}")
                out.add(int(item))
        if not out:
            raise ModelError(f"no boundary attribute in {boundary!r}")
        return tuple(sorted(out))

    def marker(self, attributes: tuple[int, ...]) -> Any:
        """MFEM's marker of boundary attributes (its size: the largest boundary attribute over the ranks)."""
        mesh = self.model.mesh
        n = mesh.bdr_attributes.Max() if mesh.bdr_attributes.Size() else 0
        return MfemHelpers.attribute_marker(list(attributes), self.model.comm.allreduce(n, op=MPI.MAX))

    def blocks(self, name: str, component: int | str | None) -> list[Any]:
        """The blocks of a DOF field (all, or the one of a component) or the block of that name.

        Raises:
            ModelError: If there is no such field, block or component.
        """
        layout = self.model._layout
        if name not in layout.fields:
            return [layout.block(name)]
        blocks = layout.field_blocks(name)
        if component is None:
            return blocks
        label = "xyz"[component] if isinstance(component, (int, np.integer)) else str(component)
        chosen = [b for b in blocks if b.component == label]
        if not chosen:
            raise ModelError(f"{name} has no component {component!r} (its blocks: {[b.name for b in blocks]})")
        return chosen

    @classmethod
    def component_index(cls, label: str) -> int:
        """The index of a component label in a 3D value (``"z"`` 2; ``"xy"`` 1 of a flattened tensor; the
        cylindrical ``"r"``, ``"phi"``, ``"z"`` of a value given in cylindrical components: 0, 1, 2)."""
        if label in cls.CYLINDRICAL:
            return cls.CYLINDRICAL.index(label)
        k = 0
        for axis in label:
            k = 3 * k + "xyz".index(axis)
        return k


class Recorder:
    """A vectorized function of the coordinates as an MFEM coefficient: a first projection records the points MFEM
    evaluates it at (returning zeros), the function is called once on all of them, a second identical projection
    replays its values in the same order."""

    def __init__(self, function: Callable[[np.ndarray], Any], sdim: int, vdim: int, k: int | None) -> None:
        """Create the coefficient of a function.

        Args:
            function: (n, sdim) coordinates -> n values, or (n, components) values.
            sdim: The space dimension.
            vdim: The vector dimension of the coefficient (0: scalar).
            k: The component a scalar coefficient takes from vector values (None: the first).
        """
        #: The function.
        self.function = function
        #: The space dimension.
        self.sdim = sdim
        #: The vector dimension (0: a scalar coefficient).
        self.vdim = vdim
        #: The component a scalar coefficient takes.
        self.k = k
        #: The recorded points.
        self.points: list[np.ndarray] = []
        #: The replayed values, one row per recorded point.
        self.replayed = np.zeros((0, max(vdim, 1)))
        #: Whether the values are replayed (else the points recorded).
        self.replay = False
        #: The next replayed value.
        self.count = 0
        recorder = self

        if vdim:
            class _Vector(mfem.VectorPyCoefficient):
                def EvalValue(self, x: Any) -> Any:
                    return recorder.value(x)
            coefficient: Any = _Vector(vdim)
        else:
            class _Scalar(mfem.PyCoefficient):
                def EvalValue(self, x: Any) -> Any:
                    return recorder.value(x)
            coefficient = _Scalar()
        #: The MFEM coefficient.
        self.coefficient = coefficient

    def start(self, replay: bool) -> None:
        """Start recording the points (False) or replaying the function's values at the recorded ones (True)."""
        if replay:
            x = np.array(self.points, dtype=float).reshape(-1, self.sdim) if self.points else np.zeros((0, self.sdim))
            v = (np.asarray(self.function(x), dtype=float).reshape(len(x), -1) if len(x)
                 else np.zeros((0, max(self.vdim, 1))))
            if self.vdim:
                out = np.zeros((len(x), self.vdim))
                out[:, : min(self.vdim, v.shape[1])] = v[:, : self.vdim]
                self.replayed = out
            else:
                self.replayed = (v[:, self.k or 0] if v.shape[1] > 1 else v[:, 0])[:, None]
        else:
            self.points = []
        self.replay, self.count = replay, 0

    def value(self, x: Any) -> Any:
        """The coefficient's value at a point: zero while recording, the function's value when replaying."""
        if not self.replay:
            self.points.append(np.asarray(x, dtype=float)[: self.sdim].copy())
            return [0.0] * self.vdim if self.vdim else 0.0
        v = self.replayed[self.count]
        self.count += 1
        return [float(a) for a in v] if self.vdim else float(v[0])
