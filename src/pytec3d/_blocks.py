"""The block layout of the DOF system: the unknowns of the linear system and where they are.

* Spaces: a DOF field is discretized on the space of its finite element collection at the model order p, in MFEM's
  exact sequence H1_p -> ND_p -> RT_(p-1) -> L2_(p-1) (grad H1_p is in ND_p, curl ND_p in RT_(p-1), div RT_(p-1) in
  L2_(p-1)). One space per collection, shared by every field and component on it (``Topology.space``: the same objects
  as the rest of the model, updated by the refinement).
* Blocks: a field becomes unknowns here, not when its space is created. H1 / L2 fields have one scalar block per active
  component (``A_z``, ``S_xy``), ND / RT fields one block; a block is sized by the true DOFs of its space on this rank
  and placed at ``offsets`` - those of MFEM's BlockOperator / BlockVector.
* Domains: a field exists on the regions whose domain (their material's) has it in the formulation. The DOFs of its
  space that no element of these regions touches (on any rank) are inactive: fixed to zero like homogeneous Dirichlet
  DOFs (``Block.inactive_tdofs``).
* Scalar DOFs (the library flag ``"scalar": true``: VOLT, EMF of stranded coils, V of circuit-coupled conductors): one
  unknown per instance, an instance being a material of the field's domain (each coil its own material). The forms
  are assembled on the L2 space of order 0 (one value per element) and reduced by the prolongation P
  (``FieldLayout.prolongation``: element -> its material's unknown, 0 / 1): the block matrices P_t^T A P_u, the
  right-hand side P^T b, the field x = P y. The unknowns are owned by the first rank, in increasing material order
  (``FieldLayout.instances``).
* The circuit (pytec3d.circuit, given to the model before loading): one more block ``CIRCUIT``, after the fields - its
  unknowns (node potentials, branch currents) on the first rank; no space (fec "circuit").
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np

from ._mfem import MfemHelpers, mfem
from .errors import LayoutError


@dataclass(frozen=True)
class FieldLayout:
    """A DOF field of the loaded model: its discretization and where it exists."""

    #: The name of the field (``A``, ``V``, ``T``).
    name: str
    #: Its collection: "H1", "ND", "RT", "L2", "scalar" (scalar DOFs) or "circuit" (the circuit's unknowns).
    fec: str
    #: Its components (H1 / L2 vector or tensor fields: ``("x", "y", "z")``); empty for a scalar, ND or RT field.
    components: tuple[str, ...]
    #: The regions (element attributes) where it exists.
    attributes: tuple[int, ...]
    #: Its space (shared by its components).
    fes: Any
    #: Per local DOF of the space: touched by an element of the field's regions, on any rank.
    active: np.ndarray
    #: The local true DOFs that are not active (int32, increasing): fixed to zero.
    inactive_tdofs: np.ndarray
    #: Scalar DOFs: the instances (the materials, increasing), one unknown each; empty otherwise.
    instances: tuple[int, ...] = ()
    #: Scalar DOFs: the prolongation P (HypreParMatrix: the space's true DOFs x the instances) - the space's
    #: values of the unknowns; None otherwise.
    prolongation: Any = None

    @property
    def scalar(self) -> bool:
        """Scalar DOFs: one unknown per instance."""
        return self.fec == "scalar"


@dataclass(frozen=True)
class Block:
    """One block of unknowns: a field, or one component of an H1 / L2 field."""

    #: Its index in the layout.
    index: int
    #: Its name: the field's, with ``_<component>`` for a component (``A_z``).
    name: str
    #: Its field.
    field: FieldLayout
    #: Its component; "" for a scalar, ND or RT field.
    component: str
    #: Its first local true DOF in the block vector.
    offset: int
    #: Its number of local true DOFs.
    size: int

    @property
    def fes(self) -> Any:
        """The space of the block (its field's)."""
        return self.field.fes

    @property
    def inactive_tdofs(self) -> np.ndarray:
        """The inactive local true DOFs of the block, in its own numbering."""
        return self.field.inactive_tdofs

    @property
    def prolongation(self) -> Any:
        """The prolongation of a scalar DOF block (its space's true DOFs x its unknowns), else None."""
        return self.field.prolongation

    def space_true_dofs(self, vector: Any) -> Any:
        """The true DOFs of the block's space from a block vector (scalar DOFs: P y).

        Args:
            vector: A block vector of the layout.

        Returns:
            An mfem.Vector of the space's true size (a copy).
        """
        data = np.asarray(vector.GetDataArray())[self.offset:self.offset + self.size]
        y = mfem.Vector(np.ascontiguousarray(data))
        if self.prolongation is None:
            return y
        x = mfem.Vector(self.fes.GetTrueVSize())
        self.prolongation.Mult(y, x)
        return x

    def gridfunction(self, vector: Any) -> Any:
        """A grid function of the block from a block vector (its local DOFs from the true DOFs; a new one)."""
        gf = mfem.ParGridFunction(self.fes)
        gf.SetFromTrueDofs(self.space_true_dofs(vector))
        return gf


class BlockLayout:
    """The fields of a loaded model and their blocks, in the order of the formulation's fields."""

    #: The space family of each collection and the shift of its order from the model order (the exact sequence);
    #: scalar DOFs: L2 of order 0 (None), one value per element, reduced to one unknown per instance.
    SPACES: ClassVar[dict[str, tuple[str, int | None]]] = {"H1": ("h1", 0), "ND": ("nd", 0), "RT": ("rt", -1),
                                                           "L2": ("l2", -1), "scalar": ("l2", None)}

    def __init__(self, model: Any) -> None:
        """Lay out the fields of a loaded model. Collective.

        Args:
            model: The loaded model.

        Raises:
            LayoutError: If a field's collection has no space at the model order (ND or H1 at order 0).
        """
        #: The loaded model.
        self.model = model
        #: The model order.
        self.order = model.order
        #: The fields that exist in some region, by name.
        self.fields: dict[str, FieldLayout] = {}
        #: The blocks, in order.
        self.blocks: list[Block] = []
        offset = 0
        for name, f in model.element_type.dof_fields.items():
            attrs = tuple(sorted(r.attribute for r in model._regions if r.domain in f.domains))
            if not attrs:
                continue
            field = self._field(f, attrs)
            self.fields[name] = field
            size = field.fes.GetTrueVSize() if field.prolongation is None else field.prolongation.Width()
            for comp in f.components or ("",):
                block_name = f"{name}_{comp}" if comp else name
                self.blocks.append(Block(len(self.blocks), block_name, field, comp, offset, size))
                offset += size
        if getattr(model, "_circuit", None) is not None:   # the circuit's unknowns, on the first rank
            from .circuit import CircuitBlock
            #: The circuit's unknowns (None without a circuit).
            self.circuit = CircuitBlock(model._circuit)
            size = self.circuit.size if model.comm.Get_rank() == 0 else 0
            field = FieldLayout(CircuitBlock.NAME, "circuit", (), (), None, np.zeros(0, dtype=bool),
                                np.zeros(0, dtype=np.int32))
            self.fields[CircuitBlock.NAME] = field
            self.blocks.append(Block(len(self.blocks), CircuitBlock.NAME, field, "", offset, size))
            offset += size
        else:
            self.circuit = None
        #: Shape (blocks + 1,): the first local true DOF of each block, then the size of the block vector.
        self.offsets = np.array([b.offset for b in self.blocks] + [offset], dtype=np.int64)
        #: The blocks by name.
        self._by_name = {b.name: b for b in self.blocks}

    @property
    def size(self) -> int:
        """The local true size of the block vector."""
        return int(self.offsets[-1])

    def block(self, name: str) -> Block:
        """A block by name.

        Args:
            name: The block's name (``A``, ``A_z``).

        Returns:
            The block.

        Raises:
            LayoutError: If there is no such block.
        """
        if name not in self._by_name:
            raise LayoutError(f"no block {name!r} (blocks: {', '.join(self._by_name)})")
        return self._by_name[name]

    def quantity_block(self, quantity: Any) -> Block | None:
        """The block of a quantity of the library.

        Args:
            quantity: A library Quantity (its field and component).

        Returns:
            The block, or None if the field has no block here (it exists in no region).
        """
        name = f"{quantity.field}_{quantity.component}" if quantity.component else quantity.field
        return self._by_name.get(name)

    def field_blocks(self, field: str) -> list[Block]:
        """The blocks of a field, in order.

        Args:
            field: The field's name.

        Returns:
            Its blocks (one per component); empty if it has none.
        """
        return [b for b in self.blocks if b.field.name == field]

    def mfem_offsets(self) -> Any:
        """The offsets as an mfem.intArray (for a BlockOperator / BlockVector)."""
        return MfemHelpers.int_array(self.offsets.astype(np.int32))

    def vector(self) -> Any:
        """A zero block vector of the layout (local true DOFs); it keeps its offsets alive."""
        offsets = self.mfem_offsets()
        v = mfem.BlockVector(offsets)
        v.Assign(0.0)
        v._offsets = offsets   # (the vector keeps a pointer to its offsets)
        return v

    def inactive_tdofs(self) -> np.ndarray:
        """The inactive true DOFs of every block, in the numbering of the block vector (int32)."""
        parts = [b.offset + b.inactive_tdofs for b in self.blocks]
        return np.concatenate(parts).astype(np.int32) if parts else np.zeros(0, dtype=np.int32)

    def _field(self, f: Any, attributes: tuple[int, ...]) -> FieldLayout:
        """The layout of a field of the library on some regions. Collective.

        Args:
            f: The library DofField.
            attributes: The regions where it exists.

        Returns:
            The field's layout: its space and its active DOFs (those of the closure of its regions' elements,
            synchronized over the ranks: a bitwise OR over the copies of the shared DOFs).

        Raises:
            LayoutError: If its collection has no space at the model order.
        """
        family, shift = self.SPACES[f.fec]
        order = 0 if shift is None else self.order + shift
        if order < (1 if family in ("h1", "nd") else 0):
            raise LayoutError(f"field {f.name}: {f.fec} at the model order {self.order}")
        spaces = self.model._spaces
        fes = spaces.space(family, order)
        active = spaces.element_dofs(fes, np.isin(self.model._attributes, attributes))
        if f.scalar:   # one unknown per instance (material): no inactive unknown
            P = self._prolongation(fes, attributes)
            return FieldLayout(f.name, f.fec, f.components, attributes, fes, active, np.zeros(0, dtype=np.int32),
                               attributes, P)
        ltdof = spaces.ldof_to_ltdof(fes)
        inactive = np.unique(ltdof[(ltdof >= 0) & ~active]).astype(np.int32)
        return FieldLayout(f.name, f.fec, f.components, attributes, fes, active, inactive)

    def _prolongation(self, fes: Any, instances: tuple[int, ...]) -> Any:
        """The prolongation of scalar DOFs: each element of an instance (a material) takes its unknown. Collective.

        Args:
            fes: The L2 space of order 0 (one true DOF per local element, in element order).
            instances: The materials, increasing: the unknowns, owned by the first rank.

        Returns:
            P, a HypreParMatrix of the space's true DOFs (rows) x the instances (columns).
        """
        model = self.model
        ne = model.mesh.GetNE()
        if fes.GetTrueVSize() != ne:
            raise LayoutError(f"scalar DOF space: {fes.GetTrueVSize()} true DOFs for {ne} elements")
        column = {m: k for k, m in enumerate(instances)}
        index = np.array([column.get(int(m), -1) for m in range(model._n_attributes + 1)], dtype=np.int64)
        cols = index[model._attributes] if ne else np.zeros(0, dtype=np.int64)
        rows = cols >= 0
        row_ptr = np.concatenate([[0], np.cumsum(rows)]).astype(np.int32)
        owned = len(instances) if model.comm.Get_rank() == 0 else 0
        return MfemHelpers.hypre_csr(model.comm, row_ptr, cols[rows], np.ones(int(rows.sum())), owned)
