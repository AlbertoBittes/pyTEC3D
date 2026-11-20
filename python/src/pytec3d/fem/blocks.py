"""The block layout of the DOF system: the unknowns of the linear system and where they are.

* Spaces: a DOF field is discretized on the space of its finite element collection at the model order p, in MFEM's
  exact sequence H1_p -> ND_p -> RT_(p-1) -> L2_(p-1) (grad H1_p is in ND_p, curl ND_p in RT_(p-1), div RT_(p-1) in
  L2_(p-1)). One space per collection, shared by every field and component on it (``Topology.space``: the same objects
  as the rest of the model, updated by the refinement).
* Blocks: a field becomes unknowns here, not when its space is created. H1 / L2 fields have one scalar block per active
  component (``A_z``, ``S_xy``), ND / RT fields one block; a block is sized by the true DOFs of its space on this rank
  and placed at ``offsets`` - those of MFEM's BlockOperator / BlockVector.
* Domains: a field exists on the regions whose element type has it in the region's domain. The DOFs of its space that
  no element of these regions touches (on any rank) are inactive: fixed to zero like homogeneous Dirichlet DOFs
  (``Block.inactive_tdofs``).
* Global fields (scalar unknowns per instance, e.g. coil voltages): an L2 field of order 0 on their regions; their
  instances are couplings of its DOFs (couplings.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ._mfem import int_array, mfem

#: the space family of each collection and its order for the model order p (the exact sequence); global fields: L2 of
#: order 0 on their regions, one value per element, collapsed to one unknown per instance by couplings (couplings.py)
SPACES = {"H1": ("h1", 0), "ND": ("nd", 0), "RT": ("rt", -1), "L2": ("l2", -1), "global": ("l2", None)}


class LayoutError(ValueError):
    """A model whose fields cannot be laid out in blocks."""


@dataclass(frozen=True)
class FieldLayout:
    """A DOF field of the model: its discretization and where it exists."""

    name: str
    fec: str
    components: tuple[str, ...]
    attributes: tuple[int, ...]       # the regions (element attributes) where it exists
    fes: Any
    active: np.ndarray                # per local DOF of fes: touched by an element of the field's regions (any rank)
    inactive_tdofs: np.ndarray        # the local true DOFs that are not active (int32, increasing)


@dataclass(frozen=True)
class Block:
    """One block of unknowns: a field, or one component of an H1 / L2 field."""

    index: int
    name: str
    field: FieldLayout
    component: str                    # "" for a scalar, ND or RT field
    offset: int                       # in the local true DOFs of the block vector
    size: int

    @property
    def fes(self) -> Any:
        return self.field.fes

    @property
    def inactive_tdofs(self) -> np.ndarray:
        return self.field.inactive_tdofs


class BlockLayout:
    """The fields of a model and their blocks (in the order of the element types, then of their fields)."""

    def __init__(self, model: Any):
        self.model = model
        self.order = model.order
        self.fields: dict[str, FieldLayout] = {}
        self.blocks: list[Block] = []
        definitions: dict[str, tuple[Any, list[int]]] = {}
        for region in model.regions:
            for f in region.element_type.fields_in(region.domain):
                if f.name in definitions:
                    first, attrs = definitions[f.name]
                    if (first.fec, first.components) != (f.fec, f.components):
                        raise LayoutError(f"field {f.name}: {f.fec} {list(f.components)} in TYPE {region.type_id}, "
                                          f"{first.fec} {list(first.components)} elsewhere")
                    attrs.append(region.attribute)
                else:
                    definitions[f.name] = (f, [region.attribute])
        offset = 0
        for name, (f, attrs) in definitions.items():
            field = self._field(f, tuple(sorted(attrs)))
            self.fields[name] = field
            size = field.fes.GetTrueVSize()
            for comp in f.components or ("",):
                block_name = f"{name}_{comp}" if comp else name
                self.blocks.append(Block(len(self.blocks), block_name, field, comp, offset, size))
                offset += size
        self.offsets = np.array([b.offset for b in self.blocks] + [offset], dtype=np.int64)
        self._by_name = {b.name: b for b in self.blocks}

    def _field(self, f: Any, attributes: tuple[int, ...]) -> FieldLayout:
        family, shift = SPACES[f.fec]
        order = 0 if shift is None else self.order + shift
        if order < (1 if family in ("h1", "nd") else 0):
            raise LayoutError(f"field {f.name}: {f.fec} at the model order {self.order}")
        topo = self.model.topology
        fes = topo.space(family, order)
        elems = np.isin(self.model.attributes, attributes)
        marker = np.zeros(fes.GetVSize(), dtype=np.int32)
        marker[topo.closure_dofs(fes, "elem").entries(elems)] = 1
        if hasattr(fes, "Synchronize"):
            m = int_array(marker)
            fes.Synchronize(m)   # bitwise OR over the copies of the shared DOFs
            marker = np.array(m.GetDataArray(), dtype=np.int32) if m.Size() else marker
        active = marker != 0
        ltdof = topo.ldof_to_ltdof(fes)
        owned = ltdof >= 0
        inactive = np.unique(ltdof[owned & ~active]).astype(np.int32)
        return FieldLayout(f.name, f.fec, f.components, attributes, fes, active, inactive)

    @property
    def size(self) -> int:
        """The local true size of the block vector."""
        return int(self.offsets[-1])

    def block(self, name: str) -> Block:
        if name not in self._by_name:
            raise LayoutError(f"no block {name!r} (blocks: {', '.join(self._by_name)})")
        return self._by_name[name]

    def field_blocks(self, field: str) -> list[Block]:
        return [b for b in self.blocks if b.field.name == field]

    def mfem_offsets(self) -> Any:
        """The offsets as an mfem.intArray (BlockOperator / BlockVector)."""
        return int_array(self.offsets.astype(np.int32))

    def vector(self) -> Any:
        """A zero block vector of the layout (local true DOFs)."""
        offsets = self.mfem_offsets()
        v = mfem.BlockVector(offsets)
        v.Assign(0.0)
        v._offsets = offsets   # the vector keeps a pointer to its offsets
        return v

    def inactive_tdofs(self) -> np.ndarray:
        """The inactive true DOFs of every block, in the numbering of the block vector."""
        parts = [b.offset + b.inactive_tdofs for b in self.blocks]
        return np.concatenate(parts).astype(np.int32) if parts else np.zeros(0, dtype=np.int32)
