"""The block layout of the DOF system: the unknowns of the linear system and where they are.

* Spaces: a DOF field is discretized on the space of its finite element collection at the model order p, in MFEM's
  exact sequence H1_p -> ND_p -> RT_(p-1) -> L2_(p-1) (grad H1_p is in ND_p, curl ND_p in RT_(p-1), div RT_(p-1) in
  L2_(p-1)). One space per collection, shared by every field and component on it (``Topology.space``: the same objects
  as the rest of the model, updated by the refinement).
* Blocks: a field becomes unknowns here, not when its space is created. H1 / L2 fields have one scalar block per active
  component (``A_z``, ``S_xy``), ND / RT fields one block; a block is sized by the true DOFs of its space on this rank
  and placed at ``offsets`` - those of MFEM's BlockOperator / BlockVector.
* Domains: a field exists on the regions whose domain (their material's) has it in the formulation. The DOFs of its
  space that no element of these regions touches (on any rank) are inactive. An H1 / L2 field keeps only its active
  DOFs as unknowns (V on the conductors, not on the whole mesh): its space's true DOFs are x = P y with P the 0 / 1
  prolongation of the active ones (``FieldLayout.unknowns``: the index of each true DOF among them) - its blocks are
  P^T A P, its right-hand sides P^T b, as the scalar DOFs below; loads and essential DOFs given in the space's numbering
  are restricted to the unknowns (``Block.restrict``, ``Block.restrict_dofs``). An ND / RT field keeps its whole space
  (hypre's AMS / ADS build their auxiliary spaces from it): its inactive DOFs are fixed to zero like homogeneous
  Dirichlet DOFs (``Block.inactive_tdofs``).
* Scalar DOFs (the library flag ``"scalar": true``: the current ICOIL of stranded coils, V of circuit-coupled
  conductors): one unknown per instance, an instance being a material of the field's domain (each coil its own
  material). The forms are assembled on the L2 space of order 0 (one value per element) and reduced by the prolongation
  P (``FieldLayout.prolongation``: element -> its material's unknown, 0 / 1): the block matrices P_t^T A P_u, the
  right-hand side P^T b, the field x = P y. The unknowns are owned by the first rank, in increasing material order
  (``FieldLayout.instances``).
* Carried scalar DOFs (``"carrier"``: ICUT, the current of a cut layer, carried by T): in the layer T = I grad(zeta)
  only (``_carrier``: MFEM's discrete gradient of zeta, 1 on the cut's side); T's DOFs there are inactive, its own
  ones those of the conductors; the forms move the carrier's contributions to the scalar (P^T A P, _forms.py) and
  the carrier's values are T' + P I (``Block.space_true_dofs``).
* The circuit (pytec3d.circuit, given to the model before loading): one more block ``CIRCUIT``, after the fields - its
  unknowns (node potentials, branch currents) on the first rank; no space (fec "circuit").
"""

from __future__ import annotations

from dataclasses import dataclass, field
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
    #: The inactive unknowns, local true DOFs (int32, increasing): fixed to zero (ND / RT fields; empty when the
    #: inactive DOFs are not unknowns).
    inactive_tdofs: np.ndarray
    #: Scalar DOFs: the instances (the materials, increasing), one unknown each; empty otherwise.
    instances: tuple[int, ...] = ()
    #: The prolongation P (HypreParMatrix: the space's true DOFs x the unknowns) - the space's values of the
    #: unknowns: scalar DOFs (the instances), a reduced H1 / L2 field (its active DOFs); None otherwise.
    prolongation: Any = None
    #: Carried scalar DOFs (a cut's current): the carrier field's name and its DOFs of each instance (HypreParMatrix:
    #: the carrier's true DOFs x the instances, P = G zeta); None otherwise.
    carried: tuple[str, Any] | None = None
    #: A carrier field (T): the blocks of the scalar DOFs it carries (filled by the layout).
    carriers: list[Any] = field(default_factory=list)
    #: A reduced H1 / L2 field: per local true DOF of the space, its local unknown (-1: inactive, not an unknown);
    #: None: the unknowns are the space's true DOFs (or the instances of scalar DOFs).
    unknowns: np.ndarray | None = None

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
        """The prolongation of the block's unknowns into its space's true DOFs (scalar DOFs, a reduced field), else
        None."""
        return self.field.prolongation

    @property
    def removed(self) -> int:
        """The local true DOFs of the block's space that are not unknowns (a reduced field's inactive DOFs)."""
        unknowns = self.field.unknowns
        return 0 if unknowns is None else int(np.count_nonzero(unknowns < 0))

    def restrict(self, values: Any) -> np.ndarray:
        """Values of the space's true DOFs (an mfem.Vector or an array) on the block's unknowns: those of the active
        DOFs of a reduced field (P^T of the 0 / 1 prolongation), else the values themselves.

        Args:
            values: One value per local true DOF of the space.

        Returns:
            The block's values (an array).
        """
        data = np.asarray(values.GetDataArray() if hasattr(values, "GetDataArray") else values)
        unknowns = self.field.unknowns
        return data if unknowns is None else data[unknowns >= 0]

    def restrict_dofs(self, tdofs: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Local true DOFs of the space and their values as the block's unknowns (those of inactive DOFs dropped).

        Args:
            tdofs: Local true DOFs of the space.
            values: Their values.

        Returns:
            The block's local unknowns (in the block's numbering) and their values.
        """
        unknowns = self.field.unknowns
        if unknowns is None:
            return tdofs, values
        u = unknowns[np.asarray(tdofs, dtype=np.int64)]
        keep = u >= 0
        return u[keep], np.asarray(values)[keep]

    def space_true_dofs(self, vector: Any) -> Any:
        """The true DOFs of the block's space from a block vector (scalar DOFs: P y; a carrier: its own DOFs plus
        those of the scalar DOFs it carries, T = T' + P_cut I).

        Args:
            vector: A block vector of the layout.

        Returns:
            An mfem.Vector of the space's true size (a copy).
        """
        # (a copy: mfem.Vector wraps a contiguous array's memory - the readback must not write into the vector)
        y = mfem.Vector(np.array(np.asarray(vector.GetDataArray())[self.offset:self.offset + self.size]))
        if self.prolongation is not None:
            x = mfem.Vector(self.fes.GetTrueVSize())
            self.prolongation.Mult(y, x)
            return x
        for carried in self.field.carriers:   # (T = T' + P I of each cut)
            current = np.asarray(vector.GetDataArray())[carried.offset:carried.offset + carried.size]
            part = mfem.Vector(self.fes.GetTrueVSize())
            carried.field.carried[1].Mult(mfem.Vector(np.ascontiguousarray(current)), part)
            y += part
        return y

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
        dof_fields = model.element_type.dof_fields
        regions = {name: tuple(sorted(r.attribute for r in model._regions if r.domain in f.domains))
                   for name, f in dof_fields.items()}
        #: The carried scalar DOFs present, by name: their carrier's DOFs of each instance (made with the carrier).
        self._carried: dict[str, Any] = {}
        for name, f in dof_fields.items():
            attrs = regions[name]
            if not attrs:
                continue
            carried = [c for c, g in dof_fields.items() if g.carrier == name and regions[c]]
            field = (self._carrier(f, attrs, {c: regions[c] for c in carried}) if carried else
                     self._field(f, attrs))
            self.fields[name] = field
            size = field.fes.GetTrueVSize() if field.prolongation is None else field.prolongation.Width()
            for comp in f.components or ("",):
                block_name = f"{name}_{comp}" if comp else name
                block = Block(len(self.blocks), block_name, field, comp, offset, size)
                self.blocks.append(block)
                offset += size
                if field.carried is not None:   # (its carrier reads it back: T = T' + P I)
                    self.fields[field.carried[0]].carriers.append(block)
        if getattr(model, "_circuit", None) is not None:   # the circuit's unknowns, on the first rank
            from .circuit import CircuitBlock
            #: The circuit's unknowns (None without a circuit).
            current_coils = frozenset(m for spec in model.element_type.point_loads.values()
                                      if spec.quantity == "voltage" and spec.field in self.fields
                                      for m in self.fields[spec.field].instances)
            self.circuit = CircuitBlock(model._circuit, current_coils)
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
            carried = (f.carrier, self._carried[f.name]) if f.carrier is not None else None
            return FieldLayout(f.name, f.fec, f.components, attributes, fes, active, np.zeros(0, dtype=np.int32),
                               attributes, P, carried)
        ltdof = spaces.ldof_to_ltdof(fes)
        inactive = np.unique(ltdof[(ltdof >= 0) & ~active]).astype(np.int32)
        if f.fec not in ("H1", "L2") or not self.model.comm.allreduce(len(inactive)):
            return FieldLayout(f.name, f.fec, f.components, attributes, fes, active, inactive)
        # (H1 / L2: the active true DOFs are the unknowns, x = P y)
        n = fes.GetTrueVSize()
        kept = np.ones(n, dtype=bool)
        kept[inactive] = False
        unknowns = np.where(kept, np.cumsum(kept) - 1, -1).astype(np.int64)
        owned = int(kept.sum())
        first = self.model.comm.scan(owned) - owned
        row_ptr = np.concatenate([[0], np.cumsum(kept)]).astype(np.int32)
        P = MfemHelpers.hypre_csr(self.model.comm, row_ptr, first + unknowns[kept], np.ones(owned), owned)
        return FieldLayout(f.name, f.fec, f.components, attributes, fes, active, np.zeros(0, dtype=np.int32),
                           prolongation=P, unknowns=unknowns)

    def carried_pairs(self) -> list[tuple[int, int, Any]]:
        """The carried scalar DOFs: (carrier block index, scalar block index, the carrier's DOFs of each instance)."""
        out = []
        for f in self.fields.values():
            if f.carried is not None:
                carrier = self.field_blocks(f.carried[0])[0]
                out.append((carrier.index, self.field_blocks(f.name)[0].index, f.carried[1]))
        return out

    def _carrier(self, f: Any, attributes: tuple[int, ...], carried: dict[str, tuple[int, ...]]) -> FieldLayout:
        """The layout of a field carrying scalar DOFs on some of its regions (T carrying the current of each cut
        layer). Collective.

        In a carried region (a cut layer) the field is only its carried part: T = I grad(zeta), zeta the H1 function 1
        on the vertices (DOFs) of the layer's side - the boundary set of the cut (Model._cuts) - and 0 elsewhere; its
        discrete gradient (MFEM's GradientInterpolator, H1 -> ND of the field's order) restricted to the layer's DOFs:
        the edges crossing the layer +-1 (their orientation), those in its faces 0. Those DOFs are carried (inactive in
        the field), the other DOFs of the layer too (zero); the field's own DOFs are those of its other regions.

        Args:
            f: The library DofField (ND).
            attributes: Its regions.
            carried: The carried scalar fields and their regions (the layers).

        Returns:
            The field's layout (its carried and layer DOFs inactive); the carried DOFs of each scalar field in
            ``_carried``.

        Raises:
            LayoutError: If a cut has no side (Model._cuts) or its side touches no DOF of its layer.
        """
        model, spaces = self.model, self.model._spaces
        layers = sorted({a for r in carried.values() for a in r})
        own = self._field(f, tuple(a for a in attributes if a not in layers))   # (its DOFs off the layers)
        fes = own.fes
        h1 = spaces.space("h1", fes.GetMaxElementOrder() if fes.GetNE() else self.order)
        grad = mfem.ParDiscreteLinearOperator(h1, fes)
        grad.AddDomainInterpolator(mfem.GradientInterpolator())
        grad.Assemble()
        grad.Finalize()
        G = grad.ParallelAssemble()
        ltdof = spaces.ldof_to_ltdof(fes)
        n = fes.GetTrueVSize()
        carried_mask = np.zeros(n, dtype=bool)
        layer_mask = np.zeros(n, dtype=bool)
        cuts = getattr(model, "_cuts", {}) or {}
        for name, layer_attributes in carried.items():
            columns = []
            for material in layer_attributes:
                if material not in cuts:
                    raise LayoutError(f"cut layer material {material}: no side (selection.set_cut, before loading)")
                marker = model._boundary_conditions.marker(model._boundary_conditions.attributes(cuts[material]))
                ess = mfem.intArray()
                h1.GetEssentialTrueDofs(marker, ess)
                zeta = mfem.Vector(h1.GetTrueVSize())
                zeta.Assign(0.0)
                if ess.Size():
                    zeta.GetDataArray()[np.asarray(ess.GetDataArray())] = 1.0
                g = mfem.Vector(n)
                G.Mult(zeta, g)
                in_layer = spaces.element_dofs(fes, model._attributes == material)
                inside = np.zeros(n, dtype=bool)
                inside[ltdof[in_layer & (ltdof >= 0)]] = True
                values = np.where(inside, np.asarray(g.GetDataArray()), 0.0)
                values[np.abs(values) < 1e-12] = 0.0
                if not model.comm.allreduce(int(np.count_nonzero(values))):
                    raise LayoutError(f"cut layer material {material}: its side {cuts[material]!r} touches no DOF of "
                                      f"the layer")
                columns.append(values)
                carried_mask |= values != 0.0
                layer_mask |= inside
            self._carried[name] = self._columns(np.stack(columns, axis=1))
        # the layers' DOFs: carried, or zero (T = I grad(zeta) there); those shared with the field's own regions
        # (the conductor's surface) stay its own unless carried
        own_active = np.zeros(n, dtype=bool)
        own_active[ltdof[own.active & (ltdof >= 0)]] = True
        inactive = np.flatnonzero(~own_active | carried_mask).astype(np.int32)
        return FieldLayout(f.name, f.fec, f.components, attributes, fes, own.active, inactive)

    def _columns(self, values: np.ndarray) -> Any:
        """A HypreParMatrix of some columns (one per instance, owned by the first rank) of local true DOF values."""
        model = self.model
        rows, cols = np.nonzero(values)
        row_ptr = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=len(values)))]).astype(np.int32)
        owned = values.shape[1] if model.comm.Get_rank() == 0 else 0
        return MfemHelpers.hypre_csr(model.comm, row_ptr, cols.astype(np.int64), values[rows, cols], owned)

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
