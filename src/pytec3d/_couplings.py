"""Couplings of DOFs: sets of DOFs of one field sharing one value (the old CP sets), and the global fields' instances.

A coupling (``Model.coupling(name, elements)``, set by the analysis after the model is loaded) is a set of DOFs of a
field (all its blocks) or of one H1 / L2 block: those of the closure of the given local elements (the field is constant
on the patch, at any order); made consistent across the ranks. Couplings are given by elements only: the DOFs of a
high-order space are not mesh nodes MFEM exposes. Its master is its lowest global DOF. Coupling ND / RT DOFs is not
supported (no need so far); a DOF in two couplings is refused.

The couplings make the prolongation P (``Coupling.prolongation``): the true DOFs of the block vector x from the
reduced unknowns y, x = P y - one column per DOF that is not a coupled slave, the slaves on their master's column. A
system with couplings solves the reduced system P^T A P y = P^T b (no extra unknown, no saddle point) and takes
x = P y.

Global fields (library fec "global": an L2 field of order 0 on its regions) are collapsed by couplings into one
unknown per instance: every DOF of a global field must be coupled (an instance: a coil, a conductor).

The block vector's global numbering: the ranks' local true DOFs one after the other (that of the merged matrices).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._mfem import MPI, MfemHelpers
from .errors import CouplingError


class Coupling:
    """The DOFs of a field or block sharing one value (see the module documentation)."""

    #: The collections whose DOFs can be coupled.
    COUPLED_FECS = ("H1", "L2", "global")

    def __init__(self, model: Any, name: str, elements: np.ndarray) -> None:
        """Couple the DOFs of a field or block on some elements. Collective.

        Args:
            model: The loaded model.
            name: A field (all its blocks) or a block (``A_z``) of an H1, L2 or global field.
            elements: Mask of the local elements: the DOFs of their closure.

        Raises:
            CouplingError: If the field is ND / RT, or fewer than two DOFs are coupled.
            LayoutError: If there is no such field or block.
        """
        layout = model._layout
        blocks = layout.field_blocks(name) if name in layout.fields else [layout.block(name)]
        for b in blocks:
            if b.field.fec not in self.COUPLED_FECS:
                raise CouplingError(f"coupling of {b.field.fec} DOFs ({name}): not implemented")
        #: The field or block coupled.
        self.name = name
        topo = model._topology
        masks = topo.closure({"elem": np.asarray(elements, dtype=bool)})
        masks = {k: topo.any_rank(k, m) for k, m in masks.items()}
        local = []
        for b in blocks:
            ltdofs = topo.ldof_to_ltdof(b.fes)[topo.entity_dofs(b.fes, masks)]
            local.append(b.offset + ltdofs[ltdofs >= 0])
        #: The coupled local true DOFs of the block vector (owned by this rank), increasing.
        self.tdofs = np.unique(np.concatenate(local)) if local else np.zeros(0, dtype=np.int64)
        #: The number of coupled true DOFs, over all the ranks.
        self.size = int(model.comm.allreduce(len(self.tdofs)))
        if self.size < 2:
            raise CouplingError(f"coupling of {name}: fewer than two DOFs")

    @classmethod
    def prolongation(cls, model: Any) -> tuple[Any, int, np.ndarray] | None:
        """The prolongation of the model's couplings. Collective.

        The reduced DOFs keep the order of the block vector's (the fields stay contiguous). The inactive DOFs of the
        global fields (their L2 space outside their regions: zero) are dropped - their rows of P are empty -, so a
        coupled global field has one reduced DOF per instance.

        Args:
            model: The loaded model, with its couplings (``model._couplings``).

        Returns:
            (P, the local reduced size, the kept local DOFs - not coupled slaves - as a mask), or None without
            couplings.

        Raises:
            CouplingError: If a DOF is in two couplings, or a DOF of a global field in none.
        """
        layout = model._layout
        comm = model.comm
        cls._check_global_fields(model)
        if not comm.allreduce(len(model._couplings)):
            return None
        n = layout.size
        first = comm.scan(n) - n
        n_global = comm.allreduce(n)
        count = np.zeros(n, dtype=np.int64)
        for c in model._couplings:
            count[c.tdofs] += 1
        if comm.allreduce(int((count > 1).sum())):
            raise CouplingError("a DOF in two couplings")
        master = np.full(n, -1, dtype=np.int64)      # per local DOF: the global id of its master (slaves only)
        is_master = np.zeros(n, dtype=bool)
        for c in model._couplings:
            gids = first + c.tdofs
            m = comm.allreduce(int(gids.min()) if len(gids) else n_global, op=MPI.MIN)
            master[c.tdofs[gids != m]] = m
            is_master[c.tdofs[gids == m]] = True
        dropped = np.zeros(n, dtype=bool)
        for name, field in layout.fields.items():
            if field.fec == "global":
                for b in layout.field_blocks(name):
                    dropped[b.offset + b.inactive_tdofs.astype(np.int64)] = True
        kept = (master < 0) & ~dropped
        n_red = int(kept.sum())
        red_first = comm.scan(n_red) - n_red
        cols = np.full(n, -1, dtype=np.int64)
        cols[kept] = red_first + np.arange(n_red)
        # the reduced column of every master (owned by one rank, used by the slaves of any rank)
        own = np.nonzero(is_master)[0]
        keys = np.concatenate(comm.allgather(first + own))
        values = np.concatenate(comm.allgather(cols[own]))
        order = np.argsort(keys)
        slaves = master >= 0
        cols[slaves] = values[order][np.searchsorted(keys[order], master[slaves])]
        rows = ~dropped   # one entry per row (its column, 1); none for a dropped DOF
        P = MfemHelpers.hypre_csr(comm, np.concatenate([[0], np.cumsum(rows)]), cols[rows],
                                  np.ones(int(rows.sum())), n_red)
        return P, n_red, kept

    @classmethod
    def _check_global_fields(cls, model: Any) -> None:
        """Check that every active DOF of a global field is coupled (its instances). Collective.

        Args:
            model: The loaded model.

        Raises:
            CouplingError: If a DOF of a global field is in no coupling.
        """
        layout = model._layout
        coupled = np.zeros(layout.size, dtype=bool)
        for c in model._couplings:
            coupled[c.tdofs] = True
        for name, field in layout.fields.items():
            if field.fec != "global":
                continue
            for b in layout.field_blocks(name):
                active = np.ones(b.size, dtype=bool)
                active[b.inactive_tdofs] = False
                missing = model.comm.allreduce(int((active & ~coupled[b.offset:b.offset + b.size]).sum()))
                if missing:
                    raise CouplingError(f"global field {name}: {missing} DOFs in no coupling (couple the elements of "
                                        "each of its instances: Model.coupling)")
