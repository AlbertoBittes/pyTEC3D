"""Couplings of DOFs: sets of DOFs of one field sharing one value (the old CP sets), and the global fields' instances.

A coupling (``Model.couple(name, elements=..., vertices=...)``) is a set of DOFs of a field (all its blocks) or of one
H1 / L2 block: those of the closure of the given local elements, or of the entities all of whose vertices are given
(the field is constant on the patch, at any order); made consistent across the ranks. Its master is its lowest global
DOF. Coupling ND / RT DOFs is not supported (no need so far); a DOF in two couplings is refused.

The couplings make the prolongation P (``prolongation``): the true DOFs of the block vector x from the reduced
unknowns y, x = P y - one column per DOF that is not a coupled slave, the slaves on their master's column. A system
with couplings solves the reduced system P^T A P y = P^T b (no extra unknown, no saddle point) and takes x = P y.

Global fields (library fec "global": an L2 field of order 0 on its regions) are collapsed by couplings into one
unknown per instance: every DOF of a global field must be coupled (an instance: a coil, a conductor).

The block vector's global numbering: the ranks' local true DOFs one after the other (that of the merged matrices).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import entities
from ._mfem import MPI, hypre_csr


class CouplingError(ValueError):
    """A coupling the solver cannot make."""


class Coupling:
    """The DOFs of a field or block sharing one value (see the module documentation)."""

    def __init__(self, model: Any, name: str, elements: np.ndarray | None = None, vertices: np.ndarray | None = None):
        layout = model.layout
        blocks = layout.field_blocks(name) if name in layout.fields else [layout.block(name)]
        for b in blocks:
            if b.field.fec not in ("H1", "L2", "global"):
                raise CouplingError(f"coupling of {b.field.fec} DOFs ({name}): not implemented")
        if (elements is None) == (vertices is None):
            raise CouplingError(f"coupling of {name}: give its elements or its vertices")
        self.name = name
        topo = model.topology
        if elements is not None:
            masks = entities.closure(topo, {"elem": np.asarray(elements, dtype=bool)})
            masks = {k: topo.any_rank(k, m) for k, m in masks.items()}
        else:
            masks = entities.filled(topo, "vertex", np.asarray(vertices, dtype=bool))
        #: the coupled local true DOFs of the block vector (owned by this rank), increasing
        local = []
        for b in blocks:
            ldofs = topo.entity_dofs(b.fes, masks)
            ltdofs = topo.ldof_to_ltdof(b.fes)[ldofs]
            local.append(b.offset + ltdofs[ltdofs >= 0])
        self.tdofs = np.unique(np.concatenate(local)) if local else np.zeros(0, dtype=np.int64)
        comm = _comm(model)
        if comm.allreduce(len(self.tdofs)) < 2:
            raise CouplingError(f"coupling of {name}: fewer than two DOFs")


def _comm(model: Any) -> Any:
    comm = model.mesh.GetComm()
    return comm if hasattr(comm, "allreduce") else MPI.COMM_WORLD


def prolongation(model: Any) -> tuple[Any, int, np.ndarray] | None:
    """(P, local reduced size, the kept local DOFs - not coupled slaves - as a mask) of the model's couplings, None
    without couplings. The reduced DOFs keep the order of the block vector's (the fields stay contiguous). The
    inactive DOFs of the global fields (their L2 space outside their regions: zero) are dropped - their rows of P are
    empty -, so a coupled global field has one reduced DOF per instance. Collective."""
    layout = model.layout
    comm = _comm(model)
    _check_global_fields(model)
    if not comm.allreduce(len(model.couplings)):
        return None
    n = layout.size
    first = comm.scan(n) - n
    n_global = comm.allreduce(n)
    count = np.zeros(n, dtype=np.int64)
    for c in model.couplings:
        count[c.tdofs] += 1
    if comm.allreduce(int((count > 1).sum())):
        raise CouplingError("a DOF in two couplings")
    master = np.full(n, -1, dtype=np.int64)      # per local DOF: the global id of its master (slaves only)
    is_master = np.zeros(n, dtype=bool)
    for c in model.couplings:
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
    P = hypre_csr(comm, np.concatenate([[0], np.cumsum(rows)]), cols[rows], np.ones(int(rows.sum())), n_red)
    return P, n_red, kept


def _check_global_fields(model: Any) -> None:
    """Every DOF of a global field must be coupled (its instances). Collective."""
    layout = model.layout
    comm = _comm(model)
    coupled = np.zeros(layout.size, dtype=bool)
    for c in model.couplings:
        coupled[c.tdofs] = True
    for name, field in layout.fields.items():
        if field.fec != "global":
            continue
        for b in layout.field_blocks(name):
            active = np.ones(b.size, dtype=bool)
            active[b.inactive_tdofs] = False
            missing = int((active & ~coupled[b.offset:b.offset + b.size]).sum())
            if comm.allreduce(missing):
                raise CouplingError(f"global field {name}: {comm.allreduce(missing)} DOFs in no coupling (couple the "
                                    "elements of each of its instances: Model.couple)")
