"""Mesh entities, tables and DOF layouts (pytec3d.fem.entities), on small Cartesian meshes (serial and parallel)."""

import numpy as np
import pytest

pytest.importorskip("mfem.par")
from pytec3d.fem import entities  # noqa: E402
from pytec3d.fem._mfem import MPI, mfem  # noqa: E402
from pytec3d.fem.entities import CSR, Topology  # noqa: E402


def _quads(parallel=False):
    mesh = mfem.Mesh.MakeCartesian2D(2, 2, mfem.Element.QUADRILATERAL, True, 1.0, 1.0)
    return mfem.ParMesh(MPI.COMM_WORLD, mesh) if parallel else mesh


def test_csr_and_ranges():
    t = CSR.of_pairs(np.array([1, 0, 1, 2]), np.array([5, 3, 4, 6]), 3)
    assert t.I.tolist() == [0, 1, 3, 4] and t.J.tolist() == [3, 5, 4, 6]
    assert t.entries(np.array([False, True, False])).tolist() == [5, 4]
    mask = np.zeros(7, bool)
    mask[[3, 5]] = True
    assert t.count(mask).tolist() == [1, 1, 0]
    assert t.all(mask).tolist() == [True, False, False] and t.any(mask).tolist() == [True, True, False]
    assert entities._ranges(np.array([2, 10]), np.array([3, 1])).tolist() == [2, 3, 4, 10]
    assert entities._decode(np.array([4, -1, -6])).tolist() == [4, 0, 5]


def test_serial_topology_tables_and_layouts():
    topo = Topology(_quads())
    assert topo.n == {"vertex": 9, "edge": 12, "face": 0, "elem": 4} and topo.kinds() == ("vertex", "edge", "elem")
    assert (topo.sub("vertex", "elem").sizes == 4).all() and (topo.sub("vertex", "edge").sizes == 2).all()
    assert (topo._geometries("elem") == mfem.Geometry.SQUARE).all()
    h2 = topo.space("h1", 2)
    lay = topo.layout(h2)
    assert [int(lay[k][-1] - lay[k][0]) for k in ("vertex", "edge", "elem")] == [9, 12, 4]
    # an edge's closure: its 2 vertices and its interior DOF; an element's: 9 DOFs of a biquadratic
    assert (topo.closure_dofs(h2, "edge").sizes == 3).all() and (topo.closure_dofs(h2, "elem").sizes == 9).all()
    edges = np.zeros(12, bool)
    edges[0] = True
    dofs = topo.entity_dofs(h2, {"edge": edges})
    assert len(dofs) == 1
    covered = topo.covered(h2, np.isin(np.arange(h2.GetNDofs()), dofs))
    assert covered["edge"].tolist() == edges.tolist() and not covered["vertex"].any()
    assert np.allclose(np.sort(topo.centres("elem")[:, 0]), [0.25, 0.25, 0.75, 0.75])


def test_closure_and_filled_masks():
    topo = Topology(_quads())
    elem = np.zeros(4, bool)
    elem[0] = True
    closed = entities.closure(topo, {"elem": elem})
    assert closed["vertex"].sum() == 4 and closed["edge"].sum() == 4
    filled = entities.filled(topo, "vertex", closed["vertex"])
    assert filled["elem"].tolist() == elem.tolist() and filled["edge"].sum() == 4


def test_parallel_true_dofs_and_shared_entities():
    topo = Topology(_quads(parallel=True))
    fes = topo.space("h1", 1)
    ltdof = topo.ldof_to_ltdof(fes)
    owned = ltdof[ltdof >= 0]
    assert sorted(owned.tolist()) == list(range(fes.GetTrueVSize()))
    assert MPI.COMM_WORLD.allreduce(fes.GetTrueVSize()) == 9
    # a vertex marked by one rank is marked on every copy: the centre vertex (0.5, 0.5) belongs to every rank
    x = topo.centres("vertex")
    centre = np.all(np.isclose(x, 0.5), axis=1)
    mark = centre if MPI.COMM_WORLD.rank == 0 else np.zeros_like(centre)
    assert (topo.any_rank("vertex", mark) == centre).all()
