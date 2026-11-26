"""The shared spaces and MFEM's tables as arrays (pytec3d._spaces), on small meshes (serial and parallel)."""

import numpy as np
import pytest

pytest.importorskip("mfem.par")
from pytec3d._mfem import MPI, mfem  # noqa: E402
from pytec3d._spaces import CSR, Spaces  # noqa: E402


def _quads(n=2, parallel=False):
    mesh = mfem.Mesh.MakeCartesian2D(n, n, mfem.Element.QUADRILATERAL, True, 1.0, 1.0)
    return mfem.ParMesh(MPI.COMM_WORLD, mesh) if parallel else mesh


def test_csr_and_ranges():
    t = CSR.of_pairs(np.array([1, 0, 1, 2]), np.array([5, 3, 4, 6]), 3)
    assert t.indptr.tolist() == [0, 1, 3, 4] and t.indices.tolist() == [3, 5, 4, 6]
    assert t.entries(np.array([False, True, False])).tolist() == [5, 4]
    mask = np.zeros(7, bool)
    mask[[3, 5]] = True
    assert t.count(mask).tolist() == [1, 1, 0]
    assert t.all(mask).tolist() == [True, False, False] and t.any(mask).tolist() == [True, True, False]
    assert CSR.ranges(np.array([2, 10]), np.array([3, 1])).tolist() == [2, 3, 4, 10]
    rows = CSR.of_table(_quads().GetVertexToElementTable())             # 3 x 3 vertices of 2 x 2 squares
    assert rows.n == 9 and sorted(rows.sizes.tolist()) == [1, 1, 1, 1, 2, 2, 2, 2, 4]


def test_spaces_geometries_and_centres():
    spaces = Spaces(_quads())
    fes = spaces.space("h1", 2)
    assert spaces.space("h1", 2) is fes and fes.GetNDofs() == 25         # made once
    assert spaces.element_geometries().tolist() == [mfem.Geometry.SQUARE] * 4
    assert np.allclose(np.sort(spaces.element_centres()[:, 0]), [0.25, 0.25, 0.75, 0.75])
    assert spaces.mesh_order == 1
    mixed = mfem.Mesh.MakeCartesian3D(1, 1, 1, mfem.Element.TETRAHEDRON, 1.0, 1.0, 1.0)
    assert set(Spaces(mixed).element_geometries().tolist()) == {mfem.Geometry.TETRAHEDRON}


def test_parallel_element_dofs_and_true_dofs():
    """The DOFs of the elements x < 0.5 (their closure, H1 order 2 on 4 x 4 squares): 5 x 9 nodes over the ranks,
    a shared DOF marked on every rank holding it."""
    mesh = _quads(4, parallel=True)
    spaces = Spaces(mesh)
    fes = spaces.space("h1", 2)
    ltdof = spaces.ldof_to_ltdof(fes)
    owned = ltdof[ltdof >= 0]
    assert sorted(owned.tolist()) == list(range(fes.GetTrueVSize()))
    assert MPI.COMM_WORLD.allreduce(fes.GetTrueVSize()) == 81
    left = spaces.element_centres()[:, 0] < 0.5
    marked = spaces.element_dofs(fes, left)
    tdofs = np.unique(ltdof[marked & (ltdof >= 0)])
    assert MPI.COMM_WORLD.allreduce(len(tdofs)) == 5 * 9
    # consistency: every local copy of a marked true DOF is marked (the owner's rows of R are its true DOFs)
    x = mfem.ParGridFunction(fes)
    x.GetDataArray()[:] = marked
    t = x.ParallelAssemble()
    x.Distribute(t)
    assert np.array_equal(np.asarray(x.GetDataArray()) > 0.5, marked)
