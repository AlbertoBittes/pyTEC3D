"""The block layout of the DOF fields (pytec3d._blocks) on small Cartesian meshes."""

import numpy as np
import pytest
from fem_models import cartesian_model as _model
from fem_models import h1_vector_potential

from pytec3d._mfem import MPI, mfem
from pytec3d.errors import LayoutError, ModelError
from pytec3d.formulations import AV, ReducedPhi, TPhi


def _global(layout):
    """(name, true size, inactive true DOFs) per block, summed over the ranks."""
    total = MPI.COMM_WORLD.allreduce
    return [(b.name, total(b.size), total(len(b.inactive_tdofs))) for b in layout.blocks]


def test_h1_components_share_a_space_and_restricted_fields_keep_their_active_dofs():
    layout = _model(3, h1_vector_potential())._layout
    # V exists on the conductor half (x < 0.5) only: the 9 vertices of the plane x = 1 are inactive, not unknowns
    assert _global(layout) == [("A_x", 27, 0), ("A_y", 27, 0), ("A_z", 27, 0), ("V", 18, 0)]
    v = layout.block("V")
    assert MPI.COMM_WORLD.allreduce(v.removed) == 9 and v.fes.GlobalTrueVSize() == 27
    assert v.prolongation.NNZ() == 18                      # (0 / 1: each unknown, one true DOF of the space)
    full = np.arange(v.fes.GetTrueVSize(), dtype=float)    # restrict, then prolong: the active DOFs back, 0 elsewhere
    x = mfem.Vector(v.fes.GetTrueVSize())
    v.prolongation.Mult(mfem.Vector(np.ascontiguousarray(v.restrict(full))), x)
    assert np.array_equal(np.asarray(x.GetDataArray()), np.where(v.field.unknowns >= 0, full, 0.0))
    assert layout.block("A_x").prolongation is None
    assert [b.offset for b in layout.blocks] == [0, layout.blocks[0].size, 2 * layout.blocks[0].size,
                                                 3 * layout.blocks[0].size]
    assert layout.block("A_x").fes is layout.block("A_z").fes
    assert layout.vector().Size() == layout.size


def test_nd_and_planar_fields():
    layout = _model(3, AV(dim=3), order=2)._layout
    assert _global(layout) == [("A", 300, 0), ("V", 75, 0)]   # (V: the 75 of its 125 DOFs on the conductor)
    layout = _model(2, TPhi(dim=2))._layout
    # T (ND_1) on the 7 edges of the conductor's 2 cells, of 12: an ND field keeps its space (AMS), 5 inactive
    assert _global(layout) == [("PHI", 9, 0), ("T", 12, 5)]


def test_model_errors_and_scalar_dofs():
    with pytest.raises(ModelError, match="2D formulation"):
        _model(3, AV(dim=2))
    with pytest.raises(ModelError, match="has no domain"):
        _model(3, ReducedPhi(), domains=("NON_CONDUCTING", "SOLID_CONDUCTOR"))
    # scalar DOFs: one unknown per instance (the coil: material 2), its prolongation from the 4 coil elements
    layout = _model(3, AV(dim=3), domains=("NON_CONDUCTING", "STRANDED_COIL"))._layout
    coil = layout.block("ICOIL")
    assert coil.field.scalar and _global(layout)[-1:] == [("ICOIL", 1, 0)]
    assert coil.field.instances == (2,) and coil.prolongation.NNZ() == 4   # (global count)
    with pytest.raises(LayoutError, match="no block"):
        layout.block("NOPE")
