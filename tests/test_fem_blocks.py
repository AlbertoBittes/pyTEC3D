"""The block layout of the DOF fields (pytec3d.fem.blocks) on small Cartesian meshes."""

import pytest
from fem_models import cartesian_model as _model

from pytec3d.fem._mfem import MPI
from pytec3d.fem.blocks import LayoutError
from pytec3d.fem.model import ModelError


def _global(layout):
    """(name, true size, inactive true DOFs) per block, summed over the ranks."""
    total = MPI.COMM_WORLD.allreduce
    return [(b.name, total(b.size), total(len(b.inactive_tdofs))) for b in layout.blocks]


def test_h1_components_share_a_space_and_restricted_fields_have_inactive_dofs():
    layout = _model(3, 6).layout
    # V exists on the conductor half (x < 0.5) only: the 9 vertices of the plane x = 1 are inactive
    assert _global(layout) == [("A_x", 27, 0), ("A_y", 27, 0), ("A_z", 27, 0), ("V", 27, 9)]
    assert [b.offset for b in layout.blocks] == [0, layout.blocks[0].size, 2 * layout.blocks[0].size,
                                                 3 * layout.blocks[0].size]
    assert layout.block("A_x").fes is layout.block("A_z").fes
    assert layout.vector().Size() == layout.size


def test_nd_and_planar_fields():
    layout = _model(3, 8, order=2).layout
    assert _global(layout) == [("A", 300, 0), ("V", 125, 50)]
    layout = _model(2, 4).layout
    # T (ND_1) on the 7 edges of the conductor's 2 cells, of 12
    assert _global(layout) == [("PHI", 9, 0), ("T", 12, 5)]


def test_model_errors_and_global_fields():
    with pytest.raises(ModelError, match="2D formulation"):
        _model(3, 0)
    with pytest.raises(ModelError, match="has no domain"):
        _model(3, 13, domains=("NON_CONDUCTING", "SOLID_CONDUCTOR"))
    # a global field: L2 of order 0 on its regions (one value per element of the coil, inactive elsewhere)
    layout = _model(3, 6, domains=("NON_CONDUCTING", "STRANDED_COIL")).layout
    volt = layout.block("VOLT")
    assert volt.field.fec == "global" and _global(layout)[-2:] == [("VOLT", 8, 4), ("EMF", 8, 4)]
    with pytest.raises(LayoutError, match="no block"):
        layout.block("NOPE")
