"""Essential boundary conditions (pytec3d._boundary_conditions, selection.set_boundary_condition): MFEM's essential
DOFs of boundary attributes and sets (exterior and generated interior ones), boundary projections of numbers, vectors
and functions (H1 of any order, ND tangential traces), order and freeing, refinement, a solve; serial and parallel."""

import numpy as np
import pytest
from fem_models import cartesian_model

from pytec3d import selection as sel
from pytec3d._mfem import mfem
from pytec3d.errors import ModelError
from pytec3d.formulations import AV
from pytec3d.system import LinearSystem

pytest.importorskip("numba")

AIR = {"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0}}}
CONDUCTOR = {"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0, "rho": 1.0}}}
AIR_DOMAINS = ("NON_CONDUCTING",) * 2


def _essential(model):
    """The essential true DOFs of the model's conditions and their values, gathered over the ranks (the last value of
    a DOF set twice), by block: {block: (sorted global true DOFs, values)}."""
    layout = model._layout
    dofs, values = model._boundary_conditions.essential()
    comm = model.comm
    out = {}
    for c, d, v in zip(model._boundary_conditions.conditions, dofs, values):
        b = layout.block(c.block)
        first = b.fes.GetMyTDofOffset()
        g = np.concatenate(comm.allgather(d - b.offset + first))
        w = np.concatenate(comm.allgather(v))
        old = out.get(c.block, (np.zeros(0, dtype=np.int64), np.zeros(0)))
        merged = dict(zip(old[0].tolist(), old[1].tolist()))
        merged.update(zip(g.tolist(), w.tolist()))
        keys = np.array(sorted(merged), dtype=np.int64)
        out[c.block] = (keys, np.array([merged[k] for k in keys.tolist()]))
    return out


def test_h1_function_and_set_names():
    model = cartesian_model(2, AV(dim=2), order=2, domains=AIR_DOMAINS, data=AIR)   # boundary attributes: 4 is x = 0
    sel.set_boundary_condition(model, "A_z", lambda p: 3.0 + p[:, 1], boundary=4)
    dofs, values = _essential(model)["A_z"]
    assert len(dofs) == 5                                                    # the H1_2 nodes of x = 0 (2 cells)
    assert np.allclose(np.sort(values), 3.0 + np.array([0.0, 0.25, 0.5, 0.75, 1.0]))
    sel.set_boundary_condition(model, "A_z", None, boundary=4)              # freed
    assert not model._boundary_conditions.conditions


def test_order_and_partial_freeing():
    model = cartesian_model(2, AV(dim=2), order=1, domains=AIR_DOMAINS, data=AIR)   # 2 x 2 cells
    sel.set_boundary_condition(model, "A", 1.0, boundary=[1, 4])            # y = 0 and x = 0: 5 vertices
    sel.set_boundary_condition(model, "A", 2.0, boundary=4)                 # x = 0 again: wins at (0, 0)
    dofs, values = _essential(model)["A_z"]
    assert len(dofs) == 5 and np.count_nonzero(values == 2.0) == 3 and np.count_nonzero(values == 1.0) == 2
    sel.set_boundary_condition(model, "A", None, boundary=4)                # only y = 0 left
    assert [c.attributes for c in model._boundary_conditions.conditions] == [(1,)]
    dofs, values = _essential(model)["A_z"]
    assert len(dofs) == 3 and np.all(values == 1.0)


def test_nd_tangential_trace():
    model = cartesian_model(3, AV(dim=3), data=CONDUCTOR)                            # edge A, 2 x 2 x 2 cells
    sel.set_boundary_condition(model, "A", [1.0, 0.0, 0.0], boundary=1)     # z = 0: circulations of (1, 0, 0)
    dofs, values = _essential(model)["A"]
    # 12 edges on the face z = 0: 6 along x (circulation +-1/2), 6 along y (0)
    assert len(dofs) == 12 and np.count_nonzero(np.isclose(np.abs(values), 0.5)) == 6
    sel.set_boundary_condition(model, "A", lambda p: np.stack([p[:, 1], 0 * p[:, 0], 0 * p[:, 0]], axis=1),
                               boundary=1)                                  # (y, 0, 0): circulation y / 2 on x edges
    dofs, values = _essential(model)["A"]
    assert len(dofs) == 12
    assert np.allclose(np.sort(np.abs(values[np.abs(values) > 1e-12])), [0.25, 0.25, 0.5, 0.5])


def test_interior_boundary_set():
    """A generated interface (x = 0.5) as a named set: H1 order 3, a function of y."""
    model = cartesian_model(2, domains=AIR_DOMAINS, data=AIR, n=4)
    sel.select_attribute(model, 2)
    sel.generate_boundary(model, 7, other="interior")
    sel.set_attribute_set(model, "interface", location="boundary")
    model._load(AV(dim=2), 3, 1.0)
    sel.set_boundary_condition(model, "A_z", lambda p: p[:, 1] ** 2, boundary="interface")
    dofs, values = _essential(model)["A_z"]
    assert len(dofs) == 13                                                   # 5 vertices + 4 edges x 2 at order 3
    assert np.isclose(values.min(), 0.0) and np.isclose(values.max(), 1.0)   # y^2 at the nodes of 0 <= y <= 1


def test_refinement_evaluates_again():
    model = cartesian_model(2, AV(dim=2), order=1, domains=AIR_DOMAINS, data=AIR)   # 2 x 2 cells
    sel.set_boundary_condition(model, "A", 0.5, boundary=4)
    assert len(_essential(model)["A_z"][0]) == 3
    model.refine(nonconforming=False)
    dofs, values = _essential(model)["A_z"]
    assert len(dofs) == 5 and np.all(values == 0.5)


def test_errors():
    model = cartesian_model(2, AV(dim=2), domains=("NON_CONDUCTING", "CIRCUIT_COUPLED_CONDUCTOR"), data=CONDUCTOR)
    with pytest.raises(ModelError, match="boundary="):
        sel.set_boundary_condition(model, "A", 0.0)
    with pytest.raises(ModelError, match="no boundary attribute set"):
        sel.set_boundary_condition(model, "A", 0.0, boundary="box")
    with pytest.raises(ModelError, match="no boundary attribute 9"):
        sel.set_boundary_condition(model, "A", 0.0, boundary=9)
    with pytest.raises(ModelError, match="no component"):
        sel.set_boundary_condition(model, "A", 0.0, boundary=1, component="x")
    with pytest.raises(ModelError, match="scalar DOFs"):
        sel.set_boundary_condition(model, "V", 0.0, boundary=1)
    unloaded = cartesian_model(2, domains=AIR_DOMAINS, data=AIR)
    with pytest.raises(ModelError, match="not loaded"):
        sel.set_boundary_condition(unloaded, "A", 0.0, boundary=1)


def test_solve():
    """A_z = 0 at x = 0, 1 at x = 1, natural elsewhere: A_z = x exactly (order 2), B = (0, -1)."""
    system = LinearSystem(AV(dim=2), order=2)
    system.load_model(cartesian_model(2, domains=AIR_DOMAINS, data=AIR, n=4))
    sel.set_boundary_condition(system, "A_z", 0.0, boundary=4)
    sel.set_boundary_condition(system, "A_z", 1.0, boundary=2)
    system.time_step["transient_effects"] = False
    system.solve()
    gf = system.gridfunction("A_z")
    exact = mfem.ParGridFunction(gf.ParFESpace())
    x = mfem.ParGridFunction(gf.ParFESpace())

    class _X(mfem.PyCoefficient):
        def EvalValue(self, p):
            return p[0]

    exact.ProjectCoefficient(_X())
    x.Assign(gf)
    x -= exact
    assert x.ComputeMaxError(mfem.ConstantCoefficient(0.0)) < 1e-9
    system.close()
