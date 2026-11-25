"""Couplings of DOFs (pytec3d._couplings): any set of H1 / L2 / global DOFs sharing one value, solved on the
reduced system P^T A P; exact piecewise linear solutions of a planar potential, and global fields' instances."""

import numpy as np
import pytest
from fem_models import cartesian_model, project

from pytec3d._mfem import MPI
from pytec3d._system import LinearSystem, NonlinearSystem
from pytec3d.errors import CouplingError

pytest.importorskip("numba")

AIR = {"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0}}}


def _potential(order=1):
    """A_z = 0 at x = 0, 1 at x = 1, free on y = 0, 1: without couplings A_z = x."""
    model = cartesian_model(2, 0, order=order, domains=("NON_CONDUCTING",) * 2, data=AIR, n=4)
    model._constraint("A_z").fix_boundary([4], 0.0)
    model._constraint("A_z").fix_boundary([2], 1.0)
    return model


def _elements(model, lo, hi):
    x = model._topology.centres("elem")[:, 0]
    return (x >= lo) & (x <= hi)


def _check(system, exact):
    system.solve()
    xe = project(system.forms, {"A": lambda p: np.array([0.0, 0.0, exact(p[0])])}).GetDataArray()
    err = MPI.COMM_WORLD.allreduce(float(np.abs(system.x.GetDataArray() - xe).max(initial=0.0)), op=MPI.MAX)
    assert err <= 1e-9


@pytest.mark.parametrize("cls", [LinearSystem, NonlinearSystem])
@pytest.mark.parametrize("order", [1, 2])
def test_floating_patch(cls, order):
    """A_z coupled on 0.25 <= x <= 0.5 (the edge DOFs too at order 2): constant there, the rest linear: slope 4/3."""
    model = _potential(order)
    model.coupling("A_z", elements=_elements(model, 0.25, 0.5))

    def exact(x):
        return 4 / 3 * x if x <= 0.25 else (1 / 3 if x <= 0.5 else 1 / 3 + 4 / 3 * (x - 0.5))

    system = cls.of(model)
    n = MPI.COMM_WORLD.allreduce(model._layout.size)
    # the patch's DOF columns (2 vertex columns; order 2: 3 node columns of 9) collapse to one unknown
    members = 2 * 5 if order == 1 else 3 * 9
    assert MPI.COMM_WORLD.allreduce(system.coupling[1]) == n - members + 1
    _check(system, exact)


def test_patch_with_a_fixed_member():
    """A_z coupled on x >= 0.5, which holds the fixed DOFs of x = 1: A_z = 1 there, slope 2 before."""
    model = _potential()
    model.coupling("A_z", elements=_elements(model, 0.5, 1.0))
    _check(LinearSystem.of(model), lambda x: min(2 * x, 1.0))


def test_global_field_instances(monkeypatch):
    """A global field (L2 of order 0) with one instance per region (x < 0.5, x > 0.5): 2 VOLT = 6 x integrated on each
    instance, VOLT = 3 mean(x) = 0.75, 2.25. Uncoupled global DOFs are refused."""
    from pytec3d import _library
    types = dict(_library.Library.element_types())
    types["Elem99"] = _library.Library.parse({"Elem99": {
        "geometry": "planar", "time_order": 0, "dof_fields": {"VOLT": {"fec": "global"}},
        "dof_kernels": {"K": [{"trial": "VOLT", "coeff": "2.0", "test": "VOLT"}],
                        "F": [{"coeff": "6.0 * x", "test": "VOLT"}]}}})["Elem99"]
    monkeypatch.setattr(_library.Library, "element_types", staticmethod(lambda: types))
    model = cartesian_model(2, 99, n=4)
    with pytest.raises(CouplingError, match="global field VOLT"):
        LinearSystem.of(model).solve()
    for r in model._regions:
        model.coupling("VOLT", elements=model._attributes == r.attribute)
    system = LinearSystem.of(model)
    assert MPI.COMM_WORLD.allreduce(system.coupling[1]) == 2
    system.solve()
    block = model._layout.block("VOLT")
    values = system.gridfunction("VOLT").GetDataArray()   # L2_0: one value per element
    centres = model._topology.centres("elem")[:, 0]
    assert block.size == model.mesh.GetNE()
    assert np.allclose(values, np.where(centres < 0.5, 0.75, 2.25))


def test_refused_couplings():
    model = cartesian_model(3, 8, data={"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0, "rho": 1.0}}})
    with pytest.raises(CouplingError, match="ND DOFs"):
        model.coupling("A", elements=np.ones(model.mesh.GetNE(), dtype=bool))
    model = _potential()
    model.coupling("A_z", elements=_elements(model, 0.25, 0.5))
    model.coupling("A_z", elements=_elements(model, 0.5, 0.75))
    with pytest.raises(CouplingError, match="two couplings"):
        LinearSystem.of(model).solve()
