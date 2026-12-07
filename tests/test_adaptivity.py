"""Error estimates and adaptive refinement (System.error_estimate, System.adapt); serial and parallel."""

import numpy as np
import pytest
from fem_models import cartesian_model

from pytec3d._mfem import mfem
from pytec3d.formulations import AV
from pytec3d.materials import Material, Winding
from pytec3d.model import Model
from pytec3d.system import LinearSystem
from pytec3d.transient import Static

pytest.importorskip("numba")


def _square(n=4):
    """The unit square in triangles, air (material 1); boundary attributes 1 y = 0, 2 x = 1, 3 y = 1, 4 x = 0."""
    mesh = mfem.Mesh.MakeCartesian2D(n, n, mfem.Element.TRIANGLE, True, 1.0, 1.0)
    return Model(mesh, {"materials": {"1": {"domain": "NON_CONDUCTING"}}}, materials=np.ones(mesh.GetNE(), dtype=int))


def _solve(system):
    system.fix("A", 0.0, on=4)
    system.fix("A", lambda p: p[:, 1], on=2)   # (A = y on x = 1, natural on y = 0, 1: corner singularities there)
    system.step(1.0, Static())


def test_adaptive_loop():
    """A_z = 0 on x = 0, y on x = 1: each adapt refines the elements of the largest indicators (at the corners of
    x = 1), carries the boundary conditions (the model's), and the global estimate decreases."""
    model = _square()
    model.assign({1: Material()})
    system = LinearSystem(AV(dim=2), order=1, log_file=False)
    system.load_model(model)
    comm = system.comm
    _solve(system)
    estimates, sizes = [], []
    for _ in range(3):
        errors = system.error_estimate()
        assert errors.shape == (system.model.mesh.GetNE(),) and np.all(errors >= 0.0)
        estimates.append(np.sqrt(comm.allreduce(float(np.sum(errors ** 2)))))
        sizes.append(comm.allreduce(system.model.mesh.GetNE()))
        system = system.adapt(fraction=0.3)
        system.step(1.0, Static())
        assert np.isclose(np.ravel(system.probe("A", np.array([[1.0, 0.5]])))[-1], 0.5, atol=1e-6)
    assert sizes == sorted(sizes) and sizes[-1] > sizes[0]
    assert estimates[-1] < 0.8 * estimates[0]
    system.close()


def test_edge_field_estimate():
    model = cartesian_model(3, domains=("NON_CONDUCTING", "STRANDED_CONDUCTOR"), n=3)
    model.assign({1: Material(), 2: Winding()})
    system = LinearSystem(AV(dim=3), order=1, log_file=False)
    system.load_model(model)
    system.fix("A", 0.0, on=[1, 2, 3, 4, 5, 6])
    system.load("Js", [0.0, 0.0, 1e6], on=2)
    system.step(1.0, Static())
    errors = system.error_estimate()
    assert errors.shape == (system.model.mesh.GetNE(),)
    assert system.comm.allreduce(float(errors.sum())) > 0.0
    with pytest.raises(ValueError, match="fraction"):
        system.adapt(fraction=0.0)
    system.close()
