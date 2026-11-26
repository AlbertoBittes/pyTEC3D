"""Mixed systems (several fields) solved by GMRES with the block preconditioner by field (pytec3d._fieldsplit):
A-V, T-PHI; the circuit scalars VOLT, EMF refused (circuit equations pending)."""

import numpy as np
import pytest
from fem_models import cartesian_model, fix, project

from pytec3d import selection as sel
from pytec3d._fieldsplit import FieldSplit
from pytec3d._mfem import MPI, mfem
from pytec3d._system import LinearSystem, NonlinearSystem
from pytec3d.errors import SolveError

pytest.importorskip("numba")


def _norm(v):
    a = np.asarray(v.GetDataArray())
    return float(np.sqrt(MPI.COMM_WORLD.allreduce(float(a @ a))))


def _residual(system):
    """||A x - b|| / ||b|| of the last solved (eliminated) system."""
    A, b = system.last_system
    x = system.x
    r = mfem.Vector(A.Height())
    A.Mult(x, r)
    r.GetDataArray()[:] -= b.GetDataArray()
    return _norm(r) / _norm(b)


@pytest.mark.parametrize("cls", [LinearSystem, NonlinearSystem])
def test_nodal_a_v(cls):
    """A (H1) fixed to (0, 0, x) on the boundary, V fixed to 3 on a conductor face: grad V = 0, A = (0, 0, x)."""
    model = cartesian_model(3, 6, data={"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0, "rho": 1e-7}}}, n=2)
    for c in "xyz":
        fix(model, f"A_{c}", [1, 2, 3, 4, 5, 6], lambda p, c=c: p[0] if c == "z" else 0.0)
    fix(model, "V", [5], 3.0)                     # x = 0: a face of the conductor x < 0.5
    system = cls.of(model)
    assert [r[0] for r in FieldSplit.field_ranges(system)] == ["A", "V"]
    system.solve()
    xe = project(system.forms, {"A": lambda p: np.array([0.0, 0.0, p[0]]), "V": lambda p: 3.0}).GetDataArray()
    active = np.ones(model._layout.size, dtype=bool)
    v = model._layout.block("V")
    active[v.offset + v.inactive_tdofs] = False                       # V is zero outside the conductor
    err = np.abs(system.x.GetDataArray() - xe)[active].max(initial=0.0)
    assert MPI.COMM_WORLD.allreduce(float(err), op=MPI.MAX) <= 1e-8


def test_planar_t_phi_step():
    """A transient step of planar T-PHI (T in the conductor, PHI everywhere; a magnet drives it): a coupled,
    nonsymmetric system solved to its tolerance."""
    data = {"materials": {"1": {"mur": 1.0, "M": [1e5, 0.0, 0.0]}, "2": {"mur": 1.0, "rho": 1e-6}}}
    model = cartesian_model(2, 4, domains=("HARD_MAGNETIC", "SOLID_CONDUCTOR"), data=data, n=4)
    fix(model, "PHI", [1, 2, 3, 4], 0.0)
    system = LinearSystem.of(model)
    system.solve(1e-3)
    assert system.info.converged and _residual(system) <= 1e-7


def test_global_fields_wait_for_the_circuit_equations():
    """A stranded coil's circuit unknowns (VOLT, EMF: global fields) are refused by the systems: their circuit
    equations are pending (the DOF couplings are retired)."""
    data = {"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0, "cross_section": 0.5, "turns": 10.0, "resistance": 2.0,
                                                   "symmetry": 1.0, "T": [0.0, 0.0, 1.0]}}}
    model = cartesian_model(2, 0, domains=("NON_CONDUCTING", "STRANDED_COIL"), data=data, n=4)
    with pytest.raises(SolveError, match="circuit equations"):
        LinearSystem.of(model)


def test_edge_a_v_with_air():
    """A transient step of edge A-V with a conductor (x < 0.5) in air - the mass term of A on the conductor only (its
    AMS regularized) - converges to the true residual. Driven by a tangential A on the boundary."""
    data = {"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0, "rho": 1e-6}}}
    model = cartesian_model(3, 8, domains=("NON_CONDUCTING", "SOLID_CONDUCTOR"), data=data, n=4)
    sel.set_boundary_condition(model, "A", lambda x: np.stack([-x[:, 1], x[:, 0], 0 * x[:, 0]], axis=1),
                               boundary=[1, 2, 3, 4, 5, 6])
    sel.set_boundary_condition(model, "V", 0.0, boundary=5)            # x = 0: a face of the conductor (its gauge)
    system = LinearSystem.of(model)
    system.solve(1e-3)
    assert system.info.converged and _residual(system) <= 1e-9
