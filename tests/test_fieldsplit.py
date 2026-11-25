"""Mixed systems (several fields) solved by GMRES with the block preconditioner by field (pytec3d._fieldsplit):
A-V, T-PHI, and A with the circuit scalars VOLT, EMF."""

import numpy as np
import pytest
from fem_models import cartesian_model, project

from pytec3d import selection as sel
from pytec3d._fieldsplit import FieldSplit
from pytec3d._mfem import MPI, mfem
from pytec3d._system import LinearSystem, NonlinearSystem

pytest.importorskip("numba")


def _norm(v):
    a = np.asarray(v.GetDataArray())
    return float(np.sqrt(MPI.COMM_WORLD.allreduce(float(a @ a))))


def _residual(system):
    """||A x - b|| / ||b|| of the last solved (eliminated) system."""
    A, b = system.last_system
    x = system.x
    if system.coupling is not None:   # the reduced unknowns of the solution: P^T x / counts (exact: x = P y)
        P, n, kept = system.coupling
        y = mfem.Vector(n)
        y.GetDataArray()[:] = system.x.GetDataArray()[kept]
        x = y
    r = mfem.Vector(A.Height())
    A.Mult(x, r)
    r.GetDataArray()[:] -= b.GetDataArray()
    return _norm(r) / _norm(b)


@pytest.mark.parametrize("cls", [LinearSystem, NonlinearSystem])
def test_nodal_a_v(cls):
    """A (H1) fixed to (0, 0, x) on the boundary, V fixed to 3 on a conductor face: grad V = 0, A = (0, 0, x)."""
    model = cartesian_model(3, 6, data={"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0, "rho": 1e-7}}}, n=2)
    for c in "xyz":
        model._constraint(f"A_{c}").fix_boundary([1, 2, 3, 4, 5, 6], lambda p, c=c: p[0] if c == "z" else 0.0)
    model._constraint("V").fix_boundary([5], 3.0)                     # x = 0: a face of the conductor x < 0.5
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
    model._constraint("PHI").fix_boundary([1, 2, 3, 4], 0.0)
    system = LinearSystem.of(model)
    system.solve(1e-3)
    assert system.info.converged and _residual(system) <= 1e-7


def test_coil_with_circuit_scalars():
    """A planar stranded coil (x < 0.5) driven by its current: VOLT, EMF one per coil (couplings); static: the coil's
    resistance gives VOLT = CURR R / symmetry, EMF = 0, and A follows from the coil's current density."""
    R, symmetry, current = 2.0, 1.0, 5.0
    data = {"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0, "cross_section": 0.5, "turns": 10.0, "resistance": R,
                                                   "symmetry": symmetry, "T": [0.0, 0.0, 1.0]}}}
    model = cartesian_model(2, 0, domains=("NON_CONDUCTING", "STRANDED_COIL"), data=data, n=4)
    coil = model._attributes == [r for r in model._regions if r.domain == "STRANDED_COIL"][0].attribute
    model.coupling("VOLT", elements=coil)
    model.coupling("EMF", elements=coil)
    model._constraint("A_z").fix_boundary([1, 2, 3, 4], 0.0)
    sel.select(model, "MATERIAL", 2, location="elem")
    sel.set_load(model, "CURR", current)
    system = LinearSystem.of(model)
    assert [r[0] for r in FieldSplit.field_ranges(system)] == ["A", "VOLT", "EMF"]
    # one reduced unknown per coil and global field (their DOFs outside the coil dropped)
    sizes = {name: MPI.COMM_WORLD.allreduce(hi - lo) for name, lo, hi in FieldSplit.field_ranges(system)}
    assert sizes["VOLT"] == 1 and sizes["EMF"] == 1
    system.solve()
    assert system.info.converged and _residual(system) <= 1e-7
    volt = system.gridfunction("VOLT").GetDataArray()[coil]
    emf = system.gridfunction("EMF").GetDataArray()[coil]
    assert np.allclose(volt, current * R / symmetry) and np.allclose(emf, 0.0)
    A = system.gridfunction("A_z").GetDataArray()
    assert MPI.COMM_WORLD.allreduce(float(np.abs(A).max(initial=0.0)), op=MPI.MAX) > 0.0


def test_edge_a_v_with_air():
    """A transient step of edge A-V with a conductor (x < 0.5) in air - the mass term of A on the conductor only (its
    AMS regularized) - converges to the true residual. Driven by a tangential A on the boundary."""
    data = {"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0, "rho": 1e-6}}}
    model = cartesian_model(3, 8, domains=("NON_CONDUCTING", "SOLID_CONDUCTOR"), data=data, n=4)
    sel.select_all(model)
    sel.select_ext(model, "edge")
    sel.set_boundary_condition(model, "A", lambda x: np.stack([-x[:, 1], x[:, 0], 0 * x[:, 0]], axis=1),
                               location="edge")
    sel.select(model, "MATERIAL", 2, location="elem")
    sel.nsle(model)
    sel.select_one(model)
    sel.set_boundary_condition(model, "V", 0.0)
    system = LinearSystem.of(model)
    system.solve(1e-3)
    assert system.info.converged and _residual(system) <= 1e-9
