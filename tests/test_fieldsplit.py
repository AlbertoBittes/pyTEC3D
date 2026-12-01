"""Mixed systems (several fields) solved by GMRES with the block preconditioner by field (pytec3d._fieldsplit):
A-V, T-PHI, and A with the circuit scalars VOLT, EMF (one unknown per coil)."""

import numpy as np
import pytest
from fem_models import cartesian_model, fix, project, step

from pytec3d import selection as sel
from pytec3d._fieldsplit import FieldSplit
from pytec3d._mfem import MPI, mfem
from pytec3d.system import LinearSystem, NonlinearSystem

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
    step(system)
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
    step(system, 1e-3)
    assert system.info.converged and _residual(system) <= 1e-7


def _global(system, name):
    """The values of a global field's unknowns (one per instance), gathered from the first rank."""
    b = system.layout.block(name)
    return MPI.COMM_WORLD.bcast(np.asarray(system.x.GetDataArray())[b.offset:b.offset + b.size].copy(), root=0)


def test_coils_get_one_unknown_per_global_field():
    """Two planar stranded coils, each its own material (x < 0.5: material 2; x > 0.5: material 3): one VOLT and one
    EMF per coil (the forms reduced by the prolongation, element -> its coil); the reduced blocks are the coil
    integrals: K_VOLT,VOLT = symmetry area / (R S) = 0.5, the VOLT column against A sums to -N / (S R) area = -5 (the
    H1 functions sum to one); a transient step converges."""
    coil = {"mur": 1.0, "cross_section": 0.5, "turns": 10.0, "resistance": 2.0, "symmetry": 1.0, "T": [0.0, 0.0, 1.0]}
    data = {"materials": {"1": {"mur": 1.0}, "2": coil, "3": coil}}
    model = cartesian_model(2, domains=("NON_CONDUCTING", "STRANDED_COIL"), data=data, n=4)
    sel.select_position(model, 0, (0.5, 1.0))
    sel.set_attribute(model, 3)
    model._load(0, 1, 1.0)
    system = LinearSystem.of(model)
    layout = system.layout
    assert [r[0] for r in FieldSplit.field_ranges(system)] == ["A", "VOLT", "EMF"]
    assert layout.fields["VOLT"].instances == (2, 3) and layout.fields["EMF"].instances == (2, 3)
    sizes = {name: MPI.COMM_WORLD.allreduce(hi - lo) for name, lo, hi in FieldSplit.field_ranges(system)}
    assert sizes["VOLT"] == 2 and sizes["EMF"] == 2
    K = system.forms.matrices("K")
    a, volt = layout.block("A_z"), layout.block("VOLT")
    vv = K[(volt.index, volt.index)]
    ones = mfem.Vector(np.ones(volt.size))
    y = mfem.Vector(volt.size)
    vv.Mult(ones, y)
    assert np.allclose(MPI.COMM_WORLD.bcast(np.asarray(y.GetDataArray()).copy(), root=0), [0.5, 0.5])
    av = K[(a.index, volt.index)]
    z = mfem.Vector(a.size)
    av.Mult(ones, z)   # the sum of both coils' columns: 2 x -5
    assert np.isclose(MPI.COMM_WORLD.allreduce(float(np.asarray(z.GetDataArray()).sum())), -10.0)
    fix(model, "A_z", [1, 2, 3, 4], lambda p: p[0])
    step(system, 1e-3)
    assert system.info.converged and _residual(system) <= 1e-7
    emf = _global(system, "EMF")
    assert emf.shape == (2,) and np.all(np.isfinite(emf))


def test_edge_a_v_with_air():
    """A transient step of edge A-V with a conductor (x < 0.5) in air - the mass term of A on the conductor only (its
    AMS regularized) - converges to the true residual. Driven by a tangential A on the boundary."""
    data = {"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0, "rho": 1e-6}}}
    model = cartesian_model(3, 8, domains=("NON_CONDUCTING", "SOLID_CONDUCTOR"), data=data, n=4)
    sel.set_boundary_condition(model, "A", lambda x: np.stack([-x[:, 1], x[:, 0], 0 * x[:, 0]], axis=1),
                               boundary=[1, 2, 3, 4, 5, 6])
    sel.set_boundary_condition(model, "V", 0.0, boundary=5)            # x = 0: a face of the conductor (its gauge)
    system = LinearSystem.of(model)
    step(system, 1e-3)
    assert system.info.converged and _residual(system) <= 1e-9


def test_circuit_coupled_conductor_gets_one_voltage():
    """A planar circuit-coupled conductor (x < 0.5) in a transient field: one V (its own material), floating: the V row
    is the conductor's net current, zero - V takes the value cancelling the induced net current."""
    data = {"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0, "rho": 1e-6}}}
    model = cartesian_model(2, domains=("NON_CONDUCTING", "CIRCUIT_COUPLED_CONDUCTOR"), data=data, n=4)
    model._load(0, 1, 1.0)
    system = LinearSystem.of(model)
    assert system.layout.fields["V"].instances == (2,)
    fix(model, "A_z", [1, 2, 3, 4], lambda p: p[0])
    step(system, 1e-3)
    assert system.info.converged and _residual(system) <= 1e-7
    v = _global(system, "V")
    assert v.shape == (1,) and np.isfinite(v[0]) and abs(v[0]) > 0.0
