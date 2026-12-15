"""The systems (pytec3d.system): static, transient (theta method, Newmark) and Newton solves on manufactured solutions
the spaces contain (the discrete solution is the exact one), formulations of the user's own, element constraints,
time-harmonic solves, time-step halving, the output fields and their files."""

from enum import Enum

import numpy as np
import pytest
from points import MU0, at, norm

from pytec3d import (
    AV,
    Curve,
    DofField,
    Domain,
    Field,
    Formulation,
    Integrator,
    LinearSystem,
    Material,
    Model,
    NonlinearLaw,
    NonlinearSystem,
    Term,
    TPhi,
)
from pytec3d._mfem import MPI, mfem
from pytec3d.errors import ModelError, SolveError

J = 1e6


def square(n=4, m=4):
    return named(Model(mfem.Mesh.MakeCartesian2D(n, m, mfem.Element.QUADRILATERAL, True, 1.0, 1.0), {1: air()}))


def cube(n=3, nx=None):
    return named(Model(mfem.Mesh.MakeCartesian3D(nx or n, n, n, mfem.Element.HEXAHEDRON, 1.0, 1.0, 1.0), {1: air()}))


def named(model):
    """The attribute sets of MFEM's Cartesian meshes: "all" (attribute 1), "boundary" (every face), "ends" (2D: y = 0,
    1), "sides" (3D: y = 0, x = 1, z = 0, 1)."""
    model.add_set("all", [1])
    faces = 4 if model.mesh.Dimension() == 2 else 6
    model.add_set("boundary", list(range(1, faces + 1)), boundary=True)
    model.add_set("ends" if faces == 4 else "sides", [1, 3] if faces == 4 else [1, 3, 5, 6], boundary=True)
    return model


def air():
    return Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)})


class U(Enum):
    U = "u"


class Scalar(Formulation):
    """A formulation of a test: one H1 field u, c (grad u, grad v) (K), m (u, v) (C, or M with time order 2)."""

    def __init__(self, time_order=0, c=1.0, m=1.0, order=2):
        super().__init__(order)
        self.time_order, self.geometry, self.axisymmetric = time_order, 2, False
        self.domains = [Domain.NON_CONDUCTING]
        self.dof_fields = {U.U: DofField(mfem.H1_FECollection)}
        self.coefficients.update({"c": lambda p: c, "m": lambda p: m})
        self.integrators = [Integrator("K", mfem.DiffusionIntegrator, U.U, U.U, "c")]
        if time_order:
            self.integrators.append(Integrator("C" if time_order == 1 else "M", mfem.MassIntegrator, U.U, U.U, "m"))
        self.outputs[U.U] = {None: [Term(None, "value", U.U)]}
        self.scalar_outputs = {U.U}


def test_planar_potential():
    """2D A_z, Js everywhere (a stranded conductor), A = 0 on y = 0, 1: A_z = mu0 J y (1 - y) / 2 (order 2: exact);
    the outputs B and Jt (= Js)."""
    model = square(2, 4)
    model.materials = {1: Material(Domain.STRANDED_CONDUCTOR, {"mur": np.eye(3)})}
    system = LinearSystem(model, AV(dim=2, order=2))
    system.body_load(Field.JS, "all", J)
    system.boundary_condition(Field.A, "ends", 0.0)
    system.rel_tol = 1e-12
    system.step(1.0, static=True)
    for y in (0.2, 0.5, 0.9):
        assert np.isclose(at(system.solution[Field.A], [0.3, y]), MU0 * J * y * (1 - y) / 2, rtol=1e-9)
    # the output B = curl(A_z e_z): B_x = dA_z/dy
    assert np.allclose(at(system.outputs[Field.B], [0.3, 0.25]), [MU0 * J * 0.25, 0.0, 0.0], atol=1e-9 * MU0 * J)
    assert np.allclose(at(system.outputs[Field.JT], [0.3, 0.25]), [0.0, 0.0, J], atol=1e-9 * J)


def test_loads_follow_the_lists():
    """The body loads and boundary fluxes are read from the system's lists at every step: a load's assigned value
    applies, a removed load no longer does; a flux likewise (2D A_z: A = 0 at y = 0, the flux K_s at y = 1)."""
    model = square(2, 4)
    model.add_set("bottom", [1], boundary=True)
    model.add_set("top", [3], boundary=True)
    model.materials = {1: Material(Domain.STRANDED_CONDUCTOR, {"mur": np.eye(3)})}
    system = LinearSystem(model, AV(dim=2, order=2))
    system.boundary_condition(Field.A, "bottom", 0.0)
    load = system.body_load(Field.JS, "all", J)
    system.step(1.0, static=True)
    a1 = at(system.solution[Field.A], [0.3, 0.5])
    assert abs(a1) > 0.0
    load.value = 2 * J
    system.step(2.0, static=True)
    assert np.isclose(at(system.solution[Field.A], [0.3, 0.5]), 2 * a1, rtol=1e-9)
    system.body_loads.remove(load)
    system.step(3.0, static=True)
    assert abs(at(system.solution[Field.A], [0.3, 0.5])) < 1e-12 * abs(a1)
    flux = system.boundary_flux(Field.K_S, "top", J)
    system.step(4.0, static=True)
    a4 = at(system.solution[Field.A], [0.3, 0.5])
    assert abs(a4) > 0.0
    flux.value = -J
    system.step(5.0, static=True)
    assert np.isclose(at(system.solution[Field.A], [0.3, 0.5]), -a4, rtol=1e-9)
    system.boundary_fluxes.clear()
    system.step(6.0, static=True)
    assert abs(at(system.solution[Field.A], [0.3, 0.5])) < 1e-12 * abs(a4)


def test_a_failing_function_raises():
    """An error in a user's function (compiled by numba, called by MFEM from C, where it is only printed) is raised
    by the system's call."""
    model = square(2, 4)
    model.materials = {1: Material(Domain.STRANDED_CONDUCTOR, {"mur": np.eye(3)})}
    system = LinearSystem(model, AV(dim=2, order=2))
    with pytest.raises(ModelError, match="ZeroDivisionError|failed on another rank"):
        system.boundary_condition(Field.A, "ends", lambda x, t: 1.0 / (x[0] - x[0]))
        system.step(1.0, static=True)


def test_a_value_of_the_wrong_size():
    """A constant of other components than the field's: told by the call (or the step, changed later), never read in
    part."""
    model = square(2, 4)
    model.materials = {1: Material(Domain.STRANDED_CONDUCTOR, {"mur": np.eye(3)})}
    system = LinearSystem(model, AV(dim=2, order=1))
    with pytest.raises(ValueError, match="3 component.*a number"):
        system.boundary_condition(Field.A, "ends", (0.0, 0.0, 1.0))
    system.boundary_condition(Field.A, "ends", 0.0)
    with pytest.raises(ValueError, match="takes a number"):
        system.body_load(Field.JS, "all", (0.0, 0.0, J))
    load = system.body_load(Field.JS, "all", J)
    load.value = (J, J)   # (changed later: told by the step)
    with pytest.raises(ValueError, match="2 component"):
        system.step(1.0, static=True)
    load.value = J
    system.step(1.0, static=True)
    in_3d = LinearSystem(cube(2), AV(dim=3))
    with pytest.raises(ValueError, match=r"1 component.*3 \(a vector\)"):
        in_3d.body_load(Field.JS, "all", 1.0)


def test_axisymmetric_potential():
    """2D axisymmetric A_z (= -A_phi), Js uniform on 1 < r < 2, the exact A_z = a r^2 fixed on the boundary:
    -d/dr (nu (1/r) d(r A)/dr) = J gives a = -mu0 J / 3 (order 2: exact)."""
    mesh = mfem.Mesh.MakeCartesian2D(2, 2, mfem.Element.QUADRILATERAL, True, 1.0, 1.0)
    mesh.Transform(mfem.jit.vector(shape=(2,))(lambda x: np.array([1.0 + x[0], x[1]])))
    system = LinearSystem(named(Model(mesh, {1: air()})), AV(dim=2, axisymmetric=True, order=2))
    a = -MU0 * J / 3
    system.body_load(Field.JS, "all", J)
    system.boundary_condition(Field.A, "boundary", lambda x: a * x[0] ** 2)
    system.step(1.0, static=True)
    for r in (1.2, 1.5, 1.9):
        assert np.isclose(at(system.solution[Field.A], [r, 0.4]), a * r * r, rtol=1e-9)


def test_edge_vector_potential():
    """3D edge A (no gauge: AMS on the singular curl-curl), Js = J e_z, n x A = 0 on x = 0, 1 and z = 0, 1:
    B_y = -mu0 J (1 - 2 x) / 2; the output fields B, H, Jt."""
    model = cube(3, nx=16)
    model.materials = {1: Material(Domain.STRANDED_CONDUCTOR, {"mur": np.eye(3)})}
    system = LinearSystem(model, AV(dim=3))
    model = system.model
    system.body_load(Field.JS, "all", [0.0, 0.0, J])
    system.boundary_condition(Field.A, "sides", [0.0, 0.0, 0.0])
    system.step(1.0, static=True)
    for x in (0.28125, 0.53125, 0.78125):   # (order 1: B constant in each element, exact at its centre)
        B = at(system.solution[Field.A], [x, 0.5, 0.5], "curl")
        assert np.allclose(B, [0.0, -MU0 * J * (1 - 2 * x) / 2, 0.0], atol=1e-8 * MU0 * J)
    x = 0.28125   # (an element centre)
    assert np.allclose(at(system.outputs[Field.H], [x, 0.5, 0.5]), [0.0, -J * (1 - 2 * x) / 2, 0.0], atol=1e-3 * J)
    assert np.allclose(at(system.outputs[Field.JT], [x, 0.5, 0.5]), [0.0, 0.0, J], atol=1e-9 * J)   # (Jt = Js)
    half = model.select(where=lambda p: p[:, 0] < 0.5)   # (B linear in x, constant per element: midpoint rule)
    assert np.allclose(system.integrate(Field.B, half), [0.0, -MU0 * J / 8, 0.0], atol=1e-8 * MU0 * J)


def test_threads():
    """A system's threads are OpenMP's at its calls (hypre's AMS here); B is the one of one thread (A, without a gauge,
    up to a gradient)."""
    from pytec3d._mfem import _openmp
    solutions = []
    for threads in (1, 3):
        model = cube(3, nx=8)
        model.materials = {1: Material(Domain.STRANDED_CONDUCTOR, {"mur": np.eye(3)})}
        system = LinearSystem(model, AV(dim=3), threads=threads)
        system.body_load(Field.JS, "all", [0.0, 0.0, J])
        system.boundary_condition(Field.A, "sides", [0.0, 0.0, 0.0])
        _openmp.omp_set_num_threads(5)   # (changed by someone else: the step sets the system's again)
        system.step(1.0, static=True)
        assert _openmp.omp_get_max_threads() == threads
        solutions.append(np.asarray(system.outputs[Field.B].GetDataArray()).copy())
    assert np.allclose(solutions[0], solutions[1], rtol=1e-6, atol=1e-6 * np.abs(solutions[0]).max())


def test_steps_keep_nothing_more():
    """Steps make no new MFEM objects to keep (the boundary conditions' markers: made once)."""
    model = cube(3)
    model.materials = {1: Material(Domain.STRANDED_CONDUCTOR, {"mur": np.eye(3)})}
    system = LinearSystem(model, AV(dim=3))
    system.body_load(Field.JS, "all", [0.0, 0.0, J])
    system.boundary_condition(Field.A, "sides", [0.0, 0.0, 0.0])
    system.step(1.0, static=True)
    kept = len(system._kept)
    for t in (2.0, 3.0):
        system.step(t, static=True)
    assert len(system._kept) == kept


@pytest.mark.parametrize("cls", [LinearSystem, NonlinearSystem])
@pytest.mark.parametrize("theta", [1.0, 0.5])
def test_first_order_transient(cls, theta):
    """m du/dt - c laplace(u) = 0 with u = x^2 + 2 c t / m (quadratic in space, linear in time: exact for the theta
    method), its values on the boundary at the end of each step."""
    c, m, dt = 2.0, 3.0, 0.1
    rate = 2 * c / m
    system = cls(square(3, 3), Scalar(time_order=1, c=c, m=m))
    system.solution[U.U].ProjectCoefficient(mfem.jit.scalar(lambda x: x[0] ** 2))
    system.rate[U.U].Assign(rate)   # (theta < 1 uses it)
    system.boundary_condition(U.U, "boundary", lambda x, t: x[0] ** 2 + rate * t)
    for k in range(1, 4):
        system.step(k * dt, theta=theta)
    assert np.isclose(system.time, 3 * dt)
    for p in ([0.3, 0.4], [0.8, 0.1]):
        assert np.isclose(at(system.solution[U.U], p), p[0] ** 2 + rate * system.time, rtol=1e-9)
        assert np.isclose(at(system.rate[U.U], p), rate, rtol=1e-7)
    system.step(system.time, static=True)   # (a static step: the rates vanish)
    assert norm(system.rate[U.U]) == 0.0


def test_second_order_transient():
    """m d2u/dt2 - c laplace(u) = 0 with u = x^2 + a t^2 / 2, a = 2 c / m (a constant acceleration: exact for
    Newmark's average acceleration)."""
    c, m, dt = 2.0, 3.0, 0.1
    acc = 2 * c / m
    system = LinearSystem(square(3, 3), Scalar(time_order=2, c=c, m=m))
    system.solution[U.U].ProjectCoefficient(mfem.jit.scalar(lambda x: x[0] ** 2))
    system.acceleration[U.U].Assign(acc)
    system.boundary_condition(U.U, "boundary",
                              lambda x, t: x[0] ** 2 + acc * t * t / 2)
    for k in range(1, 4):
        system.step(k * dt)
    t = system.time
    assert np.isclose(at(system.solution[U.U], [0.3, 0.4]), 0.09 + acc * t * t / 2, rtol=1e-9)
    assert np.isclose(at(system.rate[U.U], [0.3, 0.4]), acc * t, rtol=1e-7)
    assert np.isclose(at(system.acceleration[U.U], [0.3, 0.4]), acc, rtol=1e-7)


def test_a_transient_step_goes_forward():
    system = LinearSystem(square(2, 2), Scalar(time_order=1))
    with pytest.raises(ValueError):
        system.step(0.0)


class DivDiv(Formulation):
    """-grad(alpha div u) + beta u = beta x on Raviart-Thomas: u = x (RT_0 holds it)."""

    def __init__(self, dim):
        super().__init__(1)
        self.time_order, self.geometry, self.axisymmetric = 0, dim, False
        self.domains = [Domain.NON_CONDUCTING]
        self.dof_fields = {Field.B: DofField(mfem.RT_FECollection)}
        self.coefficients.update({"alpha": lambda p: 2.0, "beta": lambda p: 5.0,
                                  "f": lambda p: 5.0 * p["x"][:, :dim]})
        self.integrators = [Integrator("K", mfem.DivDivIntegrator, Field.B, Field.B, "alpha"),
                            Integrator("K", mfem.VectorFEMassIntegrator, Field.B, Field.B, "beta"),
                            Integrator("F", mfem.VectorFEDomainLFIntegrator, Field.B, None, "f")]
        self.outputs[Field.B] = {None: [Term(None, "value", Field.B)]}


@pytest.mark.parametrize("dim", [2, 3])
def test_raviart_thomas_div_div(dim):
    """An RT field: hypre's ADS in 3D, AMS in 2D; the normal trace fixed on the boundary."""
    system = LinearSystem(square(2, 2) if dim == 2 else cube(2), DivDiv(dim))
    system.boundary_condition(Field.B, "boundary", lambda x: x[:dim].copy())
    system.rel_tol = 1e-12
    system.step(1.0, static=True)
    p = [0.3, 0.6, 0.7][:dim]
    assert np.allclose(at(system.solution[Field.B], p), p, rtol=1e-8)


def test_element_constraint():
    """Laplace with u = 1 on the elements of a block (every DOF of their closure), u = 0 on the boundary."""
    system = LinearSystem(square(10, 10), Scalar(order=1))
    system.boundary_condition(U.U, "boundary", 0.0)
    block = system.model.select(where=lambda x: np.all(np.abs(x - 0.5) < 0.2, axis=1))
    constraint = system.element_constraint(U.U, block, 1.0)
    system.step(0.0, static=True)
    assert MPI.COMM_WORLD.allreduce(len(constraint.dofs)) == 25   # (16 elements, 5 x 5 vertices)
    assert np.isclose(system.integrate(U.U, block), 0.16, rtol=1e-12)
    system.element_constraints.remove(constraint)   # (removed: the next step without it)
    system.step(0.0, static=True)
    assert norm(system.solution[U.U]) < 1e-12


def test_newton_on_a_linear_problem():
    """Newton without laws (the tangent is the matrix) solves in one iteration: the linear system's solution."""
    linear, newton = (cls(square(2, 4), AV(dim=2, order=2)) for cls in (LinearSystem, NonlinearSystem))
    for system in (linear, newton):
        system.rel_tol = 1e-12   # (the two solutions compared to 1e-9: tight solves)
        system.body_load(Field.JS, "all", J)
        system.boundary_condition(Field.A, "ends", 0.0)
        system.step(1.0, static=True)
    assert "1 Newton" in newton._newton_text
    assert norm(np.asarray(newton.solution[Field.A].GetDataArray()) - linear.solution[Field.A].GetDataArray()) \
        <= 1e-9 * norm(linear.solution[Field.A])


def test_the_previous_solution_is_the_answer():
    """A static step solved again with the same loads: no Krylov iteration, the matrix reused."""
    system = LinearSystem(square(2, 4), AV(dim=2, order=2))
    system.body_load(Field.JS, "all", J)
    system.boundary_condition(Field.A, "ends", 0.0)
    system.step(1.0, static=True)
    first, cache = system._iterations, system._cache
    system.step(1.0, static=True)
    assert first > 0 and system._iterations == 0 and system._cache is cache


def test_harmonic():
    """(K + j w C) U = F on a conductor, A = 1 on two sides: the real form's equations hold, a phase reuses the
    phasors (q(0) - j q(pi / 2) = U), the state at phase 0 is Re(U)."""
    sigma, f = 1.0 / MU0, 0.5   # (diffusivity 1)
    model = square(2, 8)
    model.materials = {1: Material(Domain.SOLID_CONDUCTOR, {"mur": np.eye(3), "rho": MU0 * np.eye(3)})}
    system = LinearSystem(model, AV(dim=2, order=2))
    system.boundary_condition(Field.A, "ends", 1.0)
    real = at(system.harmonic(f)[Field.A], [0.5, 0.5])
    phasor = system._phasor[1]
    imag = -at(system.harmonic(f, phase=np.pi / 2)[Field.A], [0.5, 0.5])
    assert system._phasor[1] is phasor
    # the exact phasor of u_t = u_yy, u = 1 at y = 0, 1: cosh(k (y - 1/2)) / cosh(k / 2), k = sqrt(j w)
    k = np.sqrt(1j * 2 * np.pi * f * sigma * MU0)
    exact = 1.0 / np.cosh(k / 2)
    assert abs(real + 1j * imag - exact) < 1e-4


def test_harmonic_phase():
    """A value of time is its waveform: A = 0.5 + cos(w t + a) on the sides gives the phasor (0.5 + e^(j a)) times
    that of A = 1."""
    sigma, f, a = 1.0 / MU0, 0.5, 0.7
    w = 2 * np.pi * f
    model = square(2, 8)
    model.materials = {1: Material(Domain.SOLID_CONDUCTOR, {"mur": np.eye(3), "rho": MU0 * np.eye(3)})}
    system = LinearSystem(model, AV(dim=2, order=2))
    system.boundary_condition(Field.A, "ends", lambda x, t: 0.5 + np.cos(w * t + a))
    system.time = 0.3
    phasor = (at(system.harmonic(f)[Field.A], [0.5, 0.5])
              - 1j * at(system.harmonic(f, phase=np.pi / 2)[Field.A], [0.5, 0.5]))
    k = np.sqrt(1j * w * sigma * MU0)
    exact = (0.5 + np.exp(1j * (a + w * 0.3))) / np.cosh(k / 2)
    assert abs(phasor - exact) < 1e-4


def test_time_step_halving():
    """A transient Newton step that fails (too few iterations: 5 needed at dt = 0.1) is halved up to
    max_bisections times; without halving the failure is raised and the state is left as before the step."""
    law = NonlinearLaw("nu", [Field.B], Curve(lambda b: b / MU0 * (1.0 + b * b)))

    def make():
        model = square(2, 8)
        model.materials = {1: Material(Domain.SOLID_CONDUCTOR, {"rho": 1e-6 * np.eye(3)}, [law])}
        system = NonlinearSystem(model, AV(dim=2, order=2))
        system.boundary_condition(Field.A, "ends",
                                  lambda x, t: 0.5 * t)
        return system

    reference = make()
    for t in (0.05, 0.1):
        reference.step(t)
    system = make()
    system.newton_max_iter = 4
    with pytest.raises(SolveError):
        system.step(0.1)
    assert system.time == 0.0 and norm(system.solution[Field.A]) == 0.0
    system.max_bisections = 1
    system.step(0.1)
    assert system.time == 0.1
    assert norm(np.asarray(system.solution[Field.A].GetDataArray()) - reference.solution[Field.A].GetDataArray()) \
        <= 1e-8 * norm(reference.solution[Field.A])


def test_conditions_on_attribute_sets():
    """Boundary conditions, fluxes and body loads act on whole attributes: given by attribute set, by name only."""
    system = LinearSystem(square(2, 2), AV(dim=2))
    for wrong in ("missing", system.model.select(kind="boundary")):
        with pytest.raises(ModelError, match="attribute set"):
            system.boundary_condition(Field.A, wrong, 0.0)
    with pytest.raises(ModelError, match="attribute set"):
        system.body_load(Field.JS, "boundary", 1.0)   # (a boundary set, not an element one)


def test_write(tmp_path):
    """The output fields at each step: cycles of a ParaView data collection."""
    tmp_path = type(tmp_path)(MPI.COMM_WORLD.bcast(str(tmp_path)))   # (one directory for the ranks)
    system = LinearSystem(square(2, 2), AV(dim=2))
    system.boundary_condition(Field.A, "boundary", lambda x: x[0])
    for t in (1.0, 2.0):
        system.step(t, static=True)
        system.write("square", str(tmp_path))
    if MPI.COMM_WORLD.rank == 0:
        assert (tmp_path / "square" / "square.pvd").is_file()
        assert len([p for p in (tmp_path / "square").iterdir() if p.is_dir()]) == 2


def test_tphi_hb_law_of_a_linear_curve_is_the_linear_system():
    """T-phi, a conductor of mur 50 in a rising field: a law of mu, the linear curve mu0 50 H gives the linear solve."""
    def run(cls, laws):
        model = cube(6)
        model.materials[2] = Material(Domain.SOLID_CONDUCTOR, {"rho": 1e-6 * np.eye(3), "mur": 50 * np.eye(3)}, laws)
        model.set_attribute(model.select(where=lambda p: np.all(abs(p - 0.5) < 0.2, axis=1)), 2)
        system = cls(model, TPhi(dim=3))
        system.boundary_condition(Field.PHI, "boundary",
                                  lambda x, t: -1e5 * t / 1e-3 * x[2])
        for t in (1e-4, 2e-4):
            system.step(t)
        return system
    linear = run(LinearSystem, [])
    newton = run(NonlinearSystem, [NonlinearLaw("mu", [Field.H], Curve(lambda h: 50 * MU0 * h))])
    for f in (Field.H, Field.JT):   # (T and PHI: up to a gradient in the conductor, no gauge here)
        a, b = (np.asarray(s.outputs[f].GetDataArray()) for s in (linear, newton))
        assert norm(a - b) <= 1e-8 * norm(a)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
