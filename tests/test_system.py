"""The systems of a model (pytec3d._system): essential DOFs, their elimination, linear solves with hypre
preconditioners and Newton's method, on manufactured solutions the spaces contain (the discrete solution is the exact
one), periodic meshes included."""

import numpy as np
import pytest
from fem_models import cartesian_model, form_value, project

from pytec3d import periodic
from pytec3d import selection as sel
from pytec3d._mfem import MPI
from pytec3d._system import LinearSystem, NonlinearSystem, System

pytest.importorskip("numba")

MU0 = 4e-7 * np.pi
MUR = np.diag([1.0, 2.0, 4.0])
NU = 1.0 / (MU0 * np.diag(MUR))
CONDUCTORS = ("STRANDED_CONDUCTOR", "STRANDED_CONDUCTOR")


def _parabola(p):
    return np.array([0.0, 0.0, p[0] * (1 - p[0])])


def _square(p):
    return np.array([0.0, 0.0, p[0] ** 2])


def _cubic(p):
    return np.array([0.0, 0.0, p[0] ** 3])


def _model(dim, element_type, js, order, n=3, mur=MUR, **kw):
    data = {"materials": {"1": {"mur": mur.tolist()}, "2": {"mur": mur.tolist()}}, **kw.pop("data", {})}
    model = cartesian_model(dim, element_type, order=order, domains=CONDUCTORS, data=data, n=n, **kw)
    model.array("elem", "Js")[:] = js
    return model


def _fix(model, blocks, exact, attributes):
    for name in blocks:
        comp = name.partition("_")[2]
        k = "xyz".index(comp) if comp else None
        model._constraint(name).fix_boundary(attributes, lambda p, k=k: exact(p) if k is None else exact(p)[k])


def _test_type(monkeypatch, definition):
    """Registers a test-only element type as Elem99 (the library's types patched for the test)."""
    from pytec3d import _library
    types = dict(_library.Library.element_types())
    types["Elem99"] = _library.Library.parse({"Elem99": definition})["Elem99"]
    monkeypatch.setattr(_library.Library, "element_types", staticmethod(lambda: types))


def _max(a):
    return MPI.COMM_WORLD.allreduce(float(np.abs(a).max(initial=0.0)), op=MPI.MAX)


def _check(system, exact_fields, rtol=1e-8):
    x = system.solve()
    xe = project(system.forms, exact_fields)
    assert _max(x.GetDataArray() - xe.GetDataArray()) <= rtol * _max(xe.GetDataArray())
    return x, xe


def test_planar_potential():
    """-d/dx(nu_yy dA_z/dx) = Js_z with A_z = x (1 - x): Js_z = 2 nu_yy (anisotropic: the y entry of nu)."""
    model = _model(2, 0, [0.0, 0.0, 2 * NU[1]], order=2)
    _fix(model, ["A_z"], _parabola, [1, 2, 3, 4])
    system = LinearSystem.of(model)
    _check(system, {"A": _parabola})
    assert system.info.converged
    # a block of the solution as a grid function: A_z(0.5, y) = 1/4
    gf = system.gridfunction("A_z")
    assert np.isclose(_max(gf.GetDataArray()), 0.25)


def test_axisymmetric_potential():
    """A_z = r^2 (A_phi = -r^2): B_axis = -(1/r) d(r A_z)/dr = -3 r, Js_z = -d(nu_yy B_axis)/dr... = -3 nu_yy (lz 2 pi
    r on both sides; the integrands are polynomials: the discrete solution is the exact one)."""
    model = _model(2, 1, [0.0, 0.0, -3 * NU[1]], order=2, lz=0.5)
    _fix(model, ["A_z"], _square, [1, 2, 3, 4])
    _check(LinearSystem.of(model), {"A": _square})


def test_periodic_planar_potential():
    """The same potential on a mesh periodic in y (MakePeriodic): fixed on x = 0, 1 only."""
    def make(model):
        sel.select_pos(model, 1, (-1e-9, 1e-9), location="node")
        periodic.PeriodicBoundary(model, dy=1.0)

    model = _model(2, 0, [0.0, 0.0, 2 * NU[1]], order=2, periodic=make)
    _fix(model, ["A_z"], _parabola, [2, 4])
    _check(LinearSystem.of(model), {"A": _parabola})
    # 7 x 7 H1_2 nodes, the top row identified with the bottom one
    assert MPI.COMM_WORLD.allreduce(model._layout.block("A_z").size) == 7 * 6


def test_h1_vector_potential():
    """Nodal A (H1 components, curl-curl + nu div-div: the vector Laplacian for isotropic nu): A = (0, 0, x (1 - x)),
    -nu Laplacian A = (0, 0, 2 nu); AMG on the components as a system."""
    model = _model(3, 6, [0.0, 0.0, 2 / MU0], order=2, n=2, mur=np.eye(3))
    _fix(model, ["A_x", "A_y", "A_z"], _parabola, [1, 2, 3, 4, 5, 6])
    _check(LinearSystem.of(model), {"A": _parabola})


def test_edge_vector_potential():
    """Edge A (ND, no gauge: singular curl-curl, AMS): A = (0, 0, x (1 - x)), curl nu curl A = (0, 0, 2 nu_yy). The
    discrete A is defined up to a gradient: its curl is checked (energy of the error)."""
    model = _model(3, 8, [0.0, 0.0, 2 * NU[1]], order=2, n=2)
    model._constraint("A").fix_boundary([1, 2, 3, 4, 5, 6], _parabola)
    system = LinearSystem.of(model)
    x = system.solve()
    xe = project(system.forms, {"A": _parabola})
    e = model._layout.vector()
    e.GetDataArray()[:] = x.GetDataArray() - xe.GetDataArray()
    K = system.forms.matrix("K")
    assert form_value(K, e, e) <= 1e-16 * form_value(K, xe, xe)


def test_newton_on_a_linear_problem():
    """Newton (tangent = secant without laws) solves a linear problem in one iteration, as the linear system."""
    model = _model(2, 0, [0.0, 0.0, 2 * NU[1]], order=2)
    _fix(model, ["A_z"], _parabola, [1, 2, 3, 4])
    system = NonlinearSystem.of(model)
    _check(system, {"A": _parabola})
    assert system.newton_info.converged and system.newton_info.iterations == 1


def test_essential_dofs_and_unsupported_systems():
    model = cartesian_model(3, 6, data={"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0, "rho": 1e-7}}})
    system = LinearSystem.of(model)
    ess, values = system.essential()
    v = model._layout.block("V")
    assert np.array_equal(ess, v.offset + v.inactive_tdofs) and not values.any()
    assert system.mixed()
    with pytest.raises(NotImplementedError):
        System.of(model).solve()


@pytest.mark.parametrize("cls", [LinearSystem, NonlinearSystem])
@pytest.mark.parametrize("theta", [1.0, 0.5])
def test_first_order_transient(cls, theta):
    """lz sigma dA_z/dt - lz nu_yy d2A_z/dx2 = 0 with A_z = k (x^2 + 2 nu_yy t / sigma) (quadratic in space, linear in
    time: exact for the theta method), its values imposed on the boundary at the end of each step."""
    sigma, k, dt = 1e7, 1e-3, 1e-3
    rate = 2 * NU[1] * k / sigma

    def exact(t):
        return lambda p: np.array([0.0, 0.0, k * (p[0] ** 2 + 2 * NU[1] * t / sigma)])

    def exact_z(t):
        return lambda p: exact(t)(p)[2]

    data = {"materials": {"1": {"mur": MUR.tolist(), "rho": 1 / sigma}, "2": {"mur": MUR.tolist(), "rho": 1 / sigma}}}
    model = cartesian_model(2, 0, order=2, domains=("SOLID_CONDUCTOR",) * 2, data=data, n=3, lz=2.0)
    system = cls.of(model, theta=theta)
    assert system.time_order == 1
    system.x.GetDataArray()[:] = project(system.forms, {"A": exact(0.0)}).GetDataArray()
    system.v.GetDataArray()[:] = rate     # the initial rate (theta < 1 uses it)
    for _ in range(3):
        model._constraint("A_z").fix_boundary([1, 2, 3, 4], exact_z(system.t + dt))
        system.solve(dt)
    assert np.isclose(system.t, 3 * dt)
    xe = project(system.forms, {"A": exact(system.t)})
    assert _max(system.x.GetDataArray() - xe.GetDataArray()) <= 1e-8 * _max(xe.GetDataArray())
    assert _max(system.v.GetDataArray() - rate) <= 1e-6 * rate
    # a static step: the rates vanish
    system.solve()
    assert _max(system.v.GetDataArray()) == 0.0


def test_second_order_transient(monkeypatch):
    """A second order type (test only): -c Laplacian u + m d2u/dt2 = 0 with u = x^2 + a t^2 / 2, a = 2 c / m (constant
    acceleration: exact for Newmark's average acceleration)."""
    _test_type(monkeypatch, {
        "geometry": "planar", "time_order": 2, "constants": {"c": "2.0", "m": "3.0"},
        "dof_fields": {"PHI": {"fec": "H1"}},
        "dof_kernels": {"K": [{"trial": "grad(PHI)", "coeff": "c", "test": "grad(PHI)"}],
                        "M": [{"trial": "PHI", "coeff": "m", "test": "PHI"}]}})
    acc, dt = 2 * 2.0 / 3.0, 0.1

    def exact(t):
        return lambda p: p[0] ** 2 + acc * t ** 2 / 2

    model = cartesian_model(2, 99, order=2, n=3)
    system = LinearSystem.of(model)
    assert system.time_order == 2
    system.x.GetDataArray()[:] = project(system.forms, {"PHI": exact(0.0)}).GetDataArray()
    system.a.GetDataArray()[:] = acc
    for _ in range(3):
        model._constraint("PHI").fix_boundary([1, 2, 3, 4], exact(system.t + dt))
        system.solve(dt)
    xe = project(system.forms, {"PHI": exact(system.t)})
    assert _max(system.x.GetDataArray() - xe.GetDataArray()) <= 1e-8 * _max(xe.GetDataArray())
    assert _max(system.a.GetDataArray() - acc) <= 1e-6 * acc
    assert _max(system.v.GetDataArray() - acc * system.t) <= 1e-6 * acc * system.t


@pytest.mark.parametrize("dim", [2, 3])
def test_raviart_thomas_div_div(monkeypatch, dim):
    """-grad(alpha div u) + beta u = beta x with u = x (RT_0 holds it, div u = dim): hypre's ADS in 3D, AMS on the RT
    space in 2D; the normal trace fixed on the boundary."""
    _test_type(monkeypatch, {
        "geometry": "3D" if dim == 3 else "planar", "time_order": 0, "constants": {"alpha": "2.0", "beta": "5.0"},
        "dof_fields": {"B": {"fec": "RT"}},
        "dof_kernels": {"K": [{"trial": "div(B)", "coeff": "alpha", "test": "div(B)"},
                              {"trial": "B", "coeff": "beta", "test": "B"}],
                        "F": [{"coeff": "beta * np.array([x, y, z])", "test": "B"}]}})
    model = cartesian_model(dim, 99, n=2)
    model._constraint("B").fix_boundary(list(range(1, 2 * dim + 1)), lambda p: p)
    _check(LinearSystem.of(model), {"B": lambda p: np.array([p[0], p[1], p[2] if dim == 3 else 0.0])})


def test_discontinuous_field(monkeypatch):
    """An L2 field (order 2: L2_1 holds x): m u = m x, BoomerAMG on the mass matrix."""
    _test_type(monkeypatch, {
        "geometry": "planar", "time_order": 0, "constants": {"m": "4.0"},
        "dof_fields": {"PHI": {"fec": "L2"}},
        "dof_kernels": {"K": [{"trial": "PHI", "coeff": "m", "test": "PHI"}],
                        "F": [{"coeff": "m * x", "test": "PHI"}]}})
    model = cartesian_model(2, 99, order=2, n=2)
    _check(LinearSystem.of(model), {"PHI": lambda p: p[0]})


def test_static_steps_do_not_assemble_the_transient_forms():
    data = {"materials": {"1": {"mur": 1.0, "rho": 1e-7}, "2": {"mur": 1.0, "rho": 1e-7}}}
    model = cartesian_model(2, 0, domains=("SOLID_CONDUCTOR",) * 2, data=data)
    model._constraint("A_z").fix_boundary([1, 2, 3, 4], lambda p: p[0])
    system = LinearSystem.of(model)
    system.solve()
    assert system.forms.has("C") and "C" not in system.forms._assembled


def test_cyclic_sector():
    """Elem7 on an annular sector (1 < r < 2, 30 degrees) periodic under the rotation about z: the cylindrical
    components are identified across the cuts. A = g(r) e_phi, g = r / 3 + 2 / (3 r) (curl nu curl A = 0, div A = 0)
    with A = (0, 1, 0) on r = 1, 2."""
    theta = np.pi / 6

    def sector(p):
        r, phi = 1.0 + p[:, 0], theta * p[:, 1]
        return np.stack([r * np.cos(phi), r * np.sin(phi), p[:, 2]], axis=1)

    def make(model):   # the masters: the cut phi = 0 (y = 0); 30 degrees about z
        sel.select_pos(model, 1, (-1e-9, 1e-9), location="node")
        periodic.PeriodicBoundary(model, dy=30.0, coordinate_system={"type": "z_axis_cylindrical"})

    def exact(p):
        r = np.hypot(p[0], p[1])
        return (r / 3 + 2 / (3 * r)) * np.array([-p[1], p[0], 0.0]) / r

    model = _model(3, 7, [0.0, 0.0, 0.0], order=2, n=3, mur=np.eye(3), vertices=sector, periodic=make)
    for name, value in (("A_r", 0.0), ("A_z", 0.0), ("A_phi", lambda p: np.hypot(p[0], p[1]) / 3
                                                       + 2 / (3 * np.hypot(p[0], p[1])))):
        model._constraint(name).fix_boundary([3, 5], value)
    system = LinearSystem.of(model)
    x = system.solve()
    xe = project(system.forms, {"A": exact})
    assert _max(x.GetDataArray() - xe.GetDataArray()) <= 1e-3 * _max(xe.GetDataArray())


def test_step_matrix_reuse():
    """The linear system's step matrix and preconditioner are set up again only when the weights (dt), the essential
    DOFs or the couplings change; reused, the steps solve as a fresh system would."""
    sigma, k = 1e7, 1e-3

    def exact_z(t):
        return lambda p: k * (p[0] ** 2 + 2 * NU[1] * t / sigma)

    data = {"materials": {"1": {"mur": MUR.tolist(), "rho": 1 / sigma}, "2": {"mur": MUR.tolist(), "rho": 1 / sigma}}}

    def run(steps, reset_every_step=False):
        model = cartesian_model(2, 0, order=2, domains=("SOLID_CONDUCTOR",) * 2, data=data, n=3)
        system = LinearSystem.of(model)
        counts = []
        for dt, sides in steps:
            if reset_every_step:
                system._step_cache = None
            bc = model._constraint("A_z")
            bc.free(np.arange(bc.values.size))
            bc.fix_boundary(sides, exact_z(system.t + dt))
            system.solve(dt)
            counts.append(system.setups)
        return system, counts

    steps = [(1e-3, [1, 2, 3, 4]), (1e-3, [1, 2, 3, 4]), (2e-3, [1, 2, 3, 4]), (2e-3, [2, 4]), (2e-3, [2, 4])]
    reused, counts = run(steps)
    assert counts == [1, 1, 2, 3, 3]          # same dt: reused; another dt, another essential set: set up again
    fresh, _ = run(steps, reset_every_step=True)
    assert _max(reused.x.GetDataArray() - fresh.x.GetDataArray()) <= 1e-9 * _max(fresh.x.GetDataArray())


def test_solves_start_from_the_previous_solution():
    """A static step solved again with the same loads: the previous solution is the answer (no iterations needed)."""
    model = cartesian_model(2, 0, order=2, domains=("NON_CONDUCTING",) * 2, data={"materials": {
        "1": {"mur": MUR.tolist()}, "2": {"mur": MUR.tolist()}}}, n=3)
    system = LinearSystem.of(model)
    model._constraint("A_z").fix_boundary([1, 2, 3, 4], lambda p: p[0] ** 2)
    system.solve()
    first = system.info.iterations
    system.solve()
    assert first > 0 and system.info.iterations == 0 and system.setups == 1


@pytest.mark.parametrize("cls", [LinearSystem, NonlinearSystem])
def test_inconsistent_source_is_cleaned(cls):
    """Edge A magnetostatics (singular curl-curl, no gauge) with a cell-wise source that is not discretely
    solenoidal, Js = (x, 0, 0) at the element centres: the right-hand side (Newton's: the residual) is made orthogonal
    to the kernel gradients (GradientKernel: CG converges, else it diverges); the kernel is made once for the fixed
    DOFs and the forms of the step, shared by the steps (and the Newton iterations)."""
    from fem_models import element_centres

    from pytec3d._mfem import mfem
    model = _model(3, 8, [0.0, 0.0, 0.0], order=1, n=4)
    model._constraint("A").fix_boundary([1, 2, 3, 4, 5, 6], 0.0)
    system = cls.of(model)
    model.array("elem", "Js")[:, 0] = element_centres(model.mesh)[:, 0]
    for scale in (1.0, 2.0):
        model.array("elem", "Js")[:, 0] *= scale
        system.solve()
        info = system.info if cls is LinearSystem else system.newton_info
        assert info.converged
    assert len(system._kernels) == 1
    (kernel,) = system._kernels.values()
    assert kernel.parts
    if cls is LinearSystem:
        A, b = system.last_system
        for GkT, _, _, _ in kernel.parts:
            v = mfem.Vector(GkT.Height())
            GkT.Mult(b, v)
            assert np.sqrt(MPI.COMM_WORLD.allreduce(float(np.dot(v.GetDataArray(), v.GetDataArray())))) <= \
                1e-10 * system.norm(b)


@pytest.mark.parametrize("cls", [LinearSystem, NonlinearSystem])
def test_extrapolated_initial_guess(cls):
    """A_z linear in time (test_first_order_transient): from the second step the extrapolation u_n + dt v_n is the
    solution - no iteration; without it, iterations."""
    sigma, k, dt = 1e7, 1e-3, 1e-3

    def exact_z(t):
        return lambda p: k * (p[0] ** 2 + 2 * NU[1] * t / sigma)

    data = {"materials": {"1": {"mur": MUR.tolist(), "rho": 1 / sigma}, "2": {"mur": MUR.tolist(), "rho": 1 / sigma}}}
    counts = {}
    for extrapolate in (True, False):
        model = cartesian_model(2, 0, order=2, domains=("SOLID_CONDUCTOR",) * 2, data=data, n=3, lz=2.0)
        system = cls.of(model, extrapolate=extrapolate)
        assert cls.of(cartesian_model(2, 0, data=data, domains=("SOLID_CONDUCTOR",) * 2)).extrapolate is \
            (cls is LinearSystem)
        system.x.GetDataArray()[:] = project(system.forms, {"A": lambda p: np.array(
            [0.0, 0.0, exact_z(0.0)(p)])}).GetDataArray()
        system.v.GetDataArray()[:] = 2 * NU[1] * k / sigma
        for _ in range(3):
            model._constraint("A_z").fix_boundary([1, 2, 3, 4], exact_z(system.t + dt))
            system.solve(dt)
        info = system.info if cls is LinearSystem else system.newton_info
        counts[extrapolate] = info.iterations
    assert counts[True] == 0 and counts[False] > 0
