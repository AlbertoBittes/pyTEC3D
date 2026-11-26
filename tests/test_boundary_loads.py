"""Natural boundary conditions (pytec3d._boundary_loads, selection.set_boundary_flux): the library's boundary fluxes
on boundary attributes - densities, totals, functions, 2D planar and axisymmetric (dl), freeing; exact solves."""

import numpy as np
import pytest
from fem_models import cartesian_model, project

from pytec3d import selection as sel
from pytec3d._mfem import mfem
from pytec3d.errors import ModelError
from pytec3d.solver import Solver

pytest.importorskip("numba")

MU0 = 4e-7 * np.pi
RHO = 2e-6


def _max_error(gf, exact):
    """max |gf - exact| at the nodes (exact: a function of a point)."""
    class _Exact(mfem.PyCoefficient):
        def EvalValue(self, p):
            return exact(p)

    e = mfem.ParGridFunction(gf.ParFESpace())
    e.ProjectCoefficient(_Exact())
    e -= gf
    return e.ComputeMaxError(mfem.ConstantCoefficient(0.0))


def _static(solver):
    solver.time_step["transient_effects"] = False
    solver.solve()


@pytest.mark.parametrize("total", [False, True])
def test_current_injection(total):
    """A conductor cube (edge A-V), grounded at x = 1, a current density j entering at x = 0 (or the total j over the
    unit face): V = j rho (1 - x) exactly; A = 0 (fixed: static, decoupled)."""
    j = 3.0e6
    data = {"materials": {"1": {"mur": 1.0, "rho": RHO}, "2": {"mur": 1.0, "rho": RHO}}}
    solver = Solver("Elem8", order=1)
    solver.load_model(cartesian_model(3, domains=("SOLID_CONDUCTOR",) * 2, data=data, n=2))
    sel.set_boundary_condition(solver, "A", [0.0, 0.0, 0.0], boundary=[1, 2, 3, 4, 5, 6])
    sel.set_boundary_condition(solver, "V", 0.0, boundary=3)                 # x = 1: ground
    sel.set_boundary_flux(solver, "J_in", j, boundary=5, total=total)        # x = 0: 1 x 1, the total is j too
    _static(solver)
    V = solver.system.gridfunction("V")
    assert _max_error(V, lambda p: j * RHO * (1.0 - p[0])) < 1e-9 * j * RHO
    sel.set_boundary_flux(solver, "J_in", None, boundary=5)                  # freed: no current
    _static(solver)
    assert _max_error(solver.system.gridfunction("V"), lambda p: 0.0) < 1e-12
    solver.close()


@pytest.mark.parametrize(("formulation", "lz"), [("Elem4", 0.5), ("Elem5", 0.25)])
def test_flux_density_planar_and_axisymmetric(formulation, lz):
    """2D T-PHI without conductors: B_in = b entering at y = 0, PHI = 0 at y = 1: PHI = b / mu (1 - y) whatever dl
    (lz planar, 2 pi r lz axisymmetric: the kernels and the flux carry it alike). Axisymmetric, as a total: the flux
    I over the disc y = 0 (r <= 1), b = I / (pi lz)."""
    mur, b = 5.0, 0.2
    data = {"materials": {"1": {"mur": mur}, "2": {"mur": mur}}}
    solver = Solver(formulation, order=2, out_of_plane_length=lz)
    solver.load_model(cartesian_model(2, domains=("NON_CONDUCTING",) * 2, data=data, n=4))
    sel.set_boundary_condition(solver, "PHI", 0.0, boundary=3)
    if formulation == "Elem5":
        sel.set_boundary_flux(solver, "B_in", b * np.pi * lz, boundary=1, total=True)
    else:
        sel.set_boundary_flux(solver, "B_in", lambda x: np.full(len(x), b), boundary=1)
    _static(solver)
    phi = solver.system.gridfunction("PHI")
    assert _max_error(phi, lambda p: b / (MU0 * mur) * (1.0 - p[1])) < 1e-9 * b / (MU0 * mur)
    solver.close()


B0 = 0.3
#: A = B0 z e_x: B = B0 e_y uniform; on x = 1 (n = e_x) the surface current K_s = H x n = -B0 / mu0 e_z
K_X1 = [0.0, 0.0, -B0 / MU0]


@pytest.mark.parametrize("formulation", ["Elem8", "Elem6"])
def test_surface_current_3d(formulation):
    """Edge A (ND: the tangential trace, VectorFEDomainLFIntegrator on the boundary) and nodal A (H1: a component per
    block): A fixed on five faces, K_s on x = 1 - B = B0 e_y (edge A, determined up to gradients) and A = B0 z e_x
    (nodal A, gauged) exactly; K_s as a function too."""
    air = {"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0}}}
    solver = Solver(formulation, order=1)
    solver.load_model(cartesian_model(3, domains=("NON_CONDUCTING",) * 2, data=air, n=2))
    exact = lambda p: np.stack([B0 * p[:, 2], 0 * p[:, 0], 0 * p[:, 0]], axis=1)   # noqa: E731
    sel.set_boundary_condition(solver, "A", exact, boundary=[1, 2, 4, 5, 6])       # all but x = 1
    for value in (K_X1, lambda x: np.tile(K_X1, (len(x), 1))):
        sel.set_boundary_flux(solver, "K_s", value, boundary=3)
        _static(solver)
        system = solver.system
        if formulation == "Elem8":   # (edge A without gauge: A up to gradients - B = curl A is the field)
            points = np.array([[0.2, 0.3, 0.4], [0.9, 0.6, 0.1], [0.55, 0.95, 0.75]])
            B = sel.get_values_at(solver, "B", points)
            err = float(np.abs(B - np.array([0.0, B0, 0.0])).max())
        else:
            err = max(_max_error(system.gridfunction(f"A_{c}"), f) for c, f in
                      (("x", lambda p: B0 * p[2]), ("y", lambda p: 0.0), ("z", lambda p: 0.0)))
        assert err < 1e-9 * B0
    solver.close()


def test_surface_current_2d_planar():
    """A_z = -B0 x (B = B0 e_y): A_z fixed on y = 0, y = 1, x = 0; K_s on x = 1 (its z component; lz = 0.5)."""
    air = {"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0}}}
    solver = Solver("Elem0", order=2, out_of_plane_length=0.5)
    solver.load_model(cartesian_model(2, domains=("NON_CONDUCTING",) * 2, data=air, n=4))
    sel.set_boundary_condition(solver, "A_z", lambda x: -B0 * x[:, 0], boundary=[1, 3, 4])
    sel.set_boundary_flux(solver, "K_s", K_X1, boundary=2)
    _static(solver)
    assert _max_error(solver.system.gridfunction("A_z"), lambda p: -B0 * p[0]) < 1e-9 * B0
    solver.close()


def test_current_sheet_on_an_interface():
    """A current sheet K e_z on the interface x = 0.5 (boundary elements generated on its vertices: interior), A_z = 0
    at x = 0 and x = 1: the tent A_z = K / (2 nu) min(x, 1 - x) (H_y jumps by K)."""
    K, mur = 2.0e3, 2.0
    data = {"materials": {"1": {"mur": mur}, "2": {"mur": mur}}}
    model = cartesian_model(2, domains=("NON_CONDUCTING",) * 2, data=data, n=4)
    sel.select_position(model, 0, (0.5 - 1e-9, 0.5 + 1e-9), location="vertex")
    sel.generate_boundary(model, 7, location="vertex", outward_from=2)
    sel.set_attribute_set(model, "sheet", location="boundary")
    solver = Solver("Elem0", order=1)
    solver.load_model(model)
    sel.set_boundary_condition(solver, "A_z", 0.0, boundary=[2, 4])
    sel.set_boundary_flux(solver, "K_s", [0.0, 0.0, K], boundary="sheet")
    _static(solver)
    nu = 1.0 / (MU0 * mur)
    assert _max_error(solver.system.gridfunction("A_z"), lambda p: K / (2 * nu) * min(p[0], 1 - p[0])) \
        < 1e-9 * K / nu
    solver.close()


@pytest.mark.parametrize("dim", [2, 3])
def test_normal_flux_of_an_h_div_field(monkeypatch, dim):
    """RT: -grad(alpha div u) + beta u = beta x with the natural flux g = alpha div u = alpha dim on the whole
    boundary (VectorFEBoundaryFluxLFIntegrator: oriented outward), nothing fixed: u = x."""
    from pytec3d import _library
    from pytec3d._system import LinearSystem
    alpha, beta = 2.0, 5.0
    types = dict(_library.Library.element_types())
    types["Elem99"] = _library.Library.parse({"Elem99": {
        "geometry": "3D" if dim == 3 else "planar", "time_order": 0,
        "constants": {"alpha": str(alpha), "beta": str(beta)},
        "dof_fields": {"B": {"fec": "RT"}},
        "boundary_fluxes": {"g": {"field": "B", "sign": 1}},
        "dof_kernels": {"K": [{"trial": "div(B)", "coeff": "alpha", "test": "div(B)"},
                              {"trial": "B", "coeff": "beta", "test": "B"}],
                        "F": [{"coeff": "beta * np.array([x, y, z])", "test": "B"}]}}})["Elem99"]
    monkeypatch.setattr(_library.Library, "element_types", staticmethod(lambda: types))
    model = cartesian_model(dim, 99, n=2)
    sel.set_boundary_flux(model, "g", alpha * dim, boundary=list(range(1, 2 * dim + 1)))
    system = LinearSystem.of(model)
    x = system.solve()
    xe = project(system.forms, {"B": lambda p: np.array([p[0], p[1], p[2] if dim == 3 else 0.0])})
    d = x.GetDataArray() - xe.GetDataArray()
    from pytec3d._mfem import MPI
    assert MPI.COMM_WORLD.allreduce(float(np.abs(d).max(initial=0.0)), op=MPI.MAX) < 1e-8


def test_errors():
    data = {"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0, "rho": RHO}}}
    model = cartesian_model(3, 8, data=data)
    with pytest.raises(ModelError, match="no boundary flux 'B_in'"):
        sel.set_boundary_flux(model, "B_in", 1.0, boundary=1)
    with pytest.raises(ModelError, match="a total is a number"):
        sel.set_boundary_flux(model, "J_in", lambda x: x[:, 0], boundary=1, total=True)
    with pytest.raises(ModelError, match="a total is a number, of a scalar flux"):
        sel.set_boundary_flux(model, "K_s", 1.0, boundary=1, total=True)
    with pytest.raises(ModelError, match="a vector flux takes a 3D vector"):
        sel.set_boundary_flux(model, "K_s", 1.0, boundary=1)
    with pytest.raises(ModelError, match="a scalar flux takes a number"):
        sel.set_boundary_flux(model, "J_in", [1.0, 0.0, 0.0], boundary=1)
    with pytest.raises(ModelError, match="no boundary attribute 9"):
        sel.set_boundary_flux(model, "J_in", 1.0, boundary=9)
    air = cartesian_model(3, 8, domains=("NON_CONDUCTING",) * 2, data={"materials": {"1": {"mur": 1.0},
                                                                                     "2": {"mur": 1.0}}})
    with pytest.raises(ModelError, match="exists in no region"):
        sel.set_boundary_flux(air, "J_in", 1.0, boundary=1)
