"""One slab problem for every formulation, and its 1D finite-element solution.

The slab is 0 < x < CORE, the winding CORE < x < WIDTH carries the current density -H / (WIDTH - CORE) along z, so that
the field in the slab at x = CORE is H along y. A = A_z(x), J = J_z(x), H = H_y(x). x = 0 is a plane (an axis) of
symmetry: A = 0.
The T-phi and PHI types have the field H as the potential -H y (no winding), or the winding as Js (PHI3D_nodal).
"""

from dataclasses import dataclass, field

import numpy as np
from grids import box
from vtkmodules.vtkCommonCore import VTK_INT

from pytec3d import Solver, mesh, tree_gauge

MU0 = 4e-7 * np.pi
CORE, WIDTH, SIZE = 1.0, 1.25, 0.2
NX, NW = 12, 2  # cells of the slab and of the winding
X_CORE = np.linspace(0.0, CORE, NX + 1) ** 0.8  # finer near the surface
X = np.concatenate((X_CORE, np.linspace(CORE, WIDTH, NW + 1)[1:]))

IRON = np.array([[0.0, 0.0], [1e3, 0.8], [4e3, 1.3], [2e4, 1.7], [2e5, 2.0], [2e6, 4.3]])  # H, B
#: Tolerances so tight that the Newton error is nothing beside the rounding errors.
TIGHT = {"absolute_residual_tolerance": 1e-35, "relative_residual_tolerance": 1e-11,
         "absolute_step_tolerance": 1e-30, "relative_step_tolerance": 1e-12}

A_2D = ["AVA2D_nodal", "AVA2D_nodal_timint"]
A_NODAL = ["AVA3D_nodal", "AVA3D_nodal_timint"]
A_EDGE = ["AVA3D_edge", "AVA3D_edge_timint", "AA3D_edge"]
A_TYPES = A_2D + A_NODAL + A_EDGE
T_TYPES = ["TPHI2D_edge", "TPHI3D_edge"]


def curve(table):
    """Value of a curve (rows x, y) at any x > 0: piecewise linear, the last segment goes on."""
    x, y = np.asarray(table).T
    slopes = np.diff(y) / np.diff(x)

    def value(v):
        k = np.clip(np.searchsorted(x, v, side="right") - 1, 0, len(slopes) - 1)
        return y[k] + slopes[k] * (v - x[k])

    def slope(v):
        return slopes[np.clip(np.searchsorted(x, v, side="right") - 1, 0, len(slopes) - 1)]

    return value, slope


def power_table(jc=1e6, ec=1e-4, n=10, floor=1e-12, points=400):
    """Rows J, E of a power law, with a small constant resistivity."""
    j = np.concatenate(([0.0], jc * np.geomspace(1e-2, 10.0, points)))
    return np.column_stack((j, floor * j + ec * (j / jc) ** n))


# ------------------------------------------------------------------------------------------------ the 3D / 2D model


@dataclass
class Slab:
    """A loaded model of the slab."""

    solver: Solver
    formulation: str
    cells: np.ndarray  # x index of each cell
    grid: object = None
    potential: np.ndarray = None  # the points where PHI = -H y is fixed
    extra: dict = field(default_factory=dict)

    def drive(self, h):
        """Set the field at the surface."""
        if self.formulation in T_TYPES:
            y = mesh.points(self.grid)[self.potential, 1]
            mesh.array_values(self.grid, "_PHI", "node")[self.potential] = -h * y
        elif "coil" in self.extra:
            current = -h * SIZE / self.extra["turns"]  # J = turns * i / (area of the winding)
            mesh.array_values(self.grid, "CURR", "node")[self.extra["master"]] = current
        else:
            mesh.array_values(self.grid, "Js", "elem")[self.cells >= NX, 2] = -h / (WIDTH - CORE)

    def step(self, t, transient=True, theta=1.0):
        self.solver.time_step.update(time=t, transient_effects=transient, theta=theta)
        self.solver.solve()

    def profile(self, name, component):
        """The mean of an output over the cells of each x index; all those cells must agree."""
        values = mesh.array_values(self.grid, name, "elem")[:, component]
        rows = [values[self.cells == k] for k in range(self.cells.max() + 1)]
        spread = max(np.ptp(r) for r in rows)
        assert spread <= 1e-6 * max(np.abs(values).max(), 1e-30), (name, spread)
        return np.array([r.mean() for r in rows])


def build(formulation, *, domain="SOLID_CONDUCTOR", rho=1e-6, mur=1.0, law=None, magnetization=0.0, axisymmetric=False,
          order=1, settings=None, coil=False, resistance=1e-2, turns=10.0):
    """A loaded slab; ``law`` is called with the model before the load."""
    two_d = formulation in A_2D or formulation == "TPHI2D_edge"
    t_phi = formulation in T_TYPES
    phi = formulation == "PHI3D_nodal"
    x = X_CORE if t_phi else X
    shape = (len(x) - 1, 2) if two_d else (len(x) - 1, 2, 2)
    grid = box(x, *[np.linspace(0.0, SIZE, n + 1) for n in shape[1:]])
    solver = Solver.from_grid(grid, mesh_name="slab")
    row = {"element_type": formulation, "option1": domain, "option2": order, "option3": int(axisymmetric)}
    core = {"mur": (mur * np.eye(3)).tolist()}
    if domain in ("SOLID_CONDUCTOR", "CIRCUIT_COUPLED_CONDUCTOR"):
        core["rho"] = (rho * np.eye(3)).tolist()
    if magnetization:
        core["M"] = [0.0, magnetization, 0.0]
    area = (WIDTH - CORE) * SIZE
    constants = {"thickness": 1.0} if two_d else {}
    if coil:
        constants |= {"cross_section": area, "turns": turns, "resistance": resistance, "symmetry": 1.0, "T": [0, 0, 1]}
        constants |= {"radius": 1.0} if two_d else {"volume": area * SIZE}
    solver.model.data = {
        "element_types": {"1": row, "2": row | {"option1": "STRANDED_COIL" if coil else "STRANDED_CONDUCTOR"}},
        "materials": {"1": core, "2": {"mur": np.eye(3).tolist()}},
        "constants": {"1": constants},
    }
    if t_phi:
        del solver.model.data["element_types"]["2"], solver.model.data["materials"]["2"]
    if settings is None:  # B(H) is steep at the origin: full Newton steps cycle in the T-phi types
        settings = {"require_residual_reduction": t_phi}
    solver.solver_settings = {"nonlinear": TIGHT | settings}
    solver.model.update_grid()
    if law is not None:
        law(solver.model)
    cells = np.searchsorted(x, mesh.cell_centroids(grid)[:, 0]) - 1
    for name in ("TYPE", "MATERIAL"):
        mesh.array_values(grid, name, "elem")[:] = np.where(cells < NX, 1, 2)
    slab = Slab(solver, formulation, cells, grid)
    xyz = mesh.points(grid)
    sides = np.isclose(xyz[:, 2], 0.0) | np.isclose(xyz[:, 2], SIZE) if not two_d else np.zeros(len(xyz), bool)
    inside = xyz[:, 0] < CORE + 1e-9
    if t_phi:
        _t_phi_conditions(slab, xyz, sides, domain)
    elif phi:
        _phi_conditions(slab, xyz)
    else:
        _a_conditions(slab, xyz, sides, inside, domain, formulation)
    if coil:
        winding = xyz[:, 0] > CORE - 1e-9
        solver.model.add_dof_couplings({1: ["VOLT", "EMF"]})
        cp = np.where(winding, 1, 0)
        mesh.add_array(grid, "CP_0", "node", dtype=VTK_INT)
        mesh.array_values(grid, "CP_0", "node")[:] = cp
        slab.extra.update(coil=True, turns=turns, resistance=resistance, master=int(np.flatnonzero(winding)[0]))
    if domain == "CIRCUIT_COUPLED_CONDUCTOR":
        solver.model.add_dof_couplings({1: ["V"]})
        mesh.add_array(grid, "CP_0", "node", dtype=VTK_INT)
        mesh.array_values(grid, "CP_0", "node")[:] = inside.astype(int)
        slab.extra["terminal"] = int(np.flatnonzero(inside)[0])
    solver.load_model_into_solver()
    return slab


def _a_conditions(slab, xyz, sides, inside, domain, formulation):
    grid, a = slab.grid, mesh.array_values(slab.grid, "_A", "node")
    axis = np.isclose(xyz[:, 0], 0.0)
    if formulation in A_2D:
        a[axis, 2] = 0.0
    elif formulation in A_NODAL:
        a[sides, :2] = 0.0
        a[np.isclose(xyz[:, 1], 0.0) | np.isclose(xyz[:, 1], SIZE), :2] = 0.0
        a[axis] = 0.0
    else:
        tree_gauge.add_midside_nodes_mask(grid)
        edges, start, end = tree_gauge.edges(grid)
        for face in (axis, np.isclose(xyz[:, 2], 0.0), np.isclose(xyz[:, 2], SIZE)):
            a[edges[face[edges] & face[start] & face[end]], 2] = 0.0
        # A*-A: A is unique in the conductor; A, V-A: free by a gradient there too (V takes its rate)
        star = domain == "SOLID_CONDUCTOR" and formulation == "AA3D_edge"
        tree_gauge.tree_gauge(grid, start_surface_point_ids=np.flatnonzero(axis | sides),
                              excluded_cell_ids=np.flatnonzero(slab.cells < NX) if star else None)
    if domain == "SOLID_CONDUCTOR" and formulation.startswith("AVA3D"):
        mesh.array_values(grid, "_V", "node")[sides & inside] = 0.0


def _t_phi_conditions(slab, xyz, sides, domain):
    grid = slab.grid
    tree_gauge.add_midside_nodes_mask(grid)
    midside = mesh.array_values(grid, "MidsideNodes", "node") == 1
    slab.potential = np.flatnonzero(~midside)
    if domain != "SOLID_CONDUCTOR":
        return
    edges, start, end = tree_gauge.edges(grid)
    t = mesh.array_values(grid, "_T", "node")
    surface = np.isclose(xyz[:, 0], CORE)
    chord = np.abs(xyz[end] - xyz[start])
    # T is along y and zero at the surface: with the potential fixed everywhere this is no gauge, only the symmetry
    # of the slab on the faces in y and z
    t[edges[(surface[start] & surface[end]) | (chord[:, 1] < 1e-9)], 2] = 0.0


def _phi_conditions(slab, xyz):
    grid = slab.grid
    tree_gauge.add_midside_nodes_mask(grid)
    edges, start, end = tree_gauge.edges(grid)
    hs = mesh.array_values(grid, "_Hs", "node")
    faces = [np.isclose(xyz[:, 0], WIDTH), np.isclose(xyz[:, 1], 0.0), np.isclose(xyz[:, 1], SIZE)]
    for face in faces:
        hs[edges[face[edges] & face[start] & face[end]], 2] = 0.0
    tree_gauge.tree_gauge(grid, start_surface_point_ids=np.flatnonzero(np.any(faces, axis=0)), array_name="_Hs")
    midside = mesh.array_values(grid, "MidsideNodes", "node") == 1
    mesh.array_values(grid, "_PHI", "node")[(faces[1] | faces[2]) & ~midside] = 0.0


def magnetic_law(table):
    """The B-H law of rows [H, B] on material 1: bh_curve (variable B - mu0 M), bh_curve_h in the scalar potential
    types."""
    def law(model):
        name = "bh_curve_h" if {"PHI3D_nodal", *T_TYPES} & set(model.element_type_names()) else "bh_curve"
        model.set_nonlinear_law(1, name, H=table[:, 0], B=table[:, 1])
    return law


# ------------------------------------------------------------------------------------------------ the 1D references


GAUSS = np.polynomial.legendre.leggauss(2)


def _tables(x):
    """Points, weights, the two linear shape functions at the points of each cell, and the cell sizes."""
    size = np.diff(x)
    points = x[:-1, None] + size[:, None] * (GAUSS[0] + 1) / 2
    weights = size[:, None] * GAUSS[1] / 2
    shape = np.stack(((1 - GAUSS[0]) / 2, (1 + GAUSS[0]) / 2))  # (2, points)
    return points, weights, shape, size


def _newton(residual, u, free, tolerance=1e-12, iterations=200):
    """Newton with backtracking; residual(u) gives R and its matrix."""
    r, k = residual(u)
    first = np.linalg.norm(r[free])
    for _ in range(iterations):
        if np.linalg.norm(r[free]) <= tolerance * first:
            break
        du = np.zeros_like(u)
        du[free] = np.linalg.solve(k[np.ix_(free, free)], r[free])
        if np.linalg.norm(du) <= 1e-15 * np.linalg.norm(u):
            break
        scale, norm = 1.0, np.linalg.norm(r[free])
        while True:
            r_new, k_new = residual(u - scale * du)
            if np.linalg.norm(r_new[free]) < norm or scale < 1e-4:
                break
            scale /= 2
        u, r, k = u - scale * du, r_new, k_new
    return u


def reference_a(times, fields, *, rho=None, bh=None, mur=1.0, remanence=0.0, theta=1.0, h_static=None):
    """A_z(x) by the theta method on the mesh X (linear elements): per step (A, B, J of the slab cells).

    ``h_static`` starts from the static solution of that field; else A = 0. ``rho`` None: no eddy current.
    """
    points, weights, shape, size = _tables(X)
    n, cells = len(X), len(X) - 1
    core = np.arange(cells) < NX
    nu_value, nu_slope = curve(np.asarray(bh)[:, ::-1]) if bh is not None else (None, None)

    def h_of_b(b):
        """H and dH/dB of each cell."""
        h, dh = b / MU0, np.full(cells, 1 / MU0)
        if bh is None:
            h[core], dh[core] = b[core] / (MU0 * mur), 1 / (MU0 * mur)
        else:
            mag = np.abs(b[core])
            h[core], dh[core] = np.sign(b[core]) * nu_value(mag), nu_slope(mag)
        h[core] -= remanence
        return h, dh

    mass = np.zeros((n, n))
    load = np.zeros(n)  # of a unit density in the winding
    for e in range(cells):
        ids = [e, e + 1]
        if core[e] and rho is not None:
            mass[np.ix_(ids, ids)] += (shape * weights[e]) @ shape.T / rho
        if not core[e]:
            load[ids] += shape @ weights[e]
    free = np.arange(1, n)

    def internal(a):
        b = -np.diff(a) / size
        h, dh = h_of_b(b)
        r, k = np.zeros(n), np.zeros((n, n))
        for e in range(cells):  # curl w = -w'
            g = np.array([1.0, -1.0])
            r[e : e + 2] += h[e] * g
            k[e : e + 2, e : e + 2] += dh[e] / size[e] * np.outer(g, g)
        return r, k

    def solve(a_old, rate_old, h, dt):
        c = 0.0 if dt is None else 1.0 / (theta * dt)

        def residual(a):
            rate = c * (a - a_old) - (0.0 if dt is None else (1 - theta) / theta) * rate_old
            r, k = internal(a)
            return r + mass @ rate + load * h / (WIDTH - CORE), k + c * mass

        a = _newton(residual, a_old.copy(), free)
        return a, (np.zeros(n) if dt is None else c * (a - a_old) - (1 - theta) / theta * rate_old)

    a, rate, t = np.zeros(n), np.zeros(n), 0.0
    if h_static is not None:
        a, rate = solve(a, rate, h_static, None)
    out = []
    for t_new, h in zip(times, fields, strict=True):
        a, rate = solve(a, rate, h, t_new - t if rho is not None else None)
        t = t_new
        mean = 0.5 * (rate[:-1] + rate[1:])
        out.append((a.copy(), (-np.diff(a) / size), (-mean[:NX] / rho if rho is not None else None)))
    return out


def reference_h(times, fields, *, rho=None, ej=None, bh=None, mur=1.0, axisymmetric=False, x=None, theta=1.0):
    """H_y(x) in the conducting slab by the theta method, linear elements on ``x``: per step (mean B, J) of each cell.

    The T-phi types are this problem (T_y + H(t) the unknown), with the same quadrature points.
    """
    x = X_CORE if x is None else x
    points, weights, shape, size = _tables(x)
    if axisymmetric:
        weights = weights * 2 * np.pi * points
    n, cells = len(x), len(x) - 1
    b_value, b_slope = curve(bh) if bh is not None else (lambda h: MU0 * mur * h, lambda h: MU0 * mur + 0.0 * h)
    e_value, e_slope = curve(ej) if ej is not None else (lambda j: rho * j, lambda j: rho + 0.0 * j)
    free = np.arange(n - 1)

    def b_of(h):
        at = h[:-1, None] * shape[0] + h[1:, None] * shape[1]
        return np.sign(at) * b_value(np.abs(at)), b_slope(np.abs(at))

    def curl(h):
        """E integrated against -dw/dx... J = dH/dx in each cell, E and dE/dJ."""
        j = np.diff(h) / size
        return j, np.sign(j) * e_value(np.abs(j)), e_slope(np.abs(j))

    def solve(h_old, rate_old, surface, dt):
        c = 1.0 / (theta * dt)
        b_old = b_of(h_old)[0]

        def residual(h):
            b, db = b_of(h)
            rate = c * (b - b_old) - (1 - theta) / theta * rate_old
            _, e_field, de = curl(h)
            r, k = np.zeros(n), np.zeros((n, n))
            for i in range(cells):
                g, w = np.array([-1.0, 1.0]) / size[i], weights[i]
                r[i : i + 2] += shape @ (w * rate[i]) + g * e_field[i] * w.sum()
                k[i : i + 2, i : i + 2] += c * (shape * (w * db[i])) @ shape.T + np.outer(g, g) * de[i] * w.sum()
            return r, k

        h = h_old.copy()
        h[-1] = surface
        h = _newton(residual, h, free)
        return h, c * (b_of(h)[0] - b_old) - (1 - theta) / theta * rate_old

    h, rate, t, out = np.zeros(n), np.zeros((cells, 2)), 0.0, []
    for t_new, surface in zip(times, fields, strict=True):
        h, rate = solve(h, rate, surface, t_new - t)
        t = t_new
        out.append((b_of(h)[0].mean(axis=1), curl(h)[0]))
    return out
