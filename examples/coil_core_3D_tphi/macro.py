# =====================================================================================================================
# coil_core_3D_tphi - T-phi: a current-driven solenoid as T fixed on its edges, eddy currents in a core
# =====================================================================================================================
#
# What this example shows
# -----------------------
# The 3D T-phi formulation has no source current and no circuit: a current-driven coil is T fixed on its edges. Any
# field T0 with curl T0 = J (the current density of the winding at unit current) that is zero outside the winding and
# the hole it encloses will do; its values on the edges, times I(t), are imposed on every edge of those elements. PHI
# does the rest. Here a square solenoid, current ramped then held, induces eddy currents in a conducting core block
# placed in its hole. It shows:
#   * T0 = f e_z, f = J (b - max(|x|, |y|)) in the winding (a < max(|x|, |y|) < b), J (b - a) in the hole column
#     (max(|x|, |y|) < a, over the height of the winding), 0 elsewhere: curl T0 = J around z in the winding, 0 in the
#     hole (T0 uniform there);
#   * a conductor in the hole has its own T, which cannot be fixed: T0 is moved out of the core by a gradient,
#     T0' = T0 - grad(g), g = J (b - a) z chi, with chi the trilinear interpolant of the core's indicator (1 on the
#     vertices of the core, 0 on the next layer of vertices): T0' is zero on every edge of the core and carries the same
#     current;
#   * DOF values given by a function on elements (set_dof_value(..., location="elem")): the function projected on the
#     edge space. On this mesh of axis-aligned cubes every function here is at most linear along each edge (its kinks
#     at the vertices), so the projection is exact: curl T0' = 0 in the hole, exactly;
#   * the winding and the rest of the hole are SOLID_CONDUCTOR elements whose T is fixed on every edge: they carry T,
#     their rho is unused (no eddy current there); the core SOLID_CONDUCTOR with the usual gauges;
#   * the flux linked with the winding, Psi = int T0 . B dV / NI: the inductance per turn squared.
#
# Geometry and mesh: the box |x|, |y| < 2 m, |z| < 1.5 m, 3072 cubes of 0.25 m.
#   * 2 - the winding: 0.5 < max(|x|, |y|) < 1, |z| < 0.5;
#   * 3 - the core: max(|x|, |y|) < 0.25, |z| < 0.25;
#   * 4 - the rest of the hole: max(|x|, |y|) < 0.5, |z| < 0.5;
#   * 1 - air.
# Model data: 1 NON_CONDUCTING; 2 and 4 SOLID_CONDUCTOR, rho = 1 (not used: T fixed); 3 SOLID_CONDUCTOR,
#   rho = 1e-6 Ohm m (all mur = 1).
# Formulation: Elem12 (3D T-PHI), order 1.
#
# Boundary conditions: the box is a flux wall (PHI free, one vertex fixed); core: n x T = 0, PHI = 0 at its interior
#   vertices.
# Loads and time history: NI = 0.5 MA-turns (J = 1 MA/m^2) ramped from 0 over 0.1 s, then held; backward Euler,
#   dt = 0.02 s, 15 steps (the diffusion time of the core, mu0 c^2 / rho, is about 0.08 s).
# Results: output/coil_core_3D_tphi (ParaView), coil_core_3D_tphi.log; printed: B_z at the centre, the largest eddy
#   current density in the core and the inductance per turn squared (nearly constant: the core is small).
#
# How to run:  cd examples/coil_core_3D_tphi && python macro.py        (in parallel: mpiexec -n 4 python macro.py)
# =====================================================================================================================

import os

import numpy as np
from mpi4py import MPI

from pytec3d import selection as sel
from pytec3d.model import Model
from pytec3d.system import LinearSystem

HERE = os.path.dirname(os.path.abspath(__file__))
AIR, WINDING, CORE, HOLE = 1, 2, 3, 4
CORE_SURFACE = 40
A_IN, B_OUT, H, J0 = 0.5, 1.0, 0.5, 1e6       # the winding a < max(|x|, |y|) < b, |z| < h, its current density
C_CORE, CELL = 0.25, 0.25                       # the core's half size (x, y and z), the cell size
NI = J0 * (B_OUT - A_IN) * 2 * H                # 0.5 MA-turns
T_RAMP, DT, STEPS = 0.1, 0.02, 15


def t0(p: np.ndarray) -> np.ndarray:
    """T0 = f e_z at the full current NI: curl T0 = J0 around z in the winding, 0 elsewhere."""
    f = J0 * (B_OUT - np.clip(np.maximum(np.abs(p[:, 0]), np.abs(p[:, 1])), A_IN, B_OUT)) * (np.abs(p[:, 2]) < H)
    return np.column_stack((np.zeros(len(p)), np.zeros(len(p)), f))


def ramp(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """1 inside the core's half size, 0 one cell further, linear between (the hat of the core's vertices); and its
    derivative in |s|."""
    value = np.clip((C_CORE + CELL - s) / CELL, 0.0, 1.0)
    slope = np.where((s > C_CORE) & (s < C_CORE + CELL), -1.0 / CELL, 0.0)
    return value, slope


def t0_out_of_core(p: np.ndarray) -> np.ndarray:
    """T0' = T0 - grad(g), g = J0 (b - a) z chi, chi = the trilinear interpolant of the core's indicator."""
    (cx, dx), (cy, dy), (cz, dz) = (ramp(np.abs(p[:, k])) for k in range(3))
    chi = cx * cy * cz
    z = p[:, 2]
    k = J0 * (B_OUT - A_IN)
    grad = k * np.column_stack((z * dx * np.sign(p[:, 0]) * cy * cz,
                                z * cx * dy * np.sign(p[:, 1]) * cz,
                                chi + z * cx * cy * dz * np.sign(z)))
    return t0(p) - grad


# ---------------------------------------------------------------------------------------------------------------------
# 1. The model, its materials, the surface of the core (n x T = 0)
# ---------------------------------------------------------------------------------------------------------------------
model = Model.read(os.path.join(HERE, "coil_core_3D_tphi_000000.mfem_root"))
model.data = Model.check_data({"materials": {
    str(AIR): {"domain": "NON_CONDUCTING", "mur": 1.0},
    str(WINDING): {"domain": "SOLID_CONDUCTOR", "mur": 1.0, "rho": 1.0},
    str(CORE): {"domain": "SOLID_CONDUCTOR", "mur": 1.0, "rho": 1e-6},
    str(HOLE): {"domain": "SOLID_CONDUCTOR", "mur": 1.0, "rho": 1.0},   # (T fixed: rho not used)
}})
sel.select_attribute(model, CORE)
sel.generate_boundary(model, CORE_SURFACE)

# ---------------------------------------------------------------------------------------------------------------------
# 2. The system and the gauges: core n x T = 0, PHI = 0 at its interior vertices; PHI = 0 at a corner of the box
# ---------------------------------------------------------------------------------------------------------------------
system = LinearSystem("Elem12", order=1)
system.load_model(model)
comm = system.model.comm
sel.set_boundary_condition(system, "T", 0.0, boundary=CORE_SURFACE)
sel.select_attribute(system, CORE_SURFACE, location="boundary")
sel.select_attribute(system, CORE)
sel.nsle(system)
sel.nslb(system, mode="u")
sel.set_dof_value(system, "PHI", 0.0, location="vertex")
corner = np.array([-2.0, -2.0, -1.5])
sel.select_where(system, lambda p: np.linalg.norm(p - corner, axis=1) < 1e-6, location="vertex")
sel.set_dof_value(system, "PHI", 0.0, location="vertex")

# ---------------------------------------------------------------------------------------------------------------------
# 3. The time history: at each step T = I(t) T0' on every edge of the winding and of the rest of the hole
# ---------------------------------------------------------------------------------------------------------------------
system.time_step.update(theta=1.0, transient_effects=True)
centres = sel.positions(system, "elem")
coil = np.isin(system.model.materials, (WINDING, HOLE))
for n in range(1, STEPS + 1):
    t = n * DT
    current = min(t / T_RAMP, 1.0)                     # I(t) / I_max
    system.time_step["time"] = t
    sel.select_mask(system, coil)
    sel.set_dof_value(system, "T", lambda p, i=current: i * t0_out_of_core(p), location="elem")
    system.solve()
    system.write_output(os.path.join("output", "coil_core_3D_tphi"))
    bz = sel.get_values_at(system, "B", np.zeros((1, 3)))[0, 2]
    sel.select_attribute(system, CORE)
    jt = np.linalg.norm(sel.get_selection_values(system, "Jt"), axis=1)
    j_max = comm.allreduce(float(jt.max(initial=0.0)), op=MPI.MAX)
    # the inductance per turn squared, L / N^2 = int T0 . B dV / (I NI) (T0 at the full current NI; element means:
    # T0 is linear on each cube, B its mean; equal cubes)
    sel.select_mask(system, coil)
    b = sel.get_selection_values(system, "B")
    psi = comm.allreduce(float(np.einsum("ij,ij->", t0(centres[sel.selected(system)]), b)))
    inductance = psi * CELL**3 / (current * NI**2)
    if comm.rank == 0:
        print(f"step {n:2d}, t = {t:.2f} s: I = {current * NI:9.0f} A-turns, B_z(0) = {bz:.4f} T, "
              f"max |J| in the core = {j_max:.4g} A/m^2, L / N^2 = {inductance:.4g} H")
system.close()
