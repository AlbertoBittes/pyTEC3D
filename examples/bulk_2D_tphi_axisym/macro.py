# =====================================================================================================================
# bulk_2D_tphi_axisym - T-phi 2D axisymmetric: field cooling of a superconducting bulk disk, trapped field and creep
# =====================================================================================================================
#
# What this example shows
# -----------------------
# A superconducting bulk disk (radius 10 mm, thickness 10 mm) is cooled in an axial field of 2 T, then the field is
# ramped down to zero: the bulk traps the field. The 2D axisymmetric T-phi formulation (about the y axis: (x, y) =
# (r, z), the integrals times 2 pi r, component 2 of Jt and E the hoop one). It shows:
#   * no cut: the section of the bulk touches the axis, so the air of the half plane is simply connected (a ring
#     section away from the axis would need one); the axis is no surface of the conductor: n x T = 0 only on its faces
#     on the air (T_z is free on the axis);
#   * a critical current depending on the field, the Kim model Jc(B) = Jc0 / (1 + |B| / B0): the law power_law_b,
#     E = E0(J / s(|B|)), the power law E0 at B = 0 (a table) and s = Jc(B) / Jc0 (a second table);
#   * a STATIC step first, the field-cooled state: H = -grad(PHI) everywhere, B uniform, no current - T = 0 on every
#     edge of the bulk (DOF values on its elements), PHI free inside; the transient steps then take the gauges (T free
#     inside, n x T = 0 on the surface, PHI = 0 inside);
#   * the applied field on the box, PHI = -Ha(t) z (the box is 6 radii away: the field of the bulk there is small), the
#     axis r = 0 a natural boundary of PHI (its faces a boundary attribute of their own);
#   * nonlinear settings for a power law: an absolute residual tolerance (the relative one off), full Newton steps;
#   * flux creep after the ramp: with a power law the currents relax (E > 0 at J near Jc), the trapped field decays
#     slowly, logarithmically in time;
#   * a probe: the field at a point (get_values_at).
#
# Geometry and mesh: the half plane 0 < r < 60 mm, |z| < 60 mm, 2016 quadrilaterals; the bulk 2: r < 10 mm,
#   |z| < 5 mm, 0.5 mm elements; air 1. Boundary attribute 1: the outer boundary (2: the axis, set by this macro).
# Model data: 1 NON_CONDUCTING; 2 SOLID_CONDUCTOR (rho replaced by the law); mur = 1. Nonlinear law of 2:
#   power_law_b, Jc0 = 3e8 A/m^2, B0 = 0.5 T, Ec = 1e-4 V/m, n = 25, floor rho0 = 1e-16 Ohm m.
# Formulation: Elem5 (2D axisymmetric T-PHI), order 1, nonlinear.
#
# Time history: step 1 static at t = 1 s, Ha = 2 T / mu0; then backward Euler, Ha ramped to 0 from t = 1 s to 101 s
#   (2 s steps), then held for 200 s (steps growing from 2 to 40 s).
# Results: output/bulk_2D_tphi_axisym (ParaView), bulk_2D_tphi_axisym.log; printed: the applied field, B_z 1 mm above
#   the centre of the top face (a Hall probe), the largest |J| / Jc0, the Newton iterations.
#   Trapped field at the probe: 0.56 T at the end of the ramp, 0.49 T 160 s later (creep).
#
# How to run:  cd examples/bulk_2D_tphi_axisym && python macro.py        (in parallel: mpiexec -n 4 python macro.py)
# =====================================================================================================================

import os

import numpy as np
from mpi4py import MPI

from pytec3d import selection as sel
from pytec3d.model import Model
from pytec3d.solver import Solver

HERE = os.path.dirname(os.path.abspath(__file__))
AIR, BULK = 1, 2
BOX, AXIS, BULK_SURFACE = 1, 2, 40                    # boundary attributes
MU0 = 4e-7 * np.pi
JC0, B0, EC, N, RHO0 = 3e8, 0.5, 1e-4, 25.0, 1e-16
BA, T_START, T_RAMP = 2.0, 1.0, 100.0                 # the static step at T_START, then the ramp down
PROBE = np.array([[0.0, 6e-3]])                       # 1 mm above the centre of the top face


def laws() -> dict:
    """power_law_b: E0(J) at B = 0 as a table (log-spaced, ending with a normal-state segment above 100 Ec) and
    s(|B|) = 1 / (1 + |B| / B0) as a table."""
    j = np.concatenate(([0.0], JC0 * np.geomspace(1e-4, 10.0, 2001)))
    e = RHO0 * j + EC * (j / JC0) ** N
    keep = e < 1e2 * EC
    j_max = JC0 * 1e2 ** (1.0 / N)
    j = np.concatenate((j[keep], [j_max, 10 * j_max]))
    e = np.concatenate((e[keep], [1e2 * EC, 1e2 * EC + 1e-6 * 9 * j_max]))
    b = np.concatenate(([0.0], np.geomspace(1e-4, 100.0, 1000)))
    return {str(BULK): {"type": "power_law_b", "J": j.tolist(), "E": e.tolist(), "Bjc": b.tolist(),
                        "jc": (1.0 / (1.0 + b / B0)).tolist()}}


# ---------------------------------------------------------------------------------------------------------------------
# 1. The model, its materials and law; the axis faces (r = 0) get the boundary attribute 2 (the box keeps 1); the
#    faces of the bulk on the air get boundary elements (40)
# ---------------------------------------------------------------------------------------------------------------------
model = Model.read(os.path.join(HERE, "bulk_2D_tphi_axisym_000000.mfem_root"))
model.data = Model.check_data({"materials": {str(AIR): {"domain": "NON_CONDUCTING", "mur": 1.0},
                                             str(BULK): {"domain": "SOLID_CONDUCTOR", "mur": 1.0, "rho": 1.0}},
                               "nonlinear_laws": laws()})
sel.select_attribute(model, BOX, location="boundary")
sel.select_position(model, 0, (-1e-9, 1e-9), mode="r", location="boundary")
sel.set_attribute(model, AXIS, location="boundary")
sel.select_attribute(model, BULK)
sel.generate_boundary(model, BULK_SURFACE, other=AIR)   # (its faces on the air only: not those on the axis, where
#                                                         T_z is free - the axis is no surface of the conductor)

# ---------------------------------------------------------------------------------------------------------------------
# 2. The solver: Elem5, Newton with an absolute tolerance
# ---------------------------------------------------------------------------------------------------------------------
solver = Solver("Elem5", order=1, nonlinear=True, newton_abs_tol=1e-10, newton_rel_tol=1e-30, newton_max_iter=100)
solver.load_model(model)
comm = solver.model.comm


def gauges(static: bool) -> None:
    """Static: T = 0 on every edge of the bulk, PHI free inside. Transient: T free inside, n x T = 0 on the surface,
    PHI = 0 inside."""
    sel.select_attribute(solver, BULK)
    sel.set_dof_value(solver, "T", 0.0 if static else None, location="elem")
    sel.set_boundary_condition(solver, "T", 0.0, boundary=BULK_SURFACE)
    sel.select_attribute(solver, BULK_SURFACE, location="boundary")
    sel.select_attribute(solver, BULK)
    sel.nsle(solver)
    sel.nslb(solver, mode="u")
    sel.set_dof_value(solver, "PHI", None if static else 0.0, location="vertex")


def solve(t: float, ba: float, static: bool = False) -> None:
    gauges(static)
    sel.set_boundary_condition(solver, "PHI", lambda p: -ba / MU0 * p[:, 1], boundary=BOX)
    solver.time_step.update(time=t, transient_effects=not static)
    solver.solve()
    solver.write_output(os.path.join("output", "bulk_2D_tphi_axisym"))
    bz = sel.get_values_at(solver, "B", PROBE)[0, 1]
    sel.select_attribute(solver, BULK)
    jt = sel.get_selection_values(solver, "Jt", component=2)
    j_max = comm.allreduce(float(np.abs(jt).max(initial=0.0)), op=MPI.MAX)
    iterations = solver.system.newton_info.iterations
    if comm.rank == 0:
        print(f"t = {t:6.1f} s: Ba = {ba:5.2f} T, B_z(probe) = {bz:6.3f} T, max |J| / Jc0 = {j_max / JC0:5.3f}, "
              f"Newton iterations {iterations}")


# ---------------------------------------------------------------------------------------------------------------------
# 3. Field cooling: the static step at Ba, then the ramp down and the hold (backward Euler)
# ---------------------------------------------------------------------------------------------------------------------
solver.time_step["theta"] = 1.0
solve(T_START, BA, static=True)
times = np.concatenate((np.arange(2.0, T_RAMP + 1e-9, 2.0), T_RAMP + np.cumsum(np.geomspace(2.0, 40.0, 12))))
for t in times:
    solve(T_START + float(t), BA * max(1.0 - t / T_RAMP, 0.0))
solver.close()
