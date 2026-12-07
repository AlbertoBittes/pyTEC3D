# =====================================================================================================================
# wire_2D_tphi - T-phi 2D: AC loss of a superconducting wire with a transport current, against Norris's formula
# =====================================================================================================================
#
# What this example shows
# -----------------------
# The cross-section of a long round superconducting wire carrying the AC transport current I(t) = F Ic sin(2 pi t / T)
# (F = 0.5, Ic = Jc pi R^2), solved with the 2D planar T-phi formulation: T in the plane (edge elements), PHI nodal,
# J = curl T and E out of the plane (component 2 of Jt and E). The loss per cycle is compared with Norris's
# critical-state formula for a round wire. It shows:
#   * the power law E = Ec (J / Jc)^n + rho0 J as a TABLE (the law power_law: rho(J) = E(J) / J), ending with a
#     normal-state segment above E = 1e2 Ec (current sharing): the curve goes on along its last segment, where a pure
#     power law extrapolated by a Newton iterate reaches tangents of 1e30;
#   * the nonlinear settings for high n: an ABSOLUTE residual tolerance scaled to the problem (a T row is about
#     Ec curl(w) A, here 1e-9) with the relative one off, and the Newton line search (newton_line_search: a step is
#     halved until the residual decreases - the transport current changes at the cut at every step);
#   * the CUT of a 2D conductor with a net current: a one-cell strip of CUT_LAYER elements from the wire to the box
#     along the ray y = 0+, x > R. Its current ICUT is FIXED to I(t) (system.fix(..., instance=) of the cut's
#     material): the transport current. Its side: the faces of the strip off the ray;
#   * the box carries the exact potential outside the wire, PHI = -I theta / (2 pi); PHI jumps by I across the cut,
#     but it is one nodal field: the jump is across the strip (T carries it there), so the vertices on the ray take
#     theta = 2 pi and those just above it theta about 0;
#   * the loss from the E and Jt outputs: Q = int over a cycle of int E . J dA dt (J/m).
#
# Geometry and mesh: a scaled model, R = 1 m in the square [-2, 2]^2 m (O-grid, 1008 quadrilaterals).
#   * 2 - the wire; 3 - the cut strip; 1 - air. Boundary attribute 1: the box.
# Model data: 1 NON_CONDUCTING; 2 SOLID_CONDUCTOR (its rho replaced by the law); 3 CUT_LAYER (all mur = 1).
#   Nonlinear law of 2: power_law, Jc = 1e4 A/m^2, Ec = 1e-4 V/m, n = 30, rho0 = 1e-14 Ohm m, normal state above
#   100 Ec (rho_n = 1e-6 Ohm m).
# Formulation: TPhi(dim=2) = Elem4 (2D planar T-PHI), order 1, nonlinear; the results per metre
# (out_of_plane_length = 1).
#
# Boundary conditions: PHI = -I(t) theta / (2 pi) on the box; n x T = 0 on the wire surface, PHI = 0 inside the wire.
# Time history: backward Euler, period 40 s (E about Ec), 80 steps per cycle, 1.25 cycles (the loss from the first
#   peak to the next).
# Results: output/wire_2D_tphi (ParaView), wire_2D_tphi.log; printed: the net current of the wire against the imposed
#   one, the Newton iterations, the loss per cycle against Norris's: ratio about 1.25 - the power law at n = 30 against
#   the critical state (n -> infinity: 1.22 on the circle), and the straight-sided polygon of the mesh, whose section is
#   a little smaller than pi R^2 (the same current loads it more).
#
# How to run:  cd examples/wire_2D_tphi && python macro.py        (in parallel: mpiexec -n 4 python macro.py)
# =====================================================================================================================

import os

import numpy as np

from pytec3d.formulations import TPhi
from pytec3d.materials import Conductor, CutLayer, Law, Material
from pytec3d.model import Model
from pytec3d.system import NonlinearSystem
from pytec3d.transient import BackwardEuler, TimeFunction

HERE = os.path.dirname(os.path.abspath(__file__))
AIR, WIRE, CUT = 1, 2, 3
BOX, STRIP_FACES, SIDE, WIRE_SURFACE = 1, 30, 31, 40       # boundary attributes
MU0 = 4e-7 * np.pi
RADIUS, JC, EC, N, RHO0 = 1.0, 1e4, 1e-4, 30.0, 1e-14
E_MAX, RHO_N = 1e2 * EC, 1e-6
IC = JC * np.pi * RADIUS**2
F, PERIOD, PER_CYCLE = 0.5, 40.0, 80


def power_law_table() -> tuple[np.ndarray, np.ndarray]:
    """J, E of the power law E = rho0 J + Ec (J / Jc)^n: J = 0, then log-spaced from 1e-4 Jc up to E = E_MAX, then the
    normal state - the last segment of slope RHO_N, which the law continues."""
    j = np.concatenate(([0.0], JC * np.geomspace(1e-4, 10.0, 2001)))
    e = RHO0 * j + EC * (j / JC) ** N
    keep = e < E_MAX
    j_max = JC * (E_MAX / EC) ** (1.0 / N)
    return (np.concatenate((j[keep], [j_max, 10.0 * j_max])),
            np.concatenate((e[keep], [E_MAX, E_MAX + RHO_N * 9.0 * j_max])))


def current(t: float) -> float:
    return F * IC * np.sin(2.0 * np.pi * t / PERIOD)


# ---------------------------------------------------------------------------------------------------------------------
# 1. The model, its materials and the power law of the wire
# ---------------------------------------------------------------------------------------------------------------------
model = Model.read(os.path.join(HERE, "wire_2D_tphi_000000.mfem_root"))
j_table, e_table = power_law_table()
model.assign({AIR: Material(), WIRE: Conductor(rho=1.0, law=Law("power_law", {"J": j_table, "E": e_table})),
              CUT: CutLayer()})

# ---------------------------------------------------------------------------------------------------------------------
# 2. The cut: boundary elements on the faces of the strip; its side, the faces whose vertices are all off the ray
#    (y > 0: not its ends on the wire and on the box, which have a vertex on the ray)
# ---------------------------------------------------------------------------------------------------------------------
strip = model.generate_boundary(STRIP_FACES, around=model.elements.attribute(CUT))
side = strip & model.vertices.where(lambda p: p[:, 1] > 1e-9).boundary()
model.set_attribute(SIDE, on=side)
model.add_set("cut side", on=side)
model.add_cut(CUT, "cut side")

# the surface of the wire (n x T = 0)
model.generate_boundary(WIRE_SURFACE, around=model.elements.attribute(WIRE))

# ---------------------------------------------------------------------------------------------------------------------
# 3. The system: Newton with an absolute tolerance (the relative one off) and the line search
# ---------------------------------------------------------------------------------------------------------------------
system = NonlinearSystem(TPhi(dim=2), order=1, newton_abs_tol=1e-9, newton_rel_tol=1e-30, newton_max_iter=100,
                newton_line_search=16)
system.load_model(model)
comm = system.model.comm

# ---------------------------------------------------------------------------------------------------------------------
# 4. The gauges of the wire: n x T = 0 on its surface, PHI = 0 at its interior vertices
# ---------------------------------------------------------------------------------------------------------------------
system.fix("T", 0.0, on=WIRE_SURFACE)
interior = system.elements.attribute(WIRE).vertices() - system.boundary.attribute(WIRE_SURFACE).vertices()
system.fix("PHI", 0.0, on=interior)


def theta(p: np.ndarray) -> np.ndarray:
    """The angle of the positions in [0, 2 pi), 2 pi on the ray y = 0, x > 0 (the cut's side of the jump)."""
    out = np.mod(np.arctan2(p[:, 1], p[:, 0]), 2.0 * np.pi)
    return np.where(np.isclose(p[:, 1], 0.0) & (p[:, 0] > 0), 2.0 * np.pi, out)


# ---------------------------------------------------------------------------------------------------------------------
# 5. The time history: the transport current ICUT = I(t) and the box potential -I(t) theta / (2 pi) are time
#    histories (pytec3d.transient: the system evaluates them at the end of every step); march: the steps, backward
#    Euler; the loss E . J integrated over the model
# ---------------------------------------------------------------------------------------------------------------------
I_t = TimeFunction(current)
system.fix("ICUT", I_t, instance=CUT)
system.fix("PHI", I_t * (lambda p: -theta(p) / (2.0 * np.pi)), on=BOX)
dt, steps = PERIOD / PER_CYCLE, PER_CYCLE + PER_CYCLE // 4
loss = []
for n, t in enumerate(system.march(dt * np.arange(1, steps + 1), BackwardEuler()), start=1):
    i_t = current(t)
    if n % 10 == 0:
        system.write_output(os.path.join("output", "wire_2D_tphi"))
    loss.append(system.integrate(lambda v: np.einsum("ij,ij->i", v["E"], v["Jt"]), fields=("E", "Jt")) * dt)
    net = system.integrate("Jt", on=WIRE, component=2)            # (planar, lz = 1: the integral over the section)
    iterations = system.newton_info.iterations
    if comm.rank == 0 and n % 10 == 0:
        print(f"step {n:3d}, t = {t:5.1f} s: I = {net:10.2f} A (imposed {i_t:10.2f}), {iterations} Newton iterations")

q = float(np.sum(loss[PER_CYCLE // 4:PER_CYCLE // 4 + PER_CYCLE]))
norris = MU0 * IC**2 / np.pi * ((1 - F) * np.log(1 - F) + (2 - F) * F / 2)
if comm.rank == 0:
    print(f"loss per cycle {q:.4g} J/m, Norris {norris:.4g} J/m: ratio {q / norris:.3f}")
system.close()
