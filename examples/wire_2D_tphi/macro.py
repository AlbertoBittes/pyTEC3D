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
#   * the power law E = Ec (J / Jc)^n + rho0 J as a TABLE (a NonlinearLaw replacing rho, input Jt: rho(J) = E(J) / J),
#     ending with a normal-state segment above E = 1e2 Ec (current sharing): the curve goes on along its last segment,
#     where a pure power law extrapolated by a Newton iterate reaches tangents of 1e30;
#   * the nonlinear settings for high n: an ABSOLUTE residual tolerance scaled to the problem (a T row is about
#     Ec curl(w) A, here 1e-9) with the relative one off, and the Newton line search (line_search: a step is
#     halved until the residual decreases - the transport current changes at the cut at every step);
#   * the CUT of a 2D conductor with a net current: a one-cell strip of CUT_LAYER elements from the wire to the box
#     along the ray y = 0+, x > R. Its current ICUT is FIXED to I(t) (a boundary condition on the scalar unknown,
#     at the cut's elements): the transport current. Its side (CutLayer.side): the faces of the strip off the ray;
#   * the box carries the exact potential outside the wire, PHI = -I theta / (2 pi); PHI jumps by I across the cut,
#     but it is one nodal field: the jump is across the strip (T carries it there), so the vertices on the ray take
#     theta = 2 pi and those just above it theta about 0;
#   * the loss from the E and Jt outputs: Q = int over a cycle of int E . J dA dt (J/m).
#
# Geometry and mesh: a scaled model, R = 1 m in the square [-2, 2]^2 m (O-grid, 1008 quadrilaterals).
#   * 2 - the wire; 3 - the cut strip; 1 - air. Boundary attribute 1: the box.
# Materials: 1 NON_CONDUCTING; 2 SOLID_CONDUCTOR (its rho replaced by the law); 3 CUT_LAYER (all mur = 1).
#   Nonlinear law of 2: E(|J|) by points, Jc = 1e4 A/m^2, Ec = 1e-4 V/m, n = 30, rho0 = 1e-14 Ohm m, normal state above
#   100 Ec (rho_n = 1e-6 Ohm m).
# Formulation: TPhi(dim=2) (2D planar T-PHI), order 1, nonlinear; the results per metre (lz = 1).
#
# Boundary conditions: PHI = -I(t) theta / (2 pi) on the box; n x T = 0 on the wire surface, PHI = 0 inside the wire.
# Time history: backward Euler, period 40 s (E about Ec), 80 steps per cycle, 1.25 cycles (the loss from the first
#   peak to the next).
# Results: output/wire_2D_tphi (ParaView); printed: the net current of the wire against the imposed one, the loss per
#   cycle against Norris's: ratio about 1.25 - the power law at n = 30 against the critical state (n -> infinity: 1.22
#   on the circle), and the straight-sided polygon of the mesh, whose section is a little smaller than pi R^2 (the same
#   current loads it more).
#
# How to run:  cd examples/wire_2D_tphi && python macro.py        (in parallel: mpiexec -n 4 python macro.py)
# =====================================================================================================================


import os

import numpy as np

from pytec3d import Curve, CutLayer, Domain, Field, Material, Model, NonlinearLaw, NonlinearSystem, TPhi
from pytec3d._mfem import mfem

HERE = os.path.dirname(os.path.abspath(__file__))
AIR = 1
WIRE = 2
CUT = 3
BOX = 1                # boundary attributes
STRIP_FACES = 30
SIDE = 31
WIRE_SURFACE = 40
MU0 = 4e-7 * np.pi
RADIUS = 1.0
JC = 1e4
EC = 1e-4
N = 30.0
RHO0 = 1e-14
E_MAX = 1e2 * EC
RHO_N = 1e-6
IC = JC * np.pi * RADIUS**2
F = 0.5                # the current amplitude / Ic
PERIOD = 40.0
PER_CYCLE = 80

# 1. The power law E = rho0 J + Ec (J / Jc)^n by points: J = 0, then log-spaced from 1e-4 Jc up to E = E_MAX, then the
#    normal state - the last segment of slope RHO_N, which the law continues
j = np.concatenate(([0.0], JC * np.geomspace(1e-4, 10.0, 2001)))
e = RHO0 * j + EC * (j / JC) ** N
keep = e < E_MAX
j_max = JC * (E_MAX / EC) ** (1.0 / N)
j = np.concatenate((j[keep], [j_max, 10.0 * j_max]))
e = np.concatenate((e[keep], [E_MAX, E_MAX + RHO_N * 9.0 * j_max]))

# 2. The model, its materials; the cut: boundary elements on the faces of the strip, its side the faces whose vertices
#    are all off the ray (y > 0: not its ends on the wire and on the box); the surface of the wire (n x T = 0)
model = Model.read(os.path.join(HERE, "wire_2D_tphi.mesh"))
wire_material = Material(Domain.SOLID_CONDUCTOR)
wire_material.properties = {"mur": np.eye(3), "rho": np.eye(3)}
wire_material.laws = [NonlinearLaw("rho", [Field.JT], Curve(axes=(j,), values=e))]
air = Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)})
model.materials = {AIR: air, WIRE: wire_material, CUT: CutLayer(properties={"mur": np.eye(3)}, side="cut side")}
strip = model.generate_boundary(STRIP_FACES, model.select(attribute=CUT))
model.set_attribute(strip & model.select(where=lambda p: p[:, 1] > 1e-9, kind="vertices").boundary(), SIDE)
model.add_set("cut side", [SIDE], boundary=True)
model.generate_boundary(WIRE_SURFACE, model.select(attribute=WIRE))

# 3. The system: Newton with an absolute tolerance (the relative one off) and the line search
system = NonlinearSystem(model, TPhi(dim=2))
system.newton_abs_tol = 1e-9
system.newton_rel_tol = 1e-30
system.newton_max_iter = 100
system.line_search = 16

# 4. The gauges of the wire: n x T = 0 on its surface, PHI = 0 at its interior vertices
wire = model.select(attribute=WIRE)
surface = model.select(attribute=WIRE_SURFACE, kind="boundary")
model.add_set("surface", [WIRE_SURFACE], boundary=True)
system.boundary_condition(Field.T, "surface", [0.0, 0.0])   # (2D: T in the plane)
system.vertex_constraint(Field.PHI, wire.vertices() - surface.vertices(), 0.0)

# 5. The transport current ICUT = I(t) = F Ic sin(2 pi t / PERIOD) and the box potential -I(t) theta / (2 pi), theta
#    in [0, 2 pi) (2 pi on the ray y = 0, x > 0: the cut's side of the jump), at the end of every step (functions of
#    t, and of x and t compiled by numba)
model.add_set("cut", [CUT])
system.boundary_condition(Field.ICUT, "cut", lambda t: F * IC * np.sin(2.0 * np.pi * t / PERIOD))


def phi_box(x, t):
    theta = np.arctan2(x[1], x[0]) % (2.0 * np.pi)
    if abs(x[1]) < 1e-8 and x[0] > 0.0:
        theta = 2.0 * np.pi
    return -F * IC * np.sin(2.0 * np.pi * t / PERIOD) * theta / (2.0 * np.pi)


model.add_set("box", [BOX], boundary=True)
system.boundary_condition(Field.PHI, "box", phi_box)

# 6. Backward Euler, 1.25 cycles; the loss: the integral of E . Jt over the model per unit length (E is zero off the
#    conductors; on L2 of order 0, the sum of the form's entries), summed from the first peak over one cycle
e_out = mfem.VectorGridFunctionCoefficient(system.outputs[Field.E])
j_out = mfem.VectorGridFunctionCoefficient(system.outputs[Field.JT])
density = mfem.InnerProductCoefficient(e_out, j_out)
order0 = mfem.L2_FECollection(0, 2)
space = mfem.ParFiniteElementSpace(model.mesh, order0)
dt = PERIOD / PER_CYCLE
q = 0.0
for n in range(1, PER_CYCLE + PER_CYCLE // 4 + 1):
    t = n * dt
    system.step(t)
    form = mfem.ParLinearForm(space)
    form.AddDomainIntegrator(mfem.DomainLFIntegrator(density, 0, 4))   # (exact for the product of two Q1 fields)
    form.Assemble()
    power = model.comm.allreduce(float(np.sum(form.GetDataArray())))
    if n > PER_CYCLE // 4:
        q = q + power * dt
    if n % 10 == 0:
        system.write("wire_2D_tphi")
        net = system.integrate(Field.JT, wire)[2]   # (the net current through the section)
        if model.comm.rank == 0:
            print(f"step {n:3d}, t = {t:5.1f} s: I = {net:10.2f} A "
                  f"(imposed {F * IC * np.sin(2.0 * np.pi * t / PERIOD):10.2f})")
norris = MU0 * IC**2 / np.pi * ((1 - F) * np.log(1 - F) + (2 - F) * F / 2)
if model.comm.rank == 0:
    print(f"loss per cycle {q:.4g} J/m, Norris {norris:.4g} J/m: ratio {q / norris:.3f}")
