# =====================================================================================================================
# coil_core_3D_tphi - T-phi: a current-driven solenoid as T fixed on its edges, eddy currents in a core
# =====================================================================================================================
#
# What this example shows
# -----------------------
# A current-driven solenoid in T-phi: the winding is a STRANDED_CONDUCTOR loaded by its current density Js(x, t); the
# system carries it by T through its source field T0 (curl T0 = Js, solved on the whole mesh: the flag t0 of the
# 3D T-phi formulation). Here a square solenoid, current ramped then held, induces eddy currents in a conducting core
# block placed in its hole. It shows:
#   * a stranded conductor in T-phi: a body load of the winding (system.body_load on an attribute set), a function of x
#     and t evaluated at the quadrature points at each step's end; the winding needs no T of its own, the hole is air;
#   * a divergence-free source: Js = curl(f e_z), f = J (b - max(|x|, |y|)), the current along the legs (sign(x) e_y
#     where |x| > |y|, -sign(y) e_x where |y| > |x|) - the curl of a continuous field, so its T0 holds it exactly up
#     to the discretization; (a coil in a circuit: StrandedCoil, its direction solved from its shape - see
#     coil_3D_avoltemf);
#   * a conductor in T-phi: its own T, n x T = 0 on its surface (the user's condition: the core's current stays in it);
#   * the flux linked with the winding, Psi = int T0 . B dV / NI with T0 = f e_z (curl T0 = Js, zero on the box): the
#     inductance per turn squared.
#
# Geometry and mesh: the box |x|, |y| < 2 m, |z| < 1.5 m, 3072 cubes of 0.25 m.
#   * 2 - the winding: 0.5 < max(|x|, |y|) < 1, |z| < 0.5;
#   * 3 - the core: max(|x|, |y|) < 0.25, |z| < 0.25;
#   * 4 - the rest of the hole: max(|x|, |y|) < 0.5, |z| < 0.5;
#   * 1 - air.
# Materials: 1 and 4 NON_CONDUCTING; 2 STRANDED_CONDUCTOR; 3 SOLID_CONDUCTOR, rho = 1e-6 Ohm m (all mur = 1).
# Formulation: TPhi(dim=3) (3D T-PHI, t0), order 1.
#
# Boundary conditions: the box is a flux wall (PHI free, one vertex fixed; T0 free there); core: n x T = 0.
# Loads and time history: NI = 0.5 MA-turns (J = 1 MA/m^2) ramped from 0 over 0.1 s, then held; backward Euler,
#   dt = 0.02 s, 15 steps (the diffusion time of the core, mu0 c^2 / rho, is about 0.08 s).
# Results: output/coil_core_3D_tphi (ParaView); printed: B_z at the centre, the largest eddy
#   current density in the core and the inductance per turn squared (nearly constant: the core is small).
#
# How to run:  cd examples/coil_core_3D_tphi && python macro.py        (in parallel: mpiexec -n 4 python macro.py)
# =====================================================================================================================


import os

import numpy as np
from mpi4py import MPI

from pytec3d import Domain, Field, LinearSystem, Material, Model, TPhi
from pytec3d._mfem import mfem

HERE = os.path.dirname(os.path.abspath(__file__))
AIR = 1
WINDING = 2
CORE = 3
HOLE = 4
CORE_SURFACE = 40
A_IN = 0.5                         # the winding: A_IN < max(|x|, |y|) < B_OUT, |z| < H
B_OUT = 1.0
H = 0.5
J0 = 1e6                           # its current density
CELL = 0.25                        # the cell size
NI = J0 * (B_OUT - A_IN) * 2 * H   # 0.5 MA-turns
T_RAMP = 0.1
DT = 0.02


def js(x, t):
    """Js at a point at time t (compiled by numba: one point): I(t) / I_max J0 along the legs, curl(f e_z)."""
    current = min(t / T_RAMP, 1.0)   # I(t) / I_max
    if abs(x[0]) > abs(x[1]):
        return np.array([0.0, current * J0 * np.sign(x[0]), 0.0])
    return np.array([-current * J0 * np.sign(x[1]), 0.0, 0.0])


# 1. The model, its materials, the surface of the core (n x T = 0)
model = Model.read(os.path.join(HERE, "coil_core_3D_tphi.mesh"))
winding = Material(Domain.STRANDED_CONDUCTOR, {"mur": np.eye(3)})
core = Material(Domain.SOLID_CONDUCTOR)
core.properties = {"mur": np.eye(3), "rho": 1e-6 * np.eye(3)}
air = Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)})
model.materials = {AIR: air, WINDING: winding, CORE: core, HOLE: air}
model.generate_boundary(CORE_SURFACE, model.select(attribute=CORE))
model.add_set("surface", [CORE_SURFACE], boundary=True)
model.add_set("winding", [WINDING])

# 2. The system and the conditions: core n x T = 0; PHI = 0 at a corner of the box
system = LinearSystem(model, TPhi(dim=3))
system.boundary_condition(Field.T, "surface", [0.0, 0.0, 0.0])
system.vertex_constraint(Field.PHI, model.select(nearest=(-2.0, -2.0, -1.5)), 0.0)

# 3. The winding's current density (a function of x and t: at each step's end), carried by T through T0
system.body_load(Field.JS, "winding", js)

# 4. The results: B_z at the origin (on one rank), the largest element mean of |Jt| in the core, the inductance per
#    turn squared L / N^2 = int T0 . B dV / (I NI) (T0 = f e_z at the full current: linear on each cube, B its mean;
#    equal cubes). The element means: MFEM's GridFunction.GetElementAverages, one component at a time, from the
#    output's L2 space of order 1 to L2 of order 0
order1 = mfem.L2_FECollection(1, 3)
order0 = mfem.L2_FECollection(0, 3)
space1 = mfem.ParFiniteElementSpace(model.mesh, order1)
space0 = mfem.ParFiniteElementSpace(model.mesh, order0)
component = mfem.ParGridFunction(space1)
mean = mfem.ParGridFunction(space0)
_, element, point = model.mesh.FindPoints(np.zeros((1, 3)), False)
coil = model.select(attribute=[WINDING, HOLE, CORE])   # (where T0 = f e_z is not zero)
p = coil.positions
f = J0 * (B_OUT - np.clip(np.maximum(np.abs(p[:, 0]), np.abs(p[:, 1])), A_IN, B_OUT)) * (np.abs(p[:, 2]) < H)

# 5. Backward Euler, 15 steps of 0.02 s: the current ramps to NI in 0.1 s, then stays
for n in range(1, 16):
    t = n * DT
    current = min(t / T_RAMP, 1.0)
    system.step(t)
    system.write("coil_core_3D_tphi")
    b = mfem.Vector(3)
    bz = None
    if element[0] >= 0:
        system.outputs[Field.B].GetVectorValue(element[0], point[0], b)
        bz = b[2]
    for value in model.comm.allgather(bz):
        if value is not None:
            bz = value
    jt = np.asarray(system.outputs[Field.JT].GetDataArray()).reshape(-1, 3)   # (byVDIM)
    bv = np.asarray(system.outputs[Field.B].GetDataArray()).reshape(-1, 3)
    jt_mean = np.zeros((model.mesh.GetNE(), 3))
    b_mean = np.zeros((model.mesh.GetNE(), 3))
    for k in range(3):
        component.Assign(jt[:, k].copy())
        component.GetElementAverages(mean)
        jt_mean[:, k] = mean.GetDataArray()
        component.Assign(bv[:, k].copy())
        component.GetElementAverages(mean)
        b_mean[:, k] = mean.GetDataArray()
    j_core = np.linalg.norm(jt_mean[model.select(attribute=CORE).indices], axis=1)
    j_max = model.comm.allreduce(float(j_core.max(initial=0.0)), op=MPI.MAX)
    psi = model.comm.allreduce(float(np.sum(f * b_mean[coil.indices, 2])))
    inductance = psi * CELL**3 / (current * NI**2)
    if model.comm.rank == 0:
        print(f"step {n:2d}, t = {t:.2f} s: I = {current * NI:9.0f} A-turns, B_z(0) = {bz:.4f} T, "
              f"max |J| in the core = {j_max:.4g} A/m^2, L / N^2 = {inductance:.4g} H")
