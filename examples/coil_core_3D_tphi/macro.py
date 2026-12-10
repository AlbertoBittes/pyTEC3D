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
#   * DOF values given by a function on elements (system.element_constraint): the function of x and t projected
#     on the edge space. On this mesh of axis-aligned cubes every function here is at most linear along each edge (its
#     kinks at the vertices), so the projection is exact: curl T0' = 0 in the hole, exactly;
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
# Formulation: TPhi(dim=3) (3D T-PHI), order 1.
#
# Boundary conditions: the box is a flux wall (PHI free, one vertex fixed); core: n x T = 0, PHI = 0 at its interior
#   vertices.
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
C_CORE = 0.25                      # the core's half size (x, y and z)
CELL = 0.25                        # the cell size
NI = J0 * (B_OUT - A_IN) * 2 * H   # 0.5 MA-turns
T_RAMP = 0.1
DT = 0.02


def t_coil(x, t):
    """T = I(t) T0' at a point (compiled by numba: one point, plain loops): T0' = T0 - grad(g), T0 = f e_z
    (curl T0 = J0 around z in the winding), g = J0 (b - a) z chi, chi the trilinear interpolant of the core's
    indicator (1 inside the core's half size, 0 one cell further)."""
    value = np.zeros(3)
    slope = np.zeros(3)
    for k in range(3):
        s = abs(x[k])
        value[k] = min(max((C_CORE + CELL - s) / CELL, 0.0), 1.0)
        slope[k] = -np.sign(x[k]) / CELL if C_CORE < s < C_CORE + CELL else 0.0
    z = x[2]
    k0 = J0 * (B_OUT - A_IN)
    f = J0 * (B_OUT - min(max(max(abs(x[0]), abs(x[1])), A_IN), B_OUT)) if abs(z) < H else 0.0
    current = min(t / T_RAMP, 1.0)   # I(t) / I_max
    return current * np.array([-k0 * z * slope[0] * value[1] * value[2],
                               -k0 * z * value[0] * slope[1] * value[2],
                               f - k0 * (value[0] * value[1] * value[2] + z * value[0] * value[1] * slope[2])])


# 1. The model, its materials, the surface of the core (n x T = 0)
model = Model.read(os.path.join(HERE, "coil_core_3D_tphi.mesh"))
winding = Material(Domain.SOLID_CONDUCTOR)
winding.properties = {"mur": np.eye(3), "rho": np.eye(3)}   # (T fixed: rho not used)
core = Material(Domain.SOLID_CONDUCTOR)
core.properties = {"mur": np.eye(3), "rho": 1e-6 * np.eye(3)}
hole = Material(Domain.SOLID_CONDUCTOR)
hole.properties = {"mur": np.eye(3), "rho": np.eye(3)}      # (T fixed: rho not used)
air = Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)})
model.materials = {AIR: air, WINDING: winding, CORE: core, HOLE: hole}
model.generate_boundary(CORE_SURFACE, model.select(attribute=CORE))

# 2. The system and the gauges: core n x T = 0, PHI = 0 at its interior vertices; PHI = 0 at a corner of the box
system = LinearSystem(model, TPhi(dim=3))
surface = model.select(attribute=CORE_SURFACE, kind="boundary")
model.add_set("surface", [CORE_SURFACE], boundary=True)
system.boundary_condition(Field.T, "surface", [0.0, 0.0, 0.0])
system.vertex_constraint(Field.PHI, model.select(attribute=CORE).vertices() - surface.vertices(), 0.0)
system.vertex_constraint(Field.PHI, model.select(nearest=(-2.0, -2.0, -1.5)), 0.0)

# 3. T = I(t) T0' on every DOF of the winding and of the rest of the hole (a function of x and t: at each step's end)
coil = model.select(attribute=[WINDING, HOLE])
system.element_constraint(Field.T, coil, t_coil)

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
