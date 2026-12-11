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
#   * a critical current depending on the field, the Kim model Jc(B) = Jc0 / (1 + |B| / B0): a POWER_LAW of two
#     inputs, E(|J|, |B|) = E0(|J| / s(|B|)), the power law E0 at B = 0 (a table) and s = Jc(B) / Jc0 (a second table);
#   * a STATIC step first, the field-cooled state: H = -grad(PHI) everywhere, B uniform, no current - T = 0 on every
#     edge of the bulk (an element constraint), PHI free inside; the transient steps then take the gauges (T free
#     inside, n x T = 0 on the surface, PHI = 0 inside);
#   * the applied field on the box, PHI = -Ha(t) z (the box is 6 radii away: the field of the bulk there is small), the
#     axis r = 0 a natural boundary of PHI (its faces a boundary attribute of their own);
#   * nonlinear settings for a power law: an absolute residual tolerance (the relative one off), full Newton steps;
#   * flux creep after the ramp: with a power law the currents relax (E > 0 at J near Jc), the trapped field decays
#     slowly, logarithmically in time;
#   * a probe: the field at a point (MFEM's FindPoints and GetVectorValue).
#
# Geometry and mesh: the half plane 0 < r < 60 mm, |z| < 60 mm, 2016 quadrilaterals; the bulk 2: r < 10 mm,
#   |z| < 5 mm, 0.5 mm elements; air 1. Boundary attribute 1: the outer boundary (2: the axis, set by this macro).
# Materials: 1 NON_CONDUCTING; 2 SOLID_CONDUCTOR (rho replaced by the law); mur = 1. Nonlinear law of 2:
#   a NonlinearLaw replacing rho, inputs Jt and B (a function of |J| and |B|), Jc0 = 3e8 A/m^2, B0 = 0.5 T,
#   Ec = 1e-4 V/m, n = 25, floor rho0 = 1e-16 Ohm m.
# Formulation: TPhi(dim=2, axisymmetric=True) (2D axisymmetric T-PHI), order 1, nonlinear.
#
# Time history: step 1 static at t = 1 s, Ha = 2 T / mu0; then backward Euler, Ha ramped to 0 from t = 1 s to 101 s
#   (2 s steps), then held for 200 s (steps growing from 2 to 40 s).
# Results: output/bulk_2D_tphi_axisym (ParaView); printed: the applied field, B_z 1 mm above the centre of the top
#   face (a Hall probe), the largest |J| / Jc0 (element means).
#   Trapped field at the probe: 0.56 T at the end of the ramp, 0.49 T 160 s later (creep).
#
# How to run:  cd examples/bulk_2D_tphi_axisym && python macro.py        (in parallel: mpiexec -n 4 python macro.py)
# =====================================================================================================================


import os

import numpy as np
from mpi4py import MPI

from pytec3d import Curve, Domain, Field, Material, Model, NonlinearLaw, NonlinearSystem, TPhi
from pytec3d._mfem import mfem

HERE = os.path.dirname(os.path.abspath(__file__))
AIR = 1
BULK = 2
BOX = 1                # boundary attributes
AXIS = 2
BULK_SURFACE = 40
MU0 = 4e-7 * np.pi
JC0 = 3e8
B0 = 0.5
EC = 1e-4
N = 25.0
RHO0 = 1e-16
BA = 2.0               # the applied field, until T_START (the static step), then ramped down to 0 over T_RAMP
T_START = 1.0
T_RAMP = 100.0

# 1. The power law E(|J|, |B|) = E0(|J| / s(|B|)): E0 at B = 0 a table (log-spaced, ending with a normal-state segment
#    above 100 Ec), s(|B|) = 1 / (1 + |B| / B0) a table (both extrapolated linearly)
j = np.concatenate(([0.0], JC0 * np.geomspace(1e-4, 10.0, 2001)))
e = RHO0 * j + EC * (j / JC0) ** N
keep = e < 1e2 * EC
j_max = JC0 * 1e2 ** (1.0 / N)
j = np.concatenate((j[keep], [j_max, 10 * j_max]))
e = np.concatenate((e[keep], [1e2 * EC, 1e2 * EC + 1e-6 * 9 * j_max]))
b = np.concatenate(([0.0], np.geomspace(1e-4, 100.0, 1000)))
e0 = Curve(axes=(j,), values=e)
s = Curve(axes=(b,), values=1.0 / (1.0 + b / B0))
power_law = Curve(lambda jt, bt: e0(jt / s(bt)))

# 2. The model, its material and law; the axis faces (r = 0) get the boundary attribute 2 (the box keeps 1); the
#    faces of the bulk on the air get boundary elements (40) - not those on the axis, where T_z is free (the axis is no
#    surface of the conductor)
model = Model.read(os.path.join(HERE, "bulk_2D_tphi_axisym.mesh"))
bulk_material = Material(Domain.SOLID_CONDUCTOR)
bulk_material.properties = {"mur": np.eye(3), "rho": np.eye(3)}
bulk_material.laws = [NonlinearLaw("rho", [Field.JT, Field.B], power_law)]
air = Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)})
model.materials = {AIR: air, BULK: bulk_material}
axis = model.select(where=lambda p: np.abs(p[:, 0]) < 1e-9, kind="boundary")
model.set_attribute(model.select(attribute=BOX, kind="boundary") & axis, AXIS)
model.generate_boundary(BULK_SURFACE, model.select(attribute=BULK), other=AIR)

# 3. The system: TPhi(dim=2, axisymmetric=True), Newton with an absolute tolerance, full steps; n x T = 0 on the
#    bulk's surface, PHI = -Ba(t) z / mu0 on the box (a function of x and t, compiled by numba)
system = NonlinearSystem(model, TPhi(dim=2, axisymmetric=True))
system.newton_abs_tol = 1e-10
system.newton_rel_tol = 1e-30
system.newton_max_iter = 100
bulk = model.select(attribute=BULK)
surface = model.select(attribute=BULK_SURFACE, kind="boundary")
model.add_set("surface", [BULK_SURFACE], boundary=True)
system.boundary_condition(Field.T, "surface", [0.0, 0.0])   # (2D: T in the plane)
model.add_set("box", [BOX], boundary=True)
system.boundary_condition(Field.PHI, "box",
                          lambda x, t: -BA * min(max(1.0 - (t - T_START) / T_RAMP, 0.0), 1.0) / MU0 * x[1])

# 4. The results of each step: B_z at the probe, 1 mm above the centre of the top face (on one rank); the largest
#    element mean of the hoop current density (MFEM's GetElementAverages: from the output's L2 space of order 1 to L2
#    of order 0)
_, element, point = model.mesh.FindPoints(np.array([[0.0, 6e-3]]), False)
order1 = mfem.L2_FECollection(1, 2)
order0 = mfem.L2_FECollection(0, 2)
space1 = mfem.ParFiniteElementSpace(model.mesh, order1)
space0 = mfem.ParFiniteElementSpace(model.mesh, order0)
component = mfem.ParGridFunction(space1)
mean = mfem.ParGridFunction(space0)

# 5. Field cooling: the static step at Ba (T = 0 on every edge of the bulk, PHI free inside), then the gauges of the
#    transient steps (T free inside, PHI = 0 inside) for the ramp down and the hold (backward Euler)
frozen = system.element_constraint(Field.T, bulk, [0.0, 0.0])
t = T_START
system.step(t, static=True)
system.write("bulk_2D_tphi_axisym")
b = mfem.Vector(3)
bz = None
if element[0] >= 0:
    system.outputs[Field.B].GetVectorValue(element[0], point[0], b)
    bz = b[1]
for value in model.comm.allgather(bz):
    if value is not None:
        bz = value
jt = np.asarray(system.outputs[Field.JT].GetDataArray()).reshape(-1, 3)   # (byVDIM; component 2: the hoop current)
component.Assign(jt[:, 2].copy())
component.GetElementAverages(mean)
j_max = model.comm.allreduce(float(np.abs(mean.GetDataArray()[bulk.indices]).max(initial=0.0)), op=MPI.MAX)
ba = BA * min(max(1.0 - (t - T_START) / T_RAMP, 0.0), 1.0)
if model.comm.rank == 0:
    print(f"t = {t:6.1f} s: Ba = {ba:5.2f} T, B_z(probe) = {bz:6.3f} T, max |J| / Jc0 = {j_max / JC0:5.3f}")
system.element_constraints.remove(frozen)
system.vertex_constraint(Field.PHI, bulk.vertices() - surface.vertices(), 0.0)
times = np.concatenate((np.arange(2.0, T_RAMP + 1e-9, 2.0), T_RAMP + np.cumsum(np.geomspace(2.0, 40.0, 12))))
for dt in times:
    t = T_START + float(dt)
    system.step(t)
    system.write("bulk_2D_tphi_axisym")
    b = mfem.Vector(3)
    bz = None
    if element[0] >= 0:
        system.outputs[Field.B].GetVectorValue(element[0], point[0], b)
        bz = b[1]
    for value in model.comm.allgather(bz):
        if value is not None:
            bz = value
    jt = np.asarray(system.outputs[Field.JT].GetDataArray()).reshape(-1, 3)   # (byVDIM; component 2: the hoop current)
    component.Assign(jt[:, 2].copy())
    component.GetElementAverages(mean)
    j_max = model.comm.allreduce(float(np.abs(mean.GetDataArray()[bulk.indices]).max(initial=0.0)), op=MPI.MAX)
    ba = BA * min(max(1.0 - (t - T_START) / T_RAMP, 0.0), 1.0)
    if model.comm.rank == 0:
        print(f"t = {t:6.1f} s: Ba = {ba:5.2f} T, B_z(probe) = {bz:6.3f} T, max |J| / Jc0 = {j_max / JC0:5.3f}")
