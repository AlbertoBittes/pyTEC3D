# =====================================================================================================================
# rings_3D_tphi - T-phi: two rings with cuts, connected in series and in parallel, driven by a voltage
# =====================================================================================================================
#
# What this example shows
# -----------------------
# Two square conducting rings stacked along z, each with its own cut (a one-cell CUT_LAYER layer spanning its hole),
# driven by a voltage around the loop (the point load VLTG of a cut), no applied field. Two analyses:
#   * SERIES: both cut layers are ONE material, so one cut current ICUT: one current through both rings, as two turns of
#     a winding in series; VLTG is the voltage of the whole series loop;
#   * PARALLEL: each cut layer its own material, its own ICUT, both loaded with the same VLTG: the rings share the
#     voltage, each carries its own current.
# During the transient the rings are coupled by their mutual inductance; a last, very long step gives the DC state:
# the Joule power equals V I (the energy balance), and the identical rings carry in parallel twice the series current.
# Read ring_3D_tphi first: the cut and the gauges of each ring are set the same way.
#
# Geometry and mesh: the box |x|, |y| < 2 m, |z| < 1.5 m, 3072 hexahedra of 0.25 m.
#   * 2 - the lower ring, 3 - the upper ring: 0.5 < max(|x|, |y|) < 1, |z -+ 0.5| < 0.25;
#   * 4, 5 - their cut layers: max(|x|, |y|) < 0.5, zc < z < zc + 0.25 (zc = -0.5, +0.5);
#   * 1 - air. Boundary attribute 1: the box.
# Model data: 1 NON_CONDUCTING; 2, 3 SOLID_CONDUCTOR, rho = 1e-6 Ohm m; the cut layers CUT_LAYER (all mur = 1).
# Formulation: Elem12 (3D T-PHI), order 1.
#
# Boundary conditions: PHI = 0 on the box; the gauges and cuts of each ring.
# Loads and time history: VLTG = 0.1 V from t = 0; backward Euler, 10 steps of 0.02 s, then one step of 1000 s (DC).
# Results: output/rings_3D_tphi_series, output/rings_3D_tphi_parallel (ParaView), the logs; the current of each ring
# at each step and the DC checks are printed.
#
# How to run:  cd examples/rings_3D_tphi && python macro.py        (in parallel: mpiexec -n 4 python macro.py)
# =====================================================================================================================

import os

import numpy as np
from mpi4py import MPI

from pytec3d import selection as sel
from pytec3d.model import Model
from pytec3d.system import LinearSystem

HERE = os.path.dirname(os.path.abspath(__file__))
AIR, LOWER, UPPER, LOWER_CUT, UPPER_CUT = 1, 2, 3, 4, 5
RHO, VOLTAGE = 1e-6, 0.1
#: per ring: (its material, its cut layer, the top face of the layer z, the boundary attributes of the layer's faces,
#: of its side, of the ring's surface)
RINGS = ((LOWER, LOWER_CUT, -0.25, 30, 31, 40), (UPPER, UPPER_CUT, 0.75, 32, 33, 41))


def analysis(connection: str) -> list[float]:
    """One analysis: "series" (one cut material) or "parallel" (one per layer); the DC currents of its cuts."""
    model = Model.read(os.path.join(HERE, "rings_3D_tphi_000000.mfem_root"))
    model.data = Model.check_data({"materials": {
        str(AIR): {"domain": "NON_CONDUCTING", "mur": 1.0},
        str(LOWER): {"domain": "SOLID_CONDUCTOR", "mur": 1.0, "rho": RHO},
        str(UPPER): {"domain": "SOLID_CONDUCTOR", "mur": 1.0, "rho": RHO},
        str(LOWER_CUT): {"domain": "CUT_LAYER", "mur": 1.0},
        str(UPPER_CUT): {"domain": "CUT_LAYER", "mur": 1.0},
    }})
    # the cut of each ring: its layer's faces on the air, its side (the top face) named; the ring's surface
    for ring, layer, top, faces, side, surface in RINGS:
        sel.select_attribute(model, layer)
        sel.generate_boundary(model, faces, other=AIR)
        sel.select_position(model, 2, (top - 1e-6, top + 1e-6), mode="r", location="boundary")
        sel.set_attribute(model, side, location="boundary")
        sel.set_attribute_set(model, f"side {layer}", location="boundary")
        sel.select_attribute(model, ring)
        sel.generate_boundary(model, surface)
    if connection == "series":   # both layers one material: one cut current; its side: both top faces
        sel.select_attribute(model, UPPER_CUT)
        sel.set_attribute(model, LOWER_CUT)
        sel.set_attribute_set(model, "sides", [31, 33], location="boundary")
        sel.set_cut(model, LOWER_CUT, "sides")
        cuts = (LOWER_CUT,)
    else:
        for _, layer, *_ in RINGS:
            sel.set_cut(model, layer, f"side {layer}")
        cuts = (LOWER_CUT, UPPER_CUT)

    name = f"rings_3D_tphi_{connection}"
    system = LinearSystem("Elem12", order=1, log_file=f"{name}.log")
    system.load_model(model)
    comm = system.model.comm

    # the gauges of each ring (n x T = 0 on its surface, PHI = 0 at its interior vertices), PHI = 0 on the box
    for ring, _, _, _, _, surface in RINGS:
        sel.set_boundary_condition(system, "T", 0.0, boundary=surface)
        sel.select_attribute(system, surface, location="boundary")
        sel.select_attribute(system, ring)
        sel.nsle(system)
        sel.nslb(system, mode="u")
        sel.set_dof_value(system, "PHI", 0.0, location="vertex")
    sel.set_boundary_condition(system, "PHI", 0.0, boundary=1)
    # the drive: the voltage around the loop of each cut
    for cut in cuts:
        sel.set_point_load(system, "VLTG", VOLTAGE, material=cut)

    def cut_current(cut: int) -> float:
        sel.select_attribute(system, cut)
        values = sel.get_selection_values(system, "ICUT")
        return comm.allreduce(values.sum()) / comm.allreduce(values.size)

    system.time_step.update(theta=1.0, transient_effects=True)
    times = [0.02 * n for n in range(1, 11)] + [1000.0]
    for n, time in enumerate(times, start=1):
        system.time_step["time"] = time
        system.solve()
        system.write_output(os.path.join("output", name))
        currents = [cut_current(cut) for cut in cuts]
        if comm.rank == 0:
            text = ", ".join(f"{c:.6g} A" for c in currents)
            print(f"{connection} step {n:2d}, t = {time:g} s: cut current(s) {text}")
    # DC: the Joule power of both rings and V I
    sel.select_attribute(system, LOWER)
    sel.select_attribute(system, UPPER, mode="a")
    power = sel.integrate(system, lambda v: RHO * np.einsum("ij,ij->i", v["Jt"], v["Jt"]), ("Jt",))
    supplied = VOLTAGE * sum(currents)
    if comm.rank == 0:
        print(f"{connection} DC: Joule power {power:.6g} W, V I = {supplied:.6g} W (ratio {power / supplied:.6f})")
    system.close()
    return currents


series = analysis("series")
parallel = analysis("parallel")
if MPI.COMM_WORLD.rank == 0:   # (after close: every rank prints again)
    print(f"DC: parallel current of each ring / series current = {parallel[0] / series[0]:.4f}, "
          f"{parallel[1] / series[0]:.4f} (2 for identical rings)")
