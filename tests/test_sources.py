"""The sources through T0 (formulation.t0): curl T0 = J, n x T0 = 0 on the walls of the boundary conditions of
``t0_walls``. A ring coil (a closed stranded coil through a cut) and the same ring as a stranded conductor loaded by
``Js`` in a box, 8^3 hexahedra: the formulations agree with each other."""

import numpy as np
import pytest

from pytec3d import AV, Domain, LinearSystem, Material, Model, ReducedPhi, StrandedCoil, TPhi
from pytec3d._mfem import MPI, mfem
from pytec3d._native import Native
from pytec3d._source_field import source_field
from pytec3d.circuit import Circuit
from pytec3d.field import Field as F

N, S = 8, 0.35 * 0.5


def ring(coil: bool) -> Model:
    mesh = mfem.Mesh.MakeCartesian3D(N, N, N, mfem.Element.HEXAHEDRON, 2.0, 2.0, 2.0)
    mesh.Transform(mfem.jit.vector(shape=(3,))(lambda p: np.array([p[0] - 1.0, p[1] - 1.0, p[2] - 1.0])))
    model = Model(mesh)
    r = lambda p: np.hypot(p[:, 0], p[:, 1])   # noqa: E731
    model.set_attribute(model.select(where=lambda p: (r(p) > 0.3) & (r(p) < 0.7) & (np.abs(p[:, 2]) < 0.3)), 2)
    model.add_set("outer", [1, 2, 3, 4, 5, 6], boundary=True)
    model.add_set("ring", [2])
    if coil:
        ring = model.select(attribute=2)
        plane = model.select(where=lambda p: (np.abs(p[:, 1]) < 1e-9) & (p[:, 0] > 0), kind="vertices")
        model.generate_boundary(30, ring.vertices() & plane, outward_from=ring & model.select(
            where=lambda p: p[:, 1] < 0))
        model.add_set("cut", [30], boundary=True)
        second = StrandedCoil(cut="cut", properties={"mur": np.eye(3), "turns": 10, "cross_section": S,
                                                    "resistance": 1.0, "symmetry": 1.0, "volume": 1.0})
    else:
        second = Material(Domain.STRANDED_CONDUCTOR, {"mur": np.eye(3)})
    model.materials = {1: Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)}), 2: second}
    return model


def js(x):
    r = np.sqrt(x[0] ** 2 + x[1] ** 2)
    return np.array([-x[1] / r, x[0] / r, 0.0]) * (10 / S)


def energy(formulation, coil: bool) -> float:
    system = LinearSystem(ring(coil), formulation)
    if formulation.t0_walls is not None:
        system.boundary_condition(formulation.t0_walls, "outer", 0.0)
    if coil:
        system.boundary_condition(F.ICOIL, "ring", 1.0)
    else:
        system.body_load(F.JS, "ring", js)
    system.step(1.0, static=True)
    b, h = (np.asarray(system._output_parts[k].GetDataArray()).reshape(-1, 3) for k in (F.B, F.H))
    return 0.5 * float((system._weights() * np.einsum("ni,ni->n", b, h)).sum())


def test_source_field_of_a_discrete_curl():
    """curl T0 = J exactly where J is the curl of an edge field (free walls)."""
    system = LinearSystem(ring(False), AV(dim=3))
    fes = system._edge_space()
    gf = mfem.ParGridFunction(fes)
    gf.ProjectCoefficient(mfem.jit.vector(shape=(3,))(lambda x: np.array([-x[1], x[0], 0.0]) * np.exp(-x[2] ** 2)))
    j = system._curl(np.asarray(gf.ParallelProject().GetDataArray()).copy())
    t0 = source_field(fes, system._qs, j, lambda i: Native.geometry_rule(i, system._qorder))
    assert np.abs(system._curl(t0) - j).max() < 1e-8 * np.abs(j).max()


def test_stranded_conductor_through_t0():
    """The load Js carried by T (T-phi) and by Hs (ReducedPhi, t0): the same system; AV with curl T0 close."""
    tphi, reduced = energy(TPhi(order=2), False), energy(ReducedPhi(order=2, t0=True), False)
    av = energy(AV(dim=3, order=2, t0=True), False)
    assert tphi == pytest.approx(reduced, rel=1e-8)
    assert av == pytest.approx(tphi, rel=0.01)   # (the dual formulations, order 2 on 8^3)


def test_coil_through_t0():
    """The coil current carried by T (T-phi): the energy of A-V with curl T0 within the dual bracket."""
    assert energy(TPhi(order=2), True) == pytest.approx(energy(AV(dim=3, order=2, t0=True), True), rel=0.01)


def test_coil_voltage_equation():
    """A coil driven by U (R I + EMF = U): T-phi's current follows A-V's (t0)."""
    currents = []
    for formulation in (AV(dim=3, order=2, t0=True), TPhi(order=2)):
        system = LinearSystem(ring(True), formulation)
        if formulation.t0_walls is not None:
            system.boundary_condition(formulation.t0_walls, "outer", 0.0)
        system.vertex_load(F.U, system.model.select(attribute=2), 1.0)
        currents.append([system.step(k * 3e-5)[F.ICOIL][0] for k in range(1, 5)])
    assert np.allclose(currents[1], currents[0], rtol=0.01)


def test_coil_in_a_circuit_harmonic():
    """A coil in a circuit (U through a resistor), time-harmonic (omega L ~ R): T-phi's current phasor follows
    A-V's (t0); a source U = cos(w t + a) shifts it by e^(j a)."""
    phasors, w = [], 2 * np.pi * 2000.0
    for formulation, U in ((AV(dim=3, order=2, t0=True), 1.0), (TPhi(order=2), 1.0),
                           (AV(dim=3, order=2, t0=True), lambda t: np.cos(w * t + 0.4))):
        circuit = Circuit().voltage_source((1, 0), U).resistor((1, 2), 0.5).coil(2, (2, 0))
        system = LinearSystem(ring(True), formulation, circuit=circuit)
        if formulation.t0_walls is not None:
            system.boundary_condition(formulation.t0_walls, "outer", 0.0)
        phasors.append(complex(*(system.harmonic(2000.0, phase)[F.ICOIL][0] for phase in (0.0, -np.pi / 2))))
    assert abs(phasors[0].imag) > 0.1 * abs(phasors[0])   # (inductive: a phase lag)
    assert phasors[1] == pytest.approx(phasors[0], rel=0.01)
    assert phasors[2] == pytest.approx(phasors[0] * np.exp(0.4j), rel=1e-6)


@pytest.mark.parametrize("harmonic", [False, True])
def test_the_reference_of_v_is_a_gauge(harmonic):
    """A-V, a conducting core in the ring, Js a function of the point (its divergence on the mesh not zero: projected
    off the gradients; no mirror plane of the core leaves it odd, or it would not load the core as a whole): V fixed at
    one vertex, at any value, gives the B of V floating (it did not converge before)."""
    b = []
    for pin in (None, 0.0, 1e-3):
        model = ring(False)
        core = model.select(where=lambda p: np.all(np.abs(p) < 0.25 * np.array([1.0, 1.0, 2.0]), axis=1))
        model.set_attribute(core, 3)
        model.materials[3] = Material(Domain.SOLID_CONDUCTOR, {"mur": np.eye(3), "rho": 1e-6 * np.eye(3)})
        system = LinearSystem(model, AV(dim=3))
        system.max_iter = 100
        system.boundary_condition(F.A, "outer", [0.0, 0.0, 0.0])
        system.body_load(F.JS, "ring", lambda x: np.array([1e3 if x[0] > 0.0 else 0.0, 0.0, 0.0]))
        if pin is not None:
            system.vertex_constraint(F.V, model.select(nearest=(0.0, 0.0, 0.0)), pin)
        for k in range(1, 4):
            (system.harmonic(5.0, 0.4) if harmonic else system.step(0.01 * k))
        b.append(np.array(system._output_parts[F.B].GetDataArray()))
    size = np.sqrt(MPI.COMM_WORLD.allreduce(float(b[0] @ b[0])))
    for other in b[1:]:
        assert np.sqrt(MPI.COMM_WORLD.allreduce(float((other - b[0]) @ (other - b[0])))) < 1e-6 * size


def test_a_circuit_source_as_the_fixed_current():
    """Harmonic T-phi, a plate under the coil: the losses with the current of a circuit source as with the same current
    fixed (the solve's tolerance measures the fields, not the source's amperes: 5e-4 apart before)."""
    losses, rho = [], 5e-7
    for source in (False, True):
        model = ring(True)
        model.set_attribute(model.select(where=lambda p: (np.hypot(p[:, 0], p[:, 1]) < 0.7) & (p[:, 2] > -0.75)
                                         & (p[:, 2] < -0.3)), 3)
        model.generate_boundary(40, model.select(attribute=3))
        model.add_set("surface", [40], boundary=True)
        model.materials[3] = Material(Domain.SOLID_CONDUCTOR, {"mur": np.eye(3), "rho": rho * np.eye(3)})
        circuit = Circuit().current_source((0, 2), 1.0).coil(2, (2, 0)) if source else None
        system = LinearSystem(model, TPhi(dim=3), circuit=circuit)
        system.boundary_condition(F.T, "surface", [0.0, 0.0, 0.0])
        system.vertex_constraint(F.PHI, model.select(nearest=(-1.0, -1.0, -1.0)), 0.0)
        if not source:
            system.boundary_condition(F.ICOIL, "ring", 1.0)
        losses.append(0.0)
        for phase in (0.0, -np.pi / 2):
            system.harmonic(50.0, phase)
            j = np.asarray(system._output_parts[F.JT].GetDataArray()).reshape(-1, 3)
            plate = system._points_of[3]
            losses[-1] += 0.5 * rho * float(system._weights()[plate] @ (j[plate] ** 2).sum(axis=1))
        losses[-1] = model.comm.allreduce(losses[-1])
    assert losses[0] > 0.0 and losses[1] == pytest.approx(losses[0], rel=5e-6)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
