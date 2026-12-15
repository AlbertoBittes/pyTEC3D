"""A sweep over the features: every formulation with each of its loads (a source current, a coil fixed or in a circuit,
a circuit-coupled conductor, eddy currents, a magnet; nonlinear iron) in each mode (static, transient, harmonic), the
cell kinds (hexahedra, tetrahedra, wedges, pyramids, a mixed mesh, curved hexahedra; quadrilaterals, triangles, mixed)
and the orders taken in turn. Each case: a finite field, a magnet's B.H integrating to zero, the refusals as errors."""

import itertools

import numpy as np
import pytest

from pytec3d import (
    AV,
    Curve,
    Domain,
    Field,
    LinearSystem,
    Material,
    Model,
    NonlinearLaw,
    NonlinearSystem,
    ReducedPhi,
    StrandedCoil,
    TPhi,
)
from pytec3d._mfem import mfem
from pytec3d.circuit import Circuit
from pytec3d.errors import ModelError

MU0, W, N3, N2 = 4e-7 * np.pi, 2 * np.pi * 50, 4, 8
E = mfem.Element
KINDS3 = ["HEXAHEDRON", "TETRAHEDRON", "WEDGE", "PYRAMID", "mixed", "curved"]
KINDS2 = ["QUADRILATERAL", "TRIANGLE", "mixed"]
FORMS = {   # formulation: its loads (+nl: the air a saturating iron)
    "AV": ["js", "coilI", "coilU", "coilIs", "eddy", "mag", "js+nl", "mag+nl", "eddy+nl"],
    "AVt0": ["js", "coilI", "coilU", "coilIs", "mag", "js+nl"],
    "AVti": ["js", "coilI", "coilU", "coilIs", "eddy", "mag", "js+nl", "eddy+nl"],
    "TPhi": ["js", "coilI", "coilU", "coilIs", "eddy", "mag", "js+nl", "mag+nl", "eddy+nl"],
    "ReducedPhi": ["js", "mag", "js+nl", "mag+nl"],
    "AV2": ["js", "coilI", "coilU", "coilIs", "cccI", "cccU", "eddy", "mag", "js+nl", "eddy+nl"],
    "AV2axi": ["js", "coilI", "coilU", "coilIs", "cccI", "cccU", "eddy", "mag", "mag+nl"],
    "AV2ti": ["js", "coilI", "coilU", "coilIs", "eddy", "js+nl"],
    "TPhi2": ["eddy", "mag", "mag+nl", "eddy+nl"],
    "TPhi2axi": ["eddy", "mag", "mag+nl"],
}
CASES = []
for i, (form, load) in enumerate((f, x) for f, loads in FORMS.items() for x in loads):
    kinds = KINDS3 if form in ("AV", "AVt0", "AVti", "TPhi", "ReducedPhi") else KINDS2
    for j, mode in enumerate(["static"] if form == "ReducedPhi" else ["static", "transient", "harmonic"]):
        CASES.append((form, kinds[(i + j) % len(kinds)], 1 + (i + j) % 2, mode, load))


def mesh3(kind):
    """The box [-1, 1]^3 of N3^3 cubes: one kind, x bands of hexahedra | pyramids | wedges, or curved hexahedra."""
    if kind not in ("mixed", "curved"):
        mesh = mfem.Mesh.MakeCartesian3D(N3, N3, N3, getattr(E, kind), 2.0, 2.0, 2.0)
    elif kind == "curved":
        mesh = mfem.Mesh.MakeCartesian3D(N3, N3, N3, E.HEXAHEDRON, 2.0, 2.0, 2.0)
        mesh.SetCurvature(2)
    else:
        band = np.minimum(3 * np.arange(N3) // N3, 2)   # (per x column: hexahedra, pyramids, wedges)
        centres = N3 * N3 * int((band == 1).sum())   # (a pyramid cube's centre: its apex, a vertex added)
        mesh = mfem.Mesh(3, (N3 + 1) ** 3 + centres, int(N3 * N3 * np.array([1, 6, 2])[band].sum()), 0)
        g = np.linspace(0.0, 2.0, N3 + 1)
        for x, y, z in itertools.product(g, g, g):
            mesh.AddVertex([z, y, x])

        def v(i, j, k):
            return (k * (N3 + 1) + j) * (N3 + 1) + i
        added = (N3 + 1) ** 3
        for i, j, k in itertools.product(range(N3), range(N3), range(N3)):
            cube = [v(i, j, k), v(i + 1, j, k), v(i + 1, j + 1, k), v(i, j + 1, k),
                    v(i, j, k + 1), v(i + 1, j, k + 1), v(i + 1, j + 1, k + 1), v(i, j + 1, k + 1)]
            if band[i] == 1:
                mesh.AddVertex([g[i] + 1.0 / N3, g[j] + 1.0 / N3, g[k] + 1.0 / N3])
                mesh.AddHexAsPyramids(cube + [added])
                added += 1
            else:
                [mesh.AddHex, None, mesh.AddHexAsWedges][band[i]](cube)
        mesh.FinalizeTopology()   # (the boundary elements generated)
        mesh.Finalize(True, True)
    warp = 0.05 if kind == "curved" else 0.0
    mesh.Transform(mfem.jit.vector(shape=(3,))(lambda p: np.array([
        p[0] - 1.0, p[1] - 1.0, p[2] - 1.0 + warp * np.sin(np.pi * p[0])])))
    return mesh


def mesh2(kind, x0):
    """The square [x0, x0 + 2] x [-1, 1] of N2^2 squares: one kind, or x bands of quadrilaterals | triangles."""
    if kind != "mixed":
        mesh = mfem.Mesh.MakeCartesian2D(N2, N2, getattr(E, kind), True, 2.0, 2.0)
    else:
        mesh = mfem.Mesh(2, (N2 + 1) ** 2, N2 * N2 * 3 // 2, 0)
        g = np.linspace(0.0, 2.0, N2 + 1)
        for y, x in itertools.product(g, g):
            mesh.AddVertex([x, y])

        def v(i, j):
            return j * (N2 + 1) + i
        for i, j in itertools.product(range(N2), range(N2)):
            a, b, c, d = v(i, j), v(i + 1, j), v(i + 1, j + 1), v(i, j + 1)
            if 2 * i < N2:
                mesh.AddQuad([a, b, c, d])
            else:
                mesh.AddTriangle([a, b, c])
                mesh.AddTriangle([a, c, d])
        mesh.FinalizeTopology()   # (the boundary elements generated)
        mesh.Finalize(True, True)
    mesh.Transform(mfem.jit.vector(shape=(2,))(lambda p: np.array([p[0] + x0, p[1] - 1.0])))
    return mesh


def solve(form, kind, order, mode, load):
    """The case's system after its step; (B.H / 2, B.B) integrated, and B.B / mu0 its scale."""
    load, nonlinear = load.removesuffix("+nl"), load.endswith("+nl")
    dim, axi = (2 if form.endswith(("2", "axi", "2ti")) else 3), form.endswith("axi")
    coil = {"mur": np.eye(3), "turns": 10.0, "symmetry": 1.0, "resistance": 1.0}
    if dim == 3:
        model = Model(mesh3(kind))
        model.set_attribute(model.select(where=lambda p: (np.hypot(p[:, 0], p[:, 1]) > 0.3)
                                         & (np.hypot(p[:, 0], p[:, 1]) < 0.8) & (np.abs(p[:, 2]) < 0.55)), 2)
        model.add_set("outer", model.mesh.bdr_attributes.ToList(), boundary=True)
        second = StrandedCoil(cut="cut", properties={**coil, "cross_section": 0.5, "volume": 1.0})
        if load.startswith("coil"):
            ring = model.select(attribute=2)
            plane = model.select(where=lambda p: (np.abs(p[:, 1]) < 1e-9) & (p[:, 0] > 0), kind="vertices")
            model.generate_boundary(30, ring.vertices() & plane,
                                    outward_from=ring & model.select(where=lambda p: p[:, 1] < 0))
            model.add_set("cut", [30], boundary=True)
    else:
        model = Model(mesh2(kind, 0.1 if axi else -1.0))
        c = 1.1 if axi else 0.0
        model.set_attribute(model.select(where=lambda p: (np.abs(p[:, 0] - c) < 0.5) & (np.abs(p[:, 1]) < 0.5)), 2)
        model.add_set("outer", model.mesh.bdr_attributes.ToList(), boundary=True)
        second = StrandedCoil(properties={**coil, "T": [0.0, 0.0, 1.0], "cross_section": 1.0,
                                          **({"radius": 1.1} if axi else {})})
    model.add_set("ring", [2])
    conductor = {"mur": np.eye(3), "rho": 1e-6 * np.eye(3)}
    second = {"js": Material(Domain.STRANDED_CONDUCTOR, {"mur": np.eye(3)}),
              "eddy": Material(Domain.SOLID_CONDUCTOR, conductor),
              "mag": Material(Domain.HARD_MAGNETIC, {"mur": np.eye(3), "M": np.roll([1e4, 0.0, 0.0], dim - 1)}),
              "cccI": Material(Domain.CIRCUIT_COUPLED_CONDUCTOR, conductor),
              "cccU": Material(Domain.CIRCUIT_COUPLED_CONDUCTOR, conductor)}.get(load, second)
    air = Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)})
    if nonlinear:   # (mur 1000 below 2 mT, saturating above)
        law = (NonlinearLaw("nu", [Field.B], Curve(lambda b: b / (1000 * MU0) * (1 + (b / 2e-3) ** 2)))
               if form.startswith("AV") else
               NonlinearLaw("mu", [Field.H], Curve(lambda h: MU0 * h + 2e-3 * h / (h + 2e-3 / (1000 * MU0)))))
        air = Material(Domain.SOFT_MAGNETIC, {"mur": np.eye(3)}, [law])
    model.materials = {1: air, 2: second}
    formulation = {"AV": lambda: AV(dim=3, order=order), "AVt0": lambda: AV(dim=3, order=order, t0=True),
                   "AVti": lambda: AV(dim=3, order=order, time_integrated=True), "TPhi": lambda: TPhi(order=order),
                   "ReducedPhi": lambda: ReducedPhi(order=order, t0=True), "AV2": lambda: AV(dim=2, order=order),
                   "AV2axi": lambda: AV(dim=2, axisymmetric=True, order=order),
                   "AV2ti": lambda: AV(dim=2, order=order, time_integrated=True),
                   "TPhi2": lambda: TPhi(dim=2, order=order),
                   "TPhi2axi": lambda: TPhi(dim=2, axisymmetric=True, order=order)}[form]()
    circuit = {"coilU": lambda: Circuit().voltage_source((1, 0), lambda t: np.cos(W * t)).resistor((1, 2), 0.5)
               .coil(2, (2, 0)),
               "coilIs": lambda: Circuit().current_source((0, 1), lambda t: np.cos(W * t)).coil(2, (1, 0))}.get(
                   load, lambda: None)()
    s = (NonlinearSystem if nonlinear else LinearSystem)(model, formulation, circuit=circuit)
    if nonlinear:   # (the steep curve: full Newton steps overshoot - the setting)
        s.line_search, s.newton_max_iter = 6, 60
    if formulation.t0_walls is not None:
        s.boundary_condition(formulation.t0_walls, "outer", 0.0)
    if dim == 2 and form.startswith("AV") and load != "eddy":
        s.boundary_condition(Field.A, "outer", 0.0)
    if load == "js" and dim == 3:
        s.body_load(Field.JS, "ring", lambda x: np.array([-x[1], x[0], 0.0]) / np.hypot(x[0], x[1]) * 20.0)
    elif load == "js":
        s.body_load(Field.JS, "ring", 10.0)
    elif load == "coilI":   # (time-integrated: ICOIL the current's integral, a ramp)
        s.boundary_condition(Field.ICOIL, "ring", (lambda t: t) if form.endswith("ti") else 1.0)
    elif load == "cccI":
        s.vertex_load(Field.AMPS, model.select(attribute=2), 100.0)
    elif load == "cccU":
        s.boundary_condition(Field.V, "ring", 1e-3)
    elif load == "eddy" and form.startswith("AV") and dim == 3:
        s.boundary_condition(Field.A, "outer", lambda x, t: np.array([-x[1], x[0], 0.0]) * 0.5 * np.cos(W * t))
        s.vertex_constraint(Field.V, model.select(nearest=(0.5, 0.0, 0.0)), 0.0)
    elif load == "eddy" and form.startswith("AV"):
        s.boundary_condition(Field.A, "outer", lambda x, t: x[0] * np.cos(W * t))
    elif load == "eddy":
        s.boundary_condition(Field.PHI, "outer", lambda x, t: x[dim - 1] * np.cos(W * t))
    if mode == "harmonic":
        s.harmonic(50.0)
    elif mode == "transient":
        s.step(1e-3)
        s.step(2e-3)
    else:
        s.step(1.0, static=True)
    n = len(s._weights())
    w = s._weights() * (2 * np.pi * np.asarray(s._X).reshape(n, -1)[:, 0] if axi else 1.0)
    b, h = (np.asarray(s._output_parts[k].GetDataArray()).reshape(n, -1) for k in (Field.B, Field.H))
    return (0.5 * model.comm.allreduce(float((w * np.einsum("ni,ni->n", b, h)).sum())),
            model.comm.allreduce(float((w * np.einsum("ni,ni->n", b, b)).sum())))


@pytest.mark.parametrize("form, kind, order, mode, load", CASES, ids=["-".join(map(str, c)) for c in CASES])
def test_sweep(form, kind, order, mode, load):
    if mode == "static" and form.endswith("ti") and load in ("coilU", "coilIs"):
        with pytest.raises(ModelError, match="a static step of a time-integrated formulation with a circuit"):
            solve(form, kind, order, mode, load)
        return
    energy, bb = solve(form, kind, order, mode, load)
    assert np.isfinite(energy) and np.isfinite(bb)
    integral = form.endswith("ti") and load == "coilI" and mode != "transient"   # (a static or harmonic ramp: none)
    assert bb > 0.0 or integral
    if load.startswith("mag") and mode == "static":   # (no current: B.H integrates to zero)
        assert abs(energy) <= 1e-6 * bb / MU0
