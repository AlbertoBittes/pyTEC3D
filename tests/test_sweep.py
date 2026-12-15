"""A sweep over the features on the slab (tests/slab.py): every element type with each of its loads (Js, a magnet, a
stranded coil, a circuit-coupled conductor; a B-H law) in each mode (static, theta 1, theta 1/2), the cell kinds
(hexahedra, tetrahedra, wedges; quadrilaterals, triangles; planar and axisymmetric) and the orders taken in turn. Each
case: finite fields; the static Js cases: the uniform field of the core, H, as on the reference."""

import functools

import numpy as np
import pytest

pytest.importorskip("pytec3d_solver.pytec3d_solver")

import grids  # noqa: E402
import slab  # noqa: E402
from slab import mesh  # noqa: E402

LOADS = {   # element type: its (domain, load, B-H law)
    **{f: [("SOLID_CONDUCTOR", "js", False), ("SOFT_MAGNETIC", "js", True), ("NON_CONDUCTING", "js", False),
           ("HARD_MAGNETIC", "mag", False), ("SOFT_MAGNETIC", "coil", True)] for f in slab.A_NODAL + slab.A_EDGE},
    **{f: [("SOLID_CONDUCTOR", "js", False), ("SOFT_MAGNETIC", "js", True), ("NON_CONDUCTING", "js", False),
           ("HARD_MAGNETIC", "mag", False), ("SOFT_MAGNETIC", "coil", True),
           ("CIRCUIT_COUPLED_CONDUCTOR", "ccc", False)] for f in slab.A_2D},
    **{f: [("SOLID_CONDUCTOR", "js", False), ("SOFT_MAGNETIC", "js", True), ("NON_CONDUCTING", "js", False),
           ("HARD_MAGNETIC", "mag", False)] for f in slab.T_TYPES},
    "PHI3D_nodal": [("SOFT_MAGNETIC", "js", True), ("NON_CONDUCTING", "js", False), ("HARD_MAGNETIC", "mag", False)],
}
TWO_D = set(slab.A_2D) | {"TPHI2D_edge"}
FIRST_ORDER = set(slab.T_TYPES) | {"PHI3D_nodal"}
CASES = []
for i, (formulation, (domain, load, law)) in enumerate((f, x) for f, xs in LOADS.items() for x in xs):
    kinds = ["quad", "tri"] if formulation in TWO_D else ["hex", "tet", "wedge"]
    for j, mode in enumerate(["static", "theta1", "theta05"]):
        order = 1 if formulation in FIRST_ORDER else 1 + (i + j) % 2
        axisymmetric = formulation in TWO_D and (i + j) % 3 == 0
        CASES.append((formulation, domain, load, law, mode, kinds[(i + j) % len(kinds)], order, axisymmetric))


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize("formulation, domain, load, law, mode, kind, order, axisymmetric", CASES,
                         ids=["-".join(map(str, c)) for c in CASES])
def test_sweep(monkeypatch, formulation, domain, load, law, mode, kind, order, axisymmetric):
    monkeypatch.setattr(slab, "box", functools.partial(grids.box, kind=kind))
    s = slab.build(formulation, domain=domain, order=order, axisymmetric=axisymmetric, rho=1e-6,
                   mur=20.0 if domain == "SOFT_MAGNETIC" else 1.0, law=slab.magnetic_law(slab.IRON) if law else None,
                   magnetization=1e5 if load == "mag" else 0.0, coil=load == "coil",
                   settings={"require_residual_reduction": formulation in slab.T_TYPES,
                             "relative_residual_tolerance": 1e-9, "relative_step_tolerance": 1e-9})
    with s.solver:
        for k, t in enumerate([1e-3, 2e-3]):
            if load == "ccc":
                mesh.array_values(s.grid, "AMPS", "node")[s.extra["terminal"]] = 1e3 * (k + 1)
            else:
                s.drive(1e3 * (k + 1))
            if mode == "static":
                s.step(float(k + 1), transient=False)
            else:
                s.step(t, theta=0.5 if mode == "theta05" else 1.0)
            b = mesh.array_values(s.grid, "B", "elem")
            assert np.isfinite(b).all()
        if (mode == "static" and load == "js" and not law and not axisymmetric and formulation in slab.A_TYPES):
            core = mesh.cell_centroids(s.grid)[:, 0] < 0.5   # (B = mu0 mur H, H = 2e3 A/m, along y)
            mur = 20.0 if domain == "SOFT_MAGNETIC" else 1.0
            exact = kind in ("hex", "quad")   # (split cells: B within the discretization error)
            assert b[core, 1] == pytest.approx(slab.MU0 * mur * 2e3, rel=1e-6 if exact else 1e-4)
