"""The scaled Jacobian of the elements (pytec3d.gui.quality) against values by hand."""

from pathlib import Path

import numpy as np
import pytest

from pytec3d import Model, PeriodicBoundary
from pytec3d._mfem import MPI, mfem

pytest.importorskip("pygfx")
from pytec3d.gui.quality import quality, summary  # noqa: E402  (after the skip)

pytestmark = pytest.mark.skipif(MPI.COMM_WORLD.size > 1, reason="the viewer is serial")
E = mfem.Element
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def one(dim, vertices, element, sdim=None):
    """A mesh of one element, its vertices in the order given (none reoriented)."""
    vertices = np.asarray(vertices, dtype=float)
    mesh = mfem.Mesh(dim, len(vertices), 1, 0, sdim or vertices.shape[1])
    for v in vertices:
        mesh.AddVertex(list(v))
    add = {E.TETRAHEDRON: mesh.AddTet, E.HEXAHEDRON: mesh.AddHex, E.TRIANGLE: mesh.AddTri,
           E.QUADRILATERAL: mesh.AddQuad, E.WEDGE: mesh.AddWedge, E.PYRAMID: mesh.AddPyramid}[element]
    add(list(range(len(vertices))), 1)
    mesh.FinalizeTopology()
    mesh.Finalize(False, False)
    return mesh


REGULAR = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]


def test_ideal_elements():
    """1 for the cube, the square, the regular tetrahedron and pyramid, the equilateral triangle and prism."""
    s = np.sqrt(3) / 2
    cases = [(3, REGULAR, E.TETRAHEDRON),
             (3, [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)],
              E.HEXAHEDRON),
             (3, [(0, 0, 0), (1, 0, 0), (0.5, s, 0), (0, 0, 1), (1, 0, 1), (0.5, s, 1)], E.WEDGE),
             (3, [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0.5, 0.5, np.sqrt(2) / 2)], E.PYRAMID),
             (2, [(0, 0), (1, 0), (0.5, s)], E.TRIANGLE),
             (2, [(0, 0), (2, 0), (2, 2), (0, 2)], E.QUADRILATERAL)]
    for dim, vertices, element in cases:
        if element == E.TETRAHEDRON and np.linalg.det(np.subtract(vertices[1:], vertices[0])) < 0:
            vertices = [vertices[0], vertices[2], vertices[1], vertices[3]]
        assert quality(one(dim, vertices, element)) == pytest.approx([1.0]), element


def test_inverted_and_degenerate():
    """Two vertices swapped: below 0; flat: 0; any size alike."""
    tet = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    assert quality(one(3, tet, E.TETRAHEDRON))[0] > 0
    assert quality(one(3, [tet[0], tet[2], tet[1], tet[3]], E.TETRAHEDRON))[0] < 0
    assert quality(one(3, [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)], E.TETRAHEDRON)) == pytest.approx([0.0])
    assert quality(one(3, [(0, 0, 0), (1, 0, 0), (0, 0, 0), (0, 0, 1)], E.TETRAHEDRON)) == pytest.approx([0.0])
    small = np.array(tet) * 1e-6
    assert quality(one(3, small, E.TETRAHEDRON)) == pytest.approx(quality(one(3, tet, E.TETRAHEDRON)))
    hexahedron = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    turned = hexahedron[4:] + hexahedron[:4]   # (upside down: every corner inverted)
    assert quality(one(3, turned, E.HEXAHEDRON)) == pytest.approx([-1.0])
    bow = hexahedron[:6] + [(0, 1, 1), (1, 1, 1)]   # (the top face twisted)
    assert quality(one(3, bow, E.HEXAHEDRON))[0] < 0
    assert quality(one(2, [(0, 0), (0, 1), (1, 0)], E.TRIANGLE))[0] == pytest.approx(-1.0)


def test_cartesian_meshes():
    """MFEM's divided cubes: by hand, the corners of a right triangle, a cube's sixth and the like."""
    expected = {E.HEXAHEDRON: 1.0, E.WEDGE: np.sqrt(0.5) / (np.sqrt(3) / 2),
                E.PYRAMID: 0.5 / np.sqrt(0.75) / (np.sqrt(2) / 2)}
    for element, value in expected.items():
        mesh = mfem.Mesh.MakeCartesian3D(2, 2, 2, element, 1.0, 1.0, 1.0)
        assert quality(mesh) == pytest.approx(np.full(mesh.GetNE(), value)), element
    tets = quality(mfem.Mesh.MakeCartesian3D(2, 2, 2, E.TETRAHEDRON, 1.0, 1.0, 1.0))
    assert np.all((tets > 0.3) & (tets < 1.0))
    assert quality(mfem.Mesh.MakeCartesian2D(3, 2, E.QUADRILATERAL, True, 3.0, 2.0)) == pytest.approx(np.ones(6))
    triangles = quality(mfem.Mesh.MakeCartesian2D(3, 2, E.TRIANGLE, True, 3.0, 2.0))
    assert triangles == pytest.approx(np.full(12, np.sqrt(0.5) / (np.sqrt(3) / 2)))


def test_surface_in_space():
    """A 2D mesh in 3D: no sign (its normal is any)."""
    mesh = one(2, [(0, 0, 0), (0, 1, 0), (0, 0, 1)], E.TRIANGLE, sdim=3)
    flipped = one(2, [(0, 0, 0), (0, 0, 1), (0, 1, 0)], E.TRIANGLE, sdim=3)
    assert quality(flipped) == pytest.approx(quality(mesh))
    assert quality(mesh)[0] == pytest.approx(np.sqrt(0.5) / (np.sqrt(3) / 2))


def test_mixed_periodic_curved_refined():
    """Hexahedra and prisms; identified sides; curved elements (by their vertices); after a refinement."""
    model = Model.read(EXAMPLES / "coil_3D_avoltemf" / "coil_3D_avoltemf.mesh")
    q = quality(model.mesh)
    assert q.shape == (4000,) and np.all(np.isfinite(q)) and np.all(q > 0)
    s = summary(model.mesh)
    assert s["geometries"] == {"prisms": 200, "hexahedra": 3800}
    assert s["low"] == pytest.approx([0.0, -1.0, -0.5], abs=1e-9) and s["high"][:2] == pytest.approx([1.0, 1.0])
    assert 0 < s["edges"][0] < s["edges"][1]

    mesh = mfem.Mesh.MakeCartesian3D(4, 4, 4, E.HEXAHEDRON, 1.0, 1.0, 1.0)
    periodic = Model(mesh)
    bottom = periodic.select(where=lambda p: np.isclose(p[:, 2], 0.0), kind="vertices")
    periodic.make_periodic(PeriodicBoundary("translation", (0.0, 0.0, 1.0)), bottom)
    assert quality(periodic.mesh) == pytest.approx(np.ones(64))   # (by each element's own nodes)
    assert summary(periodic.mesh)["high"] == pytest.approx([1.0, 1.0, 1.0])

    curved = mfem.Mesh.MakeCartesian3D(2, 2, 2, E.HEXAHEDRON, 1.0, 1.0, 1.0)
    curved.SetCurvature(3)
    assert quality(curved) == pytest.approx(np.ones(8))

    refined = Model(mfem.Mesh.MakeCartesian3D(2, 2, 2, E.TETRAHEDRON, 1.0, 1.0, 1.0))
    refined.refine()
    q = quality(refined.mesh)
    assert q.shape == (refined.mesh.GetNE(),) and np.all(q > 0)


def test_empty_mesh():
    """No elements: nothing, no error."""
    mesh = mfem.Mesh(3, 0, 0, 0, 3)
    mesh.FinalizeTopology()
    assert quality(mesh).shape == (0,)
    s = summary(mesh)
    assert s["geometries"] == {} and s["low"] is None and s["edges"] is None
