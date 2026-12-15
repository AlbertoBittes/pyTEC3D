"""The viewer's triangles (pytec3d.gui.triangles) against exact areas, volumes and MFEM's own evaluation."""

import numpy as np
import pytest

from pytec3d import Model, PeriodicBoundary
from pytec3d._mfem import MPI, mfem
from pytec3d.gui.triangles import Tessellation, first_hit, side

pytestmark = pytest.mark.skipif(MPI.COMM_WORLD.size > 1, reason="the viewer is serial")
E3 = mfem.Element
KINDS = {"hexahedra": E3.HEXAHEDRON, "tetrahedra": E3.TETRAHEDRON, "wedges": E3.WEDGE, "pyramids": E3.PYRAMID}


class Wave(mfem.PyCoefficient):
    def EvalValue(self, x):
        return float(np.sin(3 * x[0]) + x[1] * x[2])


def box(kind, order=1, n=3):
    """The unit cube (order > 1: of curved elements inside)."""
    mesh = mfem.Mesh.MakeCartesian3D(n, n, n, KINDS[kind], 1.0, 1.0, 1.0)
    if order > 1:
        mesh.SetCurvature(order)
        nodes = mesh.GetNodes()
        a = nodes.GetDataArray()
        x = a.reshape(3, -1).T if nodes.FESpace().GetOrdering() == mfem.Ordering.byNODES else a.reshape(-1, 3)
        x = x + 0.1 * np.prod(np.sin(np.pi * x), axis=1)[:, None]
        a[:] = x.T.ravel() if nodes.FESpace().GetOrdering() == mfem.Ordering.byNODES else x.ravel()
    return mesh


def area(triangles):
    a, b, c = (triangles[:, i, :3] for i in range(3))
    return 0.5 * np.cross(b - a, c - a)


def grid_function(mesh, order, collection=mfem.L2_FECollection):
    fec = collection(order, mesh.Dimension())
    fes = mfem.FiniteElementSpace(mesh, fec)
    gf = mfem.GridFunction(fes)
    gf.ProjectCoefficient(Wave())
    gf._kept = (fec, fes)
    return gf


@pytest.mark.parametrize("kind", KINDS)
def test_surface(kind):
    """The faces close the cube, outward; half of it cut by a plane closes with the section."""
    mesh = box(kind)
    t = Tessellation(mesh)
    every = np.ones(mesh.GetNE(), dtype=bool)
    surface, _ = t.surface(every)
    normals = area(surface.corners)
    assert np.linalg.norm(normals, axis=1).sum() == pytest.approx(6.0)
    assert np.einsum("ij,ij->", normals, surface.corners[:, :, :3].mean(axis=1)) / 3 == pytest.approx(1.0)
    plane = ((0.4, 0.0, 0.0), (1.0, 0.0, 0.0))
    kept = surface.clipped(side(plane, surface.corners[..., :3]))
    assert np.linalg.norm(area(kept.corners), axis=1).sum() == pytest.approx(1.0 + 4 * 0.4)
    assert area(kept.corners).sum(axis=0) == pytest.approx([-1.0, 0.0, 0.0])
    section = t.section(every, plane)
    assert sum(np.linalg.norm(area(p.corners), axis=1).sum() for p in section) == pytest.approx(1.0)
    assert all(p.corners[..., 0] == pytest.approx(0.4) for p in section)


@pytest.mark.parametrize("order", [1, 2, 4, 6])
@pytest.mark.parametrize("kind", KINDS)
def test_the_field_is_exact(kind, order):
    """The polynomials drawn are MFEM's, anywhere on the triangles: the surface, a section, an isosurface, on curved
    elements."""
    mesh = box(kind, order=2, n=2)
    gf = grid_function(mesh, order)
    t = Tessellation(mesh, gf)
    every, ip = np.ones(mesh.GetNE(), dtype=bool), mfem.IntegrationPoint()
    plane = ((0.45, 0.4, 0.5), (1.0, 0.5, 0.2))
    surface, _ = t.surface(every)
    rng = np.random.default_rng(0)
    isosurface = t.isosurface(every, 0.8)
    assert isosurface and t.section(every, plane)
    for patches in (*t.section(every, plane), *isosurface):   # (volume polynomials: the element's own coordinates)
        rows = rng.integers(len(patches.corners), size=40)
        weights = rng.dirichlet(np.ones(3), size=40)
        r = np.einsum("nk,nkd->nd", weights, patches.corners[rows][:, :, 3:])
        for row, p, value in zip(rows.tolist(), r, patches.values(rows, r), strict=True):
            ip.Set3(*p.tolist())
            assert value == pytest.approx(gf.GetValue(int(patches.element[row]), ip), abs=1e-9)
    for patches in isosurface:
        corners = patches.corners.reshape(-1, 6)
        single = ~(patches.collapsed & (corners[:, 5] > 1 - 1e-9))   # (a pyramid's tip has a value per direction)
        assert patches.values(np.repeat(np.arange(len(patches.patch)), 3), corners[:, 3:])[single] \
            == pytest.approx(0.8, abs=1e-7)
    rows = rng.integers(len(surface.corners), size=60)   # (face polynomials: the point found by its position)
    vertex = surface.corners[rows, 0]
    for row, x, value in zip(rows.tolist(), vertex, surface.values(rows, vertex[:, 3:]), strict=True):
        assert value == pytest.approx(near(mesh, gf, int(surface.element[row]), x[:3]), abs=1e-7)


def mesh_center(mesh, element):
    c = mfem.Geometries.GetCenter(mesh.GetElementGeometry(int(element)))
    return np.array(mesh.GetElementTransformation(int(element)).Transform(c))


def near(mesh, gf, element, x):
    """The grid function at a position of an element (Newton on MFEM's map)."""
    tr, ip = mesh.GetElementTransformation(element), mfem.IntegrationPoint()
    c = mfem.Geometries.GetCenter(mesh.GetElementGeometry(element))
    r = np.array([c.x, c.y, c.z])
    for _ in range(30):
        ip.Set3(*r.tolist())
        tr.SetIntPoint(ip)
        r = r + np.linalg.solve(np.array(tr.Jacobian().GetDataArray()), x - np.array(tr.Transform(ip)))
    ip.Set3(*r.tolist())
    return gf.GetValue(element, ip)


def test_edge_field():
    """An edge-element field is drawn by its vector values: magnitude, component, arrows."""
    mesh = box("tetrahedra")
    fec = mfem.ND_FECollection(1, 3)
    fes = mfem.FiniteElementSpace(mesh, fec)
    gf = mfem.GridFunction(fes)
    gf.ProjectCoefficient(mfem.VectorConstantCoefficient(mfem.Vector([3.0, 0.0, 4.0])))
    every = np.ones(mesh.GetNE(), dtype=bool)
    for component, value in ((None, 5.0), (2, 4.0)):
        surface, _ = Tessellation(mesh, gf, component).surface(every)
        n = len(surface.patch)
        assert surface.values(np.arange(n), surface.corners[:, 1, 3:]) == pytest.approx(value)
    centers, vectors = Tessellation(mesh, gf).vectors(every, 50)
    assert 25 <= len(centers) <= 50 and vectors == pytest.approx(np.broadcast_to([3.0, 0.0, 4.0], vectors.shape))


def test_hidden_elements_boundary_and_hit():
    """Hiding elements opens the faces behind; boundary elements; the first triangle met by a ray."""
    mesh = box("hexahedra")
    t = Tessellation(mesh)
    shown = np.ones(27, dtype=bool)
    shown[0] = False
    surface, _ = t.surface(shown)
    assert np.linalg.norm(area(surface.corners), axis=1).sum() == pytest.approx(6.0) and 0 not in surface.element
    attributes = np.asarray(mesh.GetBdrAttributeArray())
    faces, _ = t.boundary(attributes == attributes[0])
    assert np.linalg.norm(area(faces.corners), axis=1).sum() == pytest.approx(1.0)
    hit, point = first_hit(surface.corners, np.array([0.1, 0.1, -5.0]), np.array([0.0, 0.0, 1.0]))
    assert point[:3] == pytest.approx([0.1, 0.1, 1.0 / 3.0]) \
        and mesh_center(mesh, surface.element[hit]) == pytest.approx([1.0 / 6.0, 1.0 / 6.0, 0.5])
    assert first_hit(surface.corners, np.array([0.1, 0.1, -5.0]), np.array([0.0, 0.0, -1.0])) is None


def test_two_dimensions():
    mesh = mfem.Mesh.MakeCartesian2D(4, 4, E3.TRIANGLE, True, 1.0, 1.0)
    t = Tessellation(mesh, refinement=3)
    surface, _ = t.surface(np.ones(mesh.GetNE(), dtype=bool))
    assert area(surface.corners)[:, 2].sum() == pytest.approx(1.0)
    _, segments = t.boundary(np.ones(mesh.GetNBE(), dtype=bool))
    assert np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1).sum() == pytest.approx(4.0)


def test_a_section_on_faces():
    """A plane on faces of the mesh shows the elements kept, whichever way its normal."""
    mesh = box("hexahedra", n=2)
    t = Tessellation(mesh)
    for sign in (1.0, -1.0):
        section, = t.section(np.ones(8, dtype=bool), ((0.5, 0.0, 0.0), (sign, 0.0, 0.0)))
        assert np.linalg.norm(area(section.corners), axis=1).sum() == pytest.approx(1.0)
        assert all(sign * (mesh_center(mesh, e)[0] - 0.5) < 0 for e in np.unique(section.element))


def test_pixels_and_picks():
    """The colors of the image are the field's polynomial at each pixel (order 4), and a pick gives MFEM's entities."""
    gfx = pytest.importorskip("pygfx")
    from pytec3d import Model
    from pytec3d.gui import View
    mesh = box("hexahedra", n=1)
    gf = grid_function(mesh, 4)
    try:
        view = View(Model(mesh), size=(300, 300))
    except RuntimeError as error:   # (no graphics adapter, not even a software one)
        pytest.skip(str(error))
    view.field, view.edges, view.colormap, view.range = gf, False, "viridis", (-1.0, 2.0)
    view.replot()
    view.fit("iso")
    view._draw()
    image = np.asarray(view._renderer.snapshot())
    scale = image.shape[0] / view._renderer.logical_size[1]
    colors = np.asarray(gfx.cm.viridis.texture.data)[:, :3]
    seen = []
    for x, y in np.random.default_rng(0).uniform((115, 60), (185, 240), (200, 2)):   # (beside the color bar, the axes)
        hit = view.pick(np.floor(x) + 0.5 / scale, np.floor(y) + 0.5 / scale)
        if hit is None:
            continue
        pixel = image[int(np.floor(y) * scale), int(np.floor(x) * scale), :3] / 255.0
        shown = np.interp((hit["value"] + 1.0) / 3.0, (np.arange(len(colors)) + 0.5) / len(colors), np.arange(
            len(colors)))
        expected = np.array([np.interp(shown, np.arange(len(colors)), c) for c in colors.T])
        seen.append(np.abs(pixel - expected).max())
        p = hit["position"]
        assert hit["value"] == pytest.approx(np.sin(3 * p[0]) + p[1] * p[2], abs=2e-3)
    assert len(seen) > 50 and max(seen) < 0.01
    hit = view.pick(150, 150)
    x = np.asarray(mesh.GetVertexArray()).reshape(-1, 3)
    assert hit["element"] == 0 and hit["attribute"] == 1 and hit["boundary"] >= 0
    assert np.linalg.norm(x - hit["position"], axis=1).argmin() == hit["vertex"]
    assert len(view.box(0, 0, 300, 300, "vertices")) == 8


def test_periodic():
    """Two sides identified by a periodicity: inside the mesh for MFEM, drawn at their own places all the same."""
    mesh = box("hexahedra", n=4)
    model = Model(mesh)
    bottom = model.select(where=lambda p: np.isclose(p[:, 2], 0.0), kind="vertices")
    assert model.make_periodic(PeriodicBoundary("translation", (0.0, 0.0, 1.0)), bottom) == 25
    t = Tessellation(model.mesh)
    surface, _ = t.surface(np.ones(64, dtype=bool))
    assert np.linalg.norm(area(surface.corners), axis=1).sum() == pytest.approx(6.0)
    assert np.unique(t.centers[:, 2]) == pytest.approx([0.125, 0.375, 0.625, 0.875])
    top = t.section(np.ones(64, dtype=bool), ((0.0, 0.0, 0.9), (0.0, 0.0, 1.0)))
    assert sum(np.linalg.norm(area(p.corners), axis=1).sum() for p in top) == pytest.approx(1.0)


def test_coil_directions():
    """The current direction of a stranded coil before any solve: solved from its shape (a ring about the y axis: the
    tangent of its circles, on the coil only), given (T, a function of the points); none hidden, without a system, in
    2D."""
    pytest.importorskip("pygfx")
    import os
    import runpy
    from pathlib import Path

    from pytec3d import AV, LinearSystem
    from pytec3d.gui import View
    here = Path(__file__).resolve().parents[1] / "examples" / "coil_3D_avoltemf"
    before = os.getcwd()
    try:
        os.chdir(here)
        ns = runpy.run_path(str(here / "macro.py"), run_name="__main__")
    finally:
        os.chdir(before)
    system, model = ns["system"], ns["system"].model
    try:
        view = View(size=(200, 200))
    except RuntimeError as error:   # (no graphics adapter)
        pytest.skip(str(error))
    view.system, view.coils = system, True
    t = Tessellation(model.mesh)
    every = np.ones(model.mesh.GetNE(), dtype=bool)

    def tangency(x, v):
        theta = np.arctan2(-x[:, 2], x[:, 0])
        tangent = np.stack([-np.sin(theta), 0 * theta, -np.cos(theta)], axis=1)
        return np.sum(tangent * v / np.linalg.norm(v, axis=1, keepdims=True), axis=1)

    x, v = view._coil_directions(t, every)
    assert len(x) == len(model.select(attribute=23))   # (80: all of them, fewer than 400)
    assert np.all(np.abs(np.hypot(x[:, 0], x[:, 2]) - 0.5) < 0.1) and np.all(np.abs(x[:, 1] + 0.5) < 0.1)
    c = tangency(x, v)
    assert np.all(np.abs(c) > 0.95) and (np.all(c > 0) or np.all(c < 0))
    view.vectors = 50
    assert len(view._coil_directions(t, every)[0]) <= 50
    view.replot()   # (drawn: no error)

    coil = model.materials[23]
    coil.properties["T"] = lambda p: np.stack([-p[:, 2], 0 * p[:, 0], p[:, 0]], axis=1)   # (the other way round)
    given = LinearSystem(model, AV(dim=3), circuit=ns["circuit"])
    view.system = given
    x, v = view._coil_directions(t, every)
    assert len(x) and np.all(tangency(x, v) < -0.95) == np.all(c > 0)
    assert len(view._coil_directions(t, model.select(attribute=[21, 24]).mask)[0]) == 0
    view.system = None
    assert len(view._coil_directions(t, every)[0]) == 0
    plane = Model(mfem.Mesh.MakeCartesian2D(2, 2, mfem.Element.QUADRILATERAL, True, 1.0, 1.0))
    view.model, view.system = plane, None
    assert len(view._coil_directions(Tessellation(plane.mesh), np.ones(4, dtype=bool))[0]) == 0


def test_view_checks():
    """The view's attributes told when wrong, not drawn wrongly; a selection of a model shown before: not drawn; no
    model: nothing picked."""
    pytest.importorskip("pygfx")
    from pytec3d.gui import View
    try:
        view = View(size=(200, 200))
    except RuntimeError as error:   # (no graphics adapter)
        pytest.skip(str(error))
    before = Model(box("hexahedra", n=2))
    view.model, view.selection, view.hidden = before, before.select(attribute=1), before.select()
    view.replot()
    view.model = Model(box("tetrahedra", n=1))
    view.replot()   # (the old selections: not shown)
    assert len(view._drawn) > 0
    view.field = grid_function(view.model.mesh, 1)
    view.component = 2   # (a scalar: its value)
    view.replot()
    fec = mfem.L2_FECollection(1, 3)
    fes = mfem.FiniteElementSpace(view.model.mesh, fec, 3)
    view.field = mfem.GridFunction(fes)   # (a vector field; its space kept alive here)
    view.field.Assign(1.0)
    for name, value, message in (("component", 3, "0 to 2"), ("cut", "clp", "'clip'"), ("colormap", "viridiss", "maps"),
                                 ("contours", -1, "integer >= 0"), ("range", (1.0, 1.0), "low < high"),
                                 ("plane", ((0, 0, 0), (0, 0, 0)), "normal not zero"),
                                 ("hidden", view.model.select(kind="vertices"), "of elements")):
        good = getattr(view, name)
        setattr(view, name, value)
        with pytest.raises(ValueError, match=message):
            view.replot()
        setattr(view, name, good)
    with pytest.raises(ValueError, match="view.fit"):
        view.fit("xy")
    view.model = None
    view.replot()
    assert view.pick(100, 100) is None and len(view.box(0, 0, 100, 100)) == 0
