"""Selections (pytec3d.selection): positions, the modes; elements, boundary elements and vertices by attribute,
position, predicate and mask; the vertex links; attributes, attribute sets and generated boundary elements (2D, 3D;
straight, distorted and curved meshes); on serial and distributed models."""

from types import SimpleNamespace

import numpy as np
import pytest
from fem_models import cartesian_model, element_centres

from pytec3d import selection as sel
from pytec3d._mfem import MPI, mfem
from pytec3d.coordinate_system import ZAxisCylindricalCoordinateSystem
from pytec3d.errors import ModelError
from pytec3d.formulations import AV
from pytec3d.model import Model

AIR = {"materials": {"1": {"mur": 1.0}, "2": {"mur": 1.0}}}
AIR_DOMAINS = ("NON_CONDUCTING",) * 2


def _model(dim, n=4, element=None, **kw):
    """The unit square (cube) of n x n (x n) cells: MATERIAL 2 at x < 0.5, 1 elsewhere (fem_models); @p element: the
    MFEM element type of the cells (default quadrilaterals / hexahedra)."""
    if element is None:
        return cartesian_model(dim, domains=AIR_DOMAINS, data=AIR, n=n, **kw)
    if dim == 3:
        mesh = mfem.Mesh.MakeCartesian3D(n, n, n, element, 1.0, 1.0, 1.0)
    else:
        mesh = mfem.Mesh.MakeCartesian2D(n, n, element, True, 1.0, 1.0)
    centres = element_centres(mesh)
    return Model(mesh, {"materials": {"1": {"domain": "NON_CONDUCTING", "mur": 1.0},
                                      "2": {"domain": "NON_CONDUCTING", "mur": 1.0}}},
                 materials=np.where(centres[:, 0] < 0.5, 2, 1))


def _total(model, location="elem"):
    """The number of selected entities of a model (over the ranks of a distributed one; a serial model is whole on
    every rank)."""
    return model.comm.allreduce(int(np.sum(sel.selection_mask(model, location))))


def _polygon_centroid(points):
    """The centroid of a simple polygon (shoelace formula)."""
    x, y = points[:, 0], points[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    cross = x * yn - xn * y
    area = cross.sum() / 2.0
    return np.array([((x + xn) * cross).sum(), ((y + yn) * cross).sum()]) / (6.0 * area)


def _square_nodes(mesh):
    """Order-2 nodes mapped by x -> x^2 (a curved mesh whose elements are rectangles [a^2, b^2] x ...)."""
    mesh.SetCurvature(2)
    nodes = mesh.GetNodes()
    data = nodes.GetDataArray()
    n = nodes.FESpace().GetNDofs()
    if nodes.FESpace().GetOrdering() == mfem.Ordering.byNODES:
        data[:n] = data[:n] ** 2
    else:
        data[0:: mesh.SpaceDimension()] = data[0:: mesh.SpaceDimension()] ** 2


def _outward(model, boundary, elements):
    """For each boundary element, whether its normal points out of its adjacent element of the mask @p elements."""
    mesh = model.mesh
    dim = mesh.SpaceDimension()
    centroids = sel.positions(model, "elem")
    out = []
    for be in boundary:
        e1, e2 = mesh.GetFaceElements(mesh.GetBdrElementFaceIndex(int(be)))
        e = e1 if elements[e1] else e2
        T = mesh.GetBdrElementTransformation(int(be))
        ip = mfem.Geometries.GetCenter(mesh.GetBdrElementGeometry(int(be)))
        T.SetIntPoint(ip)
        n = mfem.Vector(dim)
        mfem.CalcOrtho(T.Jacobian(), n)
        out.append(float(np.dot(n.GetDataArray(), np.asarray(T.Transform(ip)) - centroids[e])) > 0.0)
    return np.array(out)


def _shared_directory(tmp_path):
    """One directory for every rank (rank 0's)."""
    return MPI.COMM_WORLD.bcast(str(tmp_path), root=0)


# ---- positions -------------------------------------------------------------------------------------------------------

def test_centroids_of_distorted_straight_elements():
    """Moved vertices (straight-edged, non-parallelogram quadrilaterals): the polygon centroids, not the images of the
    reference centres."""
    model = _model(2, vertices=lambda x: np.stack([x[:, 0] + 0.3 * x[:, 0] * x[:, 1], x[:, 1] + 0.2 * x[:, 0] ** 2],
                                                  axis=1))
    mesh = model.mesh
    xv = np.asarray(mesh.GetVertexArray(), dtype=float).reshape(mesh.GetNV(), -1)[:, :2]
    exact = np.array([_polygon_centroid(xv[list(mesh.GetElementVertices(e))]) for e in range(mesh.GetNE())])
    c = sel.positions(model)
    assert c.shape == (16, 2)
    assert np.abs(c - exact).max() < 1e-13
    assert np.abs(c - element_centres(mesh)[:, :2]).max() > 1e-4   # (the reference centres differ)
    assert np.abs(sel.positions(model, "vertex") - xv).max() == 0.0


def test_positions_on_a_curved_mesh():
    """Element [a, b] x [c, d] mapped by x -> x^2: the rectangle [a^2, b^2] x [c, d], of centroid
    ((a^2 + b^2) / 2, (c + d) / 2), not ((a + b) / 2)^2; the vertices and boundary elements mapped likewise."""
    model = _model(2)
    mesh = model.mesh
    straight = element_centres(mesh)[:, :2]
    vertices = np.asarray(mesh.GetVertexArray(), dtype=float).reshape(mesh.GetNV(), -1)[:, :2].copy()
    _square_nodes(mesh)
    a, b = straight[:, 0] - 0.125, straight[:, 0] + 0.125
    c = sel.positions(model)
    assert np.abs(c[:, 0] - (a ** 2 + b ** 2) / 2).max() < 1e-13
    assert np.abs(c[:, 1] - straight[:, 1]).max() < 1e-13
    v = sel.positions(model, "vertex")
    assert np.abs(v - np.stack([vertices[:, 0] ** 2, vertices[:, 1]], axis=1)).max() < 1e-14
    sel.select_attribute(model, 1, location="boundary")                # y = 0: segments [a, b] -> [a^2, b^2]
    xb = sel.positions(model, "boundary")[sel.selected(model, "boundary")]
    lo = np.sort(xb[:, 0])
    edges = np.arange(4) / 4.0
    assert np.abs(lo - ((edges ** 2 + (edges + 0.25) ** 2) / 2)).max() < 1e-13
    assert np.abs(xb[:, 1]).max() < 1e-14


def test_positions_in_3d():
    model = _model(3, n=3)
    assert np.abs(sel.positions(model) - element_centres(model.mesh)).max() < 1e-13
    xb = sel.positions(model, "boundary")
    assert xb.shape == (54, 3)
    sel.select_attribute(model, 6, location="boundary")                # z = 1: 9 squares
    face = xb[sel.selected(model, "boundary")]
    assert np.allclose(face[:, 2], 1.0)
    assert np.allclose(np.unique(np.round(face[:, 0], 12)), np.array([1, 3, 5]) / 6.0)


# ---- selecting -------------------------------------------------------------------------------------------------------

def test_modes_and_attributes():
    model = _model(2)                                                  # MATERIAL 2 at x < 0.5: 8 of 16 elements
    sel.select_attribute(model, 2)
    assert _total(model) == 8
    sel.select_position(model, 1, (0.0, 0.3), mode="r")                # and y < 0.3: 2 elements
    assert _total(model) == 2
    sel.select_attribute(model, 1, mode="a")                           # + material 1: 10
    assert _total(model) == 10
    sel.select_attribute(model, 1, mode="u")                           # - material 1: 2
    assert _total(model) == 2
    sel.invert(model)
    assert _total(model) == 14
    sel.select_attribute(model, [1, 2])
    assert _total(model) == 16
    sel.select_attribute(model, {2, 7})
    assert _total(model) == 8
    sel.select_attribute(model, (2, 5))                                # a range
    assert _total(model) == 8
    sel.unselect_all(model)
    assert _total(model) == 0
    sel.select_all(model)
    assert _total(model) == 16 and _total(model, "boundary") == 16 and _total(model, "vertex") == 25
    assert np.array_equal(sel.selected(model), np.arange(16))
    sel.unselect_all(model, "vertex")
    assert _total(model, "vertex") == 0 and _total(model) == 16
    sel.select_attribute(model, (2, 3), location="boundary")           # x = 1, y = 1: 8 edges
    assert _total(model, "boundary") == 8


def test_position_predicate_and_mask():
    model = _model(3)
    c = sel.positions(model)
    sel.select_position(model, 2, (0.5, 1.0))                          # z >= 0.5: half
    assert np.array_equal(sel.selection_mask(model), c[:, 2] >= 0.5)
    frame = ZAxisCylindricalCoordinateSystem()                         # r of the centroids about the z axis
    sel.select_position(model, 0, (0.0, 0.5), coordinate_system=frame)
    assert np.array_equal(sel.selection_mask(model), np.hypot(c[:, 0], c[:, 1]) <= 0.5)
    sel.select_where(model, lambda x: x[:, 0] + x[:, 1] < 0.6)
    assert np.array_equal(sel.selection_mask(model), c[:, 0] + c[:, 1] < 0.6)
    mask = np.zeros(len(c), dtype=bool)
    mask[::3] = True
    sel.select_mask(model, mask)
    assert np.array_equal(sel.selected(model), np.flatnonzero(mask))
    sel.select_mask(SimpleNamespace(model=model), ~mask, mode="a")    # a system: its model
    assert sel.selection_mask(model).all()
    v = sel.positions(model, "vertex")
    sel.select_where(model, lambda x: np.abs(x[:, 2]) < 1e-9, location="vertex")   # the vertices at z = 0
    assert _total(model, "vertex") == 25 and np.array_equal(sel.selection_mask(model, "vertex"), v[:, 2] == 0.0)


def test_vertex_links():
    model = _model(2)
    sel.select_attribute(model, 2)                                     # x < 0.5
    sel.nsle(model)
    v = sel.positions(model, "vertex")
    assert np.array_equal(sel.selection_mask(model, "vertex"), v[:, 0] <= 0.5 + 1e-12)
    sel.esln(model)                                                    # all vertices: the same elements
    assert np.array_equal(sel.selection_mask(model), model.materials == 2)
    sel.esln(model, all_vertices=False)                                # any vertex: + the column at 0.5 < x < 0.75
    assert _total(model) == 12
    sel.select_where(model, lambda x: x[:, 1] < 1e-9, location="vertex")
    sel.bsln(model)                                                    # the edges at y = 0
    assert np.array_equal(sel.selection_mask(model, "boundary"), model.mesh.GetBdrAttributeArray() == 1)
    sel.select_attribute(model, 4, location="boundary")                # x = 0
    sel.nslb(model)
    assert np.array_equal(sel.selection_mask(model, "vertex"), np.abs(v[:, 0]) < 1e-12)


def test_errors():
    model = _model(2, n=2)
    with pytest.raises(ValueError, match="mode"):
        sel.select_attribute(model, 1, mode="x")
    with pytest.raises(ValueError, match="shape"):
        sel.select_mask(model, np.ones(3, dtype=bool))
    with pytest.raises(ValueError, match="range"):
        sel.select_attribute(model, (1, 2, 3))
    with pytest.raises(ValueError, match="axis"):
        sel.select_position(model, 3, (0.0, 1.0))
    with pytest.raises(ValueError, match="no attributes"):
        sel.select_attribute(model, 1, location="vertex")
    with pytest.raises(ValueError, match="unknown location"):
        sel.select_all(model, "edge")


# ---- attributes and sets ---------------------------------------------------------------------------------------------

def test_set_attribute():
    model = _model(2)
    sel.select_attribute(model, 2)
    sel.select_position(model, 1, (0.0, 0.5), mode="r")                # 4 elements
    sel.set_attribute(model, 3)
    assert np.count_nonzero(model.materials == 3) == 4
    assert np.array_equal(sel.selected(model), np.flatnonzero(model.materials == 3))   # selection kept
    sel.select_attribute(model, 3)
    sel.set_attribute(model, np.arange(4) + 10)                        # one per selected element
    assert np.array_equal(model.materials[sel.selected(model)], np.arange(4) + 10)
    assert np.array_equal(np.unique(np.asarray(model.mesh.GetAttributeArray())), [1, 2, 10, 11, 12, 13])
    with pytest.raises(ValueError, match="one per selected"):
        sel.set_attribute(model, [1, 2])
    with pytest.raises(ValueError, match="integers"):
        sel.set_attribute(model, 1.5)
    with pytest.raises(ModelError):
        sel.set_attribute(model, 0)
    sel.select_position(model, 0, (-1e-9, 1e-9), location="boundary")  # the edges at x = 0
    sel.set_attribute(model, 9, location="boundary")
    assert np.array_equal(np.unique(np.asarray(model.mesh.GetBdrAttributeArray())), [1, 2, 3, 9])
    assert model.mesh.bdr_attributes.ToList() == [1, 2, 3, 9]
    with pytest.raises(ModelError):
        sel.set_attribute(model, 0, location="boundary")


def test_attribute_sets():
    model = _model(2)
    sel.select_attribute(model, 2)
    sel.set_attribute_set(model, "left")                               # from the selection: attribute 2
    sel.set_attribute_set(model, "all", [2, 1, 2])
    assert {k: v.tolist() for k, v in sel.attribute_sets(model).items()} == {"all": [1, 2], "left": [2]}
    sel.select_attribute_set(model, "all")
    assert _total(model) == 16
    sel.select_attribute_set(model, "left", mode="u")
    assert np.array_equal(sel.selection_mask(model), model.materials == 1)
    sel.select_position(model, 1, (0.0, 0.5))                          # part of attributes 1 and 2
    with pytest.raises(ValueError, match="part of"):
        sel.set_attribute_set(model, "bottom")
    sel.unselect_all(model)
    with pytest.raises(ValueError, match="no elem entity"):
        sel.set_attribute_set(model, "none")
    sel.delete_attribute_set(model, "all")
    assert list(sel.attribute_sets(model)) == ["left"]
    with pytest.raises(ModelError, match="no elem attribute set"):
        sel.select_attribute_set(model, "all")
    with pytest.raises(ModelError):
        sel.delete_attribute_set(model, "all")
    sel.select_attribute(model, [2, 4], location="boundary")
    sel.set_attribute_set(model, "sides", location="boundary")
    assert sel.attribute_sets(model, "boundary")["sides"].tolist() == [2, 4]
    sel.select_attribute_set(model, "sides", location="boundary")
    assert _total(model, "boundary") == 8


# ---- generated boundary elements -------------------------------------------------------------------------------------

@pytest.mark.parametrize("dim, element, around, interface", [
    (2, mfem.Element.QUADRILATERAL, 12, 4),       # the left half of 4 x 4 squares: 8 exterior + 4 interface edges
    (2, mfem.Element.TRIANGLE, 12, 4),
    (3, mfem.Element.HEXAHEDRON, 64, 16),         # of 4 x 4 x 4 cubes: 48 exterior + 16 interface faces
    (3, mfem.Element.TETRAHEDRON, 128, 32),       # (each square face cut in 2 triangles)
])
def test_generate_boundary(dim, element, around, interface):
    model = _model(dim, element=element)
    mesh = model.mesh
    nbe = mesh.GetNBE()
    left = model.materials == 2
    sel.select_attribute(model, 2)
    sel.generate_boundary(model, 10)                                   # around the left half
    assert mesh.GetNBE() == nbe + interface
    boundary = sel.selected(model, "boundary")
    assert len(boundary) == around
    assert np.array_equal(np.flatnonzero(mesh.GetBdrAttributeArray() == 10), boundary)
    assert _outward(model, boundary, left).all()
    xb = sel.positions(model, "boundary")
    assert np.abs(xb[nbe:, 0] - 0.5).max() < 1e-13                     # the new ones: on the interface x = 0.5
    sel.generate_boundary(model, 11, other="interior")                 # again: relabelled, nothing added
    assert mesh.GetNBE() == nbe + interface and _total(model, "boundary") == interface
    sel.generate_boundary(model, 12, other=1)                          # the other side's attribute: the same faces
    assert _total(model, "boundary") == interface
    sel.generate_boundary(model, 13, other="exterior")
    assert _total(model, "boundary") == around - interface
    sel.select_attribute(model, 1)                                     # from the right: reoriented
    sel.generate_boundary(model, 14, other="interior")
    assert mesh.GetNBE() == nbe + interface
    assert _outward(model, sel.selected(model, "boundary"), ~left).all()
    # the right half's outer boundary
    sel.generate_boundary(model, 15, other="exterior")
    assert _total(model, "boundary") == around - interface
    assert sorted(mesh.bdr_attributes.ToList()) == [13, 14, 15]


def test_generate_boundary_on_a_curved_mesh():
    model = _model(2)
    _square_nodes(model.mesh)
    before = sel.positions(model).copy()
    sel.select_attribute(model, 2)
    sel.generate_boundary(model, 10, other="interior")                 # the interface x = 0.5 -> 0.25
    assert np.abs(sel.positions(model) - before).max() == 0.0
    sel.select_attribute(model, 10, location="boundary")
    xb = sel.positions(model, "boundary")[sel.selected(model, "boundary")]
    assert np.abs(xb[:, 0] - 0.25).max() < 1e-13
    assert _outward(model, sel.selected(model, "boundary"), model.materials == 2).all()


def _bdr_vertices(mesh, boundary):
    """The vertex lists (in order) of some boundary elements."""
    return [tuple(mesh.GetBdrElementVertices(int(be))) for be in boundary]


@pytest.mark.parametrize("dim, element, interface, exterior", [
    (2, mfem.Element.QUADRILATERAL, 4, 4),
    (2, mfem.Element.TRIANGLE, 4, 4),
    (3, mfem.Element.HEXAHEDRON, 16, 16),
    (3, mfem.Element.TETRAHEDRON, 32, 32),
])
def test_generate_boundary_on_vertices(dim, element, interface, exterior):
    """The faces on the selected vertices of the interface x = 0.5, outward from material 2: the same boundary
    elements, vertex order included, as those generated around material 2; on the exterior x = 0 relabelled; the
    faces of the plane x = 0.75 (material 1 on both sides) and a thick selection refused."""
    by_vertices, by_elements = _model(dim, element=element), _model(dim, element=element)
    sel.select_position(by_vertices, 0, (0.5 - 1e-9, 0.5 + 1e-9), location="vertex")
    sel.generate_boundary(by_vertices, 10, location="vertex", outward_from=2)
    sel.select_attribute(by_elements, 2)
    sel.generate_boundary(by_elements, 10, other="interior")
    for model in (by_vertices, by_elements):
        assert _total(model, "boundary") == interface
    a, b = (sel.selected(m, "boundary") for m in (by_vertices, by_elements))
    assert np.array_equal(a, b)
    assert _bdr_vertices(by_vertices.mesh, a) == _bdr_vertices(by_elements.mesh, b)
    assert _outward(by_vertices, a, by_vertices.materials == 2).all()
    model = by_vertices
    nbe = model.mesh.GetNBE()
    sel.select_position(model, 0, (-1e-9, 1e-9), location="vertex")        # the exterior x = 0 (material 2)
    sel.generate_boundary(model, 11, location="vertex", outward_from=2)
    assert model.mesh.GetNBE() == nbe and _total(model, "boundary") == exterior
    assert _outward(model, sel.selected(model, "boundary"), model.materials == 2).all()
    sel.select_position(model, 0, (0.75 - 1e-9, 0.75 + 1e-9), location="vertex")
    with pytest.raises(ModelError, match="not on the surface"):
        sel.generate_boundary(model, 12, location="vertex", outward_from=2)
    sel.select_position(model, 0, (0.25 - 1e-9, 0.5 + 1e-9), location="vertex")   # thick: faces inside material 2
    with pytest.raises(ModelError, match="not on the surface"):
        sel.generate_boundary(model, 12, location="vertex", outward_from=2)
    sel.select_position(model, 0, (0.1, 0.2), location="vertex")                    # no vertex there
    with pytest.raises(ModelError, match="no face"):
        sel.generate_boundary(model, 12, location="vertex", outward_from=2)
    with pytest.raises(ValueError, match="outward_from"):
        sel.generate_boundary(model, 12, location="vertex")
    with pytest.raises(ValueError, match="outward_from"):
        sel.generate_boundary(model, 12, outward_from=2)


def test_generate_boundary_errors():
    model = _model(2, n=2)
    sel.select_all(model)
    with pytest.raises(ModelError, match=">= 1"):
        sel.generate_boundary(model, 0)
    with pytest.raises(ValueError, match="other"):
        sel.generate_boundary(model, 1, other="outside")


# ---- the files and the loaded (distributed) model --------------------------------------------------------------------

def test_files_and_loaded_model(tmp_path):
    """The attributes, generated boundary elements and sets saved with the model, then distributed: the boundary
    elements of the interface once over the ranks, MFEM's essential DOFs of the interface set (H1 order 3)."""
    pytest.importorskip("numba")
    model = _model(2)
    sel.select_attribute(model, 2)
    sel.set_attribute_set(model, "left")
    sel.generate_boundary(model, 7, other="interior")
    sel.set_attribute_set(model, "interface", location="boundary")
    stem = f"{_shared_directory(tmp_path)}/m"
    model.write(stem)
    model = Model.read(stem)
    assert sel.attribute_sets(model)["left"].tolist() == [2]
    assert sel.attribute_sets(model, "boundary")["interface"].tolist() == [7]
    assert model.mesh.GetNBE() == 20
    sel.select_attribute_set(model, "interface", location="boundary")
    assert _total(model, "boundary") == 4
    model._load(AV(dim=2), 1, 1.0)                                             # distributed
    mesh = model.mesh
    assert model.comm.allreduce(mesh.GetNBE()) == 20
    sel.select_attribute_set(model, "interface", location="boundary")
    assert _total(model, "boundary") == 4
    fec = mfem.H1_FECollection(3, 2)
    fes = mfem.ParFiniteElementSpace(mesh, fec)
    marker = mesh.bdr_attribute_sets.GetAttributeSetMarker("interface")
    ess = mfem.intArray()
    fes.GetEssentialTrueDofs(marker, ess)
    assert model.comm.allreduce(ess.Size()) == 13                      # 5 vertices + 4 edges x 2 at order 3
    sel.select_attribute_set(model, "left")
    sel.nsle(model)                                                    # shared vertices consistent over the ranks
    v = sel.positions(model, "vertex")
    assert np.array_equal(sel.selection_mask(model, "vertex"), v[:, 0] <= 0.5 + 1e-12)
    sel.esln(model)
    assert np.array_equal(sel.selection_mask(model), model.materials == 2)
    with pytest.raises(ModelError):
        sel.set_attribute(model, 3)
    with pytest.raises(ModelError):
        sel.generate_boundary(model, 8)
    with pytest.raises(ModelError):
        sel.set_attribute_set(model, "x", [1])


def test_new_mesh_new_selection():
    pytest.importorskip("numba")
    model = _model(2)
    sel.select_all(model)
    model._load(AV(dim=2), 1, 1.0)                                             # distributed: a new mesh
    assert _total(model) == 0
