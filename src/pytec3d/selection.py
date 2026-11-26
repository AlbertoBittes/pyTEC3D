"""Selections of the mesh entities of a model, in the style of the APDL selection commands, on the MFEM mesh.

Levels 0 and 1 of the analysis setup (docs/design_pymfem_api.md, "Analysis setup on attributes"). A selection is a
transient mask per location over the local entities of each rank, kept on the model (working state, not saved):

* ``"elem"``: the elements - an attribute each, the material (one to one);
* ``"boundary"``: the boundary elements (faces in 3D, edges in 2D; on the exterior or on interior faces) - a boundary
  attribute each;
* ``"vertex"``: the vertices (the corners of the elements; for geometric logic only: they hold no condition).

Its persistent results, saved with the mesh (MFEM mesh v1.3), are the **attributes** (``set_attribute``), the
**boundary elements** generated around a selection of elements (``generate_boundary``) and the named **attribute
sets** and boundary attribute sets (``set_attribute_set``). Nothing here refers to DOFs.

Every selecting function takes a ``mode``: ``"s"`` replace the selection, ``"a"`` add to it, ``"r"`` reselect within
it, ``"u"`` remove from it. Values select by one value, an inclusive range ``(low, high)``, or a list / set / 1D array
of values. A typical sequence (a coil, its surface, the box)::

    from pytec3d import selection as sel

    model = Model.read("coil")
    sel.select_attribute(model, 2)                          # the elements of material 2
    sel.select_position(model, 2, (0.0, 0.1), mode="r")     # those with a centroid at 0 <= z <= 0.1
    sel.set_attribute(model, 5)                             # their material becomes 5
    sel.set_attribute_set(model, "coil")                    # a named set: attribute 5
    sel.generate_boundary(model, 10)                        # boundary elements around the coil, attribute 10
    sel.set_attribute_set(model, "coil_surface", location="boundary")
    sel.select_all(model, "elem")
    sel.generate_boundary(model, 1, other="exterior")       # the outer boundary of the mesh, attribute 1
    sel.select_position(model, 2, (-1e-9, 1e-9), mode="r", location="boundary")   # its part at z = 0
    sel.set_attribute(model, 2, location="boundary")
    model.write("coil")

Positions are the **centroids** of the elements and boundary elements (the averages of their points, exact on curved
and distorted ones) and the positions of the vertices (on a periodic mesh: those of the vertices kept by the
periodicity). The vertices link the locations: ``nsle`` / ``nslb`` select the vertices of the selected elements /
boundary elements, ``esln`` / ``bsln`` the elements / boundary elements whose vertices are all (or any) selected.

The attributes, the boundary elements, the sets and the element frames (``set_coordinate_system``: the coordinate system
of the selected elements' material properties and loads; analysis data, not saved) are set on the serial model, before
it is loaded; the selections
work on loaded (distributed) models too: each rank selects among its own entities, the functions are collective
(every rank calls them; the vertices shared by ranks are kept consistent). The functions take the model or its solver.

On the loaded model (level 2): ``set_boundary_condition`` fixes a field on **boundary attributes** - a boundary
attribute set by name, or attribute numbers - by MFEM's essential DOFs and boundary projections (not on the
selection: a condition holds on whole attributes); ``set_boundary_flux`` imposes a natural flux of the formulation
there (``J_in``: a current density entering a conductor, or a total current; ``B_in``; ``K_s``); ``set_point_load``
puts a load on DOFs - at the selected vertices of an H1 field (``AMPS`` into V), at an instance of scalar DOFs
(``CURR`` of a coil, ``material=``) - and ``set_dof_value`` fixes a scalar DOF at an instance (a coil's ``VOLT``);
``set_load`` sets an element load (Js) on the selected elements. Boundary elements can be generated on selected
vertices too (``generate_boundary(..., location="vertex", outward_from=...)``: the faces of a surface whose vertices
were picked)::

    solver.load_model(model)
    sel.set_boundary_condition(model, "A", 0.0, boundary="box")
    sel.set_boundary_condition(model, "PHI", lambda x: -h0 * x[:, 2], boundary=[1, 2])
    sel.set_boundary_flux(model, "J_in", 1e3, boundary="electrode", total=True)    # 1 kA entering
    sel.set_point_load(model, "CURR", 2e3, material=5)                              # coil 5: 2 kA
    sel.set_dof_value(model, "VOLT", 10.0, material=6)                              # coil 6: 10 V
    sel.select_attribute_set(model, "coil")
    sel.set_load(model, "Js", [0.0, 0.0, 1e6])
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar

import numpy as np

from ._logging import Log
from ._mfem import mfem
from ._spaces import CSR
from .errors import ModelError
from .model import Model

#: The log of the selections.
LOGGER = Log.get("pytec3d.selection")


class Selection:
    """The current selection of the local entities of a model (elements, boundary elements, vertices), and the
    positions and connectivities it selects by (computed on first use, once per mesh)."""

    #: The selection modes: replace, add, reselect, unselect.
    MODES: ClassVar[tuple[str, ...]] = ("s", "a", "r", "u")
    #: The locations: the elements, the boundary elements, the vertices.
    LOCATIONS: ClassVar[tuple[str, ...]] = ("elem", "boundary", "vertex")
    #: The locations with attributes.
    ATTRIBUTED: ClassVar[tuple[str, ...]] = ("elem", "boundary")
    #: The values of ``other`` of :func:`generate_boundary` that are not attributes.
    SIDES: ClassVar[tuple[str, ...]] = ("exterior", "interior")

    def __init__(self, model: Model) -> None:
        """Create the selection of a model's mesh, nothing selected.

        Args:
            model: The model.
        """
        #: The model.
        self.model = model
        #: The mesh the selection belongs to (a new mesh - distributed, periodic - starts a new selection).
        self.mesh = model.mesh
        #: The selected local entities, by location.
        self.masks = {location: np.zeros(self.count(location), dtype=bool) for location in self.LOCATIONS}
        #: The positions by location: centroids (elements, boundary elements), positions (vertices).
        self._positions: dict[str, np.ndarray] = {}
        #: The vertices of each element / boundary element, by location.
        self._vertices: dict[str, CSR] = {}
        #: The MFEM objects of the shared-vertex reduction of a distributed mesh (H1 order 1: one DOF per vertex),
        #: created once (collective) and kept alive.
        self._vertex_space: tuple[Any, Any] | None = None

    @classmethod
    def of(cls, obj: Any) -> Selection:
        """The selection of a model (or of the model of a solver), created on first use or after the mesh changed.

        Args:
            obj: A Model or a Solver.

        Returns:
            The selection kept on the model.
        """
        model = obj if isinstance(obj, Model) else obj.model
        current = model._selection
        if current is None or current.mesh is not model.mesh:
            current = model._selection = cls(model)
        return current

    def count(self, location: str) -> int:
        """The number of local entities of a location.

        Raises:
            ValueError: If the location is unknown.
        """
        self.check(location)
        return {"elem": self.mesh.GetNE, "boundary": self.mesh.GetNBE, "vertex": self.mesh.GetNV}[location]()

    @classmethod
    def check(cls, location: str, attributed: bool = False) -> str:
        """A location, checked.

        Args:
            location: The location.
            attributed: Require a location with attributes ("elem", "boundary").

        Returns:
            The location.

        Raises:
            ValueError: If the location is unknown (or has no attributes).
        """
        allowed = cls.ATTRIBUTED if attributed else cls.LOCATIONS
        if location not in allowed:
            raise ValueError(f"unknown location {location!r}: use one of {allowed}" if location not in cls.LOCATIONS
                             else f"the {location} entities have no attributes: use one of {allowed}")
        return location

    def apply(self, mask: Any, mode: str = "s", location: str = "elem") -> None:
        """Combine a mask with the selection of a location.

        Args:
            mask: One boolean per local entity.
            mode: "s" replace, "a" add, "r" reselect within, "u" remove.
            location: The location.

        Raises:
            ValueError: If the mode or the location is unknown, or the mask has the wrong shape.
        """
        if mode not in self.MODES:
            raise ValueError(f"unknown selection mode {mode!r}: use one of {self.MODES}")
        current = self.masks[self.check(location)]
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != current.shape:
            raise ValueError(f"the selection mask has shape {mask.shape}, expected {current.shape} (one boolean per "
                             f"local {location} entity)")
        if mode == "s":
            current[:] = mask
        elif mode == "a":
            current |= mask
        elif mode == "r":
            current &= mask
        else:
            current &= ~mask
        LOGGER.debug("selection %s (%s): %d of %d local entities (rank 0).", location, mode, int(current.sum()),
                     current.size)

    @staticmethod
    def matches(values: np.ndarray, value: Any) -> np.ndarray:
        """The values matching one value, an inclusive range (a tuple (low, high)) or a set of values.

        Args:
            values: The values, one per entity.
            value: One value; a tuple (low, high); a list, set or 1D array of values.

        Returns:
            One boolean per value.

        Raises:
            ValueError: If a tuple is not a pair.
        """
        if isinstance(value, tuple):
            if len(value) != 2:
                raise ValueError(f"a range is a tuple (low, high), not {value!r}")
            return (values >= value[0]) & (values <= value[1])
        if isinstance(value, (list, set, frozenset, np.ndarray)):
            return np.isin(values, np.fromiter(value, dtype=float) if isinstance(value, (set, frozenset))
                           else np.asarray(value))
        return values == value

    def attributes(self, location: str) -> np.ndarray:
        """The attribute of each local entity: the materials of the elements, the boundary attributes.

        Raises:
            ValueError: If the location has no attributes.
        """
        if self.check(location, attributed=True) == "elem":
            return self.model.materials
        if self.mesh.GetNBE() == 0:
            return np.zeros(0, dtype=np.int64)
        return np.asarray(self.mesh.GetBdrAttributeArray(), dtype=np.int64).reshape(-1)

    def positions(self, location: str) -> np.ndarray:
        """The positions of the local entities, shape (entities, space dimension) (computed once).

        Elements: their centroids (:meth:`centroids`, vectorized); boundary elements: their centroids
        (:meth:`_boundary_centroids`, one transformation per boundary element); vertices: the vertex DOFs of
        continuous mesh nodes (curved meshes), else the vertex coordinates (also on periodic meshes, whose nodes are
        discontinuous).

        Raises:
            ValueError: If the location is unknown.
        """
        self.check(location)
        if location not in self._positions:
            if location == "elem":
                self._positions[location] = self.centroids(self.mesh)
            elif location == "boundary":
                self._positions[location] = self._boundary_centroids()
            else:
                self._positions[location] = self._vertex_positions()
        return self._positions[location]

    def vertices(self, location: str) -> CSR:
        """The vertices of each local element ("elem") or boundary element ("boundary") (computed once).

        Raises:
            ValueError: If the location has no attributes.
        """
        self.check(location, attributed=True)
        if location not in self._vertices:
            if location == "elem":
                rows = CSR.of_table(self.mesh.GetVertexToElementTable())   # vertex -> elements, transposed
                self._vertices[location] = CSR.of_pairs(rows.indices, rows.rows, self.mesh.GetNE())
            else:
                self._vertices[location] = self._boundary_vertices()
        return self._vertices[location]

    def any_rank(self, vertices: np.ndarray) -> np.ndarray:
        """A vertex mask made consistent over the ranks: a vertex shared by ranks is selected on all of them if it is
        on one. Collective on a distributed model (identity on a serial one).

        Args:
            vertices: One boolean per local vertex.

        Returns:
            The consistent mask.
        """
        if not self.model.distributed:
            return vertices
        if self._vertex_space is None:   # (once per mesh, on every rank: its construction is collective)
            fec = mfem.H1_FECollection(1, self.mesh.Dimension())
            self._vertex_space = (fec, mfem.ParFiniteElementSpace(self.mesh, fec))
        fes = self._vertex_space[1]
        P = fes.GetProlongationMatrix()
        x = mfem.Vector(np.ascontiguousarray(vertices, dtype=float))
        t = mfem.Vector(fes.GetTrueVSize())
        P.MultTranspose(x, t)            # the sums on the owners
        P.Mult(t, x)                     # back on every rank sharing a vertex
        return np.asarray(x.GetDataArray()) > 0.5

    def boundary_changed(self) -> None:
        """Forget the boundary positions and vertices after the boundary elements changed (generated, relabelled);
        the boundary selection keeps its entities, the new ones unselected."""
        old = self.masks["boundary"]
        self.masks["boundary"] = np.zeros(self.mesh.GetNBE(), dtype=bool)
        self.masks["boundary"][: old.size] = old
        self._positions.pop("boundary", None)
        self._vertices.pop("boundary", None)

    def vertices_of(self, location: str, mode: str) -> None:
        """Select the vertices of the selected entities of a location ("elem", "boundary"). Collective.

        Args:
            location: The location.
            mode: The selection mode.
        """
        vertices = np.zeros(self.count("vertex"), dtype=bool)
        vertices[self.vertices(location).entries(self.masks[location])] = True
        self.apply(self.any_rank(vertices), mode, "vertex")

    def of_vertices(self, location: str, all_vertices: bool, mode: str) -> None:
        """Select the entities of a location ("elem", "boundary") by their selected vertices.

        Args:
            location: The location.
            all_vertices: All their vertices selected; False: any.
            mode: The selection mode.
        """
        rows = self.vertices(location)
        vertices = self.masks["vertex"]
        self.apply(rows.all(vertices) if all_vertices else rows.any(vertices), mode, location)

    @staticmethod
    def centroids(mesh: Any) -> np.ndarray:
        """The centroids of the elements of a mesh, shape (elements, space dimension).

        The integrals of the coordinates over the volumes, by MFEM's linear forms on the order-0 L2 space (one value
        per element): a rule per element geometry, of an order exact for the coordinate times the Jacobian
        determinant of the mesh's order. The coordinates are the mesh nodes (curved or periodic meshes), else the
        vertices as an order-1 H1 field. Local only (serial spaces on the local mesh: no communication).

        Args:
            mesh: A Mesh (a ParMesh: its local elements).

        Returns:
            The centroids.
        """
        dim, sdim, ne = mesh.Dimension(), mesh.SpaceDimension(), mesh.GetNE()
        if ne == 0:
            return np.zeros((0, sdim))
        nodes = mesh.GetNodes()
        keep: list[Any] = []   # the MFEM objects the forms point to, alive until they are assembled
        if nodes is None:      # the vertices, as an order-1 H1 vector field (its DOFs are the vertices)
            fec = mfem.H1_FECollection(1, dim)
            vfes = mfem.FiniteElementSpace(mesh, fec, sdim, mfem.Ordering.byVDIM)
            nodes = mfem.GridFunction(vfes)
            vertices = np.asarray(mesh.GetVertexArray(), dtype=float).reshape(mesh.GetNV(), -1)[:, :sdim]
            nodes.Assign(np.ascontiguousarray(vertices).reshape(-1))
            keep += [fec, vfes]
            mesh_order = 1
        else:
            mesh_order = max(int(nodes.FESpace().GetMaxElementOrder()), 1)
        # x det(J): degree mesh_order (x) + dim mesh_order - 1 (det J, per direction of a tensor element) at most
        order = mesh_order * (dim + 1) - 1
        l2 = mfem.L2_FECollection(0, dim)
        fes = mfem.FiniteElementSpace(mesh, l2)   # one DOF per element, in the element order
        keep += [nodes, l2, fes]
        integrals = []
        for k in range(sdim + 1):   # the coordinates (components 1-based), then 1 (the volume)
            coeff = mfem.ConstantCoefficient(1.0) if k == sdim else mfem.GridFunctionCoefficient(nodes, k + 1)
            form = mfem.LinearForm(fes)
            form.AddDomainIntegrator(mfem.DomainLFIntegrator(coeff, 0, order))   # rule order 0 * 0 + order
            form.Assemble()
            integrals.append(np.array(form.GetDataArray(), copy=True))
            keep += [coeff, form]
        return np.stack(integrals[:sdim], axis=1) / integrals[sdim][:, None]

    def _boundary_centroids(self) -> np.ndarray:
        """The centroids of the local boundary elements, shape (boundary elements, space dimension).

        The integrals of the coordinates over the boundary elements by their transformations (MFEM's, on the curved
        geometry too), a rule per geometry exact as in :meth:`centroids`. One transformation per boundary element: a
        loop over the surface only (a boundary SubMesh would be vectorized, but MFEM refuses a non-manifold one - an
        interior boundary meeting the exterior - and face quadrature spaces span every interior face).
        """
        mesh = self.mesh
        nbe, sdim = mesh.GetNBE(), mesh.SpaceDimension()
        out = np.zeros((nbe, sdim))
        if nbe == 0:
            return out
        nodes = mesh.GetNodes()
        mesh_order = max(int(nodes.FESpace().GetMaxElementOrder()), 1) if nodes is not None else 1
        order = mesh_order * mesh.Dimension() - 1   # (as for the elements, on (dim - 1)-dimensional ones)
        rules: dict[int, list[Any]] = {}
        for be in range(nbe):
            geometry = mesh.GetBdrElementGeometry(be)
            if geometry not in rules:
                ir = mfem.IntRules.Get(geometry, max(order, 1))
                rules[geometry] = [ir.IntPoint(k) for k in range(ir.GetNPoints())]
            T = mesh.GetBdrElementTransformation(be)   # (a temporary: kept by this reference while used)
            moment, size = np.zeros(sdim), 0.0
            for ip in rules[geometry]:
                T.SetIntPoint(ip)
                w = ip.weight * T.Weight()
                moment += w * np.asarray(T.Transform(ip))
                size += w
            out[be] = moment / size
        return out

    def _boundary_vertices(self) -> CSR:
        """The vertices of each local boundary element: those of its face (2D: an edge's; 3D: the edges' of the
        face), by MFEM's tables, vectorized."""
        mesh = self.mesh
        nbe = mesh.GetNBE()
        if nbe == 0:
            return CSR(np.zeros(1, dtype=np.int64), np.zeros(0, dtype=np.int64))
        face_bdr = np.asarray(mesh.GetFaceToBdrElMap().ToList(), dtype=np.int64)
        faces = np.flatnonzero(face_bdr >= 0)
        bdr_face = np.full(nbe, -1, dtype=np.int64)
        bdr_face[face_bdr[faces]] = faces
        bdr = np.flatnonzero(bdr_face >= 0)
        of_faces = self.face_vertices(bdr_face[bdr])
        return CSR.of_pairs(bdr[of_faces.rows], of_faces.indices, nbe)

    def face_vertices(self, faces: np.ndarray) -> CSR:
        """The vertices of some faces (2D: the edges' two; 3D: those of the face's edges), by MFEM's tables,
        vectorized.

        Args:
            faces: The face indices.

        Returns:
            One row per given face, its vertices increasing.
        """
        mesh = self.mesh
        faces = np.asarray(faces, dtype=np.int64)
        edges = CSR.of_table(mesh.GetEdgeVertexTable()).indices.reshape(-1, 2)   # two vertices per edge
        rows = np.arange(len(faces))
        if mesh.Dimension() == 2:   # the faces are the edges
            return CSR.of_pairs(np.repeat(rows, 2), np.sort(edges[faces], axis=1).reshape(-1), len(faces))
        face_edges = CSR.of_table(mesh.GetFaceEdgeTable())   # the vertices of the edges of the face, each once
        n = face_edges.sizes[faces]
        ends = edges[face_edges.indices[CSR.ranges(face_edges.indptr[faces], n)]]
        keys = np.unique(np.repeat(np.repeat(rows, n), 2) * mesh.GetNV() + ends.reshape(-1))
        return CSR.of_pairs(keys // mesh.GetNV(), keys % mesh.GetNV(), len(faces))

    def _vertex_positions(self) -> np.ndarray:
        """The positions of the local vertices (see :meth:`positions`)."""
        mesh = self.mesh
        nv, sdim = mesh.GetNV(), mesh.SpaceDimension()
        nodes = mesh.GetNodes()
        if nodes is not None and nodes.FESpace().FEColl().Name().startswith("H1"):
            fes = nodes.FESpace()   # continuous nodes: the first nv DOFs are the vertices'
            data = np.asarray(nodes.GetDataArray())
            n = fes.GetNDofs()
            if fes.GetOrdering() == mfem.Ordering.byNODES:
                return data.reshape(sdim, n)[:, :nv].T.copy()
            return data.reshape(n, sdim)[:nv].copy()
        if nv == 0:
            return np.zeros((0, sdim))
        return np.asarray(mesh.GetVertexArray(), dtype=float).reshape(nv, -1)[:, :sdim].copy()


class BoundaryGenerator:
    """The generation of boundary elements on the faces around a selection of elements (:func:`generate_boundary`):
    MFEM's boundary elements added on the faces that have none (exterior or interior faces), relabelled on those that
    have one; oriented outward from the selection. On the serial, conforming mesh of an unloaded model."""

    def __init__(self, selection: Selection) -> None:
        """Prepare the generation on the faces of a selection's mesh.

        Args:
            selection: The selection (its elements).

        Raises:
            ModelError: If the model is loaded (distributed), or its mesh is non-conforming.
        """
        model = selection.model
        model._unloaded("the boundary elements")
        if model.distributed or selection.mesh.Nonconforming():
            raise ModelError("boundary elements are generated on the serial, conforming mesh of the unloaded model")
        #: The selection.
        self.selection = selection
        #: The mesh.
        self.mesh = selection.mesh
        faces = CSR.of_table(self.mesh.GetFaceToElementTable())   # per face: Elem1, then Elem2 if any
        first = faces.indptr[:-1]
        #: The first element of each face (MFEM's Elem1: the face vertices are ordered outward from it).
        self.elem1 = faces.indices[first]
        #: The second element of each face (-1 on the exterior).
        self.elem2 = np.where(faces.sizes == 2, faces.indices[np.minimum(first + 1, len(faces.indices) - 1)], -1)

    def faces(self, other: Any = None) -> tuple[np.ndarray, np.ndarray]:
        """The faces of exactly one selected element, filtered by the other side.

        Args:
            other: None (all), "exterior" (the faces on the exterior of the mesh), "interior" (those with an
                unselected neighbour), or attribute values (see :func:`select_attribute`) of the unselected neighbour.

        Returns:
            The faces, and for each whether its selected element is its Elem2 (its vertices to be reversed).
        """
        selected = self.selection.masks["elem"]
        exterior = self.elem2 < 0
        s1 = selected[self.elem1]
        s2 = np.where(exterior, False, selected[np.maximum(self.elem2, 0)])
        around = s1 ^ s2
        if isinstance(other, str):
            if other not in Selection.SIDES:
                raise ValueError(f"other is None, {Selection.SIDES} or attribute values, not {other!r}")
            around &= exterior if other == "exterior" else ~exterior
        elif other is not None:
            neighbour = np.where(s1, self.elem2, self.elem1)
            materials = self.selection.model.materials
            around &= ~exterior & Selection.matches(materials[np.maximum(neighbour, 0)], other)
        faces = np.flatnonzero(around)
        return faces, ~s1[faces]

    def generate(self, attribute: int, other: Any = None) -> np.ndarray:
        """Generate (or relabel) the boundary elements on the faces around the selected elements.

        A face's vertices are ordered outward from its Elem1 (MFEM): reversed when the selected element is its Elem2.
        A face with a boundary element keeps it, relabelled (on an interior face also reoriented); the others get a
        new one (AddBdrSegment / Triangle / Quad, one call each), then MFEM's topology is refreshed
        (FinalizeTopology: the faces, edges and their numbering are those of the elements, unchanged; the mesh
        nodes stay valid).

        Args:
            attribute: The boundary attribute (an integer >= 1).
            other: The faces kept (see :meth:`faces`).

        Returns:
            The boundary elements on those faces, increasing.
        """
        faces, flip = self.faces(other)
        return self.generate_on(attribute, faces, flip)

    def faces_on_vertices(self, outward_from: Any) -> tuple[np.ndarray, np.ndarray]:
        """The faces whose vertices are all selected, oriented outward from the elements of some attributes.

        Each must lie on the surface of those elements: exactly one of its elements (one on the exterior) has one
        of the attributes - checked.

        Args:
            outward_from: Attribute values (see :func:`select_attribute`) of the elements the faces point away from.

        Returns:
            The faces, and for each whether that element is its Elem2 (its vertices to be reversed).

        Raises:
            ModelError: If no face has all its vertices selected, or a face is not on the surface of those elements.
        """
        selection, mesh = self.selection, self.mesh
        vertices = selection.face_vertices(np.arange(mesh.GetNumFaces()))
        faces = np.flatnonzero(vertices.all(selection.masks["vertex"]))
        if not faces.size:
            raise ModelError("no face has all its vertices selected (location='vertex')")
        materials = selection.model.materials
        side1 = Selection.matches(materials[self.elem1[faces]], outward_from)
        e2 = self.elem2[faces]
        side2 = (e2 >= 0) & Selection.matches(materials[np.maximum(e2, 0)], outward_from)
        bad = faces[side1 == side2]
        if bad.size:
            positions = selection.positions("vertex")
            first = selection.face_vertices(bad[:1]).indices
            raise ModelError(f"{bad.size} of the {faces.size} faces on the selected vertices are not on the surface of "
                             f"the elements of attributes {outward_from!r} (none or both of their elements are): e.g. "
                             f"the face at {np.round(positions[first].mean(axis=0), 6).tolist()}")
        return faces, side2

    def generate_on(self, attribute: int, faces: np.ndarray, flip: np.ndarray) -> np.ndarray:
        """Generate (or relabel) the boundary elements on some faces (see :meth:`generate`).

        Args:
            attribute: The boundary attribute.
            faces: The faces.
            flip: For each, whether its vertices are reversed (the side it points away from is its Elem2).

        Returns:
            The boundary elements on those faces, increasing.
        """
        mesh = self.mesh
        face_bdr = np.asarray(mesh.GetFaceToBdrElMap().ToList(), dtype=np.int64) if len(faces) else faces
        existing = face_bdr[faces] if len(faces) else faces
        n0 = mesh.GetNBE()
        added = 0
        for f, reverse, be in zip(faces.tolist(), flip.tolist(), existing.tolist()):
            if be >= 0:
                mesh.SetBdrAttribute(be, attribute)
                if self.elem2[f] >= 0:   # an interior face: outward from the selection (exterior: MFEM's, outward)
                    v = list(mesh.GetFaceVertices(f))
                    mesh.GetBdrElement(be).SetVertices(mfem.intArray(v[::-1] if reverse else v))
                continue
            v = [int(i) for i in mesh.GetFaceVertices(f)]
            if reverse:
                v = v[::-1]
            if len(v) == 2:
                mesh.AddBdrSegment(v[0], v[1], attribute)
            elif len(v) == 3:
                mesh.AddBdrTriangle(v[0], v[1], v[2], attribute)
            else:
                mesh.AddBdrQuad(v[0], v[1], v[2], v[3], attribute)
            added += 1
        if added:
            mesh.FinalizeTopology(False)
        mesh.SetAttributes()
        self.selection.boundary_changed()
        LOGGER.info("Boundary attribute %d on %d faces: %d boundary elements added, %d relabelled.", attribute,
                    len(faces), added, len(faces) - added)
        return np.sort(np.concatenate([existing[existing >= 0], n0 + np.arange(added)]))


# ---- the user API: selecting -----------------------------------------------------------------------------------------

def select_attribute(model: Any, value: Any, mode: str = "s", location: str = "elem") -> None:
    """Select the elements by their attribute (the material), or the boundary elements by theirs.

    Args:
        model: The model (or its solver).
        value: One attribute, a range (low, high) (inclusive), or a list / set / array of attributes.
        mode: The selection mode: "s" replace, "a" add, "r" reselect within, "u" remove.
        location: "elem" or "boundary".
    """
    selection = Selection.of(model)
    selection.apply(selection.matches(selection.attributes(location), value), mode, location)


def select_attribute_set(model: Any, name: str, mode: str = "s", location: str = "elem") -> None:
    """Select the elements (boundary elements) of a named attribute set (boundary attribute set).

    Args:
        model: The model (or its solver).
        name: The set.
        mode: The selection mode.
        location: "elem" or "boundary".

    Raises:
        ModelError: If there is no such set.
    """
    selection = Selection.of(model)
    sets = attribute_sets(model, location)
    if name not in sets:
        raise ModelError(f"no {location} attribute set {name!r}: the sets are {sorted(sets) or 'none'}")
    selection.apply(np.isin(selection.attributes(location), sets[name]), mode, location)


def select_position(model: Any, axis: int, value: Any, mode: str = "s", coordinate_system: Any = None,
                    location: str = "elem") -> None:
    """Select the entities by one coordinate of their position (the centroid of an element or boundary element).

    Args:
        model: The model (or its solver).
        axis: The coordinate: 0, 1 or 2 (of the coordinate system: x y z, r theta z, r theta phi; angles in degrees).
        value: Usually a range (low, high) (inclusive); one value or a set of values as :func:`select_attribute`.
        mode: The selection mode.
        coordinate_system: A coordinate system (pytec3d.coordinate_system); default: the global Cartesian one.
        location: "elem", "boundary" or "vertex".

    Raises:
        ValueError: If the axis is not 0, 1 or 2.
    """
    if axis not in (0, 1, 2):
        raise ValueError(f"the axis is 0, 1 or 2, not {axis!r}")
    selection = Selection.of(model)
    x = selection.positions(location)
    x = np.hstack([x, np.zeros((len(x), 3 - x.shape[1]))]) if x.shape[1] < 3 else x
    if coordinate_system is not None and len(x):
        x = coordinate_system.to_local(x)
    selection.apply(selection.matches(x[:, axis], value), mode, location)


def select_where(model: Any, predicate: Callable[[np.ndarray], np.ndarray], mode: str = "s",
                 location: str = "elem") -> None:
    """Select the entities whose position satisfies a predicate.

    Args:
        model: The model (or its solver).
        predicate: A function of the positions, shape (entities, space dimension), giving one boolean per entity.
        mode: The selection mode.
        location: "elem", "boundary" or "vertex".
    """
    selection = Selection.of(model)
    x = selection.positions(location)
    mask = np.asarray(predicate(x.copy()), dtype=bool).reshape(-1) if len(x) else np.zeros(0, dtype=bool)
    selection.apply(mask, mode, location)


def select_mask(model: Any, mask: Any, mode: str = "s", location: str = "elem") -> None:
    """Select the entities of a mask (one boolean per local entity: any logic of the script).

    Args:
        model: The model (or its solver).
        mask: One boolean per local entity of the location.
        mode: The selection mode.
        location: "elem", "boundary" or "vertex".
    """
    Selection.of(model).apply(mask, mode, location)


def select_all(model: Any, location: str | None = None) -> None:
    """Select every entity of a location, or of every location (None)."""
    selection = Selection.of(model)
    for where in Selection.LOCATIONS if location is None else (Selection.check(location),):
        selection.masks[where][:] = True


def unselect_all(model: Any, location: str | None = None) -> None:
    """Unselect every entity of a location, or of every location (None)."""
    selection = Selection.of(model)
    for where in Selection.LOCATIONS if location is None else (Selection.check(location),):
        selection.masks[where][:] = False


def invert(model: Any, location: str = "elem") -> None:
    """Invert the selection of a location."""
    selection = Selection.of(model)
    mask = selection.masks[Selection.check(location)]
    mask[:] = ~mask


# ---- the user API: the vertices linking the locations ----------------------------------------------------------------

def nsle(model: Any, mode: str = "s") -> None:
    """Select the vertices of the selected elements (APDL NSLE). Collective."""
    Selection.of(model).vertices_of("elem", mode)


def nslb(model: Any, mode: str = "s") -> None:
    """Select the vertices of the selected boundary elements. Collective."""
    Selection.of(model).vertices_of("boundary", mode)


def esln(model: Any, all_vertices: bool = True, mode: str = "s") -> None:
    """Select the elements whose vertices are all (``all_vertices=False``: any) selected (APDL ESLN)."""
    Selection.of(model).of_vertices("elem", all_vertices, mode)


def bsln(model: Any, all_vertices: bool = True, mode: str = "s") -> None:
    """Select the boundary elements whose vertices are all (``all_vertices=False``: any) selected."""
    Selection.of(model).of_vertices("boundary", all_vertices, mode)


# ---- the user API: reading -------------------------------------------------------------------------------------------

def selection_mask(model: Any, location: str = "elem") -> np.ndarray:
    """The selection of a location: one boolean per local entity (a copy)."""
    return Selection.of(model).masks[Selection.check(location)].copy()


def selected(model: Any, location: str = "elem") -> np.ndarray:
    """The indices of the selected local entities of a location, increasing."""
    return np.flatnonzero(Selection.of(model).masks[Selection.check(location)])


def positions(model: Any, location: str = "elem") -> np.ndarray:
    """The positions of the local entities, shape (entities, space dimension) (a copy): the centroids of the
    elements and boundary elements, the positions of the vertices."""
    return Selection.of(model).positions(location).copy()


def attribute_sets(model: Any, location: str = "elem") -> dict[str, np.ndarray]:
    """The named attribute sets (``location="boundary"``: boundary attribute sets) of the model's mesh.

    Returns:
        The attributes of each set, by name (increasing).
    """
    container = _Sets.container(model, location)
    return {name: np.asarray(container.GetAttributeSet(name).ToList(), dtype=np.int64)
            for name in sorted(container.GetAttributeSetNames())}


# ---- the user API: setting -------------------------------------------------------------------------------------------

def set_attribute(model: Any, value: Any, location: str = "elem") -> None:
    """Set the attribute of the selected elements (their material) or boundary elements, before the model is loaded.

    Args:
        model: The model.
        value: One attribute (an integer >= 1), or one per selected entity (in increasing order).
        location: "elem" or "boundary".

    Raises:
        ModelError: If the model is loaded, or an attribute is invalid.
        ValueError: If the values are neither one nor one per selected entity, or not integers.
    """
    selection = Selection.of(model)
    Selection.check(location, attributed=True)
    entities = np.flatnonzero(selection.masks[location])
    data = np.asarray(value)
    if data.ndim and data.shape != (entities.size,):
        raise ValueError(f"set_attribute: {data.size} values for {entities.size} selected entities (one value, or one "
                         f"per selected entity)")
    if data.size and not np.all(np.equal(np.mod(data.astype(float), 1.0), 0.0)):
        raise ValueError(f"set_attribute: attributes are integers, not {value!r}")
    values = np.broadcast_to(data.astype(np.int64), entities.shape)
    if location == "elem":
        materials = selection.model.materials
        materials[entities] = values
        selection.model.set_materials(materials)
        return
    selection.model._unloaded("the boundary attributes")
    if values.size and values.min() < 1:
        raise ModelError(f"boundary attributes are integers >= 1, not {int(values.min())}")
    mesh = selection.mesh
    current = selection.attributes("boundary")
    for be, a in zip(entities.tolist(), values.tolist()):
        if current[be] != a:
            mesh.SetBdrAttribute(be, int(a))
    mesh.SetAttributes()
    selection.boundary_changed()


def set_attribute_set(model: Any, name: str, attributes: Any = None, location: str = "elem") -> None:
    """Name an attribute set (boundary attribute set), before the model is loaded: created, or replaced.

    A set names attributes, not entities: from the selection, its entities must be all those of their attributes
    (set the attribute of a part first, :func:`set_attribute`).

    Args:
        model: The model.
        name: The set.
        attributes: Its attributes; None: those of the selected entities.
        location: "elem" (attribute sets: material ids) or "boundary" (boundary attribute sets).

    Raises:
        ModelError: If the model is loaded, or an attribute is invalid.
        ValueError: If nothing is selected, or the selection holds part of an attribute.
    """
    selection = Selection.of(model)
    container = _Sets.container(model, location)
    selection.model._unloaded("the attribute sets")
    values = selection.attributes(location)
    if attributes is None:
        mask = selection.masks[location]
        chosen = np.unique(values[mask])
        if not chosen.size:
            raise ValueError(f"set_attribute_set({name!r}): no {location} entity selected")
        partial = np.unique(values[~mask & np.isin(values, chosen)])
        if partial.size:
            raise ValueError(f"set_attribute_set({name!r}): the selection holds part of the {location} entities of "
                             f"attribute(s) {partial.tolist()} - a set names whole attributes: set the attribute of "
                             f"the selection first (set_attribute)")
    else:
        chosen = np.unique(np.asarray(attributes, dtype=np.int64).reshape(-1))
        if chosen.size and chosen.min() < 1:
            raise ModelError(f"attributes are integers >= 1, not {int(chosen.min())}")
    container.SetAttributeSet(name, mfem.intArray([int(a) for a in chosen]))
    LOGGER.debug("%s attribute set %r: %s.", location, name, chosen.tolist())


def delete_attribute_set(model: Any, name: str, location: str = "elem") -> None:
    """Delete a named attribute set (boundary attribute set), before the model is loaded.

    Raises:
        ModelError: If the model is loaded, or there is no such set.
    """
    container = _Sets.container(model, location)
    Selection.of(model).model._unloaded("the attribute sets")
    if not container.AttributeSetExists(name):
        raise ModelError(f"no {location} attribute set {name!r}")
    container.DeleteAttributeSet(name)


def set_boundary_condition(model: Any, field: str, value: Any = 0.0, boundary: Any = None,
                           component: int | str | None = None) -> None:
    """Fix a field of the loaded model on boundary attributes (MFEM's essential boundary DOFs), or free it there.

    The DOFs of the boundary elements of the attributes (at any order: vertex, edge, face DOFs), their values by
    MFEM's boundary projections; conditions set later win on shared DOFs. Collective.

    Args:
        model: The loaded model (or its solver).
        field: A DOF field (``A``) or one of its blocks (``A_z``).
        value: A number, a 3D vector (a component block takes its component; ND / RT fields the tangential / normal
            trace), a function of the coordinates (n, sdim) -> n values or (n, 3) vectors, or None (free).
        boundary: A boundary attribute set name, a boundary attribute, or a list of either.
        component: An index of a vector field (0, 1, 2) or a label (``"z"``, ``"phi"``); None: every block.

    Raises:
        ModelError: If the model is not loaded; the field, component, set or attribute is unknown; no boundary is
            given; or the field is an L2 or global one (no boundary DOFs).
    """
    target = Selection.of(model).model
    target._require_loaded()
    if boundary is None:
        raise ModelError("set_boundary_condition: boundary= a boundary attribute set name or attribute(s)")
    target._boundary_conditions.set(field, value, boundary, component)


def set_coordinate_system(model: Any, coordinate_system: Any = None) -> None:
    """Give the selected elements a frame, before the model is loaded: the vector and tensor properties of their
    materials (mur, rho, M, ...) and their element loads (Js) are given in it. Analysis data: not saved in the model
    files (the analysis sets the frames again after reading a model). A material may have elements in several frames
    (the straight legs and the corners of a square coil).

    Args:
        model: The serial model (not loaded).
        coordinate_system: A coordinate system (pytec3d.coordinate_system, or its dict); None: the global one.

    Raises:
        ModelError: If the model is loaded or the coordinate system is invalid.
    """
    selection = Selection.of(model)
    selection.model._set_frame(selection.masks["elem"], coordinate_system)


def set_boundary_flux(model: Any, flux: str, value: Any, boundary: Any, total: bool = False) -> None:
    """Impose a natural boundary flux of the formulation on boundary attributes (a set name or attribute numbers).

    The formulation declares its fluxes (the element library's ``boundary_fluxes``: ``J_in`` the current density
    entering a conductor through V, ``B_in`` the flux density entering through PHI): the flux loads the right-hand side
    of its field, ``int g w dS`` with the library's sign (times dl in 2D). Interior boundary elements (generated
    interfaces) included. Analysis data, may change between the steps; not saved.

    Args:
        model: The loaded model (or its solver).
        flux: The flux's name.
        value: A density (a number, or a vectorized function of the coordinates (n, sdim) -> n); with ``total=True``
            a number, the total over the attributes spread uniformly (a current in A); None frees the attributes.
        boundary: A boundary attribute set name, a boundary attribute, or a list of either.
        total: The value is a total.

    Raises:
        ModelError: If the model is not loaded, the formulation has no such flux, or the attributes are unknown.
    """
    target = Selection.of(model).model
    target._require_loaded()
    target._boundary_loads.set(flux, value, boundary, total)


def set_cut(model: Any, material: int, side: Any) -> None:
    """Declare a cut, before the model is loaded: a cut layer (a material of the CUT_LAYER domain, a layer of elements
    spanning a hole of a conductor) and its side - the boundary elements on one of its faces (a boundary attribute
    set name, or attributes). The cut's current (``ICUT``, one unknown per cut layer material: cuts of one material
    are in series) is carried by T in the layer, T = ICUT grad(zeta), zeta 1 on the side and 0 on the other face:
    positive from the other face to the side across the layer. Drives: ``set_dof_value(model, "ICUT", I,
    material=...)`` (a current), ``set_point_load(model, "VLTG", V, material=...)`` (the voltage around the loop);
    free otherwise (an induced current).

    Args:
        model: The serial model.
        material: The cut layer's material.
        side: A boundary attribute set name, a boundary attribute, or a list of either.

    Raises:
        ModelError: If the model is loaded.
    """
    target = Selection.of(model).model
    target._unloaded("the cuts")
    target._cuts[int(material)] = side


def set_point_load(model: Any, name: str, value: Any, material: Any = None) -> None:
    """Set a load concentrated on DOFs: on an H1 field at the selected vertices, on scalar DOFs at an instance.

    The formulation declares its point loads (the element library's ``point_loads``: ``AMPS`` the current entering
    at vertices - 3D V - or the net current of a circuit-coupled conductor - 2D V -, ``CURR`` the current of a
    stranded coil): ``sign * value`` added to the right-hand side of the DOF (a vertex's: MFEM's H1 bases are nodal;
    an instance's unknown). Set again there: the later value; None removes it. Analysis data: may change between the
    steps; not saved.

    Args:
        model: The loaded model (or its solver).
        name: The load.
        value: H1 field: one value (a 3D vector for a vector field) or one per selected vertex (increasing order);
            scalar DOFs: a number; None removes the load.
        material: Scalar DOFs: the instance (the material); H1 fields: None (the selected vertices).

    Raises:
        ModelError: If the model is not loaded, the formulation has no such load, or the target or the value does not
            fit its field.
    """
    selection = Selection.of(model)
    target = selection.model
    target._require_loaded()
    spec = target.element_type.point_loads.get(name)
    field = target._layout.fields.get(spec.field) if spec is not None else None
    vertices = selection.masks["vertex"] if field is not None and not field.scalar else None   # (H1: the vertices)
    target._point_loads.set(name, value, vertices, material)


def set_dof_value(model: Any, field: str, value: Any, material: Any = None, location: str | None = None,
                  component: Any = None) -> None:
    """Fix DOFs by value (essential DOFs, after the boundary conditions: they win). None frees them. Analysis data:
    may change between the steps (``T = 0`` in the conductors of a static step, freed for the transient); not saved.

    * ``location=None``: a scalar DOF at an instance (``material=``): ``VOLT`` of a voltage-driven coil, ``V`` of a
      grounded conductor;
    * ``location="vertex"``: the vertex DOFs of the selected vertices of an H1 field (a gauge: V = 0 at one vertex);
    * ``location="elem"``: every DOF of the selected elements of any field (their closure - the edges and faces of
      the elements too; synchronized over the ranks), the value projected on the field's space.

    The vertices and elements are those of the mesh when the DOFs are fixed: fix them again after a refinement.

    Args:
        model: The loaded model (or its solver).
        field: The field (or a component block, ``A_z``).
        value: A number (a vector for ND / RT fields, or a vector field's components), one per selected vertex
            (``vertex``), a function of the coordinates or a grid function of the field's space - the field by its
            DOFs (``elem``); None frees the DOFs.
        material: The instance of scalar DOFs (``location=None``).
        location: None, "vertex" or "elem".
        component: One component of a vector H1 field; None: all.

    Raises:
        ModelError: If the model is not loaded, or the field, location, instance or value does not fit.
    """
    selection = Selection.of(model)
    target = selection.model
    target._require_loaded()
    target._dof_values.set(field, value, material, location, selection.masks["vertex"], selection.masks["elem"],
                           component)


def set_load(model: Any, name: str, value: Any, component: int | None = None) -> None:
    """Set an element load of the formulation (``element_loads``, e.g. Js) or another element array of the model on
    the selected elements.

    Args:
        model: The model (or its solver).
        name: The load or the array.
        value: One value (vector), or one per selected element (in increasing order).
        component: One component of a vector load; None: all.

    Raises:
        ModelError: If the name is neither an element load of the formulation nor an element array of the model.
        ValueError: If the values are neither one nor one per selected element.
    """
    selection = Selection.of(model)
    target = selection.model
    p = target.element_type.parameters.get(name) if target.loaded is not None else None
    if p is not None and p.source == "element" and not target.has_array(name):
        target.add_array(name, ncomp=3 ** p.rank)
    if not target.has_array(name):
        raise ModelError(f"{name} is neither an element load of the formulation nor an element array of the model")
    array = target.array(name)
    elements = np.flatnonzero(selection.masks["elem"])
    columns = array if array.ndim == 1 or component is None else array[:, int(component)]
    shape = (elements.size,) + columns.shape[1:]
    data = np.asarray(value, dtype=float)
    try:
        columns[elements] = np.broadcast_to(data, shape)
    except ValueError:
        raise ValueError(f"set_load({name}): values of shape {data.shape} for {shape} (one value, or one per selected "
                         f"element)") from None


def generate_boundary(model: Any, attribute: int, other: Any = None, location: str = "elem",
                      outward_from: Any = None) -> None:
    """Generate boundary elements on faces, before the model is loaded: around the selected elements, or on the
    selected vertices.

    ``location="elem"``: the faces of exactly one selected element (faces in 3D, edges in 2D), on the exterior of the
    mesh or between the selection and the other elements, oriented outward from the selection. ``location="vertex"``:
    the faces whose vertices are all selected (e.g. the vertices of a surface picked by position), oriented outward
    from the elements of the attributes ``outward_from`` - each face must lie on their surface (exactly one of its
    elements has one of them), else an error. All the faces of a thick selection of vertices qualify: select the
    vertices of the surface. A face without a boundary element gets one, a face with one keeps it, relabelled. They
    become the boundary selection.

    Args:
        model: The model.
        attribute: Their boundary attribute (an integer >= 1).
        other: ``location="elem"``: the faces kept - None (all), "exterior" (on the exterior of the mesh), "interior"
            (between the selection and the other elements), or attribute values (as :func:`select_attribute`) of the
            elements on the other side.
        location: "elem" (around the selected elements) or "vertex" (on the selected vertices).
        outward_from: ``location="vertex"``: attribute values of the elements the faces point away from (required).

    Raises:
        ModelError: If the model is loaded, its mesh is non-conforming, the attribute is invalid, no face has all its
            vertices selected, or a face on the selected vertices is not on the surface of ``outward_from``.
        ValueError: If ``other`` is an unknown string, the location is unknown, or the arguments do not fit it.
    """
    if int(attribute) != attribute or attribute < 1:
        raise ModelError(f"boundary attributes are integers >= 1, not {attribute!r}")
    selection = Selection.of(model)
    generator = BoundaryGenerator(selection)
    if location == "elem":
        if outward_from is not None:
            raise ValueError("outward_from is for location='vertex' (around elements: outward from the selection)")
        boundary = generator.generate(int(attribute), other)
    elif location == "vertex":
        if other is not None or outward_from is None:
            raise ValueError("location='vertex' takes outward_from (the attributes the faces point away from), not "
                             "other")
        boundary = generator.generate_on(int(attribute), *generator.faces_on_vertices(outward_from))
    else:
        raise ValueError(f"location is 'elem' or 'vertex', not {location!r}")
    mask = np.zeros(selection.count("boundary"), dtype=bool)
    mask[boundary] = True
    selection.apply(mask, "s", "boundary")


class Readings:
    """The values of a solver's solution and output fields read by the selections: at the quadrature points, as
    element means, at physical points, integrated over the selected elements. Made once per system."""

    #: The cylindrical component labels (the vector H1 fields of axisymmetric 3D formulations).
    CYLINDRICAL: ClassVar[tuple[str, ...]] = ("r", "phi", "z")

    def __init__(self, system: Any) -> None:
        """Create the readings of a system (its output fields and projections). Collective.

        Args:
            system: The system of a solver (its loaded model).
        """
        from ._outputs import Outputs, Projection
        #: The system.
        self.system = system
        #: The output fields at the quadrature points.
        self.outputs = Outputs(system.layout, system.forms.coefficients)
        #: The element means and L2 projections of point values.
        self.projection = Projection(system.model, system.forms.coefficients)

    @classmethod
    def of(cls, obj: Any) -> Readings:
        """The readings of a solver (or of a system), made on first use.

        Raises:
            ModelError: If the object has no system (a model: read its arrays).
        """
        system = obj.system if hasattr(obj, "load_model") and hasattr(obj, "system") else obj
        if not hasattr(system, "forms"):
            raise ModelError("the solution and the output fields are read from a solver (Solver.load_model first)")
        if system._readings is None:
            system._readings = cls(system)
        return system._readings

    def point_values(self, name: str) -> np.ndarray:
        """A DOF field (its 3D values), a block (its own values: a component in its frame) or an output field at every
        quadrature point. Collective.

        Args:
            name: The field, block or output field.

        Returns:
            Shape (points, components).

        Raises:
            ModelError: If the name is none of them.
        """
        from ._library import Operand
        system = self.system
        vectors = (system.x, system.v, system.a)
        layout = system.layout
        if name in layout.fields:
            return self.outputs.operand(Operand(name), vectors)
        if name in [b.name for b in layout.blocks]:
            return self.outputs.quantity(layout.block(name), "s", vectors[0])
        points = self.outputs.model_field(system.model, name, vectors)
        if points is None:
            raise ModelError(f"{name}: neither a DOF field or block nor an output field of the model")
        return points

    def element_means(self, name: str) -> np.ndarray:
        """The mean of a DOF field, block or output field over each local element. Collective.

        Returns:
            Shape (elements,) for one component, (elements, components) otherwise.
        """
        points = self.point_values(name)
        out = self.projection.means(points)
        return out[:, 0] if points.shape[1] == 1 else out

    def at(self, name: str, points: np.ndarray) -> np.ndarray:
        """A DOF field, block or output field at physical points (GSLIB). Collective.

        A block on its own space; an H1 field from its blocks (3D values; the cylindrical components of an axisymmetric
        formulation rotated to Cartesian; exact); another field or an output field on the L2 projection of its point
        values, element by element (exact for polynomial fields; not on pyramids, whose H1 basis is rational).

        Args:
            name: The field, block or output field.
            points: Shape (n, 3) (or sdim columns): the points of this rank; any rank may give any points.

        Returns:
            Shape (n,) or (n, components); NaN outside the mesh.
        """
        from .locate import PointLocator
        system = self.system
        layout = system.layout
        points = np.atleast_2d(np.asarray(points, dtype=float))
        h1 = self.h1_field_at(name, points)
        if h1 is not None:
            return h1
        if name in [b.name for b in layout.blocks] and name not in layout.fields:
            return PointLocator.probe(system.gridfunction(name), points)
        dofs = self.projection.project(self.point_values(name))
        columns = []
        for k in range(dofs.shape[0]):
            gf = mfem.ParGridFunction(self.projection.l2)
            gf.GetDataArray()[:] = dofs[k]
            columns.append(PointLocator.probe(gf, points))
        return np.stack(columns, axis=1) if len(columns) > 1 else columns[0]

    def h1_field_at(self, name: str, points: np.ndarray) -> np.ndarray | None:
        """An H1 scalar or vector field at physical points from its blocks, each on its own space (exact), its 3D
        values (Cartesian components as they are; the cylindrical components of an axisymmetric formulation rotated
        with the frame at the points); None for the other fields (ND, RT, L2, tensors). Collective.

        Args:
            name: The field.
            points: Shape (n, sdim or 3).

        Returns:
            The values, or None.
        """
        from .locate import PointLocator
        system = self.system
        field = system.layout.fields.get(name)
        if field is None or field.fec != "H1":
            return None
        blocks = system.layout.field_blocks(name)
        labels = [b.component for b in blocks]
        if labels == [""]:
            return PointLocator.probe(system.gridfunction(blocks[0].name), points)
        if any(label not in ("x", "y", "z", *self.CYLINDRICAL) for label in labels):
            return None
        pts = np.zeros((len(points), 3))
        pts[:, : points.shape[1]] = points[:, :3]
        model = system.model
        cylindrical = model.element_type.axisymmetric and model.mesh.Dimension() == 3
        frame: dict[str, np.ndarray] = {}
        if cylindrical:
            origin, a = model.loaded.axis
            d = pts - origin
            radial = d - np.outer(d @ a, a)
            r = np.linalg.norm(radial, axis=1)
            e_r = np.divide(radial, r[:, None], out=np.zeros_like(radial), where=r[:, None] > 0)
            frame = {"r": e_r, "phi": np.cross(a, e_r), "z": np.broadcast_to(a, pts.shape)}
        out = np.zeros((len(points), 3))
        for b in blocks:
            v = PointLocator.probe(system.gridfunction(b.name), points)
            if cylindrical:
                out += v[:, None] * frame[b.component]
            else:
                out[:, "xyz".index(b.component)] += v
        return out

    def integral(self, values: np.ndarray, elements: np.ndarray) -> np.ndarray:
        """The integral of point values over some local elements, summed over the ranks (the physical measure: 2D
        formulations with their out-of-plane measure dl - lz, or lz 2 pi r axisymmetric). Collective.

        Args:
            values: Shape (points, components): one row per quadrature point.
            elements: Mask of the local elements.

        Returns:
            Shape (components,).
        """
        system = self.system
        model = system.model
        coefficients = system.forms.coefficients
        q = coefficients.quadrature
        weights = self.projection.weights.copy()
        etype = model.element_type
        if etype.geometry == "planar":
            dl = coefficients.value(etype, "dl", tuple(model._regions))
            if dl.level == "point":
                weights *= np.asarray(dl.points).reshape(q.size)
            else:
                attributes = model._attributes[q.element]
                per_point = np.zeros(q.size)
                for attribute, v in dl.region_values.items():
                    per_point[attributes == attribute] = float(np.asarray(v).reshape(-1)[0])
                weights *= per_point
        inside = np.asarray(elements, dtype=bool)[q.element]
        local = (values[inside] * weights[inside, None]).sum(axis=0)
        return np.array(model.comm.allreduce(local)) if values.shape[1] else local


def get_selection_values(obj: Any, name: str, component: int | str | None = None) -> np.ndarray:
    """The values of the selected elements (a copy, in increasing order): MATERIAL, an element array of the model, or
    - with a solver - the element means of its solution (a DOF field: 3D vectors; one block) or of an output field
    (B, H, E, Jt, ...). Collective with a solver.

    Args:
        obj: The model or its solver.
        name: MATERIAL, an element array, a DOF field or block, or an output field.
        component: One component of a vector, "magnitude", or None (all).

    Returns:
        One row per selected element.

    Raises:
        ModelError: If a model has no such array (the fields are read from a solver).
    """
    selection = Selection.of(obj)
    model = selection.model
    elements = np.flatnonzero(selection.masks["elem"])
    if name == "MATERIAL":
        return model.materials[elements]
    if model.has_array(name):
        values = model.array(name)
    elif isinstance(obj, Model):
        raise ModelError(f"no element array {name!r} (a field: read it from the solver)")
    else:
        values = Readings.of(obj).element_means(name)
    values = values[elements]
    if values.ndim == 1 or component is None:
        return values.copy()
    if component == "magnitude":
        return np.linalg.norm(values, axis=1)
    return values[:, int(component)].copy()


def get_values_at(obj: Any, name: str, points: Any, component: int | str | None = None) -> np.ndarray:
    """The values of a solver's solution field or block, or of an output field, at physical points (GSLIB; any rank
    may give any points). Collective.

    Args:
        obj: The solver.
        name: A DOF field or block, or an output field.
        points: Shape (n, 3) (or the space dimension's columns).
        component: One component of a vector, "magnitude", or None (all).

    Returns:
        Shape (n,) or (n, components); NaN outside the mesh.
    """
    values = Readings.of(obj).at(name, points)
    if values.ndim == 1 or component is None:
        return values
    if component == "magnitude":
        return np.linalg.norm(values, axis=1)
    return values[:, int(component)]


def integrate(obj: Any, quantity: str | Callable[[dict[str, np.ndarray]], np.ndarray], fields: tuple[str, ...] = (),
              component: int | None = None) -> Any:
    """The integral over the selected elements of a solver's solution field or block or output field, or of a
    function of fields (e.g. the loss density ``lambda v: (v["E"] * v["Jt"]).sum(axis=1)``). Collective.

    Args:
        obj: The solver.
        quantity: A field, block or output field name, or a function of the point values of ``fields`` (by name)
            giving one value or vector per point.
        fields: The fields a function reads.
        component: One component of a vector; None: all.

    Returns:
        A number, or a vector of the components.
    """
    readings = Readings.of(obj)
    q = readings.system.forms.coefficients.quadrature
    if callable(quantity):
        values = np.asarray(quantity({f: readings.point_values(f) for f in fields}), dtype=float)
    else:
        values = readings.point_values(quantity)
    values = values.reshape(q.size, -1)
    if component is not None:
        values = values[:, [int(component)]]
    total = readings.integral(values, Selection.of(obj).masks["elem"])
    return float(total[0]) if total.size == 1 else total


class _Sets:
    """The attribute set containers of a model's mesh."""

    @staticmethod
    def container(model: Any, location: str) -> Any:
        """The MFEM AttributeSets of a location: the mesh's attribute_sets ("elem") or bdr_attribute_sets.

        Raises:
            ValueError: If the location has no attributes.
        """
        mesh = Selection.of(model).mesh
        return mesh.attribute_sets if Selection.check(location, attributed=True) == "elem" else mesh.bdr_attribute_sets
