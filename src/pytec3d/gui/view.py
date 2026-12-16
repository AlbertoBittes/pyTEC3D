"""The view of a model (:class:`View`): plain attributes saying what to show, and :meth:`View.replot`."""

from __future__ import annotations

import struct
import zlib
from typing import Any

import numpy as np
import pygfx as gfx
import wgpu
from rendercanvas.offscreen import OffscreenRenderCanvas

from .._mfem import mfem
from ..domain import Domain
from ..selection import Selection
from .field_mesh import FieldMaterial, FieldMesh
from .triangles import Patches, Tessellation, clip, first_hit, side

#: The colors of the attributes, in turn.
PALETTE = np.array([[166, 189, 219], [240, 163, 110], [122, 186, 140], [214, 120, 130], [150, 130, 190],
                    [205, 185, 110], [110, 170, 180], [190, 150, 130], [140, 150, 165], [220, 160, 195]]) / 255.0
DIRECTIONS = {"x": (-1, 0, 0), "-x": (1, 0, 0), "y": (0, 1, 0), "-y": (0, -1, 0), "z": (0, 0, -1), "-z": (0, 0, 1),
              "iso": (-1, 1.4, -0.9)}


class View:
    """What to show of a model, as plain attributes; :meth:`replot` draws it from the mesh and the fields as they are
    now (after a refinement, a step)."""

    def __init__(self, model: Any = None, canvas: Any = None, size: tuple[int, int] = (1200, 900)) -> None:
        """Create a view.

        Args:
            model: The model to show.
            canvas: A rendercanvas canvas (the window's, Jupyter's); None: off-screen, for :meth:`snapshot`.
            size: The size of the off-screen canvas.
        """
        #: The model shown; None: the system's.
        self.model = model
        #: The system whose fields are shown.
        self.system: Any = None
        #: The field: one of the system's (Field.B, ...: an output, else a solution field) or a grid function on the
        #: mesh; None: the attributes.
        self.field: Any = None
        #: The component of a vector field: 0, 1, 2; None: the magnitude.
        self.component: int | None = None
        #: The limits (low, high) of the colors; None: those of what is shown.
        self.range: tuple[float, float] | None = None
        #: The number of contour bands; 0: continuous colors.
        self.contours = 0
        #: The values of the isosurfaces.
        self.isosurfaces: list[float] = []
        #: The elements hidden: a selection.
        self.hidden: Selection | None = None
        #: The plane (point, normal) of the cut, and what is shown: "clip" (the side opposite to the normal), "slice"
        #: (the section alone) or "elements" (the whole elements of that side).
        self.plane: tuple[Any, Any] | None = None
        self.cut = "clip"
        #: The edges of the elements.
        self.edges = True
        #: The number of arrows of a vector field.
        self.vectors = 0
        #: The current direction of the system's stranded coils (arrows: :attr:`vectors` of them, else 400): solved
        #: from their shapes, or given (``T``).
        self.coils = False
        #: The opacity of the surface.
        self.opacity = 1.0
        #: The parts of each element edge for curved elements (None: by the order of the mesh).
        self.refinement: int | None = None
        #: The selection shown.
        self.selection: Selection | None = None
        #: The name of the pygfx color map.
        self.colormap = "viridis"

        # The device asked for before pygfx's renderer does: when there is none, pygfx keeps its half-made shared state,
        # and every later view would fail with an AttributeError instead of this error.
        try:
            wgpu.get_default_device()
        except RuntimeError as error:
            raise RuntimeError(f"No graphics adapter for the viewer (Vulkan, Metal or Direct3D 12, or a software "
                               f"one such as Mesa's lavapipe): {error}") from error
        self.canvas = canvas if canvas is not None else OffscreenRenderCanvas(size=size, pixel_ratio=1)
        self._renderer = gfx.WgpuRenderer(self.canvas)
        self._scene, self._overlay, self._triad = gfx.Scene(), gfx.Scene(), gfx.Scene()
        self._scene.add(gfx.Background.from_color("#ffffff", "#dde3ec"))
        self._camera = gfx.PerspectiveCamera(30)
        self._screen, self._small = gfx.ScreenCoordsCamera(), gfx.OrthographicCamera(3.2, 3.2)
        self._controller = gfx.OrbitController(self._camera, register_events=self._renderer)
        self._shown = gfx.Group()
        self._scene.add(self._shown)
        self._drawn: list[Patches] = []
        self._tessellation: Tessellation | None = None
        self._fitted: Any = None
        self._limits = (0.0, 1.0)
        for k, color in enumerate(("#d62728", "#2ca02c", "#1f5fd6")):
            end = np.eye(3, dtype=np.float32)[k]
            self._triad.add(gfx.Line(gfx.Geometry(positions=np.stack([0 * end, end])),
                                     gfx.LineMaterial(thickness=3, color=color)))
            text = gfx.Text("xyz"[k], font_size=15, screen_space=True, material=gfx.TextMaterial(color))
            text.local.position = 1.25 * end
            self._triad.add(text)
        self.canvas.request_draw(self._draw)

    # ---- drawing -----------------------------------------------------------------------------------------------------

    def replot(self) -> None:
        """Draw again from the mesh and the fields as they are now."""
        self._shown.clear()
        self._overlay.clear()
        self._drawn = []
        model = self._model()
        if model is None or model.mesh.GetNE() == 0:   # (nothing to draw)
            self._tessellation = None
            self.canvas.request_draw(self._draw)
            return
        self._check()
        field = self._grid_function()
        n = 1 if field is None else _components(field)
        if n > 1 and self.component is not None and not 0 <= self.component < n:   # (a scalar: its value)
            raise ValueError(f"view.component: 0 to {n - 1} for this field, or None (the magnitude)")
        t = self._tessellation = Tessellation(model.mesh, field, self.component, self.refinement)
        hidden = self._of_model(self.hidden)
        shown = np.ones(model.mesh.GetNE(), dtype=bool) if hidden is None else ~hidden.mask
        surface, edges = None, np.zeros((0, 2, 3))
        if self.plane is not None and self.cut == "elements":
            shown &= side(self.plane, t.centers) <= 0
        section = self.plane is not None and self.cut != "elements"
        if not (section and self.cut == "slice"):
            surface, edges = t.surface(shown)
            if section:
                surface = surface.clipped(side(self.plane, surface.corners[..., :3]))
                edges = _clipped(edges, self.plane)
            self._drawn.append(surface)
        if section and t.dim == 3:
            self._drawn += t.section(shown, self.plane)
            if self.edges:
                edges = np.concatenate([edges, t.edges_on(self.plane, shown)])
        levels = [p for v in self.isosurfaces for p in t.isosurface(shown, v)] if field is not None else []
        self._limits = self.range or _limits(self._drawn + levels)
        if field is None:   # (the attributes in turn on the palette)
            values = np.unique(t.attributes)
            for p in self._drawn:
                p.coefficients = np.searchsorted(values, np.rint(p.coefficients)).astype(float)
            color = gfx.TextureMap(gfx.Texture(PALETTE[np.arange(len(values)) % len(PALETTE)].astype(np.float32),
                                               dim=1), filter="nearest")
            options = {"map": color, "maprange": (-0.5, len(values) - 0.5), "shade": 0.7}
        else:
            options = {"map": getattr(gfx.cm, self.colormap), "maprange": self._limits, "bands": self.contours,
                       "shade": 0.0}
            self._bar()
        opacity = 0.15 if levels and self.opacity == 1.0 else self.opacity
        for p in self._drawn:
            self._add(p, opacity, **options)
        for p in levels:
            self._add(p, 1.0, **{**options, "bands": 0, "shade": 0.6})
        self._drawn += levels
        if self.edges and len(edges):
            self._shown.add(_lines(edges, "#20242c", 1.0, opacity=0.55 if opacity == 1.0 else 0.2))
        near = shown
        if section:   # (arrows on the section; a clip: on the side kept too)
            near = t.crossed(self.plane)
            if self.cut == "clip":
                near = near | (side(self.plane, t.centers) <= 0)
        if self.vectors and field is not None:
            self._arrows(*t.vectors(shown & near, self.vectors), self.vectors)
        if self.coils:
            self._arrows(*self._coil_directions(t, shown & near), self.vectors or 400, "#c92a2a")
        self._highlight(t)
        if self._fitted is not model:
            self.fit()
            self._fitted = model
        self.canvas.request_draw(self._draw)

    def fit(self, direction: str | None = None) -> None:
        """Show everything, optionally from a direction: "x", "-x", "y", "-y", "z", "-z", "iso"."""
        if direction is not None and direction not in DIRECTIONS:
            raise ValueError(f"view.fit: one of {', '.join(DIRECTIONS)} or None, not {direction!r}")
        flat = self._tessellation is not None and self._tessellation.dim == 2
        if direction is None and self._fitted is None:
            direction = "z" if flat else "iso"
        if not self._shown.children or self._tessellation is None:
            return
        x = self._tessellation.points.values()
        low = np.min([p.min(axis=(0, 1)) for p in x], axis=0)
        high = np.max([p.max(axis=(0, 1)) for p in x], axis=0)
        sight = np.array(DIRECTIONS[direction], dtype=float) if direction else self._sight()
        up = None
        if direction:
            up = (0, 1, 0) if direction in ("z", "-z") else (0, 0, 1)
        w, h = self._renderer.logical_size
        self._camera.aspect = w / h
        radius = 0.52 * np.linalg.norm(high - low) * np.sqrt(max(w / h, h / w))   # (inside the shorter side)
        self._camera.show_object((*(0.5 * (low + high)), radius), view_dir=sight, up=up)
        self._controller.target = tuple(0.5 * (low + high))
        self.canvas.request_draw(self._draw)

    def snapshot(self, path: str) -> None:
        """Replot and save the view as a PNG image."""
        self.replot()
        self._draw()
        image = np.ascontiguousarray(np.asarray(self._renderer.snapshot())[..., :3])
        rows = np.pad(image.reshape(len(image), -1), ((0, 0), (1, 0))).tobytes()

        def chunk(name: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))
        header = struct.pack(">IIBBBBB", image.shape[1], image.shape[0], 8, 2, 0, 0, 0)
        with open(path, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows))
                    + chunk(b"IEND", b""))

    def _draw(self) -> None:
        w, h = self._renderer.logical_size
        self._renderer.render(self._scene, self._camera, flush=False)
        self._renderer.render(self._overlay, self._screen, flush=False, clear=False)
        self._small.world.position = tuple(-4.0 * self._sight())
        self._small.world.rotation = self._camera.world.rotation
        self._renderer.render(self._triad, self._small, flush=True, clear=False, rect=(0, h - 110, 110, 110))

    def _check(self) -> None:
        """The attributes' values: told, not drawn wrongly (a selection or hidden elements of another model: not
        shown, they belong to the model shown before)."""
        if self.cut not in ("clip", "slice", "elements"):
            raise ValueError(f"view.cut: 'clip', 'slice' or 'elements', not {self.cut!r}")
        if not hasattr(gfx.cm, self.colormap):
            names = sorted(n for n in dir(gfx.cm) if not n.startswith("_") and isinstance(getattr(gfx.cm, n),
                                                                                         gfx.TextureMap))
            raise ValueError(f"view.colormap: one of pygfx's maps ({', '.join(names)}), not {self.colormap!r}")
        if isinstance(self.contours, bool) or int(self.contours) != self.contours or self.contours < 0:
            raise ValueError(f"view.contours: an integer >= 0 (0: continuous), not {self.contours!r}")
        if self.range is not None:
            low, high = (float(x) for x in self.range)
            if not (np.isfinite(low) and np.isfinite(high) and low < high):
                raise ValueError(f"view.range: (low, high), finite, low < high, or None, not {self.range!r}")
        if self.plane is not None and not np.linalg.norm(np.asarray(self.plane[1], dtype=float)) > 0.0:
            raise ValueError(f"view.plane: (point, normal), the normal not zero, not {self.plane!r}")
        if self.hidden is not None and self.hidden.kind != "elements":
            raise ValueError(f"view.hidden: a selection of elements, not of {self.hidden.kind} (.elements())")

    def _of_model(self, selection: Selection | None) -> Selection | None:
        """A selection if it is of the model shown."""
        return selection if selection is not None and selection.model is self._model() else None

    def _sight(self) -> np.ndarray:
        return np.array(self._camera.world.forward, dtype=float)

    def _model(self) -> Any:
        return self.model if self.model is not None else getattr(self.system, "model", None)

    def _grid_function(self) -> Any:
        """The grid function of :attr:`field` (None: the attributes; a field without its system too)."""
        if self.field is None or hasattr(self.field, "FESpace"):
            return self.field
        for fields in (getattr(self.system, "outputs", {}), getattr(self.system, "solution", {})):
            if hasattr(fields.get(self.field), "FESpace"):
                return fields[self.field]
        return None

    def _add(self, patches: Patches, opacity: float, **options: Any) -> None:
        if len(patches.corners):
            mesh = FieldMesh(patches, FieldMaterial(opacity=opacity, **options))
            if opacity < 1.0:   # (over what is inside, not hiding it)
                mesh.material.depth_write, mesh.render_order = False, 1
            self._shown.add(mesh)

    def _highlight(self, t: Tessellation) -> None:
        s = self._of_model(self.selection)
        if s is None or not len(s):
            return
        if s.kind == "vertices":
            x = np.pad(s.positions, ((0, 0), (0, 3 - t.sdim))).astype(np.float32)
            self._shown.add(gfx.Points(gfx.Geometry(positions=x),
                                       gfx.PointsMaterial(size=9, color="#ff2d6f", depth_compare="<=")))
            return
        patches, edges = t.surface(s.mask) if s.kind == "elements" else t.boundary(s.mask)
        if len(patches.corners):
            x = patches.corners[..., :3].reshape(-1, 3).astype(np.float32)
            self._shown.add(gfx.Mesh(
                gfx.Geometry(positions=x, indices=np.arange(len(x), dtype=np.int32).reshape(-1, 3)),
                gfx.MeshBasicMaterial(color="#ff2d6f", opacity=0.45, side="both", depth_compare="<=")))
        self._shown.add(_lines(edges, "#ff2d6f", 2.5))

    def _coil_directions(self, t: Tessellation, shown: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The current direction of the stranded coils, averaged on each element shown, at its center: at most
        :attr:`vectors` (else 400) elements."""
        s, none = self.system, (np.zeros((0, 3)), np.zeros((0, 3)))
        if s is None or s.model is not self._model() or t.dim != 3:
            return none
        d = np.array(s._direction)   # (the solved ones; a T0 formulation: every coil's)
        for a, at in s._points_of.items():
            given = s.model.materials[a].properties.get("T") if a in s.model.materials else None
            if s._domain[a] == Domain.STRANDED_COIL and a not in s._directed and given is not None and len(at):
                d[at] = given(s._X[at].copy()) if callable(given) else np.asarray(given, dtype=float)
        ne = t.mesh.GetNE()
        sums = np.stack([np.bincount(s._point_element, d[:, k], minlength=ne) for k in range(3)], axis=1)
        elements = np.flatnonzero(shown & (np.linalg.norm(sums, axis=1) > 0))
        elements = elements[:: max(1, -(-len(elements) // (self.vectors or 400)))]
        return t.centers[elements], sums[elements]

    def _arrows(self, x: np.ndarray, v: np.ndarray, count: int, color: str = "#15181e") -> None:
        size = np.linalg.norm(v, axis=1)
        if not len(x) or size.max() == 0.0:
            return
        some = size > 1e-3 * size.max()
        x, v, size = x[some], v[some] / size[some, None], size[some]
        length = 1.4 * np.linalg.norm(np.ptp(self._tessellation.vertices, axis=0)) / max(count, 8) ** (
            1 / self._tessellation.dim) * np.sqrt(size / size.max())
        a = np.where(np.abs(v[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
        a = np.cross(v, a)
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        matrices = np.zeros((len(x), 4, 4), dtype=np.float32)
        for k, axis in enumerate((a, np.cross(v, a), v)):
            matrices[:, :3, k] = axis * length[:, None]
        matrices[:, :3, 3], matrices[:, 3, 3] = x, 1.0
        for shape, at in ((gfx.cylinder_geometry(0.035, 0.035, 0.65, 8), 0.325), (gfx.cone_geometry(0.1, 0.35, 12),
                                                                                  0.825)):
            shape.positions.data[:, 2] += at
            mesh = gfx.InstancedMesh(shape, gfx.MeshBasicMaterial(color=color), len(x))
            for i, m in enumerate(matrices):
                mesh.set_matrix_at(i, m)
            self._shown.add(mesh)

    def _bar(self) -> None:
        """The color bar: the map by the same bands, the limits and levels between them, the field's name."""
        low, high = self._limits
        n, x, y, w, h = self.contours or 256, self._renderer.logical_size[0] - 105.0, 30.0, 18.0, 280.0
        t = np.arange(n + 1) / n
        points = np.concatenate([np.stack([0 * t + x + s * w, y + t * h, 0 * t], 1) for s in (0, 1)])
        k = np.arange(n)
        quads = np.stack([k, k + n + 1, k + n + 2, k + 1], axis=1)
        points, at = points[quads].reshape(-1, 3), np.repeat((k + 0.5) / n, 4).clip(0.001, 0.999)
        self._overlay.add(gfx.Mesh(
            gfx.Geometry(positions=points.astype(np.float32), texcoords=at.astype(np.float32),
                         indices=np.arange(4 * n, dtype=np.int32).reshape(-1, 4)),
            gfx.MeshBasicMaterial(map=getattr(gfx.cm, self.colormap), side="both")))
        ticks = min(n, 12) if self.contours else 5
        name = getattr(self.field, "name", "field")
        if self.component is not None:
            name += "_" + "xyz"[self.component]
        levels = low + (high - low) * np.arange(ticks + 1) / ticks
        levels[np.abs(levels) < 1e-9 * np.abs(levels).max()] = 0.0
        for text, px, py in [(f"{levels[i]:.4g}", x + w + 7, y + h * i / ticks)
                             for i in range(ticks + 1)] + [(name, x, y + h + 18)]:
            label = gfx.Text(text, font_size=13, screen_space=True, anchor="middle-left",
                             material=gfx.TextMaterial("#20242c"))
            label.local.position = (px, py, 0)
            self._overlay.add(label)

    # ---- picking -----------------------------------------------------------------------------------------------------

    def _ray(self, x: float, y: float) -> tuple[np.ndarray, np.ndarray]:
        w, h = self._renderer.logical_size
        inverse = np.linalg.inv(np.array(self._camera.camera_matrix, dtype=float))
        near, far = (inverse @ [2 * x / w - 1, 1 - 2 * y / h, z, 1.0] for z in (0.0, 1.0))
        near, far = near[:3] / near[3], far[:3] / far[3]
        return near, (far - near) / np.linalg.norm(far - near)

    def pick(self, x: float, y: float) -> dict[str, Any] | None:
        """What is at a pixel of the view: element, attribute, boundary (element, -1: none), vertex (the element's
        nearest), position, value (the field's polynomial there). None: nothing."""
        origin, direction = self._ray(x, y)
        best = None
        for p in self._drawn:
            hit = first_hit(p.corners, origin, direction)
            if hit and (best is None or (hit[1][:3] - best[2][:3]) @ direction < 0):
                best = (p, *hit)
        if best is None or self._tessellation is None:
            return None
        patches, i, at = best
        t, element, face = self._tessellation, int(patches.element[i]), int(patches.face[i])
        g, row = next((g, int(np.flatnonzero(e == element)[0])) for g, e in t.elements.items() if element in e)
        corners = t.corners[g][row]
        nearest = np.linalg.norm(t.points[g][row] - at[:3], axis=1).argmin()
        field = self._grid_function()
        return {"element": element, "attribute": int(t.attributes[element]),
                "boundary": int(t.of_face()[face]) if face >= 0 else -1, "vertex": int(corners[nearest]),
                "position": at[:3],
                "value": None if field is None else float(patches.values(np.array([i]), at[None, 3:])[0])}

    def box(self, x0: float, y0: float, x1: float, y1: float, kind: str = "elements") -> np.ndarray:
        """The indices of the entities of a kind shown whose position is inside a rectangle of the view, at any
        depth."""
        model = self._model()
        if model is None:
            return np.zeros(0, dtype=np.int64)
        t = self._tessellation
        x = t.centers if kind == "elements" and t is not None and t.mesh is model.mesh \
            else model.select(kind=kind).positions
        shown = np.ones(len(x), dtype=bool)
        if self._of_model(self.hidden) is not None:
            rest = ~self.hidden
            shown = rest.mask if kind == "elements" else (rest.vertices() if kind == "vertices"
                                                          else rest.boundary()).mask
        x = np.pad(x, ((0, 0), (0, 3 - x.shape[1])))
        if self.plane is not None:
            shown = shown & (side(self.plane, x) <= 0)
        p = np.concatenate([x, np.ones((len(x), 1))], axis=1) @ np.array(self._camera.camera_matrix, dtype=float).T
        w, h = self._renderer.logical_size
        px, py = 0.5 * w * (1 + p[:, 0] / p[:, 3]), 0.5 * h * (1 - p[:, 1] / p[:, 3])
        return np.flatnonzero(shown & (px >= min(x0, x1)) & (px <= max(x0, x1)) & (py >= min(y0, y1))
                              & (py <= max(y0, y1)))


def _components(field: Any) -> int:
    """The components of a grid function's values (an edge or face field: the space dimension)."""
    fes = field.FESpace()
    fe = fes.GetFE(0) if fes.GetNE() else None
    vector = fe is not None and fe.GetRangeType() != mfem.FiniteElement.SCALAR
    return fes.GetMesh().SpaceDimension() if vector else fes.GetVDim()


def _limits(drawn: list[Patches]) -> tuple[float, float]:
    """The limits of the polynomials on the triangles: at their corners and inside, finer with the degree."""
    low, high = np.inf, -np.inf
    for p in drawn:
        n = p.coefficients.shape[1]
        rows = np.arange(len(p.patch))
        for i in range(n + 1):
            for j in range(n + 1 - i):
                w = np.array([i, j, n - i - j]) / n
                if len(rows) * n * n < 2e6 or 0 in (i, j) and n in (i + j, i, j):
                    v = p.values(rows, np.einsum("k,nkd->nd", w, p.corners[..., 3:]))
                    low, high = min(low, v.min(initial=np.inf)), max(high, v.max(initial=-np.inf))
    if not np.isfinite(low):
        return 0.0, 1.0
    return (low, high) if high > low else (low - 0.5 * (abs(low) or 1.0), high + 0.5 * (abs(high) or 1.0))


def _lines(segments: np.ndarray, color: str, thickness: float, opacity: float = 1.0) -> gfx.Line:
    return gfx.Line(gfx.Geometry(positions=segments.reshape(-1, 3).astype(np.float32)),
                    gfx.LineSegmentMaterial(thickness=thickness, color=color, opacity=opacity, depth_compare="<="))


def _clipped(segments: np.ndarray, plane: Any) -> np.ndarray:
    return clip(segments, side(plane, segments))[0]
