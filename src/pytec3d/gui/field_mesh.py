"""The drawing of :class:`~.triangles.Patches` with pygfx: its mesh shader with the color computed from the field's
polynomial at each pixel. Internal."""

from __future__ import annotations

from typing import Any

import numpy as np
import pygfx as gfx
from pygfx.renderers.wgpu import Binding, register_wgpu_render_function
from pygfx.renderers.wgpu.shaders.meshshader import MeshShader

from .triangles import Patches

# The field at a pixel: sum of c_ijk P_i P_j P_k (Legendre, at 2r - 1) over the triangle's polynomial; a vector: its
# magnitude. Then its color: the map, by bands (contours: a line where the value crosses a level).
_FIELD = """
fn legendre(x: f32) -> array<f32, {{ n }}> {
    var p: array<f32, {{ n }}>;
    p[0] = 1.0;
    $$ if n > 1
    p[1] = x;
    for (var i = 2; i < {{ n }}; i++) {
        p[i] = (f32(2 * i - 1) * x * p[i - 1] - f32(i - 1) * p[i - 2]) / f32(i);
    }
    $$ endif
    return p;
}

fn field_value(triangle: u32, reference: vec3<f32>) -> f32 {
    var r = reference;
    $$ if collapsed
    let h = max(1.0 - r.z, 1e-6);
    r = vec3<f32>(r.xy / h, r.z);
    $$ endif
    let pi = legendre(2.0 * r.x - 1.0);
    let pj = legendre(2.0 * r.y - 1.0);
    let pk = legendre(2.0 * r.z - 1.0);
    var v = vec3<f32>(0.0);
    var at = i32(load_s_patch(i32(triangle))) * {{ n * n * nk * components }};
    for (var i = 0; i < {{ n }}; i++) {
        for (var j = 0; j < {{ n }}; j++) {
            let pij = pi[i] * pj[j];
            for (var k = 0; k < {{ nk }}; k++) {
                for (var c = 0; c < {{ components }}; c++) {
                    v[c] += pij * pk[k] * load_s_coefficients(at);
                    at++;
                }
            }
        }
    }
    return {{ "v[0]" if components == 1 else "length(v)" }};
}

fn field_color(value: f32) -> vec4<f32> {
    let span = max(u_material.maprange[1] - u_material.maprange[0], 1e-30);
    var t = clamp((value - u_material.maprange[0]) / span, 0.0, 1.0);
    $$ if bands
    let b = t * {{ bands }}.0;
    t = (min(floor(b), {{ bands - 1 }}.0) + 0.5) / {{ bands }}.0;
    let edge = abs(b - round(b)) / max(fwidth(b), 1e-12);
    let line = select(1.0, 0.35 + 0.65 * smoothstep(0.3, 1.2, edge), round(b) > 0.5 && round(b) < {{ bands }}.0 - 0.5);
    $$ else
    let line = 1.0;
    $$ endif
    let color = sample_colormap_nomaprange(clamp(t, 0.001, 0.999));
    return vec4<f32>(color.rgb * line, color.a);
}
"""


class FieldMaterial(gfx.MeshBasicMaterial):
    """The colors of a field: ``map`` and ``maprange``; ``bands``: the number of contour bands (0: continuous);
    ``shade``: lit from the camera (0 - 1)."""

    def __init__(self, bands: int = 0, shade: float = 0.0, **kwargs: Any) -> None:
        super().__init__(side="both", flat_shading=True, **kwargs)
        self.bands, self.shade = bands, shade


class FieldMesh(gfx.Mesh):
    """The triangles of some patches."""

    def __init__(self, patches: Patches, material: FieldMaterial) -> None:
        n = len(patches.corners)
        corners = patches.corners.reshape(-1, 6).astype(np.float32)
        normals = np.zeros((3 * n, 3), dtype=np.float32)   # (not used: flat shading)
        normals[:, 2] = 1.0
        geometry = gfx.Geometry(
            positions=np.ascontiguousarray(corners[:, :3]), normals=normals,
            indices=np.arange(3 * n, dtype=np.int32).reshape(-1, 3), colors=np.ascontiguousarray(corners[:, 3:]),
            texcoords=np.zeros(3 * n, dtype=np.float32), patch=patches.patch.astype(np.int32),
            coefficients=patches.coefficients.astype(np.float32).ravel())
        super().__init__(geometry, material)
        _, self.n, _, self.nk, self.components = patches.coefficients.shape
        self.collapsed = patches.collapsed


@register_wgpu_render_function(FieldMesh, FieldMaterial)
class _FieldShader(MeshShader):
    def __init__(self, wobject: FieldMesh) -> None:
        super().__init__(wobject)
        for name in ("n", "nk", "components", "collapsed"):
            self[name] = getattr(wobject, name)
        self["bands"], self["shade"] = wobject.material.bands, float(wobject.material.shade)

    def get_bindings(self, wobject: FieldMesh, shared: Any, scene: Any) -> dict:
        groups = super().get_bindings(wobject, shared, scene)
        extra = [Binding("s_patch", "buffer/read_only_storage", wobject.geometry.patch, "FRAGMENT"),
                 Binding("s_coefficients", "buffer/read_only_storage", wobject.geometry.coefficients, "FRAGMENT")]
        first = len(groups[0])
        added = {first + i: binding for i, binding in enumerate(extra)}
        self.define_bindings(0, added)
        groups[0].update(added)
        return groups

    def get_code(self) -> str:
        code = super().get_code()
        for old, new in (("@fragment\nfn fs_main", _FIELD + "\n@fragment\nfn fs_main"),
                         ("sample_colormap(varyings.texcoord)",
                          "field_color(field_value(varyings.elementIndex, varyings.color.xyz))"),
                         ("diffuse_color *= varyings.color;",
                          "let sight = normalize(u_stdinfo.cam_transform_inv[3].xyz - varyings.world_pos);\n"
                          "diffuse_color = vec4<f32>(diffuse_color.rgb * mix(1.0, 0.25 + 0.75 "
                          "* abs(dot(surface_normal, sight)), {{ shade }}), diffuse_color.a);")):
            if old not in code:
                raise RuntimeError(f"pygfx {gfx.__version__}: its mesh shader has changed ({old!r} not found)")
            code = code.replace(old, new, 1)
        return code
