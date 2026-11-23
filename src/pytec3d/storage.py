"""The model files: one MFEM VisIt data collection (mesh, fields, model data), read and written here only.

A model on disk is the collection ``<stem>`` (cycle 0): the root file ``<stem>_000000.mfem_root`` (JSON) and the
directory ``<stem>_000000/`` with the serial mesh (attribute = material) and one file per field. VisIt and GLVis open
it as it is. MFEM reads the root's ``dsets`` entry; the root also holds the entry ``"pytec3d"``:

* ``"data"``: the model data (``materials``, ``dof_couplings``, ``nonlinear_laws``);
* ``"fields"``: what each field is - ``{"array": "<location>"}`` (an array of the model: ``elem`` L2_0, ``node`` H1 of
  the mesh order, ``edge``, ``face``; e.g. the components, the element loads) or ``{"bc" | "load": "<block>",
  "part": "values" | "fixed"}`` (the boundary conditions and DOF loads of a loaded model, in the block's space; the
  field names ``bc.<block>.values``, ...).

``write`` saves serial MFEM objects (no communication: the converter calls it from one process, Model.write on rank 0
with the serial mesh and grid functions); ``read`` loads the serial collection (every rank the whole model: it is
distributed when the model is loaded, Model.load). Values are written with 17 digits (exact doubles).
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: the cycle of the model files
CYCLE = 0
#: the entry of the root file holding what MFEM does not (model data, field kinds)
KEY = "pytec3d"
#: the stores of a loaded model saved per block
STORES = ("bc", "load")


def root_path(stem: str | os.PathLike) -> Path:
    """The root file of the model files of @p stem (``<stem>_000000.mfem_root``); a root file path is kept."""
    stem = Path(stem)
    if stem.name.endswith(".mfem_root"):
        return stem
    return stem.parent / f"{stem.name}_{CYCLE:06d}.mfem_root"


def _stem(path: str | os.PathLike) -> Path:
    """The stem of a root file path (or the stem itself)."""
    path = Path(path)
    if path.name.endswith(".mfem_root"):
        return path.parent / path.name[: -len(f"_{CYCLE:06d}.mfem_root")]
    return path


def write(stem: str | os.PathLike, mesh: Any, data: Mapping[str, Any] | None = None,
          arrays: Mapping[tuple[str, str], Any] | None = None,
          stores: Mapping[str, Mapping[str, tuple[Any, Any]]] | None = None) -> Path:
    """Saves the model files of a serial @p mesh: @p data the model data, @p arrays ``(location, name) -> grid
    function``, @p stores ``"bc" | "load" -> block -> (values, fixed)`` grid functions. Returns the root file."""
    import mfem.par as mfem
    stem = _stem(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    dc = mfem.VisItDataCollection(stem.name, mesh)
    dc.SetPrefixPath(str(stem.parent) + os.sep)
    dc.SetPrecision(17)
    dc.SetCycle(CYCLE)
    kinds: dict[str, dict[str, str]] = {}
    keep = []
    for (location, name), gf in (arrays or {}).items():
        if name in kinds:
            raise ValueError(f"two arrays named {name!r}")
        kinds[name] = {"array": location}
        dc.RegisterField(name, gf)
        keep.append(gf)
    for tag in STORES:
        for block, gfs in ((stores or {}).get(tag) or {}).items():
            for part, gf in zip(("values", "fixed"), gfs):
                name = f"{tag}.{block}.{part}"
                kinds[name] = {tag: block, "part": part}
                dc.RegisterField(name, gf)
                keep.append(gf)
    dc.Save()
    root = root_path(stem)
    content = json.loads(root.read_text())
    content[KEY] = {"data": dict(data or {}), "fields": kinds}
    root.write_text(json.dumps(content, indent=1))
    return root


@dataclass
class Stored:
    """A model read from its files, serial: the MFEM data collection (it owns the mesh and the fields: kept alive with
    them), the mesh, the model data, the arrays and the stores (block -> (values, fixed)) as its grid functions."""

    collection: Any
    mesh: Any
    data: dict[str, Any]
    arrays: dict[tuple[str, str], Any] = field(default_factory=dict)
    stores: dict[str, dict[str, tuple[Any, Any]]] = field(default_factory=dict)


def read(path: str | os.PathLike, nonconforming: bool = False) -> Stored:
    """Loads the model files of @p path (the stem or the root file), serial (see the module documentation).
    @p nonconforming: the mesh made non-conforming (adaptive refinement of hexahedra / quads)."""
    import mfem.par as mfem
    stem = _stem(path)
    root = root_path(stem)
    if not root.exists():
        raise FileNotFoundError(f"no model files {root}")
    extra = json.loads(root.read_text()).get(KEY, {})
    dc = mfem.VisItDataCollection(stem.name)
    dc.SetPrefixPath(str(stem.parent) + os.sep)
    dc.Load(CYCLE)
    if dc.Error():
        raise OSError(f"cannot load the model files {root} (MFEM error {dc.Error()})")
    mesh = dc.GetMesh()
    if nonconforming:
        mesh.EnsureNCMesh(True)

    def gf(name: str) -> Any:
        out = dc.GetField(name)
        if out is None:
            raise OSError(f"{root}: no field {name!r}")
        return out

    out = Stored(dc, mesh, dict(extra.get("data", {})))
    parts: dict[tuple[str, str], dict[str, Any]] = {}
    for name, kind in extra.get("fields", {}).items():
        if "array" in kind:
            out.arrays[(kind["array"], name)] = gf(name)
        else:
            tag = next(t for t in STORES if t in kind)
            parts.setdefault((tag, kind[tag]), {})[kind["part"]] = gf(name)
    for (tag, block), p in parts.items():
        out.stores.setdefault(tag, {})[block] = (p["values"], p["fixed"])
    return out
