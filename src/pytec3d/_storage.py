"""The model files: one MFEM VisIt data collection (mesh, fields, model data), read and written here only.

A model on disk is the collection ``<stem>`` (cycle 0): the root file ``<stem>_000000.mfem_root`` (JSON) and the
directory ``<stem>_000000/`` with the serial mesh (attribute = material; its boundary elements and attribute sets:
MFEM mesh v1.3) and one file per field. VisIt and GLVis open
it as it is. MFEM reads the root's ``dsets`` entry; the root also holds the entry ``"pytec3d"``:

* ``"data"``: the model data (``materials``, ``nonlinear_laws``, ``coordinate_systems``);
* ``"fields"``: what each field is - ``{"array": "<location>"}`` (an array of the model: ``elem`` L2_0, ``node`` H1 of
  the mesh order, ``edge``, ``face``; e.g. the components, the element loads). Boundary conditions are not saved.

``ModelFiles.write`` saves serial MFEM objects (no communication: the converter calls it from one process,
Model.write on rank 0 with the serial mesh and grid functions); ``ModelFiles.read`` loads the serial collection (every
rank the whole model: it is distributed when the model is loaded, Model.load). Values are written with 17 digits
(exact doubles).
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from ._mfem import mfem


@dataclass
class StoredModel:
    """A model read from its files, serial, as MFEM objects."""

    #: The MFEM data collection: it owns the mesh and the fields (kept alive with them).
    collection: Any
    #: The serial mesh (attribute = material).
    mesh: Any
    #: The model data.
    data: dict[str, Any]
    #: The arrays, by (location, name): grid functions.
    arrays: dict[tuple[str, str], Any] = field(default_factory=dict)


class ModelFiles:
    """Reading and writing the model files: never instantiated, its methods are class methods."""

    #: The cycle of the model files.
    CYCLE: ClassVar[int] = 0
    #: The entry of the root file holding what MFEM does not (the model data, the kinds of the fields).
    KEY: ClassVar[str] = "pytec3d"

    @classmethod
    def root_path(cls, stem: str | os.PathLike) -> Path:
        """The root file of the model files of a stem.

        Args:
            stem: The stem, or the root file (kept).

        Returns:
            ``<stem>_000000.mfem_root``.
        """
        stem = Path(stem)
        if stem.name.endswith(".mfem_root"):
            return stem
        return stem.parent / f"{stem.name}_{cls.CYCLE:06d}.mfem_root"

    @classmethod
    def write(cls, stem: str | os.PathLike, mesh: Any, data: Mapping[str, Any] | None = None,
              arrays: Mapping[tuple[str, str], Any] | None = None) -> Path:
        """Save the model files of a serial mesh. Not collective: called by one process.

        Args:
            stem: The stem (or the root file) of the files; its directory is created.
            mesh: The serial mesh.
            data: The model data.
            arrays: The arrays, by (location, name): serial grid functions on the mesh.

        Returns:
            The root file.

        Raises:
            ValueError: If two arrays have the same name.
        """
        stem = cls._stem(stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        dc = mfem.VisItDataCollection(stem.name, mesh)
        dc.SetPrefixPath(str(stem.parent) + os.sep)
        dc.SetPrecision(17)
        dc.SetCycle(cls.CYCLE)
        kinds: dict[str, dict[str, str]] = {}
        for (location, name), gf in (arrays or {}).items():
            if name in kinds:
                raise ValueError(f"two arrays named {name!r}")
            kinds[name] = {"array": location}
            dc.RegisterField(name, gf)
        dc.Save()
        root = cls.root_path(stem)
        content = json.loads(root.read_text())
        content[cls.KEY] = {"data": dict(data or {}), "fields": kinds}
        root.write_text(json.dumps(content, indent=1))
        return root

    @classmethod
    def read(cls, path: str | os.PathLike, nonconforming: bool = False) -> StoredModel:
        """Load the model files, serial (every process the whole model).

        Args:
            path: The stem or the root file.
            nonconforming: Make the mesh non-conforming (adaptive refinement of hexahedra and quadrilaterals).

        Returns:
            The model as MFEM objects.

        Raises:
            FileNotFoundError: If there is no root file.
            OSError: If MFEM cannot load the collection, or a field of the root file is missing.
        """
        stem = cls._stem(path)
        root = cls.root_path(stem)
        if not root.exists():
            raise FileNotFoundError(f"no model files {root}")
        extra = json.loads(root.read_text()).get(cls.KEY, {})
        dc = mfem.VisItDataCollection(stem.name)
        dc.SetPrefixPath(str(stem.parent) + os.sep)
        dc.Load(cls.CYCLE)
        if dc.Error():
            raise OSError(f"cannot load the model files {root} (MFEM error {dc.Error()})")
        mesh = dc.GetMesh()
        if nonconforming:
            mesh.EnsureNCMesh(True)
        out = StoredModel(dc, mesh, dict(extra.get("data", {})))
        for name, kind in extra.get("fields", {}).items():
            gf = dc.GetField(name)
            if gf is None:
                raise OSError(f"{root}: no field {name!r}")
            if "array" not in kind:
                raise OSError(f"{root}: field {name!r} is not an array (old model files: boundary conditions are no "
                              f"longer saved)")
            out.arrays[(kind["array"], name)] = gf
        return out

    @classmethod
    def _stem(cls, path: str | os.PathLike) -> Path:
        """The stem of a root file (or the stem itself)."""
        path = Path(path)
        if path.name.endswith(".mfem_root"):
            return path.parent / path.name[: -len(f"_{cls.CYCLE:06d}.mfem_root")]
        return path
