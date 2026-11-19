"""Outputs: the solution and derived fields in MFEM data collections, for ParaView, VisIt and GLVis.

No nodal or centroidal averaging: the DOF fields are written in their own spaces (H1, Nedelec, ...), the derived
fields (B, H, E, Jt, ... from the element library kernels) projected on discontinuous L2 spaces of the solution order
(exact for curl / grad of the solution; or the order asked). Each call of :meth:`Output.write` saves a cycle (the step) at its time.

* ``paraview``: ``mfem.ParaViewDataCollection`` (VTU of high-order Lagrange cells, a .pvd series), read by ParaView.
* ``visit``:    ``mfem.VisItDataCollection`` (MFEM's own mesh / grid function format + a .mfem_root, JSON, which also
  holds the model data under the key "pytec3d"), read by VisIt and by GLVis (``glvis -m <dir>/<name>_<cycle>/mesh.<rank>
  -g ...`` or ``glvis -run`` scripts).
* ``mfem``:     ``mfem.DataCollection`` (the mesh and grid function files per cycle and rank), read by GLVis.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ._mfem import mfem


class Output:
    def __init__(self, system, name: str, directory: str | Path = "output", format: str = "paraview",
                 derived: tuple[str, ...] = ("B", "H", "Jt"), order: int | None = None, high_order: bool = True):
        self.system = system
        self.derived = derived
        self.order = order
        Path(directory).mkdir(parents=True, exist_ok=True)
        if format == "paraview":
            dc = mfem.ParaViewDataCollection(name, system.mesh)
            dc.SetPrefixPath(str(directory))
            dc.SetDataFormat(mfem.VTKFormat_BINARY)
            dc.SetHighOrderOutput(high_order)
            p = max(f.order for f in system.fields.values())
            dc.SetLevelsOfDetail(max(p, 1))
        elif format == "visit":
            dc = mfem.VisItDataCollection(name, system.mesh)
            dc.SetPrefixPath(str(directory))
        elif format == "mfem":
            # MFEM's own format (mesh and grid function files per cycle and rank), read by GLVis
            dc = mfem.DataCollection(name, system.mesh)
            dc.SetPrefixPath(str(directory))
        else:
            raise ValueError(f"unknown output format {format}")
        self.dc = dc
        self.format, self.name, self.directory = format, name, Path(directory)
        self.keep: list[Any] = []
        self.cycle = 0

    def _fields(self) -> dict[str, Any]:
        out = dict(self.system.solution)
        for name in self.derived:
            try:
                out[name] = self.system.field_coefficients.project(name, self.order)
            except Exception:   # a field not defined by these element types
                continue
        return out

    def write(self) -> None:
        """Saves the current solution and derived fields as one cycle at the system's time."""
        fields = self._fields()
        self.keep = list(fields.values())   # the collection refers to them until the next write
        for name, gf in fields.items():
            self.dc.RegisterField(name, gf)
        self.dc.SetCycle(self.cycle)
        self.dc.SetTime(self.system.time)
        self.dc.Save()
        if self.format == "visit":
            self._embed_model_data()
        self.cycle += 1

    def _embed_model_data(self) -> None:
        """The model data in the JSON root file of the VisIt collection (key "pytec3d"; MFEM's reader skips it)."""
        import json
        from .model import _comm
        comm = _comm(self.system.mesh.GetComm())
        if comm.Get_rank() == 0:
            root = self.directory / f"{self.name}_{self.cycle:06d}.mfem_root"
            top = json.loads(root.read_text())
            top["pytec3d"] = {"model_data": self.system.model.data}
            root.write_text(json.dumps(top, indent=1))
        comm.Barrier()
