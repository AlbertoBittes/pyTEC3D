"""Outputs: the solution and derived fields in MFEM data collections, for ParaView, VisIt and GLVis.

No nodal or centroidal averaging: the DOF fields are written in their own spaces (H1, Nedelec, ...), the derived
fields (B, H, E, Jt, ... from the element library kernels) projected on discontinuous L2 spaces of the solution order
(exact for curl / grad of the solution; or the order asked). Each call of :meth:`Output.write` saves a cycle (the step) at its time.

* ``paraview``: ``mfem.ParaViewDataCollection`` (VTU of high-order Lagrange cells, a .pvd series), read by ParaView.
* ``visit``:    ``mfem.VisItDataCollection`` (MFEM's own mesh / grid function format + a .mfem_root), read by VisIt and
  by GLVis (``glvis -m <dir>/<name>_<cycle>/mesh.<rank> -g ...`` or ``glvis -run`` scripts).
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
        else:
            raise ValueError(f"unknown output format {format}")
        self.dc = dc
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
        self.cycle += 1
