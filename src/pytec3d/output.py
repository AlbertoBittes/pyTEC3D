"""Results: the solution and the output fields of a system in MFEM data collections (ParaView, VisIt / GLVis).

No nodal or centroidal averaging:

* DOF fields in their own spaces: ND / RT fields as they are, the components of an H1 / L2 field as one vector grid
  function (its blocks share one space: ordered by nodes), a single component as a scalar named after it (``A_z``);
* output fields (B, H, E, Jt, ... of the formulation: outputs.py) L2-projected element by element on a
  discontinuous space of the model order: their values at the quadrature points integrated against the L2 basis with
  the quadrature's rules and the inverse element masses, element by element (outputs.Projection, NumPy).

``Writer.write()`` saves a cycle (default: the next one) at the system's time.

* ``paraview``: ``mfem.ParaViewDataCollection`` (VTU of high-order Lagrange cells: ``<directory>/<name>/<name>.pvd``
  and a ``Cycle<n>`` directory per cycle; binary, 32-bit floats by default, zlib level 1 - MFEM built with zlib; each
  element writes its own points: the output fields are discontinuous);
* ``visit``: ``mfem.VisItDataCollection`` (``<directory>/<name>_<cycle>.mfem_root`` and the MFEM meshes and grid
  functions of each cycle), read by VisIt and GLVis.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ._mfem import mfem
from .outputs import Outputs, Projection
from .system import System


class Writer:
    """Writes a system's solution and output fields (default: every output field of the formulation)."""

    def __init__(self, system: System, name: str, directory: str | Path = "output", format: str = "paraview",
                 fields: tuple[str, ...] | None = None, precision: str = "single", compression: int = 1):
        """@p precision of the ParaView data ("single": 32-bit floats, "double"); @p compression: zlib level
        (0: none; ParaView: binary compressed; VisIt: gzipped text files)."""
        self.system = system
        model = system.model
        mesh = model.mesh
        self.outputs = Outputs(system.layout, system.forms.coefficients)
        etype = model.element_type
        available = list(etype.output_fields)
        self.fields = available if fields is None else [f for f in fields if f in available]
        Path(directory).mkdir(parents=True, exist_ok=True)
        if format == "paraview":
            dc = mfem.ParaViewDataCollection(name, mesh)
            if precision not in ("single", "double"):
                raise ValueError(f"precision {precision!r}: single or double")
            dc.SetDataFormat(mfem.VTKFormat_BINARY32 if precision == "single" else mfem.VTKFormat_BINARY)
            dc.SetCompressionLevel(int(compression))
            dc.SetHighOrderOutput(True)
            dc.SetLevelsOfDetail(max(model.order, 1))
        elif format == "visit":
            dc = mfem.VisItDataCollection(name, mesh)
            dc.SetCompression(bool(compression))
        else:
            raise ValueError(f"output format {format!r}: paraview or visit")
        dc.SetPrefixPath(str(directory))
        self.dc = dc
        self.cycle = -1
        self._keep: list[Any] = []
        self.gridfunctions: dict[str, Any] = {}
        # the DOF fields
        for name_, field in system.layout.fields.items():
            blocks = system.layout.field_blocks(name_)
            if field.fec in ("H1", "L2") and len(blocks) > 1:
                fes = self._space(field.fes, len(blocks))
                self._register(name_, mfem.ParGridFunction(fes))
            else:
                self._register(blocks[0].name, mfem.ParGridFunction(field.fes))
        # the output fields: discontinuous L2 of the model order, one component per value of their rank
        self.projection = Projection(model, system.forms.coefficients)
        self.l2 = self.projection.l2
        for f in self.fields:
            n = 3 ** etype.output_fields[f].rank
            self._register(f, mfem.ParGridFunction(self._space(self.l2, n) if n > 1 else self.l2))

    def _keep_(self, obj: Any) -> Any:
        self._keep.append(obj)
        return obj

    def _space(self, fes: Any, vdim: int) -> Any:
        """The space of @p vdim copies of a scalar space (ordered by nodes: one component after the other)."""
        return self._keep_(mfem.ParFiniteElementSpace(fes.GetParMesh(), fes.FEColl(), vdim, mfem.Ordering.byNODES))

    def _register(self, name: str, gf: Any) -> None:
        self.gridfunctions[name] = self._keep_(gf)
        self.dc.RegisterField(name, gf)

    # ---- values ----------------------------------------------------------------------------------------------

    def update(self) -> None:
        """The grid functions of the current state of the system."""
        s = self.system
        for name, field in s.layout.fields.items():
            blocks = s.layout.field_blocks(name)
            if field.fec in ("H1", "L2") and len(blocks) > 1:
                gf = self.gridfunctions[name]
                data = gf.GetDataArray()
                n = field.fes.GetVSize()
                for k, b in enumerate(blocks):
                    data[k * n:(k + 1) * n] = s.gridfunction(b.name).GetDataArray()
            else:
                self.gridfunctions[blocks[0].name].GetDataArray()[:] = s.gridfunction(blocks[0].name).GetDataArray()
        operands: dict = {}   # (each operand once for all the fields)
        for f in self.fields:
            self.gridfunctions[f].GetDataArray()[:] = self.project(self.values(f, operands)).reshape(-1)

    def values(self, name: str, operands: dict | None = None) -> np.ndarray:
        """An output field at every quadrature point, (points, components); @p operands: shared by the fields of one
        update."""
        s = self.system
        return self.outputs.model_field(s.model, name, (s.x, s.v, s.a), operands)

    def project(self, values: np.ndarray) -> np.ndarray:
        """The L2 projection of point values (points, components): the L2 DOFs, component after component."""
        return self.projection.project(values)

    # ---- files -----------------------------------------------------------------------------------------------

    def write(self, cycle: int | None = None) -> None:
        """Saves the current state as a cycle (default: the next one) at the system's time. Collective."""
        self.update()
        self.cycle = self.cycle + 1 if cycle is None else int(cycle)
        self.dc.SetCycle(self.cycle)
        self.dc.SetTime(float(self.system.t))
        self.dc.Save()
