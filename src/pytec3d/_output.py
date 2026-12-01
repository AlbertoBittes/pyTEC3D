"""Results: the solution and the output fields of a system in MFEM data collections (ParaView, VisIt / GLVis).

No nodal or centroidal averaging:

* DOF fields in their own spaces: ND / RT fields as they are, the components of an H1 / L2 field as one vector grid
  function (its blocks share one space: ordered by nodes), a single component as a scalar named after it (``A_z``);
* output fields (B, H, E, Jt, ... of the formulation: _outputs.py) L2-projected element by element on a
  discontinuous space of the model order: their values at the quadrature points integrated against the L2 basis with
  the quadrature's rules and the inverse element masses, element by element (_outputs.Projection, NumPy).

``Writer.write()`` saves a cycle (default: the next one) at the system's time (``System.write_output``).

* ``paraview``: ``mfem.ParaViewDataCollection`` (VTU of high-order Lagrange cells: ``<directory>/<name>/<name>.pvd``
  and a ``Cycle<n>`` directory per cycle; binary, 32-bit floats by default, zlib level 1 - MFEM built with zlib; each
  element writes its own points: the output fields are discontinuous);
* ``visit``: ``mfem.VisItDataCollection`` (``<directory>/<name>_<cycle>.mfem_root`` and the MFEM meshes and grid
  functions of each cycle), read by VisIt and GLVis.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from ._mfem import mfem
from ._outputs import Outputs, Projection

if TYPE_CHECKING:
    from .system import System


class Writer:
    """Writes a system's solution and output fields as the cycles of one data collection."""

    #: The output formats.
    FORMATS: ClassVar[tuple[str, ...]] = ("paraview", "visit")
    #: The precisions of the ParaView data.
    PRECISIONS: ClassVar[tuple[str, ...]] = ("single", "double")

    def __init__(self, system: System, name: str, directory: str | Path = "output", format: str = "paraview",
                 fields: tuple[str, ...] | None = None, precision: str = "single", compression: int = 1) -> None:
        """Create the data collection of a system's results; nothing is written yet.

        Args:
            system: The system whose state is written.
            name: The name of the collection.
            directory: Its directory, created if needed.
            format: "paraview" or "visit".
            fields: The output fields written (those the formulation has); default: all of them.
            precision: Of the ParaView data: "single" (32-bit floats) or "double".
            compression: The zlib level (0: none; ParaView: binary compressed, VisIt: gzipped text files).

        Raises:
            ValueError: If the format or the precision is unknown.
        """
        if format not in self.FORMATS:
            raise ValueError(f"output format {format!r}: paraview or visit")
        if precision not in self.PRECISIONS:
            raise ValueError(f"precision {precision!r}: single or double")
        model = system.model
        etype = model.element_type
        #: The system whose state is written.
        self.system = system
        #: The output fields of the formulation at the quadrature points.
        self.outputs = Outputs(system.layout, system.forms.coefficients)
        #: The output fields written.
        self.fields = list(etype.output_fields) if fields is None else [f for f in fields if f in etype.output_fields]
        Path(directory).mkdir(parents=True, exist_ok=True)
        if format == "paraview":
            dc = mfem.ParaViewDataCollection(name, model.mesh)
            dc.SetDataFormat(mfem.VTKFormat_BINARY32 if precision == "single" else mfem.VTKFormat_BINARY)
            dc.SetCompressionLevel(int(compression))
            dc.SetHighOrderOutput(True)
            dc.SetLevelsOfDetail(max(model.order, 1))
        else:
            dc = mfem.VisItDataCollection(name, model.mesh)
            dc.SetCompression(bool(compression))
        dc.SetPrefixPath(str(directory))
        #: The MFEM data collection.
        self.dc = dc
        #: The last cycle written (-1: none).
        self.cycle = -1
        #: The MFEM objects the collection refers to (PyMFEM does not keep them alive).
        self._kept: list[Any] = []
        #: The grid functions of the collection, by name: DOF fields and output fields.
        self.gridfunctions: dict[str, Any] = {}
        for field_name, field in system.layout.fields.items():
            if field.fec == "circuit":   # (no space: the circuit's values are Circuit.values)
                continue
            blocks = system.layout.field_blocks(field_name)
            if field.fec in ("H1", "L2") and len(blocks) > 1:   # the components as one vector grid function
                self._register(field_name, mfem.ParGridFunction(self._space(field.fes, len(blocks))))
            else:
                self._register(blocks[0].name, mfem.ParGridFunction(field.fes))
        #: The L2 projection of point values on the discontinuous space of the model order.
        self.projection = Projection(model, system.forms.coefficients)
        #: That space.
        self.l2 = self.projection.l2
        for f in self.fields:   # one component per value of their rank
            n = 3 ** etype.output_fields[f].rank
            self._register(f, mfem.ParGridFunction(self._space(self.l2, n) if n > 1 else self.l2))

    def update(self) -> None:
        """Set the grid functions to the current state of the system. Collective."""
        s = self.system
        for name, field in s.layout.fields.items():
            if field.fec == "circuit":
                continue
            blocks = s.layout.field_blocks(name)
            if field.fec in ("H1", "L2") and len(blocks) > 1:
                data = self.gridfunctions[name].GetDataArray()
                n = field.fes.GetVSize()
                for k, b in enumerate(blocks):
                    data[k * n:(k + 1) * n] = s.gridfunction(b.name).GetDataArray()
            else:
                self.gridfunctions[blocks[0].name].GetDataArray()[:] = s.gridfunction(blocks[0].name).GetDataArray()
        operands: dict = {}   # (each operand once for all the fields)
        for f in self.fields:
            values = self.outputs.model_field(s.model, f, (s.x, s.v, s.a), operands)
            self.gridfunctions[f].GetDataArray()[:] = self.projection.project(values).reshape(-1)

    def write(self, cycle: int | None = None) -> None:
        """Save the current state as a cycle, at the system's time. Collective.

        Args:
            cycle: The cycle; default: the next one.
        """
        self.update()
        self.cycle = self.cycle + 1 if cycle is None else int(cycle)
        self.dc.SetCycle(self.cycle)
        self.dc.SetTime(float(self.system.time))
        self.dc.Save()

    def _space(self, fes: Any, vdim: int) -> Any:
        """The space of vdim copies of a scalar space, ordered by nodes (one component after the other), kept."""
        space = mfem.ParFiniteElementSpace(fes.GetParMesh(), fes.FEColl(), vdim, mfem.Ordering.byNODES)
        self._kept.append(space)
        return space

    def _register(self, name: str, gf: Any) -> None:
        """Register a grid function in the collection, kept."""
        self.gridfunctions[name] = gf
        self.dc.RegisterField(name, gf)
