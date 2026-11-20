"""Results: the solution and the output fields of a system in MFEM data collections (ParaView, VisIt / GLVis).

No nodal or centroidal averaging:

* DOF fields in their own spaces: ND / RT fields as they are, the components of an H1 / L2 field as one vector grid
  function (its blocks share one space: ordered by nodes), a single component as a scalar named after it (``A_z``);
* output fields (B, H, E, Jt, ... of the element types: outputs.py) L2-projected element by element on a
  discontinuous space of the model order: their values at the quadrature points integrated against the L2 basis with
  the quadrature's rules (one linear form per component, per element geometry), then MFEM's ``DGMassInverse``.

``Writer.write()`` saves a cycle (default: the next one) at the system's time.

* ``paraview``: ``mfem.ParaViewDataCollection`` (VTU of high-order Lagrange cells: ``<directory>/<name>/<name>.pvd``
  and a ``Cycle<n>`` directory per cycle);
* ``visit``: ``mfem.VisItDataCollection`` (``<directory>/<name>_<cycle>.mfem_root`` and the MFEM meshes and grid
  functions of each cycle), read by VisIt and GLVis.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ._mfem import mfem
from .outputs import Outputs
from .system import System


class Writer:
    """Writes a system's solution and output fields (default: every output field of the model's element types)."""

    def __init__(self, system: System, name: str, directory: str | Path = "output", format: str = "paraview",
                 fields: tuple[str, ...] | None = None):
        self.system = system
        model = system.model
        mesh = model.mesh
        self.outputs = Outputs(system.layout, system.forms.coefficients)
        types = {r.element_type.name: r.element_type for r in model.regions}
        available = list(dict.fromkeys(f for t in types.values() for f in t.output_fields))
        self.fields = available if fields is None else [f for f in fields if f in available]
        Path(directory).mkdir(parents=True, exist_ok=True)
        if format == "paraview":
            dc = mfem.ParaViewDataCollection(name, mesh)
            dc.SetDataFormat(mfem.VTKFormat_BINARY)
            dc.SetHighOrderOutput(True)
            dc.SetLevelsOfDetail(max(model.order, 1))
        elif format == "visit":
            dc = mfem.VisItDataCollection(name, mesh)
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
        dim = mesh.Dimension()
        self.l2 = mfem.ParFiniteElementSpace(mesh, self._keep_(mfem.L2_FECollection(model.order, dim)))
        self.mass_inverse = mfem.DGMassInverse(self.l2)
        for f in self.fields:
            rank = next(t.output_fields[f].rank for t in types.values() if f in t.output_fields)
            n = 3 ** rank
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
        for f in self.fields:
            self.gridfunctions[f].GetDataArray()[:] = self.project(self.values(f)).reshape(-1)

    def values(self, name: str) -> np.ndarray:
        """An output field at every quadrature point, (points, components): the sum over the element types having it."""
        s = self.system
        vectors = (s.x, s.v, s.a)
        out = None
        groups: dict[str, list] = {}
        for r in s.model.regions:
            if name in r.element_type.output_fields:
                groups.setdefault(r.element_type.name, []).append(r)
        for regions in groups.values():
            v = self.outputs.field(regions[0].element_type, name, tuple(regions), vectors)
            out = v if out is None else out + v
        return out

    def project(self, values: np.ndarray) -> np.ndarray:
        """The L2 projection of point values (points, components) element by element: the L2 DOFs, component after
        component (points of the coefficients' quadrature: rules per element geometry)."""
        q = self.outputs.quadrature
        model = self.system.model
        by_geometry: dict[int, list[int]] = {}
        for r in model.regions:
            by_geometry.setdefault(r.geometry, []).append(r.attribute)
        n = self.l2.GetVSize()
        out = np.zeros((values.shape[1], n))
        for k in range(values.shape[1]):
            qf = mfem.QuadratureFunction(q.space, 1)
            qf.GetDataArray()[:] = values[:, k]
            coeff = mfem.QuadratureFunctionCoefficient(qf)
            lf = mfem.ParLinearForm(self.l2)
            markers = []
            for geometry, attrs in sorted(by_geometry.items()):
                integ = mfem.DomainLFIntegrator(coeff)
                integ.SetIntRule(q.rule(geometry))
                markers.append(model.marker(attrs))
                lf.AddDomainIntegrator(integ, markers[-1])
            lf.Assemble()
            x = mfem.Vector(n)
            self.mass_inverse.Mult(lf, x)
            out[k] = x.GetDataArray()
        return out

    # ---- files -----------------------------------------------------------------------------------------------

    def write(self, cycle: int | None = None) -> None:
        """Saves the current state as a cycle (default: the next one) at the system's time. Collective."""
        self.update()
        self.cycle = self.cycle + 1 if cycle is None else int(cycle)
        self.dc.SetCycle(self.cycle)
        self.dc.SetTime(float(self.system.t))
        self.dc.Save()
