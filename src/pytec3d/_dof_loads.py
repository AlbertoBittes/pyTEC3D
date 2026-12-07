"""Loads and values concentrated on DOFs (level 2 of the analysis setup, docs/design_pymfem_api.md): what the
boundary conditions and fluxes do on attributes, here on a vertex or an instance. Analysis data: not in the model files.

* ``PointLoads`` (``selection.set_point_load``): one of the formulation's ``point_loads`` (the element library: its
  name, field and sign - ``AMPS``, ``U``), ``sign * value`` added to the right-hand side of its field:

  - on an H1 field, at the selected vertices: the vertex DOF of each (MFEM's H1 bases are nodal: the weak form of a
    point source, ``int delta(x - x0) g w = g w(x0)``, is the one entry); a vector field takes a 3D vector, its
    component per block. A point source is singular for a continuous field: the field near the point depends on the
    mesh (as APDL's nodal loads), its integrals converge. The vertices keep their numbers through MFEM's refinements;
  - on scalar DOFs, at an instance (``material=``): the row of the instance's unknown (``U``: the terminal voltage
    of a coil, into its voltage equation).

  Set again on the same vertices or instance, the later value; None removes it.
* ``DofValues`` (``selection.set_dof_value``): DOFs fixed by value, essential DOFs of the system like the boundary
  conditions' (after them: they win): a scalar DOF at an instance (``ICOIL`` of a current-driven coil, ``V`` of a
  grounded conductor); the vertex DOFs of the selected vertices of an H1 field (``location="vertex"``: a gauge, a
  floating potential's reference); every DOF of the selected elements of any field (``location="elem"``: their
  closure, synchronized over the ranks - ``T = 0`` in the conductors of a static step; the value projected on the
  field's space). The vertices and elements are those of the mesh when they are set: set again after a refinement.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._boundary_conditions import BoundaryConditions, Recorder
from ._mfem import mfem
from .errors import ModelError


def _instance(model: Any, field: str, material: Any) -> int:
    """The index of a scalar DOF's instance (a material of its domain).

    Raises:
        ModelError: If the field is not scalar DOFs of the model, or the material is not one of its instances.
    """
    layout = model._layout
    f = layout.fields.get(field)
    if f is None or not f.scalar:
        raise ModelError(f"{field} is not a scalar DOF field of the model (its scalar DOFs: "
                         f"{sorted(n for n, g in layout.fields.items() if g.scalar) or 'none'})")
    if material is None or int(material) not in f.instances:
        raise ModelError(f"{field}: material={material!r} is not one of its instances {list(f.instances)}")
    return f.instances.index(int(material))


class PointLoads:
    """The point loads of a loaded model (see the module documentation)."""

    def __init__(self, model: Any) -> None:
        """Create the point loads of a model, none set.

        Args:
            model: The loaded model.
        """
        #: The model.
        self.model = model
        #: At vertices: per load name, the local vertices and their values (one row each).
        self.at_vertices: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        #: At instances: per (load name, material), the value.
        self.at_instances: dict[tuple[str, int], float] = {}
        #: The assembled loads: the layout they were assembled for and (block index, true DOF vector) pairs.
        self._assembled: tuple[Any, list[tuple[int, Any]]] | None = None

    def set(self, name: str, value: Any, vertices: np.ndarray | None, material: Any) -> None:
        """Set a point load (None removes it).

        Args:
            name: The load (the library's ``point_loads``).
            value: On an H1 field: one value (a 3D vector for a vector field) or one per vertex; on scalar DOFs: a
                number. None removes the load there.
            vertices: H1 field: the local vertices (a mask); else None.
            material: Scalar DOFs: the instance; else None.

        Raises:
            ModelError: If the formulation has no such load, the target does not fit its field, or the value does
                not fit.
        """
        etype = self.model.element_type
        if name not in etype.point_loads:
            raise ModelError(f"{etype.name} has no point load {name!r} (its point loads: "
                             f"{sorted(etype.point_loads) or 'none'})")
        spec = etype.point_loads[name]
        layout = self.model._layout
        f = layout.fields.get(spec.field)
        if f is None:
            raise ModelError(f"point load {name}: the field {spec.field} exists in no region of the model")
        if f.scalar:
            if vertices is not None:
                raise ModelError(f"point load {name} on scalar DOFs ({spec.field}): at an instance, material=")
            key = (name, int(material) if material is not None else -1)
            _instance(self.model, spec.field, material)
            if value is None:
                self.at_instances.pop(key, None)
            elif np.ndim(value) != 0:
                raise ModelError(f"point load {name}: a number at an instance")
            else:
                self.at_instances[key] = float(value)
        else:
            if material is not None:
                raise ModelError(f"point load {name} on the H1 field {spec.field}: at the selected vertices, not "
                                 f"material=")
            self._set_vertices(name, spec.rank, value, np.flatnonzero(np.asarray(vertices, dtype=bool)))
        self._assembled = None

    def _set_vertices(self, name: str, rank: int, value: Any, chosen: np.ndarray) -> None:
        """Set (or remove) a load at some local vertices, replacing their earlier values."""
        width = 3 if rank else 1
        old_v, old_x = self.at_vertices.get(name, (np.zeros(0, dtype=np.int64), np.zeros((0, width))))
        keep = ~np.isin(old_v, chosen)
        old_v, old_x = old_v[keep], old_x[keep]
        if value is not None:
            data, n = np.asarray(value, dtype=float), chosen.size
            if data.size == width:          # one value (vector) for all the vertices
                x = np.tile(data.reshape(1, width), (n, 1))
            elif data.size == n * width:    # one per vertex
                x = data.reshape(n, width)
            else:
                raise ModelError(f"point load {name}: values of shape {data.shape} for {n} vertices "
                                 f"({'a 3D vector' if rank else 'a number'}, or one per vertex)")
            old_v, old_x = np.concatenate([old_v, chosen]), np.concatenate([old_x, x])
        self.at_vertices[name] = (old_v, old_x)

    def vectors(self) -> list[tuple[int, Any]]:
        """The assembled loads: per loaded block, its right-hand side contribution (true DOFs).

        Returns:
            (block index, mfem.Vector of the block's true DOFs) pairs.
        """
        layout = self.model._layout
        if self._assembled is not None and self._assembled[0] is layout:
            return self._assembled[1]
        out: dict[int, np.ndarray] = {}
        loads = self.model.element_type.point_loads
        spaces = self.model._spaces
        for name, (vertices, values) in self.at_vertices.items():
            spec = loads[name]
            for block in layout.field_blocks(spec.field):
                k = BoundaryConditions.component_index(block.component) if spec.rank else 0
                tdofs = spaces.ldof_to_ltdof(block.fes)[vertices]   # (scalar H1 space: vertex v is local DOF v)
                owned = tdofs >= 0                                   # (a shared vertex: on its owner only)
                t = out.setdefault(block.index, np.zeros(block.fes.GetTrueVSize()))   # (the space's true DOFs)
                np.add.at(t, tdofs[owned], spec.sign * values[owned, k])
        for (name, material), value in self.at_instances.items():
            spec = loads[name]
            block = layout.field_blocks(spec.field)[0]
            t = out.setdefault(block.index, np.zeros(block.size))
            if block.size:   # (the instances' unknowns: on the first rank)
                t[_instance(self.model, spec.field, material)] += spec.sign * value
        self._assembled = (layout, [(i, mfem.Vector(t)) for i, t in sorted(out.items())])
        return self._assembled[1]


class DofValues:
    """The DOFs fixed by value (see the module documentation): at instances of scalar DOFs, at selected vertices of an
    H1 field, on the DOFs of selected elements of any field."""

    #: The locations of fixed DOFs.
    LOCATIONS = (None, "vertex", "elem")

    def __init__(self, model: Any) -> None:
        """Create the fixed DOFs of a model, none set.

        Args:
            model: The loaded model.
        """
        #: The model.
        self.model = model
        #: At instances: per (field, material), the value.
        self.values: dict[tuple[str, int], float] = {}
        #: At vertices and on elements: (block name, layout, local true DOFs of the block, values), in order.
        self.fixed: list[tuple[str, Any, np.ndarray, np.ndarray]] = []

    def set(self, field: str, value: Any, material: Any = None, location: str | None = None,
            vertices: np.ndarray | None = None, elements: np.ndarray | None = None, component: Any = None) -> None:
        """Fix DOFs (None frees them). Collective for ``location="elem"``.

        Args:
            field: The field (scalar DOFs; an H1 field at vertices; any field on elements).
            value: The value: a number (a vector for an ND / RT field, or a vector field's components), one per
                vertex (``vertex``), a function of the coordinates or a grid function of the field's space (its
                DOFs; ``elem``); None frees the DOFs.
            material: An instance of scalar DOFs (``location=None``).
            location: None (an instance), "vertex" or "elem".
            vertices: The selected local vertices (a mask), for ``vertex``.
            elements: The selected local elements (a mask), for ``elem``.
            component: A component block of a vector H1 field; None: all.

        Raises:
            ModelError: If the location, field, instance or value does not fit.
        """
        if location not in self.LOCATIONS:
            raise ModelError(f"set_dof_value: location None (an instance), 'vertex' or 'elem', not {location!r}")
        if location is None:
            _instance(self.model, field, material)
            if value is None:
                self.values.pop((field, int(material)), None)
            elif np.ndim(value) != 0:
                raise ModelError(f"set_dof_value({field}): a number")
            else:
                self.values[(field, int(material))] = float(value)
            return
        if material is not None:
            raise ModelError(f"set_dof_value({field}, location={location!r}): on the selection, not material=")
        model = self.model
        layout = model._layout
        f = layout.fields.get(field)
        if f is not None and (f.scalar or f.fec == "circuit"):
            raise ModelError(f"set_dof_value({field}): scalar DOFs are fixed at an instance (material=)")
        for block in model._boundary_conditions.blocks(field, component):
            if location == "vertex":
                if block.field.fec != "H1":
                    raise ModelError(f"set_dof_value({block.name}, location='vertex'): H1 fields (vertex DOFs) only")
                tdofs, values = self._at_vertices(block, value, np.flatnonzero(np.asarray(vertices, dtype=bool)))
            else:
                tdofs, values = self._on_elements(block, value, np.asarray(elements, dtype=bool))
            kept = []
            for name, lay, t, v in self.fixed:   # (the DOFs fixed again, or freed, leave the earlier entries)
                if name == block.name and lay is layout:
                    keep = ~np.isin(t, tdofs)
                    t, v = t[keep], v[keep]
                if t.size or name != block.name:
                    kept.append((name, lay, t, v))
            if values is not None:
                kept.append((block.name, layout, tdofs, values))
            self.fixed = kept

    def _component(self, block: Any, value: Any) -> Any:
        """The value of a block: a vector field's component of a vector value."""
        if block.component and np.ndim(value) == 1 and not callable(value):
            return np.asarray(value, dtype=float)[BoundaryConditions.component_index(block.component)]
        return value

    def _at_vertices(self, block: Any, value: Any, chosen: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """The block's true DOFs at some vertices (on this rank: those it owns) and their values."""
        tdofs = self.model._spaces.ldof_to_ltdof(block.fes)[chosen]   # (scalar H1 space: vertex v is local DOF v)
        owned = tdofs >= 0
        if value is None:
            return tdofs[owned], None
        v = np.asarray(self._component(block, value), dtype=float)
        if v.ndim == 0:
            values = np.full(chosen.size, float(v))
        elif v.shape == (chosen.size,):
            values = v
        else:
            raise ModelError(f"set_dof_value({block.name}): one value, or one per selected vertex ({chosen.size}), "
                             f"not shape {v.shape}")
        return tdofs[owned], values[owned]

    def _on_elements(self, block: Any, value: Any, elements: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """The block's true DOFs of some elements (their closure, over the ranks; on this rank: those it owns) and
        their values (the value projected on the field's space). Collective."""
        spaces = self.model._spaces
        marker = spaces.element_dofs(block.fes, elements)
        ltdof = spaces.ldof_to_ltdof(block.fes)
        tdofs = np.unique(ltdof[marker & (ltdof >= 0)])
        if value is None:
            return tdofs, None
        if isinstance(value, mfem.GridFunction):   # the field by its DOFs (a grid function of the block's space)
            if value.FESpace().GetVSize() != block.fes.GetVSize():
                raise ModelError(f"set_dof_value({block.name}): a grid function of another space")
            t = mfem.Vector(block.fes.GetTrueVSize())
            value.GetTrueDofs(t)
            return tdofs, np.asarray(t.GetDataArray())[tdofs].copy()
        value = self._component(block, value)
        fixed = None if callable(value) else np.asarray(value, dtype=float)
        if fixed is not None and fixed.ndim == 0 and float(fixed) == 0.0:
            return tdofs, np.zeros(tdofs.size)
        fec = block.field.fec
        vector = fec in ("ND", "RT")
        sdim = self.model.mesh.SpaceDimension()
        kept: list[Any] = []
        recorder = None
        if fixed is None:
            recorder = Recorder(value, sdim, sdim if vector else 0, None)
            coefficient = recorder.coefficient
        elif vector:
            if fixed.ndim != 1:
                raise ModelError(f"set_dof_value({block.name}): an {fec} field takes a vector")
            v = np.zeros(sdim)
            v[: min(sdim, fixed.size)] = fixed[:sdim]
            kept.append(mfem.Vector(v))
            coefficient = mfem.VectorConstantCoefficient(kept[-1])
        elif fixed.ndim != 0:
            raise ModelError(f"set_dof_value({block.name}): a number (or a vector field's components)")
        else:
            coefficient = mfem.ConstantCoefficient(float(fixed))
        gf = mfem.ParGridFunction(block.fes)
        for replay in (False, True) if recorder is not None else (True,):
            if recorder is not None:
                recorder.start(replay)
            gf.ProjectCoefficient(coefficient)
        t = mfem.Vector(block.fes.GetTrueVSize())
        gf.GetTrueDofs(t)
        return tdofs, np.asarray(t.GetDataArray())[tdofs].copy()

    def essential(self) -> tuple[np.ndarray, np.ndarray]:
        """The fixed DOFs of the block vector (local) and their values, in the order they were set.

        Raises:
            ModelError: If DOFs were fixed on vertices or elements before a refinement (set them again).
        """
        layout = self.model._layout
        dofs, vals = [], []
        for (field, material), value in self.values.items():
            block = layout.field_blocks(field)[0]
            if block.size:
                dofs.append(np.array([block.offset + _instance(self.model, field, material)], dtype=np.int64))
                vals.append(np.array([value]))
        for name, lay, tdofs, values in self.fixed:
            if lay is not layout:
                raise ModelError(f"set_dof_value({name}): fixed on vertices or elements of the mesh before a "
                                 f"refinement - set it again")
            block = layout.block(name)
            unknowns, values = block.restrict_dofs(tdofs, values)   # (a reduced field: its unknowns)
            dofs.append(block.offset + unknowns.astype(np.int64))
            vals.append(values)
        if not dofs:
            return np.zeros(0, dtype=np.int64), np.zeros(0)
        return np.concatenate(dofs), np.concatenate(vals)
