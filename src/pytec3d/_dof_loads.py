"""Loads and values concentrated on DOFs (level 2 of the analysis setup, docs/design_pymfem_api.md): what the
boundary conditions and fluxes do on attributes, here on a vertex or an instance. Analysis data: not in the model files.

* ``PointLoads`` (``selection.set_point_load``): one of the formulation's ``point_loads`` (the element library: its
  name, field and sign - ``AMPS``, ``CURR``), ``sign * value`` added to the right-hand side of its field:

  - on an H1 field, at the selected vertices: the vertex DOF of each (MFEM's H1 bases are nodal: the weak form of a
    point source, ``int delta(x - x0) g w = g w(x0)``, is the one entry); a vector field takes a 3D vector, its
    component per block. A point source is singular for a continuous field: the field near the point depends on the
    mesh (as APDL's nodal loads), its integrals converge. The vertices keep their numbers through MFEM's refinements;
  - on scalar DOFs, at an instance (``material=``): the instance's unknown (``CURR``: the current of a coil).

  Set again on the same vertices or instance, the later value; None removes it.
* ``DofValues`` (``selection.set_dof_value``): a scalar DOF fixed at an instance (``VOLT`` of a voltage-driven
  coil, ``V`` of a grounded conductor): an essential DOF of the system, like the boundary conditions'.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._boundary_conditions import BoundaryConditions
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
                t = out.setdefault(block.index, np.zeros(block.size))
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
    """The scalar DOFs fixed at instances (see the module documentation)."""

    def __init__(self, model: Any) -> None:
        """Create the fixed scalar DOFs of a model, none set.

        Args:
            model: The loaded model.
        """
        #: The model.
        self.model = model
        #: Per (field, material), the value.
        self.values: dict[tuple[str, int], float] = {}

    def set(self, field: str, value: Any, material: Any) -> None:
        """Fix a scalar DOF at an instance (None frees it).

        Raises:
            ModelError: If the field is not scalar DOFs, the material not one of its instances, or the value not a
                number.
        """
        _instance(self.model, field, material)
        if value is None:
            self.values.pop((field, int(material)), None)
        elif np.ndim(value) != 0:
            raise ModelError(f"set_dof_value({field}): a number")
        else:
            self.values[(field, int(material))] = float(value)

    def essential(self) -> tuple[np.ndarray, np.ndarray]:
        """The fixed DOFs of the block vector (local, the first rank's) and their values."""
        layout = self.model._layout
        dofs, vals = [], []
        for (field, material), value in self.values.items():
            block = layout.field_blocks(field)[0]
            if block.size:
                dofs.append(block.offset + _instance(self.model, field, material))
                vals.append(value)
        return np.array(dofs, dtype=np.int64), np.array(vals, dtype=float)
