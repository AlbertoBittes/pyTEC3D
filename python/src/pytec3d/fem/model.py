"""The finite element model: an MFEM parallel mesh, the ids of its elements and the model data.

Every local element has the ids TYPE, MATERIAL, CONSTANT and COORDINATE_SYSTEM (NumPy int arrays of the local
elements of each rank). Each distinct combination is a *region*; the regions are numbered the same on every rank and
become the element attributes of the mesh (1, 2, ...), so that MFEM integrators and coefficients can be restricted
or made piecewise by region.

The model data is the dict of the current model (``element_types``, ``materials``, ``constants``, ``nonlinear_laws``):
see ``solver/include/model_data.h``. ``element_types`` rows give per TYPE id the element type (name or index), the
domain (option1), the order of the finite elements (option2) and axisymmetry (option3).

Element loads (``me.`` parameters such as Js) are arrays over the local elements, in the element coordinate system;
``element_rotations`` (local elements, 3 x 3, local to global) rotate them and the tensors of the materials.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from . import expressions as ex
from . import library
from ._mfem import MPI, mfem

ID_NAMES = ("TYPE", "MATERIAL", "CONSTANT", "COORDINATE_SYSTEM")


class ModelError(ValueError):
    """A model the solver cannot build."""


@dataclass(frozen=True)
class Region:
    """A distinct (TYPE, MATERIAL, CONSTANT, COORDINATE_SYSTEM) combination: one element attribute."""

    attribute: int
    type_id: int
    material: int
    constant: int
    coordinate_system: int
    element_type: library.ElementTypeDef
    domain: str
    order: int
    axisymmetric: bool


@dataclass
class Model:
    mesh: Any                                   # mfem.ParMesh
    ids: Mapping[str, np.ndarray]
    data: Mapping[str, Any]
    element_loads: dict[str, np.ndarray] = field(default_factory=dict)
    element_rotations: np.ndarray | None = None

    def __post_init__(self) -> None:
        n = self.mesh.GetNE()
        self.ids = {name: np.ascontiguousarray(self.ids[name], dtype=np.int32) for name in ID_NAMES}
        for name, values in self.ids.items():
            if values.shape != (n,):
                raise ModelError(f"the id array {name} has shape {values.shape}, the mesh {n} local elements")
        self.comm = self.mesh.GetComm()
        self._build_regions()

    # ---- regions -------------------------------------------------------------------------------------------------

    def _build_regions(self) -> None:
        local = np.stack([self.ids[k] for k in ID_NAMES], axis=1) if self.mesh.GetNE() else np.zeros((0, 4), np.int32)
        unique_rows, inverse = np.unique(local, axis=0, return_inverse=True)
        combos = {tuple(int(v) for v in row) for row in unique_rows}
        all_combos = sorted(set().union(*MPI.COMM_WORLD.allgather(combos)) if self.comm is None else
                            set().union(*_comm(self.comm).allgather(combos)))
        self.regions: list[Region] = []
        rows = self.data.get("element_types", {})
        for attribute, (type_id, material, constant, cs) in enumerate(all_combos, start=1):
            row = rows.get(str(type_id), rows.get(type_id))
            if row is None:
                raise ModelError(f"TYPE {type_id} has no row in the model data element_types")
            etype = library.element_type(row.get("element_type", 0))
            domain = library.domain_name(row.get("option1", 0))
            if domain not in etype.supported_domains:
                raise ModelError(f"TYPE {type_id}: the element type {etype.name} has no domain {domain}")
            order = int(row.get("option2", 1))
            if order < 1:
                raise ModelError(f"TYPE {type_id}: option2 (order) must be >= 1")
            self.regions.append(Region(attribute, type_id, material, constant, cs, etype, domain, order,
                                       bool(row.get("option3", 0))))
        index = {(r.type_id, r.material, r.constant, r.coordinate_system): r.attribute for r in self.regions}
        row_attribute = np.array([index[tuple(int(v) for v in row)] for row in unique_rows], dtype=np.int32)
        self.attributes = row_attribute[np.asarray(inverse).reshape(-1)] if len(local) else np.zeros(0, np.int32)
        for e, a in enumerate(self.attributes):
            self.mesh.SetAttribute(e, int(a))
        self.mesh.SetAttributes()
        dims = {r.element_type.dimension for r in self.regions}
        if dims != {self.mesh.Dimension()}:
            raise ModelError(f"element types of dimension {sorted(dims)} on a mesh of dimension {self.mesh.Dimension()}")

    def marker(self, regions: list[Region] | set[int]) -> Any:
        """An attribute marker (mfem.intArray) of the given regions (or attribute numbers)."""
        wanted = {r.attribute if isinstance(r, Region) else int(r) for r in regions}
        n = max(len(self.regions), self.mesh.attributes.Max() if self.mesh.attributes.Size() else 0)
        return mfem.intArray([1 if a in wanted else 0 for a in range(1, n + 1)])

    # ---- parameters ----------------------------------------------------------------------------------------------

    def region_scope(self, region: Region) -> dict[str, Any]:
        """The constants, material properties, real constants and expressions of a region (linear values)."""
        etype = region.element_type
        scope: dict[str, Any] = {"axisymmetric": region.axisymmetric}
        for name, text in etype.constants.items():
            scope[name] = ex.evaluate(text, scope)
        material = self.data.get("materials", {}).get(str(region.material), {})
        constants = self.data.get("constants", {}).get(str(region.constant), {})
        for name, p in etype.parameters.items():
            if region.domain not in p.domains or p.source in ("me", "mn"):
                continue
            source = material if p.source == "mat" else constants
            value = source.get(name, p.default)
            if value is None:
                continue  # undefined: an error only if a term of the region needs it
            scope[name] = _shaped(value, p.rank, name)
        for name, (text, doms, _rank) in etype.expressions.items():
            if region.domain not in doms:
                continue
            try:
                scope[name] = ex.evaluate(text, scope)
            except ex.ExpressionError:
                pass  # depends on an undefined parameter: an error only if used
        return scope

    def rotation(self, region: Region) -> np.ndarray | None:
        """The constant rotation of a region's elements, or None when they differ (or identity everywhere)."""
        if self.element_rotations is None:
            return None
        mask = self.attributes == region.attribute
        if not mask.any():
            return np.eye(3)
        r = self.element_rotations[mask].reshape(-1, 3, 3)
        return r[0] if np.allclose(r, r[0]) else None   # (local: Coefficients decides globally)


def _shaped(value: Any, rank: int, name: str) -> Any:
    """A number stands for a vector with equal components or an isotropic tensor."""
    a = np.asarray(value, dtype=float)
    if rank == 0:
        if a.ndim != 0:
            raise ModelError(f"the parameter {name} is a number, got {value!r}")
        return float(a)
    if rank == 1:
        return np.full(3, float(a)) if a.ndim == 0 else a.reshape(3)
    return np.eye(3) * float(a) if a.ndim == 0 else a.reshape(3, 3)


def _comm(comm: Any) -> Any:
    """The mpi4py communicator of a PyMFEM ParMesh."""
    return comm if hasattr(comm, "allgather") else MPI.COMM_WORLD
