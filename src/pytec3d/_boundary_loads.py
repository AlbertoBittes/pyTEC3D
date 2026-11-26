"""Natural boundary conditions of a loaded model, the MFEM way: boundary fluxes on **boundary attributes** (level 2 of
the analysis setup, docs/design_pymfem_api.md), the counterpart of the essential conditions (_boundary_conditions.py).

A flux is one of the formulation's ``boundary_fluxes`` (the element library: its physical name, the DOF field whose
test functions it loads, its sign): ``set_boundary_flux(model, "J_in", g, boundary=...)`` adds ``sign * int g .
trace(w) dS`` over the boundary elements of the attributes to the right-hand side of the field (times ``dl`` in 2D, as
the kernels: the out-of-plane length, or ``2 pi r lz`` axisymmetric), interior boundary elements included. By the
field's space, MFEM's boundary linear forms on the attribute marker:

* H1 scalar (V, PHI): g a scalar, ``BoundaryLFIntegrator`` - the flux density entering (``J_in``, ``B_in``);
* H1 vector (component blocks: nodal A): g a 3D vector (in the field's components: Cartesian, or r, phi, z), its
  component per block, ``BoundaryLFIntegrator`` each;
* ND (edge A): g a 3D vector, its tangential trace, ``VectorFEDomainLFIntegrator`` on the boundary trace elements -
  a surface current density ``K_s`` (no normal: no orientation needed);
* RT: g a scalar, the normal trace ``w . n``, ``VectorFEBoundaryFluxLFIntegrator`` - oriented by the boundary
  elements (outward on the exterior; generated ones as generated).

The value is a density (a number or a 3D vector, or a vectorized function of the coordinates: :class:`Recorder`);
with ``total=True`` a scalar flux's number is a total over the attributes, spread uniformly (g = total / int dl dS).
Entries in the order they are set: on an attribute set twice for the same flux, the later one; None frees the
attributes. Assembled once per layout (again after a refinement or a change), added to F at every step. Analysis
data: not in the model files.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._boundary_conditions import BoundaryConditions, Recorder
from ._logging import Log
from ._mfem import mfem
from .errors import ModelError

#: The log of the boundary loads.
LOGGER = Log.get("pytec3d.selection")


@dataclass
class Load:
    """One boundary flux on boundary attributes."""

    #: The flux's name (the library's ``boundary_fluxes``).
    flux: str
    #: The boundary attributes, increasing.
    attributes: tuple[int, ...]
    #: The value: a number, a 3D vector or a function of the coordinates (a density), or a number (a total).
    value: Any
    #: Whether the value is a total over the attributes.
    total: bool


class BoundaryLoads:
    """The boundary fluxes of a loaded model (see the module documentation)."""

    def __init__(self, model: Any) -> None:
        """Create the boundary loads of a model, none set.

        Args:
            model: The loaded model.
        """
        #: The model.
        self.model = model
        #: The loads, in the order they were set.
        self.loads: list[Load] = []
        #: The assembled loads: the layout they were assembled for and (block index, true DOF vector) pairs.
        self._assembled: tuple[Any, list[tuple[int, Any]]] | None = None

    def set(self, flux: str, value: Any, boundary: Any, total: bool = False) -> None:
        """Set a boundary flux on boundary attributes (None frees them).

        Args:
            flux: The flux's name (``J_in``, ``K_s``).
            value: A density - a number (a scalar flux) or a 3D vector (a vector flux), or a function of the
                coordinates (n, sdim) -> (n,) or (n, 3) -, a total with ``total=True`` (a number), or None.
            boundary: A boundary attribute set name, a boundary attribute, or a list of either.
            total: The value is a total over the attributes (scalar fluxes).

        Raises:
            ModelError: If the formulation has no such flux (or its field exists nowhere), the attributes are
                unknown, or the value does not fit the flux.
        """
        etype = self.model.element_type
        if flux not in etype.boundary_fluxes:
            raise ModelError(f"{etype.name} has no boundary flux {flux!r} (its fluxes: "
                             f"{sorted(etype.boundary_fluxes) or 'none'})")
        spec = etype.boundary_fluxes[flux]
        if spec.field not in self.model._layout.fields:
            raise ModelError(f"boundary flux {flux}: the field {spec.field} exists in no region of the model")
        if value is not None:
            self._check(flux, spec.rank, value, total)
        attributes = self.model._boundary_conditions.attributes(boundary)
        kept = []
        for load in self.loads:   # the attributes set again (or freed) leave the earlier loads of the flux
            if load.flux == flux:
                rest = tuple(a for a in load.attributes if a not in attributes)
                if not rest:
                    continue
                if rest != load.attributes:
                    load = Load(load.flux, rest, load.value, load.total)
            kept.append(load)
        if value is not None:
            kept.append(Load(flux, attributes, value, bool(total)))
        self.loads = kept
        self._assembled = None
        LOGGER.debug("Boundary flux %s on boundary attributes %s: %s.", flux, list(attributes),
                     "freed" if value is None else ("a total" if total else "a density"))

    @staticmethod
    def _check(flux: str, rank: int, value: Any, total: bool) -> None:
        """Check a value against the rank of its flux.

        Raises:
            ModelError: If it does not fit.
        """
        if total and (rank != 0 or callable(value) or np.ndim(value) != 0):
            raise ModelError(f"boundary flux {flux}: a total is a number, of a scalar flux")
        if callable(value):
            return
        shape = np.shape(value)
        if rank == 0 and shape != ():
            raise ModelError(f"boundary flux {flux}: a scalar flux takes a number or a function, not shape {shape}")
        if rank == 1 and shape != (3,):
            raise ModelError(f"boundary flux {flux}: a vector flux takes a 3D vector or a function, not shape {shape}")

    def vectors(self) -> list[tuple[int, Any]]:
        """The assembled loads: per loaded block, its right-hand side contribution (true DOFs). Collective.

        Returns:
            (block index, mfem.Vector of the block's true DOFs) pairs; empty without loads.
        """
        layout = self.model._layout
        if self._assembled is None or self._assembled[0] is not layout:
            out: dict[int, Any] = {}
            for load in self.loads:
                spec = self.model.element_type.boundary_fluxes[load.flux]
                for block in layout.field_blocks(spec.field):
                    t = self._assemble(block, load, spec.sign, spec.rank)
                    if block.index in out:
                        out[block.index] += t
                    else:
                        out[block.index] = t
            self._assembled = (layout, sorted(out.items()))
        return self._assembled[1]

    def _assemble(self, block: Any, load: Load, sign: int, rank: int) -> Any:
        """The true-DOF vector of one load on one block: sign * int g dl . trace(w) over its attributes.
        Collective."""
        scale = float(sign)
        if load.total:
            area = self._integral(load.attributes)
            if area <= 0.0:
                raise ModelError(f"boundary flux {load.flux}: the attributes {list(load.attributes)} have no area")
            scale /= area
        value = load.value
        if callable(value):
            def density(x: np.ndarray) -> np.ndarray:
                v = np.asarray(value(x), dtype=float)
                return v.reshape(len(x)) if rank == 0 else v.reshape(len(x), -1)
        else:
            fixed = np.asarray(value, dtype=float)

            def density(x: np.ndarray) -> np.ndarray:
                return np.broadcast_to(fixed, (len(x),) + fixed.shape)

        def function(x: np.ndarray) -> np.ndarray:
            v = scale * density(x)
            dl = self._dl(x)
            return v * dl if rank == 0 else v * dl[:, None]

        constant = None if callable(value) else scale * np.asarray(value, dtype=float)
        return self._linear_form(block, load.attributes, function, constant, rank)

    def _integral(self, attributes: tuple[int, ...]) -> float:
        """int dl dS over the boundary elements of the attributes (over the ranks). Collective."""
        fes = self.model._spaces.space("h1", 1)
        t = self._form(fes, attributes, lambda c: mfem.BoundaryLFIntegrator(c), self._dl, 0, None, 1.0)
        ones = mfem.Vector(np.ones(t.Size()))   # (the H1 functions sum to one: the sum of the true entries)
        return float(self.model.comm.allreduce(float(t * ones) if t.Size() else 0.0))

    def _linear_form(self, block: Any, attributes: tuple[int, ...], function: Callable[[np.ndarray], np.ndarray],
                     constant: np.ndarray | None, rank: int) -> Any:
        """The true-DOF vector of the trace integral of a block (see the module documentation). Collective."""
        fec = block.field.fec
        sdim = self.model.mesh.SpaceDimension()
        if fec == "ND":
            return self._form(block.fes, attributes, lambda c: mfem.VectorFEDomainLFIntegrator(c), function, sdim,
                              None, constant)
        if fec == "RT":
            return self._form(block.fes, attributes, lambda c: mfem.VectorFEBoundaryFluxLFIntegrator(c), function, 0,
                              None, constant)
        k = None   # H1: a scalar flux, or the block's component of a vector one
        if rank == 1:
            k = BoundaryConditions.component_index(block.component)
            if constant is not None:
                constant = np.asarray(constant)[k]
        return self._form(block.fes, attributes, lambda c: mfem.BoundaryLFIntegrator(c), function, 0, k, constant)

    def _form(self, fes: Any, attributes: tuple[int, ...], make: Callable[[Any], Any],
              function: Callable[[np.ndarray], np.ndarray], vdim: int, k: int | None, constant: Any) -> Any:
        """Assemble ``make(coefficient)`` on the boundary attributes of a space. The coefficient: ``constant * dl``
        when both are constant (a planar or 3D formulation), else the function's values (Recorder: two passes).
        Collective.

        Args:
            fes: The space.
            attributes: The boundary attributes.
            make: The integrator of a coefficient.
            function: The integrand's coefficient at points (n, sdim) -> (n,) or (n, 3), dl included.
            vdim: 0 for a scalar coefficient, else its vector dimension (the space dimension).
            k: A scalar coefficient's component of vector values (None: scalar values).
            constant: The constant density (scaled), or None.

        Returns:
            The true-DOF vector (mfem.Vector).
        """
        model = self.model
        marker = model._boundary_conditions.marker(attributes)
        lz = self._constant_dl()
        recorder = None
        kept: list[Any] = []
        if constant is not None and lz is not None:
            c = np.asarray(constant, dtype=float) * lz
            if vdim:
                v = np.zeros(vdim)
                v[: min(vdim, c.size)] = c.reshape(-1)[:vdim]
                kept.append(mfem.Vector(v))
                coefficient = mfem.VectorConstantCoefficient(kept[-1])
            else:
                coefficient = mfem.ConstantCoefficient(float(c))
        else:
            recorder = Recorder(function, model.mesh.SpaceDimension(), vdim, k)
            coefficient = recorder.coefficient
        form = mfem.ParLinearForm(fes)
        form.AddBoundaryIntegrator(make(coefficient), marker)
        for replay in (False, True) if recorder is not None else (True,):
            if recorder is not None:
                recorder.start(replay)
            form.Assemble()
        return form.ParallelAssemble()

    def _constant_dl(self) -> float | None:
        """dl when it is a constant: 1 in 3D, lz planar; None axisymmetric 2D (2 pi r lz)."""
        etype = self.model.element_type
        if etype.geometry != "planar":
            return 1.0
        return None if etype.axisymmetric else float(self.model.lz)

    def _dl(self, x: np.ndarray) -> np.ndarray:
        """dl at points (n, sdim): 1 in 3D, lz planar, 2 pi r lz axisymmetric 2D (r = x)."""
        lz = self._constant_dl()
        if lz is not None:
            return np.full(len(x), lz)
        return 2.0 * np.pi * np.asarray(x)[:, 0] * float(self.model.lz)
