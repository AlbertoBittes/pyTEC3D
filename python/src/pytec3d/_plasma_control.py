"""The control-coil currents that cancel the poloidal field at the target axis."""

from __future__ import annotations

from typing import Any

import numpy as np
from vtkmodules.util import numpy_support as vtknp
from vtkmodules.vtkCommonCore import reference
from vtkmodules.vtkCommonDataModel import vtkCellLocator

from . import mesh as meshes
from ._logging import get_logger
from ._plasma_context import PSI_GRADIENT, PlasmaContext, PlasmaPart

LOGGER = get_logger("pytec3d.algorithm")


class ControlCurrents(PlasmaPart):
    """Corrects the currents of the control coils on the solver mesh."""

    def __init__(self, context: PlasmaContext) -> None:
        super().__init__(context)
        self.reset()

    def reset(self) -> None:
        """Forget the current densities the corrections are added to."""
        self._base_density: np.ndarray | None = None
        self._b_target_cache: tuple[tuple[Any, ...], np.ndarray, np.ndarray] | None = None

    def correct(self) -> None:
        """Correct the control-coil currents so that the poloidal field at the target axis vanishes."""
        self._set_b_target_axis()
        self._compute_correction_currents()
        self._apply_control_currents()
        LOGGER.info(
            "Control currents: radial %.6g A, vertical %.6g A.",
            self.status["radial_correction_current"], self.status["vertical_correction_current"],
        )

    def _set_b_target_axis(self) -> None:
        """The poloidal field (B_R, B_Z) at the target axis, from the PSI gradient interpolated in its cell.

        Raises:
            ValueError: If the target point is outside the plasma region or at R <= 0.
        """
        chamber = self.plasma_region_mesh
        gradient = meshes.array_values(chamber, PSI_GRADIENT, "node")
        p = self.input_parameters
        target = tuple(float(p[f"target_central_axis_{axis}"]) for axis in "xyz")
        if target[0] <= 0.0:
            raise ValueError(f"The target axis must be at R > 0, got R = {target[0]}.")

        key = (id(chamber), chamber.GetNumberOfPoints(), chamber.GetNumberOfCells(), target)
        if self._b_target_cache is None or self._b_target_cache[0] != key:
            locator = vtkCellLocator()
            locator.SetDataSet(chamber)
            locator.BuildLocator()
            cell_id = int(locator.FindCell(list(target)))
            if cell_id < 0:
                raise ValueError(f"The target axis {target} is outside the plasma region.")
            cell = chamber.GetCell(cell_id)
            n = int(cell.GetNumberOfPoints())
            weights = [0.0] * n
            inside = cell.EvaluatePosition(
                list(target), [0.0, 0.0, 0.0], reference(0), [0.0, 0.0, 0.0], reference(0.0), weights  # type: ignore[arg-type]
            )
            if int(inside) < 0:
                raise ValueError(f"Cannot interpolate at the target axis {target} in cell {cell_id}.")
            ids = cell.GetPointIds()
            point_ids = np.array([ids.GetId(i) for i in range(n)], dtype=np.int64)
            self._b_target_cache = (key, point_ids, np.asarray(weights, dtype=float))
        _, point_ids, weights_np = self._b_target_cache

        d_psi = weights_np @ gradient[point_ids, :2]
        b_target = (float(-d_psi[1] / target[0]), float(d_psi[0] / target[0]))
        self.status["b_target_axis"] = b_target
        LOGGER.debug("Field at the target axis: B_R = %.6g, B_Z = %.6g.", *b_target)

    def _compute_correction_currents(self) -> None:
        """Radial and vertical correction currents cancelling the field at the target axis (2x2 linear system)."""
        p = self.input_parameters
        bradx, brady = float(p["bradx_value"]), float(p["brady_value"])
        bverx, bvery = float(p["bverx_value"]), float(p["bvery_value"])
        btx, bty = self.status["b_target_axis"]
        determinant = bradx * bvery - bverx * brady
        if abs(determinant) <= np.finfo(float).eps:
            radial = vertical = 0.0
        else:
            radial = (bverx * bty - bvery * btx) / determinant
            vertical = (brady * btx - bradx * bty) / determinant
        self.status.update(radial_correction_current=float(radial), vertical_correction_current=float(vertical))
        LOGGER.debug("Correction currents: radial %.6g A, vertical %.6g A.", radial, vertical)

    def _control_coils(self) -> list[dict[str, Any]]:
        """``input_parameters["control_coils"]``, checked: component name and the two gains of each coil."""
        coils = self.input_parameters.get("control_coils") or []
        if not isinstance(coils, list):
            raise TypeError("input_parameters['control_coils'] must be a list of dicts.")
        out = []
        for index, coil in enumerate(coils, start=1):
            if not isinstance(coil, dict):
                raise TypeError(f"control_coils[{index}] must be a dict, got {type(coil).__name__}.")
            component = str(coil.get("component", "")).strip()
            missing = [k for k in ("radial_gain", "vertical_gain") if k not in coil]
            if not component or missing:
                raise ValueError(f"control_coils[{index}] needs a 'component', 'radial_gain' and 'vertical_gain'.")
            out.append({"component": component, "radial_gain": float(coil["radial_gain"]),
                        "vertical_gain": float(coil["vertical_gain"])})
        return out

    def _apply_control_currents(self) -> None:
        """Add the correction current density of each control coil to the Js of its cells on the solver mesh.

        Raises:
            ValueError: If a coil cell has a constants row without (or with a zero) ``cross_section``.
        """
        coils = self._control_coils()
        if not coils:
            LOGGER.debug("No control coils.")
            return
        target = self.solver.model.mesh
        js_array = meshes.get_array(target, "Js", "elem")
        js = vtknp.vtk_to_numpy(js_array)
        radial = float(self.status["radial_correction_current"])
        vertical = float(self.status["vertical_correction_current"])

        in_coil = np.zeros(js.shape[0], dtype=bool)
        current = np.zeros(js.shape[0])
        for coil in coils:
            cells = meshes.array_values(target, coil["component"], "elem") == 1
            in_coil |= cells
            current[cells] += coil["radial_gain"] * radial + coil["vertical_gain"] * vertical
        cells = np.flatnonzero(in_coil)
        if cells.size == 0:
            LOGGER.debug("The control coils have no cells.")
            return

        constants_ids = meshes.array_values(target, "CONSTANT", "elem")[cells].astype(int)
        areas = {int(i): self.solver.model.real_constant(int(i), "cross_section") for i in np.unique(constants_ids)}
        missing = sorted(i for i, area in areas.items() if area is None)
        if missing:
            raise ValueError(f"The constants rows {missing} of control-coil cells have no 'cross_section'.")
        cell_areas = np.array([float(areas[i]) for i in constants_ids.tolist()])
        zero = np.abs(cell_areas) <= np.finfo(float).eps
        if np.any(zero):
            raise ValueError(f"The constants rows {np.unique(constants_ids[zero]).tolist()} have cross_section = 0.")

        if self._base_density is None or self._base_density.shape[0] != js.shape[0]:
            self._base_density = np.asarray(js[:, 2], dtype=float).copy()
        js[cells, 2] = self._base_density[cells] + current[cells] / cell_areas
        js_array.Modified()
