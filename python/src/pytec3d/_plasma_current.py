"""The plasma current density of the Grad-Shafranov profiles, and the halo currents."""

from __future__ import annotations

import numpy as np
from vtkmodules.util import numpy_support as vtknp

from . import mesh as meshes
from . import selection
from ._logging import get_logger
from ._plasma_context import MU_0, PlasmaContext, PlasmaPart
from ._plasma_geometry import PlasmaGeometry
from .errors import ConvergenceError

LOGGER = get_logger("pytec3d.algorithm")


class PlasmaCurrent(PlasmaPart):
    """Computes Js of the plasma cells, and AMPS of the halo wall points, of the plasma-region mesh."""

    def __init__(self, context: PlasmaContext, geometry: PlasmaGeometry) -> None:
        super().__init__(context)
        self._geometry = geometry

    def compute(self) -> None:
        """Compute the plasma current density Js of the PLASMA cells, and the halo currents AMPS on the wall.

        Toroidal: ``J_phi = lambda * (beta_p R / R0 g_p + (1 - beta_p) R0 / R g_F)``, with the profiles of the
        pressure ``g_p = (1 - psi_n^alpha_mp)^alpha_np`` and of F F' ``g_F = (1 - psi_n^alpha_mf)^alpha_nf``,
        ``psi_n`` the normalized flux of the cell and ``lambda`` scaling the total to ``plasma_current``. Poloidal:
        ``J_p = F'(psi) B_p`` from ``g_F``, as the halo currents.
        """
        chamber = self.plasma_region_mesh
        js_array = meshes.get_array(chamber, "Js", "elem")
        js = vtknp.vtk_to_numpy(js_array)
        psi_point = meshes.array_values(chamber, "PSI", "node")
        psi_cell = meshes.array_values(chamber, "PSIe", "elem")
        cell_gradient = self._geometry.cell_psi_gradient(chamber)
        radius = meshes.array_values(chamber, meshes.CENTROIDS_ARRAY, "elem")[:, 0]
        # Poloidal field: B_R = -dPSI/dZ / R, B_Z = dPSI/dR / R.
        b_r = -cell_gradient[:, 1] / radius
        b_z = cell_gradient[:, 0] / radius
        volume = meshes.array_values(chamber, meshes.SIZES_ARRAY, "elem")

        psi_axis = float(self.status["psi_magnetic_axis"])
        psi_min = float(self.status["psi_2_min"])
        psi_span = psi_min - psi_axis
        p = self.input_parameters
        if abs(psi_span) <= np.finfo(float).eps:
            self.status.update(total_plasma_current_before_scaling=0.0, plasma_current_scaling_lambda=0.0,
                               plasma_element_count=0)
            self._require_plasma(0)
            return

        beta = float(p["beta_p"])
        alpha_mp, alpha_np = float(p["alpha_mp"]), float(p["alpha_np"])
        alpha_mf = alpha_mp if p.get("alpha_mf") is None else float(p["alpha_mf"])
        alpha_nf = alpha_np if p.get("alpha_nf") is None else float(p["alpha_nf"])
        r0, af0 = float(p["R0"]), float(p["AF0"])
        target_current = float(p["plasma_current"])

        selection.select(chamber, "PLASMA", 1, location="elem")
        plasma = selection.selected_ids(chamber, "elem")
        self._require_plasma(plasma.size)

        psi_n = np.nan_to_num((psi_cell[plasma] - psi_axis) / psi_span, nan=0.0, posinf=1.0, neginf=0.0)
        psi_n = np.clip(psi_n, 0.0, 1.0)
        profile_p = np.power(np.maximum(1.0 - np.power(psi_n, alpha_mp), 0.0), alpha_np)
        one_minus_f = np.maximum(1.0 - np.power(psi_n, alpha_mf), 0.0)
        profile_f = np.power(one_minus_f, alpha_nf)
        density = beta * radius[plasma] / r0 * profile_p + (1.0 - beta) * (r0 / radius[plasma]) * profile_f
        total = float(np.sum(density * volume[plasma]))
        scale = target_current / total if abs(total) > np.finfo(float).eps else 0.0

        c_const = 2.0 * MU_0 * r0 * (1.0 - beta) * (psi_axis - psi_min) * scale / (alpha_nf + 1.0)
        f_value = np.sqrt(np.maximum(c_const * np.power(one_minus_f, alpha_nf + 1.0) + af0 * af0, 0.0))
        f_prime = (profile_f * (1.0 - beta) * r0 * scale) / f_value
        js[plasma, 0] = f_prime * b_r[plasma]
        js[plasma, 1] = f_prime * b_z[plasma]
        js[plasma, 2] = density * scale
        js_array.Modified()

        amps_array = chamber.GetPointData().GetArray("AMPS")
        halo_currents = (
            self.solver.model.mesh.GetMaxSpatialDimension() > 2
            and self._geometry.halo_active()
            and float(self.status["psi_2_min"]) < float(self.status["psi_min"])
        )
        if halo_currents and amps_array is not None and self._geometry.halo_node_groups:
            amps = vtknp.vtk_to_numpy(amps_array)
            angle_factor = float(p.get("extrusion_angle", 360.0)) / 360.0
            for path in self._geometry.halo_node_groups:
                if path.size <= 1:
                    continue
                # Current between two wall points: the change of the poloidal current function F along the wall.
                psi_seg = np.clip((psi_point[path] - psi_axis) / psi_span, 0.0, 1.0)
                integrand = np.power(np.maximum(1.0 - np.power(psi_seg, alpha_mf), 0.0), alpha_nf)
                integral = np.concatenate(([0.0], np.cumsum(0.5 * (integrand[:-1] + integrand[1:]) * np.diff(psi_seg))))
                f_const = 2.0 * MU_0 * r0 * (1.0 - beta) * psi_span * scale
                f_profile = np.sqrt(np.maximum(f_const * integral + af0 * af0, 0.0))
                half_currents = 0.5 * (2.0 * np.pi / MU_0) * (f_profile[:-1] - f_profile[1:]) * angle_factor
                np.add.at(amps, path[:-1], half_currents)
                np.add.at(amps, path[1:], half_currents)
            amps_array.Modified()

        self.status.update(
            total_plasma_current_before_scaling=total,
            plasma_current_scaling_lambda=float(scale),
            plasma_element_count=int(plasma.size),
        )
        LOGGER.info("Grad-Shafranov: %d plasma cells, I_raw = %.6g A, lambda = %.6g.", plasma.size, total, scale)

    def _require_plasma(self, cell_count: int) -> None:
        """Stop the Picard loop when a plasma current is requested but no cell carries it.

        Raises:
            ConvergenceError: If plasma_current is not zero and there is no plasma cell.
        """
        if cell_count == 0 and float(self.input_parameters["plasma_current"]) != 0.0:
            raise ConvergenceError(
                f"The plasma region is empty at Picard iteration {self.status['picard_iteration']} "
                f"(t = {self.solver.time_step['time']}, {self.status['separatrix_configuration']} configuration, "
                f"PSI_axis = {self.status['psi_magnetic_axis']}, PSI_2_min = {self.status['psi_2_min']})."
            )
