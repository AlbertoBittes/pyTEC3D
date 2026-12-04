"""Plasma equilibrium and evolution: Picard iterations of the free-boundary Grad-Shafranov problem.

The plasma lives on the *plasma-region mesh*: a 2D (R, Z) mesh of the PLASMA_REGION cells. The solver mesh is
that same 2D mesh or a 3D torus built by revolving it about the y axis; toroidal maps then carry the plasma current
density from the plasma-region mesh to the solver mesh (projection) and the poloidal flux back (toroidal average).

Each Picard iteration:

1. finds the magnetic axis (PSI maximum), the X point (PSI saddle) and the limiter point, and from them the last closed
   flux surface; the cells inside it, connected to the axis, are the plasma (``PLASMA`` cell array);
2. computes the plasma current density ``Js`` from the Grad-Shafranov profiles of p and F (``alpha_mp``,
   ``alpha_np``, ``alpha_mf``, ``alpha_nf``, ``beta_p``), scaled to the target ``plasma_current``,
   and, in a limiter configuration with a halo, the halo
   currents ``AMPS`` along the plasma-region wall;
3. for an equilibrium, corrects the control-coil currents so that the field at the target axis is zero;
4. projects ``Js`` and ``AMPS`` to the solver mesh, solves, and averages the new flux ``PSI`` back;
5. stops when the largest change of PSI is below ``tolerance_value``; otherwise relaxes PSI and PSIe towards the
   previous iterate, ``(1 - w) PSI_old + w PSI_new``, with ``w`` halved when the iterations oscillate or stall.

Arrays read: ``PLASMA_REGION``, ``PLASMA``, ``Js``, ``CONSTANT``, the control-coil component arrays and
``cell_centroids`` / ``cell_volume`` (cells); ``PSI`` and the vector potential ``A`` (points). ``AMPS`` (points) is
optional: the mesh only has it when an element type has the field it loads (the voltage ``V`` of a solid conductor);
without it there are no halo currents.

The parts: :mod:`pytec3d._plasma_maps` (toroidal maps), :mod:`pytec3d._plasma_geometry` (axis, X point, limiter, plasma
region), :mod:`pytec3d._plasma_current` (Grad-Shafranov current), :mod:`pytec3d._plasma_control` (control coils); here,
the Picard loop.
"""

from __future__ import annotations

import contextlib
import copy
import csv
import math
import os
import time
from collections import deque
from typing import TYPE_CHECKING, Any

import numpy as np
from vtkmodules.util import numpy_support as vtknp
from vtkmodules.vtkCommonDataModel import vtkUnstructuredGrid

from . import mesh as meshes
from . import model_edit, selection
from ._logging import get_logger
from ._plasma_context import (
    DEFAULT_INPUT_PARAMETERS,
    DEFAULT_STATUS,
    MU_0,
    OPTIONAL_LOADS,
    PSI_GRADIENT,
    PSI_HESSIAN,
    PlasmaContext,
    PlasmaPart,
    has_array,
)
from ._plasma_control import ControlCurrents
from ._plasma_current import PlasmaCurrent
from ._plasma_geometry import PlasmaGeometry
from ._plasma_maps import ToroidalMaps
from ._typing import Location
from .coordinate_system import CylindricalCoordinateSystem, YAxisCylindricalCoordinateSystem
from .errors import ConvergenceError, SolverStateError

if TYPE_CHECKING:
    from .solver import Solver

__all__ = ["DEFAULT_INPUT_PARAMETERS", "DEFAULT_STATUS", "DIAGNOSTICS_SUFFIX", "MU_0", "OPTIONAL_LOADS",
           "PSI_GRADIENT", "PSI_HESSIAN", "Algorithm"]

LOGGER = get_logger("pytec3d.algorithm")

#: The diagnostics CSV of the Picard iterations, in the output folder of the solver: <mesh_name><suffix>.
DIAGNOSTICS_SUFFIX = "_iteration_diagnostics.csv"


class Algorithm(PlasmaPart):
    """Plasma equilibrium and evolution solves driving a :class:`~pytec3d.Solver`.

    The algorithm only uses the public API of the solver (its model, ``time_step``, ``solve()``)::

        solver = Solver()
        solver.read_model("ITER_2D.vtu")
        solver.model.read_json("model_data.json")
        solver.load_model_into_solver()

        algorithm = Algorithm(solver)
        algorithm.input_parameters["R0"] = 6.2
        algorithm.equilibrium_solve()

    Attributes:
        solver: The solver the algorithm drives.
        input_parameters: Parameters of the algorithm (:data:`DEFAULT_INPUT_PARAMETERS`).
        status: Results of the last iteration (:data:`DEFAULT_STATUS`).
    """

    def __init__(self, solver: Solver, input_parameters: dict[str, Any] | None = None) -> None:
        """Create the algorithm for a solver.

        Args:
            solver: The solver whose model the algorithm drives.
            input_parameters: Overrides of :data:`DEFAULT_INPUT_PARAMETERS`.
        """
        super().__init__(PlasmaContext(solver))
        self._maps = ToroidalMaps(self._context)
        self._geometry = PlasmaGeometry(self._context)
        self._current = PlasmaCurrent(self._context, self._geometry)
        self._control = ControlCurrents(self._context)
        if input_parameters:
            self.input_parameters.update(input_parameters)
        self.reset()

    def reset(self) -> None:
        """Forget the iterations: status, previous flux, cached maps and graphs (the plasma-region mesh stays)."""
        self.status = copy.deepcopy(DEFAULT_STATUS)
        self._first_absolute_iteration = True
        self._previous_flux: np.ndarray | None = None
        self._previous_cell_flux: np.ndarray | None = None
        self._solved_fluxes: deque[np.ndarray] = deque(maxlen=2)
        self._flux_norms: list[float] = []
        self._relaxation_time: float | None = None
        for part in (self._maps, self._geometry, self._control):
            part.reset()

    @property
    def input_parameters(self) -> dict[str, Any]:
        """The parameters of the algorithm (:data:`DEFAULT_INPUT_PARAMETERS`)."""
        return self._context.input_parameters

    @input_parameters.setter
    def input_parameters(self, value: dict[str, Any]) -> None:
        self._context.input_parameters = value

    @property
    def status(self) -> dict[str, Any]:
        """The results of the last iteration (:data:`DEFAULT_STATUS`)."""
        return self._context.status

    @status.setter
    def status(self, value: dict[str, Any]) -> None:
        self._context.status = value

    @property
    def plasma_region_mesh(self) -> vtkUnstructuredGrid:
        """The 2D mesh of the plasma region, where the plasma is computed.

        Set it from a 2D mesh with a ``PLASMA_REGION`` cell array: a copy of its PLASMA_REGION cells is kept.
        :meth:`equilibrium_solve` sets it from the solver mesh when it is not set.

        Raises:
            SolverStateError: When reading it before it is set, or setting it twice.
            ValueError: When the mesh has no PLASMA_REGION cell.
        """
        return super().plasma_region_mesh

    @plasma_region_mesh.setter
    def plasma_region_mesh(self, value: vtkUnstructuredGrid) -> None:
        if self._context.plasma_region_mesh is not None:
            raise SolverStateError("The plasma-region mesh is already set.")
        source = vtkUnstructuredGrid()
        source.DeepCopy(meshes.check_grid(value))
        selection.select(source, "PLASMA_REGION", 1, location="elem")
        cells = selection.selected_ids(source, "elem")
        if cells.size == 0:
            raise ValueError("The mesh has no PLASMA_REGION cell.")
        extracted = vtkUnstructuredGrid.SafeDownCast(selection._extract_cells(source, cells))
        if extracted is None or extracted.GetNumberOfCells() == 0:
            raise ValueError("Failed to extract the PLASMA_REGION cells.")
        selection.select_all(extracted, location="elem")
        selection.nsle(extracted)
        self._context.plasma_region_mesh = extracted
        self._maps.reset()
        self._geometry.reset()

    @staticmethod
    def build_toroidal_slices(
        input_mesh: vtkUnstructuredGrid,
        target_mesh: vtkUnstructuredGrid,
        location: Location = "node",
        extrusion_angle: float = 360.0,
        n_divisions: int | None = None,
        coordinate_system: CylindricalCoordinateSystem | None = None,
    ) -> np.ndarray:
        """Map the selected points / cells of a 2D mesh to their images on a target mesh around the torus.

        Each selected entity of ``input_mesh`` is revolved about the axis of ``coordinate_system`` to the toroidal
        stations of the target, and matched with the nearest selected entity of ``target_mesh``.

        Args:
            input_mesh: The 2D (R, Z) mesh.
            target_mesh: The target mesh: the same 2D mesh, or the 3D torus.
            location: ``"node"`` (points) or ``"elem"`` (cell centroids).
            extrusion_angle: Toroidal extent of a 3D target, degrees.
            n_divisions: Number of cells along the torus of a 3D target. A 3D target has ``n_divisions + 1`` point
                stations or ``n_divisions`` cell stations; a 2D target one.
            coordinate_system: The cylindrical system of the torus; :class:`YAxisCylindricalCoordinateSystem` by
                default.

        Returns:
            Shape (selected inputs, 1 + stations): the input id, then the matched target id at each station.

        Raises:
            ValueError: On an invalid argument, a 3D input mesh, or an empty target selection.
        """
        return ToroidalMaps.build_slices(
            input_mesh, target_mesh, location, extrusion_angle, n_divisions, coordinate_system
        )

    def toroidal_average(self, array_name: str, location: Location, component: int | None = None) -> None:
        """Average an array of the solver mesh over the toroidal stations into the plasma-region mesh.

        Args:
            array_name: Array present on both meshes.
            location: ``"node"`` or ``"elem"``.
            component: Component of a vector array; all of them when None.

        Raises:
            MissingArrayError: If the array is missing on a mesh.
            ValueError: If ``component`` is out of range.
        """
        self._maps.average(array_name, location, component)

    def toroidal_projection(self, array_name: str, location: Location, component: int | None = None) -> None:
        """Copy an array of the plasma-region mesh to every toroidal station of the solver mesh.

        A nodal load (:data:`OPTIONAL_LOADS`, the halo currents ``AMPS``) is the load of the whole sector: it is not
        copied but shared among the node stations (trapezoid weights), so that the sector receives it once.

        Same arguments and errors as :meth:`toroidal_average`, except for an optional load: when the solver mesh does
        not have it (no element type has the field it loads) nothing is projected.
        """
        self._maps.project(array_name, location, component)

    def calculate_poloidal_flux(self) -> None:
        """Update ``Ae``, ``PSI`` and ``PSIe`` on the solver mesh from the vector potential ``A``.

        Raises:
            MissingArrayError: If the point array ``A`` is missing.
        """
        target = self.solver.model.mesh
        meshes.get_array(target, "A", "node")
        model_edit.element_solution(target, "A")
        model_edit.poloidal_flux(target, YAxisCylindricalCoordinateSystem())

    def _compute_psi_derivatives(self) -> None:
        """Store the PSI gradient and Hessian (``vtkGradientFilter``) as point arrays of the plasma-region mesh."""
        self._geometry.compute_psi_derivatives()

    def find_separatrix(self) -> None:
        """Find the axis, X point and limiter, the last closed flux surface (``psi_min``), the halo boundary
        (``psi_2_min``), and mark the plasma cells.

        Raises:
            ValueError: If halo_delta1 is negative, or no X point / limiter is found.
        """
        self._geometry.find()

    def compute_jplasma_gradshafranov(self) -> None:
        """Compute the plasma current density Js of the PLASMA cells, and the halo currents AMPS on the wall.

        Toroidal: ``J_phi = lambda * (beta_p R / R0 g_p + (1 - beta_p) R0 / R g_F)``, with the profiles of the
        pressure ``g_p = (1 - psi_n^alpha_mp)^alpha_np`` and of F F' ``g_F = (1 - psi_n^alpha_mf)^alpha_nf``,
        ``psi_n`` the normalized flux of the cell and ``lambda`` scaling the total to ``plasma_current``. Poloidal:
        ``J_p = F'(psi) B_p`` from ``g_F``, as the halo currents.
        """
        self._current.compute()

    def control_currents(self) -> None:
        """Correct the control-coil currents so that the poloidal field at the target axis vanishes."""
        self._control.correct()

    def check_convergence(self) -> bool:
        """Compare PSI with the PSI the iteration started from: converged when ``max |dPSI| <= tolerance_value``.

        ``max |dPSI|`` is the fixed-point residual, whatever the relaxation. When not converged, PSI and PSIe of the
        plasma-region mesh are relaxed towards the previous iterate (:meth:`_relax_flux`). The first call only stores
        PSI and returns False.
        """
        chamber = self.plasma_region_mesh
        psi = meshes.array_values(chamber, "PSI", "node").copy()
        psi_cell = meshes.array_values(chamber, "PSIe", "elem").copy() if has_array(chamber, "PSIe", "elem") else None
        tolerance = float(self.input_parameters["tolerance_value"])
        self.status["flux_tolerance"] = tolerance
        if self._first_absolute_iteration or self._previous_flux is None:
            self._previous_flux, self._previous_cell_flux = psi, psi_cell
            self.status.update(flux_norm=np.nan, converged=False)
            return False
        if self._previous_flux.size != psi.size:
            raise ValueError("PSI changed size between two iterations.")
        flux_norm = float(np.max(np.abs(psi - self._previous_flux)))
        converged = flux_norm <= tolerance
        self.status.update(flux_norm=flux_norm, converged=converged)
        LOGGER.info("Convergence: max |dPSI| = %.6g, tolerance %.6g: %s.", flux_norm, tolerance,
                    "converged" if converged else "not converged")
        if converged:
            self.status["oscillation"] = ""
            self._previous_flux, self._previous_cell_flux = psi, psi_cell
        else:
            self._detect_oscillation(psi, flux_norm)
            self._relax_flux(psi, psi_cell)
        return converged

    def _reset_relaxation(self) -> None:
        """Start a time step from w = relaxation, with no oscillation history (kept across calls at the same time)."""
        p = self.input_parameters
        relaxation, minimum = float(p["relaxation"]), float(p["relaxation_min"])
        factor, stall = float(p["relaxation_factor"]), int(p["stall_iterations"])
        if not 0.0 < relaxation <= 1.0 or not 0.0 < minimum <= 1.0:
            raise ValueError("input_parameters['relaxation'] and ['relaxation_min'] must be in (0, 1].")
        if not 0.0 < factor < 1.0:
            raise ValueError("input_parameters['relaxation_factor'] must be in (0, 1).")
        if stall < 0:
            raise ValueError("input_parameters['stall_iterations'] must not be negative.")
        time_now = float(self.solver.time_step["time"])
        if self._relaxation_time == time_now:
            return
        self._relaxation_time = time_now
        self._solved_fluxes.clear()
        self._flux_norms = []
        self.status.update(relaxation=relaxation, oscillation="")

    def _detect_oscillation(self, psi: np.ndarray, flux_norm: float) -> None:
        """Reduce the relaxation factor when the iterations oscillate or stall, raise it back when they converge.

        2-cycle: the solved PSI comes back within half its last change to the one of two iterations before. Stall:
        ``max |dPSI|`` has not gone below its earlier minimum in the last ``stall_iterations`` iterations (a slow but
        monotone convergence is not a stall). Recovery: ``max |dPSI|`` has decreased at each of the last
        ``stall_iterations`` iterations, so a reduced factor does not slow down the rest of the convergence. After a
        change of the factor the history restarts, so the next one needs new evidence.
        """
        p = self.input_parameters
        oscillation = ""
        if len(self._solved_fluxes) == 2:
            change = float(np.max(np.abs(psi - self._solved_fluxes[-1])))
            if change > float(self.status["flux_tolerance"]) and \
                    float(np.max(np.abs(psi - self._solved_fluxes[0]))) < 0.5 * change:
                oscillation = "2-cycle"
        stall = int(p["stall_iterations"])
        self._flux_norms.append(flux_norm)
        if not oscillation and stall > 0 and len(self._flux_norms) > stall and \
                min(self._flux_norms[-stall:]) >= min(self._flux_norms[:-stall]):
            oscillation = "stall"
        self._solved_fluxes.append(psi)

        relaxation = float(self.status["relaxation"])
        minimum, initial, factor = float(p["relaxation_min"]), float(p["relaxation"]), float(p["relaxation_factor"])
        recent = self._flux_norms[-1 - stall:]
        converging = stall > 0 and len(recent) == stall + 1 and all(b < a for a, b in zip(recent, recent[1:]))
        if oscillation and relaxation > minimum:
            relaxation = max(minimum, relaxation * factor)
            self._solved_fluxes.clear()
            self._flux_norms = []
            LOGGER.warning("Picard %s detected (max |dPSI| = %.6g): relaxation reduced to %.4g.",
                           oscillation, flux_norm, relaxation)
        elif not oscillation and converging and relaxation < initial:
            relaxation = min(initial, relaxation / factor)
            self._solved_fluxes.clear()
            self._flux_norms = []
            LOGGER.info("Picard converging (max |dPSI| = %.6g): relaxation raised to %.4g.", flux_norm, relaxation)
        elif oscillation:
            LOGGER.info("Picard %s detected (max |dPSI| = %.6g) at the minimum relaxation %.4g.",
                        oscillation, flux_norm, relaxation)
        self.status.update(relaxation=relaxation, oscillation=oscillation)

    def _relax_flux(self, psi: np.ndarray, psi_cell: np.ndarray | None) -> None:
        """PSI <- (1 - w) PSI_old + w PSI on the plasma-region mesh (PSIe too), and store it as the next start.

        PSI and PSIe are linear in the field, so the relaxed PSIe is the cell flux of the relaxed field; the axis,
        X point, limiter and plasma region of the next iteration all come from the relaxed flux.
        """
        chamber = self.plasma_region_mesh
        w = float(self.status["relaxation"])
        if w < 1.0 and self._previous_flux is not None:
            psi = w * psi + (1.0 - w) * self._previous_flux
            values = [("PSI", "node", psi)]
            if psi_cell is not None and self._previous_cell_flux is not None:
                psi_cell = w * psi_cell + (1.0 - w) * self._previous_cell_flux
                values.append(("PSIe", "elem", psi_cell))
            for name, location, relaxed in values:
                array = meshes.get_array(chamber, name, location)  # type: ignore[arg-type]
                vtknp.vtk_to_numpy(array)[...] = relaxed
                array.Modified()
        self._previous_flux, self._previous_cell_flux = psi, psi_cell

    def _diagnostics_path(self) -> str:
        from pytec3d.solver import OUTPUT_DIRECTORY
        directory = os.path.join(os.getcwd(), OUTPUT_DIRECTORY)
        os.makedirs(directory, exist_ok=True)
        return os.path.join(directory, self.solver.model.mesh_name + DIAGNOSTICS_SUFFIX)

    def _clear_diagnostics(self) -> None:
        if self.solver.rank == 0:
            with contextlib.suppress(FileNotFoundError):
                os.remove(self._diagnostics_path())

    def _diagnostics_row(self) -> dict[str, Any]:
        """One CSV row of the status; points become one column per coordinate."""
        row: dict[str, Any] = {
            "time": float(self.solver.time_step["time"]),
            "picard_iteration": int(self.status["picard_iteration"]),
            "flux_metric": float(self.status["flux_norm"]),
            "flux_threshold": float(self.status["flux_tolerance"]),
            "converged": bool(self.status["converged"]),
        }
        expanded = {"magnetic_axis": "magnetic_axis", "limiter_point": "limiter", "x_point": "x_point",
                    "b_target_axis": "b_target_axis"}
        for key, value in self.status.items():
            if key in ("picard_iteration", "converged", "flux_norm", "flux_tolerance"):
                continue
            if key in expanded:
                for axis, coordinate in zip("xyz", value, strict=False):
                    row[f"{expanded[key]}_{axis}"] = float(coordinate)
            else:
                row[key] = value
        return row

    def _append_diagnostics(self) -> None:
        """Append the status to the diagnostics CSV (rank 0); NaN is written as an empty field."""
        if self.solver.rank != 0:
            return
        row = {k: "" if isinstance(v, float) and math.isnan(v) else v for k, v in self._diagnostics_row().items()}
        path = self._diagnostics_path()
        new_file = not os.path.exists(path) or os.path.getsize(path) == 0
        with open(path, "a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            if new_file:
                writer.writeheader()
            writer.writerow(row)

    def _run_picard_loop(self, label: str, equilibrium: bool) -> bool:
        """The Picard iterations shared by the equilibrium and evolution solves.

        Raises:
            ConvergenceError: If PSI does not converge within ``max_picard_iterations``.
        """
        max_iterations = max(1, int(self.input_parameters["max_picard_iterations"]))
        self.status["converged"] = False
        if self._first_absolute_iteration:
            self._maps.ensure()
            self._geometry.halo_boundary_graph()
        self._reset_relaxation()

        for iteration in range(1, max_iterations + 1):
            self.status["picard_iteration"] = iteration
            LOGGER.info("%s Picard iteration %d/%d (t = %g).", label, iteration, max_iterations,
                        self.solver.time_step["time"])
            started = time.perf_counter()
            if self._first_absolute_iteration:
                self.check_convergence()
            else:
                self._compute_psi_derivatives()
                self.find_separatrix()
                self.compute_jplasma_gradshafranov()
                if equilibrium:
                    self.control_currents()

            self.toroidal_projection("Js", "elem")
            self._maps.swap_projected_js_components()
            self.toroidal_projection("AMPS", "node")
            self.solver.solve(output_fields=False)
            self.calculate_poloidal_flux()
            self.toroidal_average("PSI", "node")
            self.toroidal_average("PSIe", "elem")

            converged = self.check_convergence() or (not equilibrium and self._first_absolute_iteration)
            self.status["converged"] = converged
            self._append_diagnostics()
            self._first_absolute_iteration = False
            LOGGER.info("%s Picard iteration %d done in %.2f s.", label, iteration, time.perf_counter() - started)
            if converged:
                self.solver.compute_output_fields()
                LOGGER.info("%s solve converged at iteration %d (max |dPSI| = %s).", label, iteration,
                            self.status["flux_norm"])
                return True

        raise ConvergenceError(
            f"The {label.lower()} solve did not converge in {max_iterations} Picard iterations "
            f"(last max |dPSI| = {self.status['flux_norm']})."
        )

    def _require_session(self, what: str) -> None:
        if not self.solver.is_loaded:
            raise SolverStateError(f"No solver session: call solver.load_model_into_solver() before {what}().")

    def equilibrium_solve(self) -> bool:
        """Iterate the free-boundary equilibrium, with control currents, until PSI converges.

        The plasma-region mesh is taken from the solver mesh if it is not set.

        Returns:
            True (it raises otherwise).

        Raises:
            SolverStateError: If the model is not loaded into a solver session.
            ConvergenceError: If PSI does not converge within ``max_picard_iterations``.
        """
        LOGGER.info("Starting the equilibrium solve.")
        self._require_session("equilibrium_solve")
        if self._first_absolute_iteration:
            self._clear_diagnostics()
        if self._context.plasma_region_mesh is None:
            self.plasma_region_mesh = self.solver.model.mesh
        return self._run_picard_loop("Equilibrium", equilibrium=True)

    def evolution_solve(self) -> bool:
        """Iterate one time step of the plasma evolution (no control currents) until PSI converges.

        The first call only initializes the flux and returns after one solve.

        Returns:
            True (it raises otherwise).

        Raises:
            SolverStateError: If the model is not loaded or the plasma-region mesh is not set.
            ConvergenceError: If PSI does not converge within ``max_picard_iterations``.
        """
        LOGGER.info("Starting the evolution solve.")
        self._require_session("evolution_solve")
        if self._first_absolute_iteration:
            self._clear_diagnostics()
        return self._run_picard_loop("Evolution", equilibrium=False)
