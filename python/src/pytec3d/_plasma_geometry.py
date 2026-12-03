"""The plasma region: magnetic axis, X point, limiter, separatrix, plasma cells and halo wall paths."""

from __future__ import annotations

import numpy as np
from vtkmodules.util import numpy_support as vtknp
from vtkmodules.vtkCommonDataModel import vtkDataObject, vtkUnstructuredGrid
from vtkmodules.vtkFiltersCore import vtkPointDataToCellData
from vtkmodules.vtkFiltersGeneral import vtkGradientFilter

from . import mesh as meshes
from . import selection
from ._logging import get_logger
from ._plasma_context import OPTIONAL_LOADS, PSI_GRADIENT, PSI_HESSIAN, PlasmaContext, PlasmaPart, has_array

LOGGER = get_logger("pytec3d.algorithm")


class PlasmaGeometry(PlasmaPart):
    """Finds the plasma from the flux PSI of the plasma-region mesh."""

    def __init__(self, context: PlasmaContext) -> None:
        super().__init__(context)
        self.reset()

    def reset(self) -> None:
        """Forget the halo paths and the wall graph."""
        self.halo_node_groups: tuple[np.ndarray, ...] = ()
        self._halo_boundary: tuple[np.ndarray, dict[int, np.ndarray]] | None = None

    def compute_psi_derivatives(self) -> None:
        """Store the PSI gradient and Hessian (``vtkGradientFilter``) as point arrays of the plasma-region mesh."""
        chamber = self.plasma_region_mesh
        gradient = vtkGradientFilter()
        gradient.SetInputData(chamber)
        gradient.SetInputScalars(vtkDataObject.FIELD_ASSOCIATION_POINTS, "PSI")
        gradient.SetResultArrayName(PSI_GRADIENT)
        gradient.SetComputeGradient(True)
        gradient.Update()
        gradient_array = gradient.GetOutput().GetPointData().GetArray(PSI_GRADIENT)
        if gradient_array is None:
            raise RuntimeError("Failed to compute the PSI gradient.")

        hessian = vtkGradientFilter()
        hessian.SetInputConnection(gradient.GetOutputPort())
        hessian.SetInputScalars(vtkDataObject.FIELD_ASSOCIATION_POINTS, PSI_GRADIENT)
        hessian.SetResultArrayName(PSI_HESSIAN)
        hessian.SetComputeGradient(True)
        hessian.Update()
        hessian_array = hessian.GetOutput().GetPointData().GetArray(PSI_HESSIAN)
        if hessian_array is None:
            raise RuntimeError("Failed to compute the PSI Hessian.")

        point_data = chamber.GetPointData()
        for array in (gradient_array, hessian_array):
            point_data.RemoveArray(array.GetName())
            point_data.AddArray(array)

    def _set_psi_magnetic_axis(self) -> None:
        """The magnetic axis: the point of largest PSI."""
        chamber = self.plasma_region_mesh
        psi = meshes.array_values(chamber, "PSI", "node")
        axis = int(np.argmax(psi))
        psi_axis = float(psi[axis])
        point = tuple(float(v) for v in meshes.points(chamber)[axis])
        self.status.update(
            psi_magnetic_axis=psi_axis, psi_max=psi_axis, magnetic_axis_node_id=axis, magnetic_axis=point
        )
        LOGGER.debug("Magnetic axis at (%.4g, %.4g, %.4g), PSI = %.6g.", *point, psi_axis)

    def _check_x_point(self) -> None:
        """The X point: among the PSI saddle points (det(Hessian) < 0), the one of smallest |grad PSI|.

        Raises:
            ValueError: If PSI has no saddle point.
        """
        chamber = self.plasma_region_mesh
        psi = meshes.array_values(chamber, "PSI", "node")
        hessian = meshes.array_values(chamber, PSI_HESSIAN, "node")
        gradient = meshes.array_values(chamber, PSI_GRADIENT, "node")
        if hessian.ndim != 2 or hessian.shape[1] != 9:
            raise ValueError(f"The PSI Hessian must have 9 components, got shape {hessian.shape}.")
        # Row-major tensor: [xx, xy, xz, yx, yy, yz, zx, zy, zz].
        determinant = hessian[:, 0] * hessian[:, 4] - hessian[:, 1] * hessian[:, 3]
        saddles = np.flatnonzero(np.isfinite(determinant) & (determinant < 0.0))
        if saddles.size == 0:
            raise ValueError("PSI has no saddle point: no X point.")
        if gradient.ndim != 2 or gradient.shape[1] < 2:
            raise ValueError(f"The PSI gradient must have at least 2 components, got shape {gradient.shape}.")
        magnitude = np.sqrt(np.square(gradient[:, 0]) + np.square(gradient[:, 1]))
        saddles = saddles[np.isfinite(magnitude[saddles])]
        if saddles.size == 0:
            raise ValueError("The PSI gradient is not finite at any saddle point.")
        x_point = int(saddles[int(np.argmin(magnitude[saddles]))])
        point = tuple(float(v) for v in meshes.points(chamber)[x_point])
        self.status.update(last_psi_x_point=float(psi[x_point]), x_point_node_id=x_point, x_point=point)
        LOGGER.debug("X point at (%.4g, %.4g, %.4g), PSI = %.6g.", *point, psi[x_point])

    def _check_limiter(self) -> None:
        """The limiter point: the wall point of largest PSI, among those where the poloidal field turns as in the core.

        Raises:
            ValueError: If the plasma-region mesh has no boundary point.
        """
        chamber = self.plasma_region_mesh
        psi = meshes.array_values(chamber, "PSI", "node")
        selection.select_all(chamber, location="elem")
        selection.nsel_ext(chamber)
        candidates = selection.selected_ids(chamber, "node")
        if candidates.size == 0:
            raise ValueError("The plasma region has no boundary point to be a limiter.")

        # Drop the divertor / private-flux points, where (r - r_axis) . grad(PSI) has the sign opposite to the core's.
        gradient = meshes.array_values(chamber, PSI_GRADIENT, "node")
        coordinates = meshes.points(chamber)
        axis = int(self.status.get("magnetic_axis_node_id", -1))
        psi_x = self.status.get("last_psi_x_point")
        if 0 <= axis < chamber.GetNumberOfPoints():
            reference_psi = float(psi_x) if psi_x is not None else float(psi.max())
            core_sign = 1.0 if reference_psi >= psi[axis] else -1.0
            radial = coordinates[candidates, :2] - coordinates[axis, :2]
            alignment = radial[:, 0] * gradient[candidates, 0] + radial[:, 1] * gradient[candidates, 1]
            outward = core_sign * alignment > 0.0
            if np.any(outward):
                candidates = candidates[outward]

        limiter = int(candidates[int(np.argmax(psi[candidates]))])
        point = tuple(float(v) for v in coordinates[limiter])
        self.status.update(last_psi_limiter=float(psi[limiter]), limiter_node_id=limiter, limiter_point=point)
        LOGGER.debug("Limiter at (%.4g, %.4g, %.4g), PSI = %.6g.", *point, psi[limiter])

    def halo_active(self) -> bool:
        """A halo is requested: limiter configuration, halo_delta1 > 0, from t0_halo on."""
        return (
            self.status["separatrix_configuration"] == "limiter"
            and float(self.input_parameters.get("halo_delta1", 0.0)) > 0.0
            and self.solver.time_step["time"] >= float(self.input_parameters.get("t0_halo", 0.0))
        )

    def find(self) -> None:
        """Find the axis, X point and limiter, the last closed flux surface (``psi_min``), the halo boundary
        (``psi_2_min``), and mark the plasma cells.

        Raises:
            ValueError: If halo_delta1 is negative, or no X point / limiter is found.
        """
        self._reset_plasma_components()
        self._set_psi_magnetic_axis()
        self._check_x_point()
        self._check_limiter()
        psi_limiter = float(self.status["last_psi_limiter"])
        psi_x_point = float(self.status["last_psi_x_point"])
        if psi_limiter > psi_x_point:
            self.status.update(psi_min=psi_limiter, separatrix_configuration="limiter")
        else:
            self.status.update(psi_min=psi_x_point, separatrix_configuration="X-point")

        delta1 = float(self.input_parameters.get("halo_delta1", 0.0))
        if delta1 < 0.0:
            raise ValueError("input_parameters['halo_delta1'] must not be negative.")
        if self.halo_active():
            delta2 = float(self.input_parameters.get("halo_delta2", 0.0))
            t0 = float(self.input_parameters.get("t0_halo", 0.0))
            scale = delta1 * (1.0 + (self.solver.time_step["time"] - t0) * delta2)
            psi_min, psi_max = self.status["psi_min"], self.status["psi_max"]
            self.status["psi_2_min"] = psi_min - scale * (psi_max - psi_min)
        else:
            self.status["psi_2_min"] = self.status["psi_min"]
        self._identify_plasma_region()
        LOGGER.info(
            "Separatrix: %s, PSI_min = %.6g, PSI_2_min = %.6g, PSI_axis = %.6g.",
            self.status["separatrix_configuration"], self.status["psi_min"], self.status["psi_2_min"],
            self.status["psi_magnetic_axis"],
        )

    def _reset_plasma_components(self) -> None:
        """PLASMA = 1, AMPS = 0, Js = 0 on the whole plasma-region mesh."""
        chamber = self.plasma_region_mesh
        for name, location, value in (("PLASMA", "elem", 1), ("AMPS", "node", 0.0), ("Js", "elem", 0.0)):
            if name in OPTIONAL_LOADS and not has_array(chamber, name, location):  # type: ignore[arg-type]
                continue
            array = meshes.get_array(chamber, name, location)  # type: ignore[arg-type]
            vtknp.vtk_to_numpy(array)[...] = value
            array.Modified()

    @staticmethod
    def _grow_from_axis(chamber: vtkUnstructuredGrid, axis_node: int, candidate: np.ndarray) -> np.ndarray:
        """The ``candidate`` cells connected to the magnetic axis through shared points (as APEC).

        From the cells around the axis point, repeat NSLE, ESLN (any point) and the restriction to the candidates until
        the selection stops growing.

        Returns:
            Mask of the connected cells (none when no candidate touches the axis point).
        """
        axis_point = np.zeros(chamber.GetNumberOfPoints(), dtype=bool)
        axis_point[axis_node] = True
        selection.apply_mask(chamber, axis_point, "node", "s")
        selection.esln(chamber, all_nodes=False, mode="s")
        selection.apply_mask(chamber, candidate, "elem", "r")
        count = int(np.count_nonzero(selection.selection_mask(chamber, "elem")))
        while count:
            selection.nsle(chamber, "s")
            selection.esln(chamber, all_nodes=False, mode="s")
            selection.apply_mask(chamber, candidate, "elem", "r")
            grown = int(np.count_nonzero(selection.selection_mask(chamber, "elem")))
            if grown == count:
                break
            count = grown
        return selection.selection_mask(chamber, "elem").astype(bool) if count else np.zeros(candidate.size, bool)

    def _identify_plasma_region(self) -> None:
        """PLASMA = 1 on the cells that carry plasma current, 0 elsewhere; with a halo, find the halo wall paths.

        One search for the core and the halo, bounded by ``psi_2_min`` (the limiter or X-point flux, or the halo
        boundary), the same as APEC:

        1. candidates: the cells whose cell flux PSIe is inside ``psi_2_min`` (a cell crossing the boundary, e.g. at the
           limiter or along the separatrix, carries current as its PSIe says);
        2. the private flux region is excluded by the field rotation: a cell where PSI does not fall away from the
           magnetic axis, ``(r_c - r_axis) . grad(PSI)`` with the sign of the core reversed (cell gradient of
           :meth:`cell_psi_gradient`), is beyond the X point, on field lines not connected to the plasma. A test of
           the cell alone: it does not depend on the X-point flux being above or below the saddle flux of the mesh.
           The cells around the axis point are never dropped (the O point is inside them, where the field is too
           small to have a direction);
        3. the candidates connected to the magnetic axis through shared points (:meth:`_grow_from_axis`): islands
           elsewhere in the chamber are dropped.

        The halo wall paths are the wall points of these cells: the interface between the plasma region and the wall.

        Raises:
            ValueError: If a halo is requested but psi_2_min >= psi_min.
        """
        chamber = self.plasma_region_mesh
        psi_2_min, psi_min = float(self.status["psi_2_min"]), float(self.status["psi_min"])
        halo_requested = self.halo_active()
        if halo_requested and psi_2_min >= psi_min:
            raise ValueError("psi_2_min must be below psi_min to identify the plasma region with a halo.")
        self.halo_node_groups = ()

        axis = int(self.status.get("magnetic_axis_node_id", -1))
        if axis < 0:
            return
        psi_axis = float(meshes.array_values(chamber, "PSI", "node")[axis])
        boundary = psi_2_min
        inward = 1.0 if psi_axis >= boundary else -1.0
        candidate = inward * (meshes.array_values(chamber, "PSIe", "elem") - boundary) >= 0.0
        # PSI rising away from the axis (falling for a core of PSI minimum): the private flux region. The cells around
        # the axis point are kept: the O point is inside them, where the field is too small to have a direction.
        gradient = self.cell_psi_gradient(chamber)
        radial = meshes.array_values(chamber, meshes.CENTROIDS_ARRAY, "elem")[:, :2] - meshes.points(chamber)[axis, :2]
        offsets, connectivity = meshes.cell_connectivity(chamber)
        cell_of_entry = np.repeat(np.arange(chamber.GetNumberOfCells()), np.diff(offsets))
        around_axis = np.bincount(cell_of_entry, weights=connectivity == axis, minlength=chamber.GetNumberOfCells()) > 0
        candidate &= (inward * (radial[:, 0] * gradient[:, 0] + radial[:, 1] * gradient[:, 1]) <= 0.0) | around_axis
        plasma = self._grow_from_axis(chamber, axis, candidate)
        if not np.all(plasma):
            selection.apply_mask(chamber, ~plasma, "elem", "s")
            selection.set_value_on_selection(chamber, "PLASMA", 0, location="elem")

        if halo_requested:
            # Wall points of the plasma cells, as ordered paths along the wall.
            selection.select(chamber, "PLASMA", 1, location="elem")
            selection.nsle(chamber)
            wall_points, adjacency = self.halo_boundary_graph()
            halo_points = np.intersect1d(selection.selected_ids(chamber, "node"), wall_points, assume_unique=True)
            self.halo_node_groups = self._orient_halo_node_groups(
                self._connected_node_groups(halo_points, adjacency),
                meshes.points(chamber),
                self.status["magnetic_axis"],
                float(self.input_parameters["plasma_current"]),
            )
        LOGGER.debug(
            "Plasma region: %d cells (boundary PSI = %.6g), %d halo group(s).",
            int(np.count_nonzero(plasma)), boundary, len(self.halo_node_groups),
        )

    def halo_boundary_graph(self) -> tuple[np.ndarray, dict[int, np.ndarray]]:
        """The wall of the plasma region as a graph of points (computed once)."""
        if self._halo_boundary is None:
            chamber = self.plasma_region_mesh
            selection.select_all(chamber)
            self._halo_boundary = selection.external_node_adjacency(chamber)
        return self._halo_boundary

    @staticmethod
    def _connected_node_groups(nodes: np.ndarray, adjacency: dict[int, np.ndarray]) -> tuple[np.ndarray, ...]:
        """Split points into the paths they form along the wall graph, each ordered from one end to the other.

        Returns:
            The paths, sorted by their first point.

        Raises:
            ValueError: If a group branches or closes on itself.
        """
        nodes = np.unique(np.asarray(nodes, dtype=np.int64).reshape(-1))
        if nodes.size <= 1:
            return (nodes,) if nodes.size else ()

        def neighbours_of(node: int) -> list[int]:
            return adjacency[node].tolist() if node in adjacency else []

        selected = set(nodes.tolist())
        visited: set[int] = set()
        groups: list[np.ndarray] = []
        for start in nodes.tolist():
            if start in visited:
                continue
            stack, component = [start], []
            visited.add(start)
            while stack:
                node = stack.pop()
                component.append(node)
                for neighbour in neighbours_of(node):
                    if neighbour in selected and neighbour not in visited:
                        visited.add(neighbour)
                        stack.append(neighbour)
            if len(component) <= 2:
                groups.append(np.asarray(component, dtype=np.int64))
                continue

            members = set(component)
            neighbours = {node: [n for n in neighbours_of(node) if n in members] for node in component}
            if any(len(n) > 2 for n in neighbours.values()):
                raise ValueError("A halo point group branches: it cannot be ordered as one path along the wall.")
            ends = [node for node, n in neighbours.items() if len(n) == 1]
            if len(ends) != 2:
                raise ValueError("A halo point group is not an open path along the wall.")
            ordered = [min(ends)]
            previous = -1
            while True:
                following = [n for n in neighbours[ordered[-1]] if n != previous and n not in ordered]
                if not following:
                    break
                previous = ordered[-1]
                ordered.append(following[0])
            if len(ordered) != len(component):
                raise ValueError("A halo point group is not a simple path along the wall.")
            groups.append(np.asarray(ordered, dtype=np.int64))
        return tuple(sorted(groups, key=lambda group: int(group[0])))

    @staticmethod
    def _orient_halo_node_groups(
        groups: tuple[np.ndarray, ...],
        coordinates: np.ndarray,
        axis_point: tuple[float, float, float],
        plasma_current: float,
    ) -> tuple[np.ndarray, ...]:
        """Orient each path: clockwise around the axis for a positive plasma current, counterclockwise otherwise."""
        if not groups or plasma_current == 0.0:
            return groups
        axis_xy = np.asarray(axis_point[:2], dtype=float)
        clockwise_wanted = plasma_current > 0.0
        oriented = []
        for group in groups:
            if group.size > 1:
                xy = np.asarray(coordinates[group, :2], dtype=float) - axis_xy
                cross = xy[:-1, 0] * xy[1:, 1] - xy[:-1, 1] * xy[1:, 0]
                dot = np.einsum("ij,ij->i", xy[:-1], xy[1:])
                turn = float(np.sum(np.arctan2(cross, dot)))
                if abs(turn) > np.finfo(float).eps and (turn < 0.0) != clockwise_wanted:
                    group = group[::-1].copy()
            oriented.append(group)
        return tuple(oriented)

    @staticmethod
    def cell_psi_gradient(chamber: vtkUnstructuredGrid) -> np.ndarray:
        """The PSI gradient of the cells: the point gradient (:meth:`compute_psi_derivatives`) averaged on each cell."""
        meshes.get_array(chamber, PSI_GRADIENT, "node")
        averaging = vtkPointDataToCellData()
        averaging.SetInputData(chamber)
        averaging.SetProcessAllArrays(False)
        averaging.AddPointDataArray(PSI_GRADIENT)
        averaging.Update()
        return vtknp.vtk_to_numpy(averaging.GetOutput().GetCellData().GetArray(PSI_GRADIENT))
