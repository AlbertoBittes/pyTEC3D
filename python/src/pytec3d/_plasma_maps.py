"""The toroidal maps between the plasma-region mesh and the solver mesh (2D, or the 3D torus)."""

from __future__ import annotations

import numpy as np
from vtkmodules.util import numpy_support as vtknp
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkPolyData, vtkStaticPointLocator, vtkUnstructuredGrid

from . import mesh as meshes
from . import model_edit, selection
from ._logging import get_logger
from ._plasma_context import OPTIONAL_LOADS, PlasmaContext, PlasmaPart, has_array
from ._typing import Location
from .coordinate_system import CylindricalCoordinateSystem, YAxisCylindricalCoordinateSystem

LOGGER = get_logger("pytec3d.algorithm")


class ToroidalMaps(PlasmaPart):
    """Carries arrays between the plasma-region mesh and the solver mesh, around the torus."""

    def __init__(self, context: PlasmaContext) -> None:
        super().__init__(context)
        self.reset()

    def reset(self) -> None:
        """Forget the maps."""
        self._nodes = np.zeros((0, 0), dtype=np.int64)
        self._cells = np.zeros((0, 0), dtype=np.int64)

    @staticmethod
    def build_slices(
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
        location = meshes.check_location(location)
        if extrusion_angle <= 0.0:
            raise ValueError("extrusion_angle must be positive.")
        if input_mesh.GetNumberOfCells() > 0 and input_mesh.GetMaxSpatialDimension() > 2:
            raise ValueError("The input mesh must be 2D.")
        coordinate_system = coordinate_system or YAxisCylindricalCoordinateSystem()
        if not isinstance(coordinate_system, CylindricalCoordinateSystem):
            raise ValueError("The toroidal maps need a cylindrical coordinate system.")

        if target_mesh.GetMaxSpatialDimension() > 2:
            if n_divisions is None or int(n_divisions) <= 0:
                raise ValueError("A 3D target mesh needs a positive n_divisions.")
            n_divisions = int(n_divisions)
            if location == "node":
                stations = np.linspace(0.0, float(extrusion_angle), n_divisions + 1)
            else:
                stations = (np.arange(n_divisions, dtype=np.float64) + 0.5) * (float(extrusion_angle) / n_divisions)
        else:
            stations = np.zeros(1)
        n_stations = stations.size

        inputs, input_ids = model_edit.to_local_coordinates(input_mesh, coordinate_system, location, True)
        targets, target_ids = model_edit.to_local_coordinates(target_mesh, coordinate_system, location, True)
        if inputs.size == 0:
            return np.empty((0, 1 + n_stations), dtype=np.int64)
        if targets.size == 0:
            raise ValueError("The target mesh has no selected points / cells to map to.")
        inputs = np.asarray(inputs, dtype=np.float64)
        targets = np.asarray(targets, dtype=np.float64)

        # Cartesian positions in the frame of the y-axis system: x = R cos(theta), y = Z, z = R sin(theta).
        target_theta = np.deg2rad(targets[:, 1])
        target_xyz = np.column_stack(
            (targets[:, 0] * np.cos(target_theta), targets[:, 2], targets[:, 0] * np.sin(target_theta))
        )
        locator_points = vtkPoints()
        locator_points.SetData(vtknp.numpy_to_vtk(target_xyz, deep=True))
        locator_data = vtkPolyData()
        locator_data.SetPoints(locator_points)
        locator = vtkStaticPointLocator()
        locator.SetDataSet(locator_data)
        locator.AutomaticOn()
        locator.BuildLocator()

        theta = np.deg2rad(stations)
        n_inputs = inputs.shape[0]
        queries = np.empty((n_inputs * n_stations, 3))
        queries[:, 0] = (inputs[:, 0, None] * np.cos(theta)[None, :]).ravel()
        queries[:, 1] = np.broadcast_to(inputs[:, 2, None], (n_inputs, n_stations)).ravel()
        queries[:, 2] = (inputs[:, 0, None] * np.sin(theta)[None, :]).ravel()
        nearest = np.fromiter((locator.FindClosestPoint(q) for q in queries), dtype=np.int64, count=len(queries))

        mapping = np.empty((n_inputs, 1 + n_stations), dtype=np.int64)
        mapping[:, 0] = input_ids
        mapping[:, 1:] = np.asarray(target_ids)[nearest].reshape(n_inputs, n_stations)
        return mapping

    def ensure(self) -> None:
        """Build the point and cell toroidal maps between the plasma-region mesh and the solver mesh, once."""
        if self._nodes.size and self._cells.size:
            return
        LOGGER.debug("Building the toroidal maps.")
        chamber = self.plasma_region_mesh
        target = self.solver.model.mesh
        divisions = int(self.input_parameters.get("n_toroidal_divisions", -1))
        if target.GetMaxSpatialDimension() > 2 and divisions <= 0:
            raise ValueError("input_parameters['n_toroidal_divisions'] must be positive for a 3D solver mesh.")
        if divisions <= 0:
            divisions = 1
        angle = float(self.input_parameters.get("extrusion_angle", 360.0))

        selection.select(target, "PLASMA_REGION", 1, location="elem")
        selection.nsle(target)
        selection.select(chamber, "PLASMA_REGION", 1, location="elem")
        self._nodes = self.build_slices(chamber, target, "node", angle, divisions)
        self._cells = self.build_slices(chamber, target, "elem", angle, divisions)

    def _map(self, location: Location) -> tuple[np.ndarray, np.ndarray]:
        self.ensure()
        mapping = self._nodes if location == "node" else self._cells
        return np.asarray(mapping[:, 0], dtype=np.int64), np.asarray(mapping[:, 1:], dtype=np.int64)

    def average(self, array_name: str, location: Location, component: int | None = None) -> None:
        """Average an array of the solver mesh over the toroidal stations into the plasma-region mesh.

        Args:
            array_name: Array present on both meshes.
            location: ``"node"`` or ``"elem"``.
            component: Component of a vector array; all of them when None.

        Raises:
            MissingArrayError: If the array is missing on a mesh.
            ValueError: If ``component`` is out of range.
        """
        location = meshes.check_location(location)
        sources, targets = self._map(location)
        chamber_array = meshes.get_array(self.plasma_region_mesh, array_name, location)
        chamber = vtknp.vtk_to_numpy(chamber_array)
        model = meshes.array_values(self.solver.model.mesh, array_name, location)
        if chamber.ndim == 1:
            chamber[sources] = np.mean(model[targets], axis=1)
        else:
            for c in self._components(chamber, component, array_name):
                chamber[sources, c] = np.mean(model[targets, c], axis=1)
        chamber_array.Modified()

    def project(self, array_name: str, location: Location, component: int | None = None) -> None:
        """Copy an array of the plasma-region mesh to every toroidal station of the solver mesh.

        A nodal load (:data:`OPTIONAL_LOADS`, the halo currents ``AMPS``) is the load of the whole sector: it is not
        copied but shared among the node stations (trapezoid weights), so that the sector receives it once.

        Same arguments and errors as :meth:`average`, except for an optional load: when the solver mesh does
        not have it (no element type has the field it loads) nothing is projected.
        """
        location = meshes.check_location(location)
        if array_name in OPTIONAL_LOADS and not has_array(self.solver.model.mesh, array_name, location):
            LOGGER.debug("No '%s' array on the solver mesh (no field takes it): not projected.", array_name)
            return
        sources, targets = self._map(location)
        chamber = meshes.array_values(self.plasma_region_mesh, array_name, location)
        model_array = meshes.get_array(self.solver.model.mesh, array_name, location)
        model = vtknp.vtk_to_numpy(model_array)
        flat_targets = targets.reshape(-1)
        valid = flat_targets >= 0
        if not np.any(valid):
            return
        flat_targets = flat_targets[valid]
        if array_name in OPTIONAL_LOADS and chamber.ndim == 1 and targets.shape[1] > 1:
            # A nodal load of the chamber is the current of the whole sector: shared among the node stations with
            # the trapezoid weights (1/(2n) on the two end stations, 1/n inside), so that the sector receives it
            # once, also when the end stations are coupled by cyclic symmetry (the load of a slave node is carried
            # to its master).
            n = targets.shape[1] - 1
            weights = np.full(targets.shape[1], 1.0 / n)
            weights[[0, -1]] = 0.5 / n
            shares = (chamber[sources, np.newaxis] * weights[np.newaxis, :]).reshape(-1)[valid]
            model[flat_targets] = 0.0
            np.add.at(model, flat_targets, shares)
            model_array.Modified()
            return
        if chamber.ndim == 1:
            model[flat_targets] = np.broadcast_to(chamber[sources, np.newaxis], targets.shape).reshape(-1)[valid]
        else:
            for c in self._components(chamber, component, array_name):
                projected = np.broadcast_to(chamber[sources, c][:, np.newaxis], targets.shape).reshape(-1)[valid]
                model[flat_targets, c] = projected
        model_array.Modified()

    @staticmethod
    def _components(values: np.ndarray, component: int | None, array_name: str) -> list[int]:
        """All the components of a vector array, or the one asked for."""
        if component is None:
            return list(range(values.shape[1]))
        if not 0 <= component < values.shape[1]:
            raise ValueError(f"Component {component} out of range for array '{array_name}'.")
        return [component]

    def swap_projected_js_components(self) -> None:
        """On a 3D solver mesh, turn the projected (R, Z, phi) components of Js into global Cartesian ones."""
        target = self.solver.model.mesh
        if target.GetMaxSpatialDimension() <= 2:
            return
        _, targets = self._map("elem")
        js_array = meshes.get_array(target, "Js", "elem")
        js = vtknp.vtk_to_numpy(js_array)
        if js.ndim != 2 or js.shape[1] < 3:
            raise ValueError("Js must be a vector array.")
        cells = targets.reshape(-1)
        cells = cells[cells >= 0]
        if cells.size == 0:
            return
        js[cells, :] = js[cells][:, [0, 2, 1]]
        selection.select(target, selection.ID, np.unique(cells), location="elem")
        model_edit.map_vector_field_to_global_components(
            target, "Js", YAxisCylindricalCoordinateSystem(), "elem", selected_only=True
        )
        js_array.Modified()
