"""What the parts of the plasma algorithm share (see algorithm.py): the solver, the parameters, the status, the mesh."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

import numpy as np

from ._typing import Location
from .errors import SolverStateError

if TYPE_CHECKING:
    from vtkmodules.vtkCommonDataModel import vtkUnstructuredGrid

    from .solver import Solver

MU_0 = 4.0e-7 * np.pi

#: Point arrays of the PSI gradient and Hessian computed on the plasma-region mesh.
PSI_GRADIENT = "__pytec3d_psi_gradient__"
PSI_HESSIAN = "__pytec3d_psi_hessian__"
#: Load arrays the algorithm writes only when the solver mesh has them, i.e. when an element type of the model has
#: the field they load (AMPS: the nodal current of the solid-conductor voltage V).
OPTIONAL_LOADS = frozenset({"AMPS"})

#: Default input parameters; override them in :attr:`Algorithm.input_parameters`.
DEFAULT_INPUT_PARAMETERS: dict[str, Any] = {
    # Target position of the magnetic axis (x = R, y = Z).
    "target_central_axis_x": 0.0,
    "target_central_axis_y": 0.0,
    "target_central_axis_z": 0.0,
    # Major radius and Grad-Shafranov profiles: (1 - psi_n^alpha_mp)^alpha_np of the pressure term (beta_p R / R0),
    # (1 - psi_n^alpha_mf)^alpha_nf of the F F' term ((1 - beta_p) R0 / R); alpha_mf / alpha_nf None: the same as
    # alpha_mp / alpha_np.
    "R0": 0.0,
    "alpha_mp": 1.0001,
    "alpha_np": 0.83197,
    "alpha_mf": None,
    "alpha_nf": None,
    "beta_p": 0.0,
    "AF0": 5.3 * 6.2,
    "plasma_current": 0.0,
    # Picard iterations.
    "max_picard_iterations": 1,
    "tolerance_value": 1e-6,
    # Relaxation of PSI between Picard iterations: PSI <- (1 - w) PSI_old + w PSI_new, starting from w = relaxation
    # at each time step; w is multiplied by relaxation_factor (down to relaxation_min) when the solved flux comes
    # back to the one of two iterations before (2-cycle), or when max |dPSI| has not reached a new minimum in
    # stall_iterations iterations (stall), and divided by it (up to relaxation) when max |dPSI| has decreased at
    # each of the last stall_iterations iterations (0: no stall test, no recovery). relaxation_min = relaxation keeps
    # w fixed.
    "relaxation": 1.0,
    "relaxation_min": 0.1,
    "relaxation_factor": 0.5,
    "stall_iterations": 5,
    # Field at the target axis of a unit radial / vertical correction current.
    "bradx_value": 0.0,
    "brady_value": 0.0,
    "bverx_value": 0.0,
    "bvery_value": 0.0,
    # Meshes and toroidal extrusion of a 3D solver mesh.
    "equilibrium_mesh": "",
    "static_mesh": "",
    "evolution_mesh": "",
    "extrusion_angle": 360.0,
    "n_toroidal_divisions": -1,
    # Halo: psi_2_min = psi_min - delta1 * (1 + (t - t0) * delta2) * (psi_max - psi_min), from t0_halo on.
    "halo_delta1": 0.0,
    "halo_delta2": 0.0,
    "t0_halo": 0.0,
    # Control coils: each coil gets I = radial_gain * I_radial + vertical_gain * I_vertical, as a current density
    # I / cross_section added to the Js of its cells (component array of that name).
    "control_coils": [
        {"component": "PFC_2", "radial_gain": 1.0, "vertical_gain": 0.0},
        {"component": "PFC_3", "radial_gain": 0.0, "vertical_gain": 1.0},
        {"component": "PFC_4", "radial_gain": 0.0, "vertical_gain": 1.0},
        {"component": "PFC_5", "radial_gain": -1.0, "vertical_gain": 0.0},
    ],
}

#: Initial status; :attr:`Algorithm.status` holds the results of the last iteration.
DEFAULT_STATUS: dict[str, Any] = {
    "psi_magnetic_axis": 0.0,
    "psi_max": 0.0,
    "psi_min": 0.0,
    "psi_2_min": 0.0,
    "magnetic_axis_node_id": -1,
    "limiter_node_id": -1,
    "x_point_node_id": -1,
    "magnetic_axis": (0.0, 0.0, 0.0),
    "b_target_axis": (0.0, 0.0),
    "last_psi_limiter": 0.0,
    "last_psi_x_point": 0.0,
    "separatrix_configuration": "uninitialized",
    "limiter_point": (np.nan, np.nan, np.nan),
    "x_point": (np.nan, np.nan, np.nan),
    "flux_norm": np.nan,
    "flux_tolerance": np.nan,
    "relaxation": 1.0,
    "oscillation": "",
    "radial_correction_current": 0.0,
    "vertical_correction_current": 0.0,
    "total_plasma_current_before_scaling": 0.0,
    "plasma_current_scaling_lambda": 0.0,
    "plasma_element_count": 0,
    "picard_iteration": 0,
    "converged": False,
}


def has_array(mesh: vtkUnstructuredGrid, name: str, location: Location) -> bool:
    data = mesh.GetPointData() if location == "node" else mesh.GetCellData()
    return data.GetArray(name) is not None


class PlasmaContext:
    """The state shared by the parts of the algorithm."""

    def __init__(self, solver: Solver) -> None:
        self.solver = solver
        self.input_parameters: dict[str, Any] = copy.deepcopy(DEFAULT_INPUT_PARAMETERS)
        self.status: dict[str, Any] = copy.deepcopy(DEFAULT_STATUS)
        self.plasma_region_mesh: vtkUnstructuredGrid | None = None


class PlasmaPart:
    """Base class of the parts of the algorithm: they read and write the shared context."""

    def __init__(self, context: PlasmaContext) -> None:
        self._context = context

    @property
    def solver(self) -> Solver:
        return self._context.solver

    @property
    def input_parameters(self) -> dict[str, Any]:
        return self._context.input_parameters

    @property
    def status(self) -> dict[str, Any]:
        return self._context.status

    @property
    def plasma_region_mesh(self) -> vtkUnstructuredGrid:
        if self._context.plasma_region_mesh is None:
            raise SolverStateError("The plasma-region mesh is not set.")
        return self._context.plasma_region_mesh
