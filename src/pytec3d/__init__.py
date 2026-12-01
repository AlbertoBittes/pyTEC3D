"""pyTEC3D: low-frequency electromagnetic finite elements on MFEM (PyMFEM), in Python.

* :mod:`pytec3d.system` - :class:`~pytec3d.system.LinearSystem` and :class:`~pytec3d.system.NonlinearSystem`
  (Newton), the analysis (formulation, order, ``load_model``, ``time_step``, solves, output);
* :mod:`pytec3d.model` - :class:`~pytec3d.model.Model`, the mesh, its arrays and the model data;
* :mod:`pytec3d.selection` - selections (elements, boundary elements, vertices), attributes, attribute sets,
  generated boundaries, boundary conditions, loads, values, probes, integrals;
* :mod:`pytec3d.periodic` - :class:`~pytec3d.periodic.PeriodicBoundary`;
* :mod:`pytec3d.circuit` - :class:`~pytec3d.circuit.Circuit`, the circuits of the coils and conductors (modified
  nodal analysis: sources, resistors, inductors, capacitors, coils in series and in parallel);
* :mod:`pytec3d.locate` - :class:`~pytec3d.locate.PointLocator`, field values at physical points (probes);
* :mod:`pytec3d.convert` - the mesh format converter (ANSYS .cdb, VTU, Gmsh -> the model files);
* :mod:`pytec3d.coordinate_system` - Cartesian, cylindrical and spherical coordinate systems;
* :mod:`pytec3d.errors` - the exceptions.

The log: :func:`set_log_level` (or ``PYTEC3D_LOG_LEVEL``), on MPI rank 0, as pyTEC3D 0.5; the log file and the tables
of a run are the system's (``LinearSystem(..., log_file=...)``, ``PYTEC3D_LOG_FILE``).

Importing this package does not import MFEM; its modules do (PyMFEM, mpi4py).
"""

from importlib.metadata import PackageNotFoundError, version

from ._logging import Log
from .coordinate_system import (
    CartesianCoordinateSystem,
    CoordinateSystem,
    CylindricalCoordinateSystem,
    SphericalCoordinateSystem,
    XAxisCylindricalCoordinateSystem,
    YAxisCylindricalCoordinateSystem,
    ZAxisCylindricalCoordinateSystem,
)

#: Change the level of the package log (``"DEBUG"``, ``logging.WARNING``, ...; see pytec3d._logging).
set_log_level = Log.set_level

try:
    __version__ = version("pytec3d")
except PackageNotFoundError:  # Not installed: the source tree.
    __version__ = "0.0.0"

__all__ = [
    "CartesianCoordinateSystem",
    "CoordinateSystem",
    "CylindricalCoordinateSystem",
    "SphericalCoordinateSystem",
    "XAxisCylindricalCoordinateSystem",
    "YAxisCylindricalCoordinateSystem",
    "ZAxisCylindricalCoordinateSystem",
    "__version__",
    "set_log_level",
]
