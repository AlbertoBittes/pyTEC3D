"""pyTEC3D: low-frequency electromagnetic finite elements on MFEM (PyMFEM), in Python.

* :mod:`pytec3d.solver` - :class:`~pytec3d.solver.Solver`, the orchestrator of an analysis (formulation, order,
  ``load_model``, ``time_step``, solves, output);
* :mod:`pytec3d.model` - :class:`~pytec3d.model.Model`, the mesh, its arrays and the model data;
* :mod:`pytec3d.selection` - selections, boundary conditions, loads, values, probes, integrals;
* :mod:`pytec3d.periodic` - :class:`~pytec3d.periodic.PeriodicBoundary`;
* :mod:`pytec3d.convert` - the mesh format converter (ANSYS .cdb, VTU, Gmsh -> the model files);
* :mod:`pytec3d.coordinate_system` - Cartesian, cylindrical and spherical coordinate systems.

Importing this package does not import MFEM; its modules do (PyMFEM, mpi4py).
"""

from importlib.metadata import PackageNotFoundError, version

from .coordinate_system import (
    CartesianCoordinateSystem,
    CoordinateSystem,
    CylindricalCoordinateSystem,
    SphericalCoordinateSystem,
    XAxisCylindricalCoordinateSystem,
    YAxisCylindricalCoordinateSystem,
    ZAxisCylindricalCoordinateSystem,
)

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
]
