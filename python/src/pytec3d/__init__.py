"""pyTEC3D: low-frequency electromagnetic finite elements on MFEM (PyMFEM), in Python.

* :mod:`pytec3d.fem` - the solver: the model (mesh, materials, model data), the selections, the systems (the
  formulation and the order, ``load_model``, solves), the outputs;
* :mod:`pytec3d.coordinate_system` - Cartesian, cylindrical and spherical coordinate systems (the model data
  ``coordinate_systems``).

The MFEM parts are imported with :mod:`pytec3d.fem` (PyMFEM, mpi4py), not here.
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
