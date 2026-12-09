"""pyTEC3D: low-frequency electromagnetic finite elements on MFEM (PyMFEM), in Python.

* :mod:`pytec3d.system` - :class:`~pytec3d.system.LinearSystem` and :class:`~pytec3d.system.NonlinearSystem`
  (Newton), the analysis (formulation, order, ``load_model``, ``time_step``, solves, output);
* :mod:`pytec3d.formulations` - the formulations (:class:`~pytec3d.formulations.AV`,
  :class:`~pytec3d.formulations.TPhi`, :class:`~pytec3d.formulations.ReducedPhi`; also exported here) and their
  nonlinear laws (:mod:`pytec3d.formulations.laws`);
* :mod:`pytec3d.domains` - the domains of the materials and the physical fields (:class:`~pytec3d.domains.Domain`,
  :class:`~pytec3d.domains.Field`; also exported here);
* :mod:`pytec3d.transient` - the time schemes (Static, Theta, BackwardEuler, Newmark) and the time histories of the
  analysis data (Ramp, Table, Sine, ...: ``system.step``, ``system.march``);
* :mod:`pytec3d.weakform` - the weak form builder the formulations are written with (WeakForm: a formulation of
  one's own);
* :mod:`pytec3d.model` - :class:`~pytec3d.model.Model`, the mesh, its arrays and the model data;
* :mod:`pytec3d.materials` - typed materials (Material, Conductor, Coil, ...), their orientations, coil directions and
  nonlinear laws (``model.assign``; also exported here);
* :mod:`pytec3d.entities` - :class:`~pytec3d.entities.Entities`, sets of elements, boundary elements or vertices as
  values (queries, operators), the targets of the commands of the model and the system (``on=``);
* :mod:`pytec3d.geometry` - coordinate helpers for predicates and functions of position (radius, angle, ...);
* :mod:`pytec3d.selection` - the select-then-act functions the methods are built on (current selections);
* :mod:`pytec3d.periodic` - :class:`~pytec3d.periodic.Periodic` (translations, rotations: ``Model.make_periodic``);
* :mod:`pytec3d.circuit` - :class:`~pytec3d.circuit.Circuit`, the circuits of the coils and conductors (modified
  nodal analysis: sources, resistors, inductors, capacitors, coils in series and in parallel);
* :mod:`pytec3d.locate` - :class:`~pytec3d.locate.PointLocator`, field values at physical points (probes);
* :mod:`pytec3d.convert` - the mesh format converter (ANSYS .cdb, VTU, Gmsh -> the model files);
* :mod:`pytec3d.coordinate_system` - coordinate systems of the legacy selection API (selection.set_coordinate_system);
* :mod:`pytec3d.errors` - the exceptions.

The log: :func:`set_log_level` (or ``PYTEC3D_LOG_LEVEL``), on MPI rank 0, as pyTEC3D 0.5; the log file and the tables
of a run are the system's (``LinearSystem(..., log_file=...)``, ``PYTEC3D_LOG_FILE``).

Importing this package does not import MFEM; its modules do (PyMFEM, mpi4py).
"""

from importlib.metadata import PackageNotFoundError, version

from ._logging import Log
from .domains import Domain, Field
from .formulations import AV, Formulation, ReducedPhi, TPhi
from .materials import (
    Azimuthal,
    BHCurve,
    Coil,
    ComputedDirection,
    Conductor,
    CutLayer,
    Cylindrical,
    Law,
    Magnet,
    MagneticMaterial,
    Material,
    Rotation,
    TerminalConductor,
    Winding,
)

#: Change the level of the package log (``"DEBUG"``, ``logging.WARNING``, ...; see pytec3d._logging).
set_log_level = Log.set_level

try:
    __version__ = version("pytec3d")
except PackageNotFoundError:  # Not installed: the source tree.
    __version__ = "0.0.0"

__all__ = [
    "AV",
    "Azimuthal",
    "BHCurve",
    "Coil",
    "ComputedDirection",
    "Conductor",
    "Formulation",
    "CutLayer",
    "Cylindrical",
    "Domain",
    "Field",
    "Law",
    "Magnet",
    "MagneticMaterial",
    "Material",
    "ReducedPhi",
    "Rotation",
    "TPhi",
    "TerminalConductor",
    "Winding",
    "__version__",
    "set_log_level",
]
