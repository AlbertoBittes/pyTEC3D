"""pyTEC3D: low-frequency electromagnetic finite elements on MFEM (PyMFEM), in Python.

* :class:`LinearSystem`, :class:`NonlinearSystem` (:mod:`pytec3d.system`): a formulation on a model - the
  distributed mesh, the MFEM spaces, coefficients and forms (a NonlinearSystem: with the materials' nonlinear laws);
* :mod:`pytec3d.formulation` - :class:`Formulation` (derive it for a formulation of your own: its fields, MFEM
  integrators, coefficients, outputs) and the formulations :class:`AV`, :class:`AStar`, :class:`TPhi`,
  :class:`ReducedPhi`;
* :mod:`pytec3d.domain` - Domain, the domains of the materials (also exported here);
* :mod:`pytec3d.field` - Field, the physical fields (also exported here);
* :mod:`pytec3d.loads_boundary_conditions` - the records of the loads and conditions a system applies
  (BoundaryCondition, BoundaryFlux, VertexLoad, VertexConstraint, ElementConstraint, BodyLoad; also exported here);
* :mod:`pytec3d.model` - :class:`Model`, the mesh and its materials (attribute = material = domain);
* :mod:`pytec3d.materials` - Material (domain, properties, nonlinear laws), StrandedCoil, NonlinearLaw (the coefficient
  replaced, the input fields, a Curve), Curve (analytical or by points) (also exported here);
* :mod:`pytec3d.selection` - :class:`Selection`, sets of elements, boundary elements or vertices (``Model.select``
  makes them, operators combine them; they follow the model): the targets of the model's and the system's commands;
* :mod:`pytec3d.periodic` - :class:`PeriodicBoundary` (a translation or a rotation: ``Model.make_periodic``);
* :mod:`pytec3d.circuit` - :class:`~pytec3d.circuit.Circuit`, the circuits of the coils and conductors (modified
  nodal analysis: sources, resistors, inductors, capacitors, coils in series and in parallel);
* :mod:`pytec3d.convert` - the mesh format converter (ANSYS .cdb, VTU, Gmsh -> an MFEM .mesh);
* :mod:`pytec3d.errors` - the exceptions.

The log: :func:`set_log_level` (or ``PYTEC3D_LOG_LEVEL``), :func:`set_log_file`, on MPI rank 0.
"""

from importlib.metadata import PackageNotFoundError, version

from ._logging import Log
from .domain import Domain
from .field import Field
from .formulation import AV, AStar, DofField, Formulation, Integrator, ReducedPhi, Term, TPhi
from .loads_boundary_conditions import (
    BodyLoad,
    BoundaryCondition,
    BoundaryFlux,
    ElementConstraint,
    VertexConstraint,
    VertexLoad,
)
from .materials import Curve, CutLayer, Material, NonlinearLaw, StrandedCoil
from .model import Model
from .periodic import PeriodicBoundary
from .selection import Selection
from .system import LinearSystem, NonlinearSystem

#: Change the level of the package log (``"DEBUG"``, ``logging.WARNING``, ...; see pytec3d._logging).
set_log_level = Log.set_level
#: Also write the package log to a file (rank 0), the run's summary at its end: ``set_log_file("run.log")``.
set_log_file = Log.open_file

try:
    __version__ = version("pytec3d")
except PackageNotFoundError:  # Not installed: the source tree.
    __version__ = "0.0.0"

__all__ = [
    "AV",
    "AStar",
    "BodyLoad",
    "BoundaryCondition",
    "BoundaryFlux",
    "Curve",
    "CutLayer",
    "DofField",
    "ElementConstraint",
    "Domain",
    "Field",
    "Formulation",
    "Integrator",
    "LinearSystem",
    "Material",
    "Model",
    "NonlinearLaw",
    "NonlinearSystem",
    "PeriodicBoundary",
    "ReducedPhi",
    "Selection",
    "StrandedCoil",
    "TPhi",
    "Term",
    "VertexConstraint",
    "VertexLoad",
    "__version__",
    "set_log_level",
    "set_log_file",
]
