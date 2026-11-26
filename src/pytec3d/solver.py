"""The solver: the orchestrator of an analysis - the formulation, loading the model, the steps, the results.

A typical analysis::

    from pytec3d import selection as sel
    from pytec3d.solver import Solver

    solver = Solver("Elem8", order=2)                  # the formulation (element type) and the order
    model = solver.load_model("coil")                  # the model files (or a Model): distributed, materials fixed
    sel.set_boundary_condition(model, "A", 0.0, boundary="box")   # on boundary attributes (a set, or numbers)
    sel.select_attribute_set(model, "coil")            # loads: on the selected elements
    sel.set_load(model, "Js", [0.0, 0.0, 1e6])
    solver.time_step["transient_effects"] = False
    solver.solve()                                     # a static step (time_step: the end time, theta, ...)
    solver.write_output("coil")                        # the solution and the output fields (ParaView)
    solver.close()                                     # the run summary (also at exit; or: with Solver(...) as s)

A model is serial until it is loaded (every rank holds all of it: the setup - attributes, boundary elements, attribute
sets, periodic boundaries: pytec3d.selection, pytec3d.periodic - works on the whole mesh); ``load_model`` distributes
it (MFEM's partitioning) and clears the selection. Before ``load_model`` the model can be edited (materials,
element frames: selection.set_coordinate_system); after it only the loads (e.g. Js: every step takes the values set on
the model then) and the boundary conditions change, between the steps.

The solver makes the discrete system of the model: Newton's method with ``nonlinear=True`` (the nonlinear laws of the
model data are evaluated), else the linear system; the options of the solves (tolerances, print level, ...) are given
to the solver, the time scheme by ``time_step``. Expert use: ``Solver.system`` is that system - its forms and matrices
(``system.forms.matrix("K")``), block layout, state (``x``, ``v``, ``a``) and solves.

The log (rank 0, as pyTEC3D 0.5): the package log (``pytec3d.set_log_level``, ``PYTEC3D_LOG_LEVEL``) and the tables
of the run - its provenance and the loaded model at ``load_model``, a table per step, the run summary at ``close``
(or at exit) - on the terminal and in the log file ``<name>.log`` (``log_file``; ``PYTEC3D_LOG_FILE``), with the
steps as ``<name>_steps.csv`` next to it (see pytec3d._run_log).
"""

from __future__ import annotations

import atexit
import copy
import os
import sys
import time
import weakref
from pathlib import Path
from types import TracebackType
from typing import Any, ClassVar

from . import _library
from ._logging import Log
from ._run_log import LOGGER, RunLog
from ._system import LinearSystem, NonlinearSystem, System
from .errors import ModelError
from .model import Model


class Solver:
    """The orchestrator of an analysis (see the module documentation)."""

    #: The default time step: its end time, transient (else static), theta (first order formulations), beta and
    #: gamma (Newmark, second order ones).
    DEFAULT_TIME_STEP: ClassVar[dict[str, Any]] = {"time": 1.0, "transient_effects": True, "theta": 1.0, "beta": 0.25,
                                                   "gamma": 0.5}
    #: The options of the nonlinear analysis only.
    NEWTON_OPTIONS: ClassVar[tuple[str, ...]] = ("newton_rel_tol", "newton_abs_tol", "newton_max_iter",
                                                 "newton_line_search")

    #: The solvers not closed yet: closed (their run summary) at the exit of the interpreter.
    _open: ClassVar[weakref.WeakSet] = weakref.WeakSet()
    #: Whether the exit hook is registered.
    _hooked: ClassVar[bool] = False

    def __init__(self, formulation: str | int, order: int = 1, out_of_plane_length: float = 1.0,
                 nonlinear: bool = False, axis: Any = None, log_file: bool | str | os.PathLike = True,
                 root_only_output: bool = True, **options: Any) -> None:
        """Create the solver of an analysis.

        Args:
            formulation: An element type of the library (``"Elem8"`` or 8).
            order: The order of the finite elements.
            out_of_plane_length: ``lz`` of the 2D formulations (the length of a planar model, the fraction of the
                revolution of an axisymmetric one).
            nonlinear: Newton's method on the nonlinear laws of the model data.
            axis: The axis of a 3D axisymmetric formulation, a cylindrical coordinate system (e.g.
                ``YAxisCylindricalCoordinateSystem()``); default: the z axis.
            log_file: Also write the log of the run (the package log and the tables) to a file, on rank 0: True for
                ``<name>.log`` in the working directory (the name: the stem of the model files, else of the script;
                the environment variable ``PYTEC3D_LOG_FILE``: another path, or 0 for none), a path, or False for
                none. Started by :meth:`load_model`, overwriting an older one.
            root_only_output: Silence ``sys.stdout`` on the MPI ranks other than 0 (the prints of the script),
                until :meth:`close`.
            **options: The options of the solves: ``rel_tol``, ``max_iter``, ``print_level``, ``quadrature_order``,
                ``extrapolate``; nonlinear: ``newton_rel_tol``, ``newton_abs_tol``, ``newton_max_iter``,
                ``newton_line_search`` (the most halvings of a Newton step, 0: none).

        Raises:
            LibraryError: If the formulation is unknown.
            TypeError: If ``log_file`` is not a bool or a path.
        """
        #: The formulation.
        self.element_type = _library.Library.element_type(formulation)
        #: The order of the finite elements.
        self.order = int(order)
        #: ``lz`` of the 2D formulations.
        self.out_of_plane_length = float(out_of_plane_length)
        #: Whether the analysis is nonlinear (Newton's method).
        self.nonlinear = bool(nonlinear)
        #: The axis of a 3D axisymmetric formulation (None: the z axis).
        self.axis = axis
        #: The options of the solves.
        self.options = options
        #: The step solved by :meth:`solve`, read at every solve: ``time`` (its end time), ``transient_effects``
        #: (False: a static solve at ``time``), ``theta``, ``beta``, ``gamma``.
        self.time_step: dict[str, Any] = copy.deepcopy(self.DEFAULT_TIME_STEP)
        #: The system of the loaded model (None: none loaded).
        self._system: System | None = None
        #: The output writers, by (name, directory, format).
        self._writers: dict[tuple[str, str, str], Any] = {}
        #: The log of the run: its file, the step records, the summary.
        self._log = RunLog(log_file)
        #: The standard output replaced on the other ranks (restored by close).
        self._saved_stdout: Any = None
        #: Whether the solver is closed.
        self._closed = False
        if root_only_output and Log.rank() != 0:
            self._saved_stdout = sys.stdout
            sys.stdout = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115 - closed by close()
        Solver._open.add(self)
        if not Solver._hooked:
            # after mpi4py's own exit hook is registered (it finalizes MPI): this one runs first
            from ._mfem import MPI  # noqa: F401
            atexit.register(Solver._close_all)
            Solver._hooked = True

    def __enter__(self) -> Solver:
        """The solver itself (closed at the end of the block)."""
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 traceback: TracebackType | None) -> None:
        """Close the solver (:meth:`close`)."""
        self.close()

    def close(self) -> None:
        """End the run: print its summary (a row per step) and totals, write the steps CSV file, close the log file
        and restore the standard output. Idempotent; not collective (rank 0 prints).

        The model stays loaded: the solver can still be read (solution, probes).
        """
        if self._closed:
            return
        self._closed = True
        Solver._open.discard(self)
        try:
            self._log.close()
        finally:
            if self._saved_stdout is not None:
                sys.stdout.close()
                sys.stdout, self._saved_stdout = self._saved_stdout, None

    @classmethod
    def _close_all(cls) -> None:
        """Close the solvers left open (the exit of the interpreter)."""
        for solver in list(cls._open):
            solver.close()

    @property
    def log_file(self) -> Path | None:
        """The log file of the run (None: none, or no model loaded yet)."""
        return self._log.path

    @property
    def steps(self) -> list[dict[str, Any]]:
        """One record per solved step: ``index``, ``time``, ``dt``, ``scheme``, ``matrix`` (set up / reused),
        ``start``, ``kernel``, ``newton_iterations``, ``linear_solves``, ``linear_iterations``, ``linear_norm``,
        ``converged``, ``wall_seconds``, ``output`` (written after it), ``phases`` (wall time by phase)."""
        return self._log.steps

    def load_model(self, model: Model | str | os.PathLike, comm: Any = None) -> Model:
        """Load a model into the solver. Collective.

        Its materials and coordinate systems are fixed; it is distributed (MFEM's partitioning: the selection is
        cleared); its system is made.

        Args:
            model: A Model, or its model files (the stem or the root file).
            comm: The communicator; default: COMM_WORLD.

        Returns:
            The loaded model.

        Raises:
            ModelError: If the solver has a model already, a nonlinear option is given to a linear analysis, or the
                model does not fit the formulation.
        """
        if self._system is not None:
            raise ModelError("the solver has a model already")
        options = dict(self.options)
        if not self.nonlinear:
            unused = sorted(set(options) & set(self.NEWTON_OPTIONS))
            if unused:
                raise ModelError(f"the options {unused} are for a nonlinear analysis (nonlinear=True)")
        start = time.perf_counter()
        from ._storage import ModelFiles
        if not isinstance(model, Model):
            self._log.open(ModelFiles._stem(model).name)   # (the reading logged too)
            model = Model.read(model)
        files = model._files
        self._log.open(ModelFiles._stem(files).name if files is not None else None)
        LOGGER.info("Loading the model: %s (%s), order %d%s.", self.element_type.name,
                    "Newton" if self.nonlinear else "linear", self.order,
                    f", out-of-plane length {self.out_of_plane_length:g}" if self.element_type.geometry != "3D"
                    else "")
        cls = NonlinearSystem if self.nonlinear else LinearSystem
        self._system = cls(self.element_type.name, self.order, self.out_of_plane_length, axis=self.axis, **options)
        self._system.load_model(model, comm=comm)
        self._log.load_summary(self, files, time.perf_counter() - start)
        return model

    @property
    def model(self) -> Model:
        """The loaded model.

        Raises:
            ModelError: If no model is loaded.
        """
        return self.system.model

    @property
    def system(self) -> System:
        """The discrete system of the loaded model (expert use: forms, matrices, layout, state).

        Raises:
            ModelError: If no model is loaded.
        """
        if self._system is None:
            raise ModelError("no model loaded: Solver.load_model(model) first")
        return self._system

    @property
    def time(self) -> float:
        """The time of the analysis (the sum of the transient steps)."""
        return self.system.t

    def solve(self) -> Any:
        """Solve the step ``time_step``, with the loads and boundary conditions set on the model now. Collective.

        Transient: from the current time to ``time_step["time"]`` (with its theta, beta, gamma); static
        (``transient_effects`` False): the time becomes ``time``.

        Returns:
            The solution (a block vector of true DOFs).

        Raises:
            ModelError: If ``time_step`` has an unknown key, or a transient step does not go forward in time.
            SolveError: If a solve does not converge.
        """
        step = {**self.DEFAULT_TIME_STEP, **self.time_step}
        unknown = set(step) - set(self.DEFAULT_TIME_STEP)
        if unknown:
            raise ModelError(f"time_step: unknown keys {sorted(unknown)} ({', '.join(self.DEFAULT_TIME_STEP)})")
        system = self.system
        system.theta, system.beta, system.gamma = float(step["theta"]), float(step["beta"]), float(step["gamma"])
        end = float(step["time"])
        dt = None
        if step["transient_effects"]:
            dt = end - system.t
            if dt <= 0.0:
                raise ModelError(f"time_step: a transient step to t = {end:g} from t = {system.t:g} (it must be "
                                 "later)")
        LOGGER.info("Solving t = %g (%s).", end, "static" if dt is None else f"transient, dt = {dt:g}")
        system.report = None
        start = time.perf_counter()
        try:
            x = system.solve(dt)
            if dt is None:
                system.t = end
        finally:
            self._log.step(self, time.perf_counter() - start)
        return x

    def write_output(self, name: str, directory: str | os.PathLike = "output", format: str = "paraview",
                     fields: tuple[str, ...] | None = None, precision: str = "single", compression: int = 1) -> None:
        """Write the current state as the next cycle of a data collection. Collective.

        The DOF fields in their own spaces, the output fields (B, H, E, Jt, ...) L2-projected element by element on a
        discontinuous space of the model order.

        Args:
            name: The collection.
            directory: Its directory.
            format: "paraview" or "visit".
            fields: The output fields written; default: all those of the formulation.
            precision: Of the ParaView data: "single" or "double".
            compression: The zlib level (0: none).

        Raises:
            ValueError: If the format or the precision is unknown.
        """
        from ._output import Writer
        start = time.perf_counter()
        key = (name, str(Path(directory)), format)
        if key not in self._writers:
            self._writers[key] = Writer(self.system, name, directory, format, fields, precision, compression)
        writer = self._writers[key]
        writer.write()
        LOGGER.info("Output written: %s cycle %d, t = %g, %d field(s) (%s) in '%s' (%.2f s).", name, writer.cycle,
                    self.system.t, len(writer.gridfunctions), format, Path(directory).absolute(),
                    time.perf_counter() - start)
        self._log.output(f"{name} cycle {writer.cycle}")

    def write_model(self, stem: str | os.PathLike) -> Path:
        """Write the model files (Model.write: the mesh, arrays, boundary conditions, loads, model data). Collective.

        Returns:
            The root file.
        """
        start = time.perf_counter()
        root = self.model.write(stem)
        LOGGER.info("Model files written: '%s' (%.2f s).", root.absolute(), time.perf_counter() - start)
        return root
