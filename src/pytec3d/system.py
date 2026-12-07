"""The analysis: the discrete system of a formulation on a model - loading the model, the steps, the results.

A typical analysis::

    from pytec3d.formulations import AV
    from pytec3d.system import LinearSystem

    system = LinearSystem(AV(dim=3), order=2)         # the formulation and the order
    system.load_model("coil")                          # the model files (or a Model): distributed, materials fixed
    system.fix("A", 0.0, on="box")                     # on boundary attributes (a set name, numbers, boundary elements)
    system.load("Js", [0.0, 0.0, 1e6], on="coil")      # on elements (an attribute set, materials, an Entities)
    system.step(1.0, Static())                         # a static step (pytec3d.transient; march: many steps)
    system.write_output("coil")                        # the solution and the output fields (ParaView)
    system.close()                                     # the run summary (also at exit; or: with LinearSystem(...) as s)

``LinearSystem`` solves the linear formulations; ``NonlinearSystem`` Newton's method on the nonlinear laws of the model
data. Both take the formulation - a named one of :mod:`pytec3d.formulations` (``AV(dim=3)``: 3D A-V with edge A,
``AV(dim=2, axisymmetric=True)``, ``TPhi(dim=3)``, ``ReducedPhi()``, ...), or an element type of the library
(``"Elem8"`` or 8) -, the ``order`` of the finite elements, ``out_of_plane_length`` (``lz`` of
the 2D formulations: the length of a planar model, the fraction of the revolution of an axisymmetric one) and the
options of the solves.

A model is serial until it is loaded (every rank holds all of it: the setup - attributes, boundary elements, attribute
sets, periodic boundaries: Model, pytec3d.entities, pytec3d.periodic - works on the whole mesh); ``load_model``
distributes it (MFEM's partitioning), clears the selection and freezes its materials and frames; then the block layout
of its DOF fields (_blocks.py), the coefficients (_coefficients.py), the forms of the kernels (_forms.py) and a zero
state. After it only the loads (e.g. Js: every step takes the values set on the model then) and the boundary conditions
change, between the steps:

- essential true DOFs (``essential``): the inactive DOFs of every block (zero: outside the field's regions), the
  boundary conditions (MFEM's essential DOFs of boundary attributes, _boundary_conditions.py) and the DOFs fixed by
  value (_dof_loads.py). Periodicity is in the mesh (``Mesh::MakePeriodic``, periodic.py);
- elimination: MFEM's ``EliminateRowsCols`` and ``EliminateBC`` (the system keeps its size, the solution its
  essential values);
- linear solves (``linear_solver``): one field - CG preconditioned by hypre (BoomerAMG for H1 / L2, AMS for ND,
  ADS for 3D RT, AMS for 2D RT); several fields - FGMRES (right preconditioned: the tolerance on the true residual)
  with the block diagonal preconditioner by field (_fieldsplit.py).

Time: the state is the solution ``x`` (u), its rates ``v``, ``a`` and the ``time``; ``solve()`` solves the step
``time_step`` - static (v = a = 0) or transient by the time scheme (_time_scheme.py: theta method for first order
formulations, Newmark for second order ones): v = c_v u + h_v and a = c_a u + h_a with the history h of the state at
the start of the step, i.e. the effective matrix K + c_v C + c_a M with the right-hand side F - C h_v - M h_a.
Initial conditions: set ``x``, ``v``, ``a`` before the first step.

* ``LinearSystem``: the matrices assembled once, the right-hand side at every step (element loads); the step matrix
  and its preconditioner are set up again only when the weights (dt, theta) or the essential DOFs change. A transient
  step starts from the previous solution extrapolated by its rates (``predict``).
* ``NonlinearSystem``: MFEM's NewtonSolver on R(u) = K u + C v(u) + M a(u) - F with the tangent
  K_t + c_v C_t + c_a M_t; ``update(x)`` evaluates the laws (_laws.py) at the iterate before each assembly; the
  residual operator and the rates of law outputs are in _newton.py.

Scalar DOFs (library flag ``"scalar": true``: ICOIL of stranded coils, the 2D V of circuit-coupled conductors):
one unknown per material of their domain (_blocks.py). The log (rank 0, as pyTEC3D 0.5; _run_log.py): the provenance
and the loaded model at ``load_model``, a table per step, the run summary at ``close`` (or at exit), on the terminal
and in the log file ``<name>.log`` (``log_file``; ``PYTEC3D_LOG_FILE``) with the steps as ``<name>_steps.csv``.

Collective: every rank builds and solves the same system. Expert use: the forms and matrices
(``system.forms.matrix("K")``), the block layout, the state and its solves.
"""

from __future__ import annotations

import copy
import os
import time
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, ClassVar

import numpy as np

from . import _library
from ._coefficients import Coefficients
from ._fieldsplit import FieldSplit
from ._forms import Forms
from ._gradient_kernel import GradientKernel
from ._laws import Laws
from ._logging import Log
from ._mfem import MPI, MfemHelpers, mfem
from ._native import Native
from ._newton import OutputRates, Residual
from ._quadrature import Quadrature
from ._run_log import RunLog, SolveInfo, StepReport
from ._time_scheme import TimeScheme
from .errors import LibraryError, ModelError, SolveError
from .formulations import Formulation
from .model import Model
from .transient import History, Scheme
from .transient import times as _times

#: The log of the systems.
LOGGER = Log.get("pytec3d.system")


class System:
    """The discrete system of a formulation on a model, and the analysis run on it (see the module documentation):
    ``LinearSystem`` or ``NonlinearSystem``."""

    #: Whether the system solves by Newton's method.
    nonlinear: ClassVar[bool] = False
    #: The default of ``extrapolate``.
    EXTRAPOLATE: ClassVar[bool] = True
    #: The default time step: its end time, transient (else static), theta (first order formulations), beta and
    #: gamma (Newmark, second order ones).
    DEFAULT_TIME_STEP: ClassVar[dict[str, Any]] = {"time": 1.0, "transient_effects": True, "theta": 1.0, "beta": 0.25,
                                                   "gamma": 0.5}

    def __init__(self, formulation: Formulation | str | int | _library.ElementType, order: int = 1,
                 out_of_plane_length: float = 1.0,
                 quadrature_order: int | None = None, rel_tol: float = 1e-12, max_iter: int = 2000,
                 print_level: int = 0, extrapolate: bool | None = None, log_file: bool | str | os.PathLike = True,
                 root_only_output: bool = True) -> None:
        """Create the system of a formulation.

        Args:
            formulation: The formulation (pytec3d.formulations: ``AV(dim=3)``, ``TPhi(dim=2, axisymmetric=True)``,
                ...), or an element type of the library (``"Elem8"`` or 8).
            order: The order of the finite elements.
            out_of_plane_length: ``lz`` of the 2D formulations (the length of a planar model, the fraction of the
                revolution of an axisymmetric one).
            quadrature_order: The order of the quadrature of the coefficients; default: twice the element order plus
                the mesh order.
            rel_tol: The relative tolerance of the linear solves.
            max_iter: Their maximum number of iterations.
            print_level: MFEM's print level of the solvers (0: silent).
            extrapolate: Start a transient step from the state extrapolated to its end (:meth:`predict`), else from
                the previous solution; default: the class's ``EXTRAPOLATE``.
            log_file: Also write the log of the run (the package log and the tables) to a file, on rank 0: True for
                ``<name>.log`` in the working directory (the name: the stem of the model files, else of the script;
                the environment variable ``PYTEC3D_LOG_FILE``: another path, or 0 for none), a path, or False for
                none. Started by :meth:`load_model`, overwriting an older one.
            root_only_output: Silence ``sys.stdout`` on the MPI ranks other than 0 (the prints of the script),
                until :meth:`close`.

        Raises:
            LibraryError: If the formulation is unknown.
            TypeError: If ``log_file`` is not a bool or a path.
        """
        #: The element type of the formulation (the library's kernels; :attr:`formulation`: its name).
        self.element_type = _library.Library.element_type(formulation)
        #: The order of the finite elements.
        self.order = int(order)
        #: ``lz`` of the 2D formulations.
        self.out_of_plane_length = float(out_of_plane_length)
        #: The order of the quadrature of the coefficients (None: the default).
        self.quadrature_order = quadrature_order
        #: The relative tolerance, the maximum number of iterations and the print level of the linear solves.
        self.rel_tol, self.max_iter, self.print_level = rel_tol, max_iter, print_level
        #: Whether a transient step starts from the state extrapolated to its end.
        self.extrapolate = type(self).EXTRAPOLATE if extrapolate is None else bool(extrapolate)
        #: The time order of the formulation.
        self.time_order = self.element_type.time_order
        #: The step solved by :meth:`solve`, read at every solve: ``time`` (its end time), ``transient_effects``
        #: (False: a static solve at ``time``), ``theta``, ``beta``, ``gamma``.
        self.time_step: dict[str, Any] = copy.deepcopy(self.DEFAULT_TIME_STEP)
        #: The loaded model (None: not yet).
        self.model: Model | None = None
        #: The time of the analysis (the sum of the transient steps).
        self.time = 0.0
        #: The time-harmonic solution (solve_harmonic; None: none, or a step solved since).
        self.harmonic: Any = None
        #: The analysis data given as time histories (pytec3d.transient): re-applied at the end time of every step,
        #: by what they set (the command and its target).
        self._histories: dict[tuple, Any] = {}
        #: The outcome of the last linear solve.
        self.info: SolveInfo | None = None
        #: The matrix being solved (the Jacobian of Newton's method: read by the field split's SetOperator).
        self.current_matrix: Any = None
        #: The last solved (eliminated) system (A, b): its residual checks the solve.
        self.last_system: tuple[Any, Any] | None = None
        #: The linear systems' step matrix, reused while it does not change (LinearSystem._step_matrix).
        self._step_cache: Any = None
        #: The number of times a step matrix was set up.
        self.setups = 0
        #: The gradient kernels of the step matrices, by what defines them (:meth:`gradient_kernel`).
        self._kernels: dict[tuple, GradientKernel] = {}
        #: What the last step did (None: no step yet).
        self.report: StepReport | None = None
        #: The readings of the selections (selection.Readings: output fields, projections), made on first use.
        self._readings: Any = None
        #: The output writers, by (name, directory, format).
        self._writers: dict[tuple[str, str, str], Any] = {}
        #: The log of the run: its file, the step records, the summary.
        self._log = RunLog(log_file, root_only_output)

    # ---- the analysis ----------------------------------------------------------------------------------------------

    def __enter__(self) -> System:
        """The system itself (closed at the end of the block)."""
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 traceback: TracebackType | None) -> None:
        """Close the system (:meth:`close`)."""
        self.close()

    def close(self) -> None:
        """End the run: print its summary (a row per step) and totals, write the steps CSV file, close the log file
        and restore the standard output. Idempotent; not collective (rank 0 prints).

        The model stays loaded: the system can still be read (solution, probes).
        """
        self._log.close()

    @property
    def formulation(self) -> Formulation | None:
        """The named formulation of the system (pytec3d.formulations; None: an element type without one)."""
        try:
            return Formulation.of(self.element_type)
        except LibraryError:
            return None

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

    def load_model(self, model: Model | str | os.PathLike, comm: Any = None, forms: Forms | None = None) -> Model:
        """Load a model: distributed (MFEM's partitioning: the selection is cleared), its materials and coordinate
        systems fixed; then its layout, coefficients and forms, and a zero state. Collective.

        Args:
            model: A Model (serial, or already loaded with the system's formulation, order and out-of-plane length),
                or its model files (the stem or the root file).
            comm: The communicator a serial model is distributed over; default: COMM_WORLD.
            forms: Forms built on the loaded model (expert use); default: made here.

        Returns:
            The loaded model.

        Raises:
            SolveError: If the system has a model already, the model is loaded with another formulation, or the forms
                are of another model.
        """
        if self.model is not None:
            raise SolveError("the system has a model already")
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
        mine = (self.element_type.name, self.order, self.out_of_plane_length)
        if model.loaded is None:
            model._load(self.element_type, self.order, self.out_of_plane_length, comm)
        elif (model.loaded.element_type.name, model.loaded.order, model.loaded.out_of_plane_length) != mine:
            raise SolveError(f"the model is loaded with {model.loaded}, the system is {mine}")
        if forms is None:
            forms = self._forms(model, Coefficients(model, Quadrature(model, self.quadrature_order)))
        elif forms.model is not model:
            raise SolveError("the forms are not built on this model")
        self.model = model
        #: The block layout of the model.
        self.layout = model._layout
        #: The forms of the model's kernels.
        self.forms = forms
        #: The communicator of the model.
        self.comm = model.comm
        #: The state: the solution u, its first and second time derivatives (block vectors of true DOFs).
        self.x = self.layout.vector()
        self.v = self.layout.vector()
        self.a = self.layout.vector()
        self._loaded()
        self._log.load_summary(self, files, time.perf_counter() - start)
        return model

    def _forms(self, model: Model, coefficients: Coefficients) -> Forms:
        """The forms of a loaded model (the nonlinear system registers its laws first)."""
        return Forms(model, coefficients)

    def _loaded(self) -> None:
        """After the model is loaded (the nonlinear system finds its output-rate forms)."""

    @classmethod
    def of(cls, target: Model | Forms, **kwargs: Any) -> System:
        """A system of the formulation, order and out-of-plane length a model is loaded with (expert use, tests): no
        log file, the output of every rank kept, unless given.

        Args:
            target: The loaded model, or forms built on it.
            **kwargs: The other arguments of the system.

        Returns:
            The system, the model loaded into it.

        Raises:
            SolveError: If the model is not loaded.
        """
        forms = target if isinstance(target, Forms) else None
        model = target.model if forms is not None else target
        loaded = model.loaded
        if loaded is None:
            raise SolveError("System.of: the model is not loaded")
        kwargs = {"log_file": False, "root_only_output": False, **kwargs}
        system = cls(loaded.element_type, loaded.order, loaded.out_of_plane_length, **kwargs)
        system.load_model(model, forms=forms)
        return system

    def solve(self) -> Any:
        """Solve the step ``time_step``, with the loads and boundary conditions set on the model now. Collective.

        Transient: from the current time to ``time_step["time"]`` (with its theta, beta, gamma); static
        (``transient_effects`` False): the time becomes ``time``.

        Returns:
            The solution ``x`` (a block vector of true DOFs).

        Raises:
            ModelError: If no model is loaded, ``time_step`` has an unknown key, or a transient step does not go
                forward in time.
            SolveError: If a solve does not converge.
        """
        if self.model is None:
            raise ModelError("no model loaded: load_model(model) first")
        step = {**self.DEFAULT_TIME_STEP, **self.time_step}
        unknown = set(step) - set(self.DEFAULT_TIME_STEP)
        if unknown:
            raise ModelError(f"time_step: unknown keys {sorted(unknown)} ({', '.join(self.DEFAULT_TIME_STEP)})")
        end = float(step["time"])
        dt = None
        if step["transient_effects"]:
            dt = end - self.time
            if dt <= 0.0:
                raise ModelError(f"time_step: a transient step to t = {end:g} from t = {self.time:g} (it must be "
                                 "later)")
        self._apply_histories(end)
        self.harmonic = None
        LOGGER.info("Solving t = %g (%s).", end, "static" if dt is None else f"transient, dt = {dt:g}")
        self.report = None
        start = time.perf_counter()
        try:
            x = self._solve(dt)
            if dt is None:
                self.time = end
        finally:
            self._log.step(self, time.perf_counter() - start)
        return x

    def step(self, to: float, scheme: Scheme | None = None) -> Any:
        """Solve one step to the time ``to``: :meth:`solve` with ``time_step["time"] = to``. Collective.

        Args:
            to: The end time of the step.
            scheme: Its time scheme (pytec3d.transient: ``Static()``, ``BackwardEuler()``, ``Theta(0.5)``,
                ``Newmark()``); None: the present ``time_step`` (transient by default).

        Returns:
            The solution ``x``.
        """
        if scheme is not None:
            self.time_step.update(scheme.time_step())
        self.time_step["time"] = float(to)
        return self.solve()

    def march(self, times: Any, scheme: Scheme | None = None) -> Any:
        """Solve the steps to the given end times, one by one: a generator yielding each end time after its step (the
        loop body reads the results, writes the output, changes the analysis data). Collective.

        Args:
            times: The end times (increasing; transient steps go forward from :attr:`time`).
            scheme: The time scheme of every step (see :meth:`step`).

        Yields:
            The end time of the step just solved.
        """
        for t in _times(times):
            self.step(float(t), scheme)
            yield float(t)

    def solve_harmonic(self, frequency: float) -> Any:
        """The sinusoidal steady state at a frequency: the phasors U of (K + j omega C) U = F. Linear systems only.

        See :meth:`LinearSystem.solve_harmonic`.

        Raises:
            SolveError: A nonlinear system (no time-harmonic solution).
        """
        raise SolveError(f"{type(self).__name__}: no time-harmonic solve (linear systems only)")

    def set_phase(self, angle: float) -> None:
        """Show the time-harmonic solution at a phase: the state u = Re(U e^(j angle)) and its rates (what the
        results - values, probes, integrals, the coils, the circuit, the output files - read). Collective.

        Args:
            angle: omega t, in radians (0: the real part; -pi/2: the imaginary part).

        Raises:
            SolveError: If there is no time-harmonic solution.
        """
        h = self.harmonic
        if h is None:
            raise SolveError("set_phase: no time-harmonic solution (solve_harmonic first)")
        c, s, w = np.cos(angle), np.sin(angle), h.omega
        self.x.GetDataArray()[:] = h.real * c - h.imag * s
        self.v.GetDataArray()[:] = -w * (h.real * s + h.imag * c)
        self.a.GetDataArray()[:] = -w * w * (h.real * c - h.imag * s)

    def phasor(self, quantity: Any) -> complex:
        """The phasor of a result linear in the state, from the time-harmonic solution: ``quantity()`` (a function of
        no argument reading the system, e.g. ``lambda: system.coil(2).current``) at the phases 0 and -pi/2, as
        ``real + j imag``. The state is left at phase 0. Collective (as the quantity).

        Raises:
            SolveError: If there is no time-harmonic solution.
        """
        self.set_phase(-np.pi / 2)
        imag = quantity()
        self.set_phase(0.0)
        return complex(quantity() + 1j * np.asarray(imag))

    def _history(self, key: tuple, value: Any, apply: Any) -> None:
        """Apply a value of the analysis data now; a time history (pytec3d.transient.History) also at every step's end
        time (by ``key``: a later plain value of the same command and target replaces it)."""
        if isinstance(value, History):
            self._histories[key] = (value, apply)
            apply(value(self.time))
        else:
            self._histories.pop(key, None)
            apply(value)

    def _apply_histories(self, t: float) -> None:
        """Evaluate the time histories at t: the analysis data of the step ending then (and the circuit's)."""
        for history, apply in self._histories.values():
            apply(history(t))
        circuit = getattr(self.model, "_circuit", None)
        if circuit is not None:
            circuit.at(t)

    def _solve(self, dt: float | None) -> Any:
        """Solve a step: the subclasses. Collective.

        Args:
            dt: The time step of a transient step; None: a static step.

        Returns:
            The solution ``x``.
        """
        raise NotImplementedError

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
            self._writers[key] = Writer(self, name, directory, format, fields, precision, compression)
        writer = self._writers[key]
        writer.write()
        LOGGER.info("Output written: %s cycle %d, t = %g, %d field(s) (%s) in '%s' (%.2f s).", name, writer.cycle,
                    self.time, len(writer.gridfunctions), format, Path(directory).absolute(),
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

    # ---- the analysis data and the results, on explicit sets (pytec3d.entities) -------------------------------------

    @property
    def elements(self) -> Any:
        """Every local element of the loaded model (an Entities): ``system.elements.attribute(COIL)``."""
        return self._require_model().elements

    @property
    def boundary(self) -> Any:
        """Every local boundary element of the loaded model (an Entities)."""
        return self._require_model().boundary

    @property
    def vertices(self) -> Any:
        """Every local vertex of the loaded model (an Entities)."""
        return self._require_model().vertices

    def fix(self, field: str, value: Any, on: Any = None, *, instance: int | None = None,
            component: int | str | None = None) -> None:
        """Fix DOFs of a field (essential DOFs; None frees them). Analysis data: may change between the steps.

        * ``on`` boundary elements, a boundary attribute set name, boundary attribute(s): a boundary condition - every
          DOF of the boundary elements (whole attributes), the value by MFEM's boundary projection (the tangential
          trace of an ND field, the normal one of an RT field);
        * ``on`` elements: every DOF of the elements (their closure), the value projected on the field's space;
        * ``on`` vertices: the vertex DOFs of an H1 field (grounding a potential: ``on=conductor.vertices().lowest()``);
        * ``instance``: the scalar DOF of a material (``ICOIL`` of a coil, the 2D ``V`` of a conductor).

        DOFs fixed on elements, vertices or instances win over boundary conditions; among boundary conditions the later
        wins on shared DOFs.

        Args:
            field: The field, or one of its blocks (``A_z``).
            value: A number, a vector, a function of the coordinates (n, sdim) -> values, one value per vertex
                (``on`` vertices), a time history of one (pytec3d.transient: evaluated at the end of every step), or
                None (free).
            on: The target (see above).
            instance: The material of a scalar DOF (instead of ``on``).
            component: One component of a vector field (an index or a label); None: all.

        Raises:
            ModelError: If no model is loaded, or the target does not fit the field.
            ValueError: If both or neither of ``on`` and ``instance`` are given.
        """
        if (on is None) == (instance is None):
            raise ValueError("fix: on= a set (boundary elements, elements, vertices) or instance= a material")
        self._history(("fix", field, _key(on), instance, component), value,
                      lambda v: self._fix(field, v, on, instance, component))

    def _fix(self, field: str, value: Any, on: Any, instance: int | None, component: int | str | None) -> None:
        from . import selection
        from .entities import Entities, Scope, boundary_attributes
        model = self._require_model()
        if instance is not None:
            selection.set_dof_value(model, field, value, material=instance, component=component)
        elif isinstance(on, Entities) and on.kind != "boundary":
            location = "elem" if on.kind == "elements" else "vertex"
            with Scope(model, on):
                selection.set_dof_value(model, field, value, location=location, component=component)
        else:
            selection.set_boundary_condition(model, field, value, boundary=boundary_attributes(on),
                                             component=component)

    def free(self, field: str, on: Any = None, *, instance: int | None = None,
             component: int | str | None = None) -> None:
        """Free DOFs fixed by :meth:`fix` (the same target)."""
        self.fix(field, None, on, instance=instance, component=component)

    def flux(self, name: str, value: Any, on: Any, total: bool = False) -> None:
        """Impose a natural boundary flux of the formulation (``J_in``, ``B_in``) on boundary elements (whole
        attributes), a boundary attribute set name or attribute(s). Analysis data.

        Args:
            name: The flux.
            value: A density (a number or a function of the coordinates); ``total=True``: the total over the
                target, spread uniformly; a time history of one; None removes it.
            on: The target.
            total: The value is a total (a current in A).
        """
        from . import selection
        from .entities import boundary_attributes
        model = self._require_model()
        self._history(("flux", name, _key(on), total), value,
                      lambda v: selection.set_boundary_flux(model, name, v, boundary_attributes(on), total))

    def load(self, name: str, value: Any, on: Any, component: int | None = None) -> None:
        """Set an element load of the formulation (``Js``, ``M``) or an element array on elements. Analysis data: the
        next step takes the values set now.

        Args:
            name: The load or the array.
            value: One value (a vector), or one per element of the target (increasing order); or a time history of
                them (pytec3d.transient: ``Ramp(0, 1e-3) * [0, 0, 1e6]``), evaluated at the end of every step.
            on: Elements: an Entities, an attribute set name, or attribute(s) (materials).
            component: One component of a vector load; None: all.
        """
        from . import selection
        from .entities import Scope
        model = self._require_model()
        target = _elements(model, on)

        def apply(v: Any) -> None:
            with Scope(model, target):
                selection.set_load(model, name, v, component)
        self._history(("load", name, _key(on), component), value, apply)

    def point_load(self, name: str, value: Any, on: Any = None, *, instance: int | None = None) -> None:
        """Set a load concentrated on DOFs: on the vertices of an H1 field (``AMPS`` entering a 3D conductor), or on
        the scalar DOF of a material (``instance``: ``U`` of a coil). None removes it. Analysis data.

        Args:
            name: The load.
            value: One value, or one per vertex of the target (increasing order), or a time history of it.
            on: Vertices (an Entities).
            instance: The material of a scalar DOF (instead of ``on``).
        """
        from . import selection
        from .entities import Scope
        model = self._require_model()
        if (on is None) == (instance is None):
            raise ValueError("point_load: on= vertices or instance= a material")
        if instance is None and on.kind != "vertices":
            raise ValueError(f"point_load: on= vertices, not {on.kind} (.vertices())")

        def apply(v: Any) -> None:
            if instance is not None:
                selection.set_point_load(model, name, v, material=instance)
                return
            with Scope(model, on):
                selection.set_point_load(model, name, v)
        self._history(("point_load", name, _key(on), instance), value, apply)

    def values(self, name: str, on: Any = None, component: int | str | None = None) -> np.ndarray:
        """The values of elements (a copy, increasing order): MATERIAL, an element array, or the element means of a DOF
        field or an output field (B, H, E, Jt, ...). Collective.

        Args:
            name: The quantity.
            on: Elements (an Entities, a set name, attribute(s)); None: all the local ones.
            component: One component of a vector, "magnitude", or None (all).
        """
        from . import selection
        from .entities import Scope
        model = self._require_model()
        with Scope(model, _elements(model, model.elements if on is None else on)):
            return selection.get_selection_values(self, name, component)

    def probe(self, name: str, points: Any, component: int | str | None = None) -> np.ndarray:
        """The values of a DOF field or an output field at physical points (any rank may give any points; NaN outside
        the mesh). Collective."""
        from . import selection
        self._require_model()
        return selection.get_values_at(self, name, points, component)

    def integrate(self, quantity: Any, on: Any = None, fields: tuple[str, ...] = (),
                  component: int | None = None, measure: str = "volume") -> Any:
        """The integral over elements of a DOF field or an output field, or of a function of the point values of
        ``fields`` (``lambda v: (v["E"] * v["Jt"]).sum(axis=1)``; ``"x"``: the point coordinates). Collective.

        Args:
            quantity: A field name or a function.
            on: Elements (an Entities, a set name, attribute(s)); None: the whole model.
            fields: The fields a function reads (``"x"``: the coordinates of the points, (n, 3)).
            component: One component of a vector; None: all.
            measure: ``"volume"`` (2D: with the out-of-plane measure, lz or lz 2 pi r), or ``"area"`` (2D: over the
                cross-section alone).

        Returns:
            A number, or a vector of the components.
        """
        from . import selection
        from .entities import Scope
        model = self._require_model()
        with Scope(model, _elements(model, model.elements if on is None else on)):
            return selection.integrate(self, quantity, fields, component, measure)

    def average(self, quantity: Any, on: Any = None, fields: tuple[str, ...] = (),
                component: int | str | None = None) -> Any:
        """The volume (2D: area) average over elements of a field or of a function of fields (as :meth:`integrate`);
        ``component="magnitude"``: of the magnitude of a vector field. Collective."""
        if component == "magnitude":
            name = quantity
            quantity, fields, component = (lambda v: np.linalg.norm(v[name].reshape(len(v[name]), -1), axis=1),
                                           (name,), None)
        def unit(v: dict[str, np.ndarray]) -> np.ndarray:
            return np.ones(len(next(iter(v.values()))))
        reference = fields[0] if fields else quantity
        volume = self.integrate(unit, on, (reference,))
        return self.integrate(quantity, on, fields, component) / volume

    # ---- functionals ---------------------------------------------------------------------------------------------

    def joule_loss(self, on: Any = None) -> float:
        """The power dissipated by the currents, int E . J dV (W; 2D: per its out-of-plane measure, the whole ring
        axisymmetric). Collective.

        Args:
            on: Elements (an Entities, a set name, attribute(s)); None: the whole model.
        """
        self._require_fields("joule_loss", ("E", "Jt"))
        return self.integrate(lambda v: np.einsum("ij,ij->i", v["E"], v["Jt"]), on, ("E", "Jt"))

    def magnetic_energy(self, on: Any = None) -> float:
        """The magnetic energy 1/2 int B . H dV (J): exact for linear materials; with a nonlinear law the integral of
        H dB is not this (it is the energy of the secant permeability). Collective."""
        self._require_fields("magnetic_energy", ("B", "H"))
        return 0.5 * self.integrate(lambda v: np.einsum("ij,ij->i", v["B"], v["H"]), on, ("B", "H"))

    def lorentz_force(self, on: Any) -> np.ndarray:
        """The Lorentz force on the currents of elements, int J x B dV (N, a 3-vector): the force on a conductor or
        a coil in the field (not on magnetized iron: Maxwell's stress tensor does that, not yet). Axisymmetric: the
        axial component (y) is the net force; the radial one (x) the integral of the radial density (the hoop
        stress's resultant over the revolution). Collective.

        Args:
            on: The elements (the conductor).
        """
        self._require_fields("lorentz_force", ("Jt", "B"))
        return np.asarray(self.integrate(lambda v: np.cross(v["Jt"], v["B"]), on, ("Jt", "B")), dtype=float)

    def torque(self, on: Any, axis: Any = (0.0, 0.0, 1.0), origin: Any = (0.0, 0.0, 0.0)) -> float:
        """The torque of the Lorentz force about an axis, axis . int (x - origin) x (J x B) dV (N m). Collective.

        Args:
            on: The elements.
            axis: The axis direction (normalized here).
            origin: A point of the axis.
        """
        self._require_fields("torque", ("Jt", "B"))
        a = np.asarray(axis, dtype=float)
        a = a / np.linalg.norm(a)
        o = np.asarray(origin, dtype=float)

        def density(v: dict[str, np.ndarray]) -> np.ndarray:
            return np.cross(v["x"] - o, np.cross(v["Jt"], v["B"])) @ a
        return float(self.integrate(density, on, ("x", "Jt", "B")))

    def current(self, on: Any) -> float:
        """The net out-of-plane current of 2D elements, int J_z dA over their cross-section (A; axisymmetric: the hoop
        current, along -phi - pyTEC3D's z). Collective.

        Args:
            on: The elements (a conductor's cross-section).

        Raises:
            ModelError: A 3D model (a current needs a cross-section surface there; a coil: :meth:`coil`).
        """
        if self._require_model().mesh.Dimension() != 2:
            raise ModelError("current: 2D only (3D: through a surface - not yet; a stranded coil: System.coil)")
        self._require_fields("current", ("Jt",))
        return float(self.integrate("Jt", on, component=2, measure="area"))

    def field(self, name: str) -> Any:
        """A field of the state as an MFEM grid function in its natural space (a new one): a DOF field or block in its
        own space; ``B`` of an edge A (3D) exactly as curl A in the Raviart-Thomas space of the same order; another
        output field L2-projected element by element on the discontinuous space of the model order (as the output
        files; a vector: three components ordered by nodes). Collective.

        Raises:
            ModelError: If the name is neither a DOF field or block nor an output field.
        """
        from .selection import Readings
        model = self._require_model()
        layout = self.layout
        if name in [b.name for b in layout.blocks]:
            return self.gridfunction(name)
        if name in layout.fields and len(layout.field_blocks(name)) == 1:
            return self.gridfunction(layout.field_blocks(name)[0].name)
        a = layout.fields.get("A")
        if name == "B" and a is not None and a.fec == "ND" and model.mesh.Dimension() == 3:
            rt = model._spaces.space("rt", self.order - 1)
            curl = mfem.ParDiscreteLinearOperator(a.fes, rt)
            curl.AddDomainInterpolator(mfem.CurlInterpolator())
            curl.Assemble()
            curl.Finalize()
            out = mfem.ParGridFunction(rt)
            curl.Mult(self.gridfunction(layout.field_blocks("A")[0].name), out)
            out._kept = curl   # (PyMFEM does not keep it alive; the space is the model's)
            return out
        if name not in model.element_type.output_fields:
            raise ModelError(f"{name}: neither a DOF field or block nor an output field of {model.element_type.name}")
        readings = Readings.of(self)
        values = readings.point_values(name)
        l2 = readings.projection.l2
        n = 3 ** model.element_type.output_fields[name].rank
        fes = l2 if n == 1 else mfem.ParFiniteElementSpace(model.mesh, l2.FEColl(), n, mfem.Ordering.byNODES)
        out = mfem.ParGridFunction(fes)
        out.GetDataArray()[:] = readings.projection.project(values).reshape(-1)
        out._kept = fes
        return out

    # ---- adaptivity ------------------------------------------------------------------------------------------------

    def error_estimate(self, quantity: str = "B") -> np.ndarray:
        """An error indicator per local element, Zienkiewicz-Zhu: the distance of a field (an output field, default B,
        or a DOF field) from its smoothed version, the global L2 projection on the continuous H1 space of the model
        order - ``eta_e^2 = int_e |F - P F|^2`` at the quadrature points (2D: with the out-of-plane measure). A material
        interface, where a component of the field jumps by right, is marked too. Collective.

        Args:
            quantity: The field.

        Returns:
            Shape (local elements,): the indicators (their squares sum to the squared global estimate).
        """
        from ._native import Native
        from .selection import Readings
        model = self._require_model()
        q = self.forms.coefficients.quadrature
        values = Readings.of(self).point_values(quantity).reshape(q.size, -1)
        n = values.shape[1]
        fes = model._spaces.space("h1", self.order)   # (component by component: one mass matrix)
        a = mfem.ParBilinearForm(fes)
        a.AddDomainIntegrator(Native.geometry_rule(mfem.MassIntegrator(), q.order))
        a.Assemble()
        a.Finalize()
        M = a.ParallelAssemble()
        jacobi = mfem.HypreDiagScale(M)
        cg = mfem.CGSolver(self.comm)
        cg.SetOperator(M)
        cg.SetPreconditioner(jacobi)
        cg.SetRelTol(1e-12)
        cg.SetMaxIter(2000)
        smoothed = np.zeros_like(values)
        kept: list[Any] = [a, M, jacobi, cg]
        marker = MfemHelpers.int_array(np.ones(int(model.mesh.attributes.Max()), dtype=np.int32))
        for k in range(n):
            qf = mfem.QuadratureFunction(q.space, 1)
            qf.GetDataArray()[:] = values[:, k]
            coefficient = Native.checked(qf)
            b = mfem.ParLinearForm(fes)
            b.AddDomainIntegrator(Native.geometry_rule(mfem.DomainLFIntegrator(coefficient), q.order))
            b.Assemble()
            B = b.ParallelAssemble()
            X = mfem.Vector(fes.GetTrueVSize())
            X.Assign(0.0)
            cg.Mult(B, X)
            smooth = mfem.ParGridFunction(fes)
            smooth.SetFromTrueDofs(X)
            projector = mfem.GridFunctionCoefficient(smooth)
            if q.mixed:   # (MFEM's generic projection: its fast ones take one element geometry)
                kept.append(projector)
                projector = mfem.RestrictedCoefficient(projector, marker)
            out = mfem.QuadratureFunction(q.space, 1)
            projector.Project(out)
            smoothed[:, k] = out.GetDataArray()
            kept += [qf, coefficient, b, smooth, projector]
        difference = values - smoothed
        density = np.einsum("ij,ij->i", difference, difference)
        weights = Readings.of(self).projection.weights
        squares = np.bincount(q.element, weights=weights * density, minlength=model.mesh.GetNE())
        del kept
        return np.sqrt(squares)

    def adapt(self, fraction: float = 0.5, quantity: str = "B") -> System:
        """Refine the elements whose error indicator (:meth:`error_estimate`) exceeds ``fraction`` of the largest, and
        give a new system of the same formulation and options on the refined model: the model's analysis data
        (boundary conditions, loads, fixed values on the model) carry over; the state starts from zero. This system is
        closed. For static analyses (an adaptive loop: solve, adapt, solve, ...). Collective.

        Hexahedra and quadrilaterals refine locally only on a non-conforming mesh (``Model.read(...,
        nonconforming=True)``); simplices refine conformingly otherwise.

        Args:
            fraction: The threshold, in (0, 1].
            quantity: The field of the estimate.

        Returns:
            The new system, the refined model loaded into it.

        Raises:
            ValueError: If the fraction is not in (0, 1].
        """
        if not 0.0 < fraction <= 1.0:
            raise ValueError(f"adapt: fraction must be in (0, 1], got {fraction}")
        model = self._require_model()
        errors = self.error_estimate(quantity)
        peak = self.comm.allreduce(float(errors.max(initial=0.0)), op=MPI.MAX)
        marked = np.nonzero(errors >= fraction * peak)[0] if peak > 0.0 else np.zeros(0, dtype=np.int64)
        options = self._options()
        self.close()
        model.refine(marked, nonconforming=model.mesh.Nonconforming())
        return type(self).of(model, **options)

    def _options(self) -> dict[str, Any]:
        """The options of the system (``adapt``: the new system's)."""
        return {"quadrature_order": self.quadrature_order, "rel_tol": self.rel_tol, "max_iter": self.max_iter,
                "print_level": self.print_level, "extrapolate": self.extrapolate}

    def _require_fields(self, what: str, names: tuple[str, ...]) -> None:
        """Check the formulation has the output fields a functional reads."""
        fields = self._require_model().element_type.output_fields
        missing = [n for n in names if n not in fields]
        if missing:
            raise ModelError(f"{what}: {self.element_type.name} has no output field {', '.join(missing)}")

    def coil(self, material: int) -> CoilState:
        """The state of a stranded coil (a material of the STRANDED_COIL domain): its current, the flux it links, its
        EMF and its terminal voltage - of the whole coil (its symmetry included). Collective.

        Raises:
            ModelError: If no model is loaded or the material is no coil of the formulation.
        """
        model = self._require_model()
        field = "ICOIL"
        f = self.layout.fields.get(field)
        if f is None or int(material) not in f.instances:
            raise ModelError(f"material {material} is no stranded coil of the model (the coils: "
                             f"{list(f.instances) if f is not None else 'none'})")
        _, index, _, form, _ = self.forms.circuit_instance(int(material))
        block = self.layout.field_blocks(field)[0]
        state = self.v if form == "C" else self.x                        # (time-integrated: its rate)
        local = np.asarray(state.GetDataArray())[block.offset:block.offset + block.size]
        current = float(model.comm.bcast(local[index] if block.size else None, root=0))
        regions = [r for r in model._regions if r.material == int(material)]
        value = self.forms.coefficients.value(model.element_type, "coil_r", regions)
        volume = self.integrate(lambda v: np.ones(len(v["psi_density"])), on=int(material), fields=("psi_density",))
        resistance = float(value.region_values[regions[0].attribute]) * volume   # (int coil_r dV: as solved)
        return CoilState(int(material), current, self.integrate("psi_density", on=int(material)),
                         self.integrate("emf_density", on=int(material)), resistance)

    def _require_model(self) -> Model:
        if self.model is None:
            raise ModelError("no model loaded: load_model(model) first")
        return self.model

    # ---- the steps -------------------------------------------------------------------------------------------------

    def start_report(self, scheme: TimeScheme, dt: float | None, ess: np.ndarray) -> StepReport:
        """Start the report of a step: its scheme, the essential DOFs of each block. Collective.

        Args:
            scheme: The step's time scheme.
            dt: Its time step (None: static).
            ess: Its essential true DOFs of the block vector (increasing).

        Returns:
            The report, also :attr:`report`.
        """
        step = {**self.DEFAULT_TIME_STEP, **self.time_step}
        if scheme.static:
            text = "static"
        elif self.time_order > 1:
            text = f"Newmark beta = {float(step['beta']):g}, gamma = {float(step['gamma']):g}"
        else:
            text = f"theta = {float(step['theta']):g}"
        blocks = self.layout.blocks
        bounds = np.searchsorted(ess, self.layout.offsets)   # (ess increasing: per block, one search)
        counts = self.comm.allreduce(np.diff(bounds).astype(np.int64))
        self.report = StepReport(None if scheme.static else dt, text,
                                 {b.name: int(c) for b, c in zip(blocks, counts)})
        return self.report

    # ---- time steps ----------------------------------------------------------------------------------------------

    def scheme(self, dt: float | None) -> TimeScheme:
        """The time scheme of a step: static (dt None, or a formulation of time order 0), else of the formulation's
        order, with the theta, beta, gamma of ``time_step``."""
        step = {**self.DEFAULT_TIME_STEP, **self.time_step}
        return TimeScheme.make(0.0 if dt is None else dt, self.time_order, dt is not None, float(step["theta"]),
                               float(step["beta"]), float(step["gamma"]))

    def singular(self, scheme: TimeScheme) -> bool:
        """Whether the step's matrix has no mass-type (value-value) term on the blocks of the field (the curl-curl or
        div-div operators alone are singular): for AMS / ADS."""
        weights = self.weights(scheme)
        return not any(self.forms.has_mass(weights, b.index) for b in self.layout.blocks)

    @staticmethod
    def weights(scheme: TimeScheme, tangent: bool = False) -> dict[str, float]:
        """The forms of the step's matrix and their weights: K + c_v C + c_a M (or their tangents)."""
        t = "_t" if tangent else ""
        return {"K" + t: 1.0, "C" + t: scheme.c_v, "M" + t: scheme.c_a}

    def history(self, scheme: TimeScheme) -> tuple[Any, Any]:
        """(h_v, h_a): the parts of v and a given by the state at the start of the step."""
        h_v, h_a = self.layout.vector(), self.layout.vector()
        u, v, a = (w.GetDataArray() for w in (self.x, self.v, self.a))
        h_v.GetDataArray()[:] = scheme.hu_v * u + scheme.hv_v * v + scheme.ha_v * a
        h_a.GetDataArray()[:] = scheme.hu_a * u + scheme.hv_a * v + scheme.ha_a * a
        return h_v, h_a

    def predict(self, scheme: TimeScheme, dt: float | None) -> None:
        """Move the state to the initial guess of a transient step (``extrapolate``). Collective.

        The state at its start extrapolated to its end by its rates, u_n + dt v_n (+ dt^2 / 2 a_n, second order) -
        the linear extrapolation of the last two solutions for theta = 1; the previous solution after a static step
        (v = a = 0). Before the essential values are set.
        """
        if not self.predicts(scheme, dt):
            return
        u = self.x.GetDataArray()
        u += dt * self.v.GetDataArray()
        if self.time_order > 1:
            u += 0.5 * dt * dt * self.a.GetDataArray()

    def predicts(self, scheme: TimeScheme, dt: float | None) -> bool:
        """Whether ``predict`` moves the state: a transient step with nonzero rates (``extrapolate``). Collective."""
        if not self.extrapolate or scheme.static or not dt:
            return False
        moving = bool(np.any(self.v.GetDataArray()) or (self.time_order > 1 and np.any(self.a.GetDataArray())))
        return bool(self.comm.allreduce(moving, op=MPI.LOR))

    def rhs(self, scheme: TimeScheme, h_v: Any, h_a: Any) -> Any:
        """F - C h_v - M h_a."""
        b = self.forms.vector("F")
        data = b.GetDataArray()
        if scheme.c_v:
            data -= self.forms.apply("C", h_v).GetDataArray()
        if scheme.c_a:
            data -= self.forms.apply("M", h_a).GetDataArray()
        return b

    def advance(self, scheme: TimeScheme, h_v: Any, h_a: Any, dt: float | None) -> None:
        """The rates at the end of the step (zero after a static one) and the new time."""
        u = self.x.GetDataArray()
        self.v.GetDataArray()[:] = scheme.c_v * u + h_v.GetDataArray() if not scheme.static else 0.0
        self.a.GetDataArray()[:] = scheme.c_a * u + h_a.GetDataArray() if not scheme.static else 0.0
        self.time += dt or 0.0

    # ---- shared machinery ----------------------------------------------------------------------------------------

    def essential(self) -> tuple[np.ndarray, np.ndarray]:
        """The essential true DOFs of the block vector and their values. Collective.

        Returns:
            The DOFs (increasing, int32) and their values: the inactive DOFs (zero), the boundary conditions of
            the model (MFEM's essential DOFs of their boundary attributes, in the order they were set: their values
            win, the later ones over the earlier ones) and the scalar DOFs fixed at instances (set_dof_value).
        """
        layout = self.layout
        idx = [b.offset + b.inactive_tdofs.astype(np.int64) for b in layout.blocks]
        val = [np.zeros(len(b.inactive_tdofs)) for b in layout.blocks]
        dofs, values = self.model._boundary_conditions.essential()   # (collective: on every rank)
        idx += dofs
        val += values
        fixed, fixed_values = self.model._dof_values.essential()      # the scalar DOFs fixed at instances
        idx.append(fixed)
        val.append(fixed_values)
        if layout.circuit is not None:                                # the currents of current-driven sources
            block = layout.block(layout.circuit.NAME)
            k, v = layout.circuit.essential()
            if block.size:   # (the circuit's unknowns: on the first rank)
                idx.append(block.offset + k)
                val.append(v)
        idx_all = np.concatenate(idx) if idx else np.zeros(0, dtype=np.int64)
        val_all = np.concatenate(val) if val else np.zeros(0)
        # the last occurrence of each DOF (np.unique keeps the first: on the reversed arrays)
        keys, first = np.unique(idx_all[::-1], return_index=True)
        return keys.astype(np.int32), val_all[::-1][first]

    def preconditioner(self, A: Any | None = None, singular: bool = True) -> Any:
        """hypre's preconditioner of a single-field system.

        Args:
            A: The matrix; None: set up by its solver's SetOperator (the Jacobians of Newton's method).
            singular: No mass term (AMS: SetSingularProblem).

        Returns:
            AMS (one ND block, one RT block in 2D), ADS (one RT block in 3D, with a mass term) or BoomerAMG (the
            H1 / L2 blocks of one field: its components as a system).

        Raises:
            SolveError: If the system has several fields, or a 3D RT field has no mass term.
        """
        blocks = self.layout.blocks
        fields = {b.field.name for b in blocks}
        if len(fields) != 1:
            raise SolveError(f"fields {sorted(fields)}: several fields - the field split (linear_solver)")
        field = blocks[0].field
        LOGGER.debug("Preconditioner of the field %s (%s, %s): %s.", field.name, field.fec,
                     "no mass term" if singular else "a mass term",
                     {"ND": "AMS", "RT": "AMS" if self.model.mesh.Dimension() == 2 else "ADS"}.get(field.fec,
                                                                                               "BoomerAMG"))
        if field.fec == "ND":
            ams =mfem.HypreAMS(field.fes) if A is None else mfem.HypreAMS(A, field.fes)
            ams.SetPrintLevel(0)
            if singular:
                ams.SetSingularProblem()
            return ams
        if field.fec == "RT":
            if self.model.mesh.Dimension() == 2:   # 2D H(div): a rotated H(curl), AMS on the RT space
                ams = mfem.HypreAMS(field.fes) if A is None else mfem.HypreAMS(A, field.fes)
                ams.SetPrintLevel(0)
                if singular:
                    ams.SetSingularProblem()
                return ams
            if singular:
                raise SolveError(f"field {field.name}: a div-div system without mass term (ADS needs one)")
            ads = mfem.HypreADS(field.fes) if A is None else mfem.HypreADS(A, field.fes)
            ads.SetPrintLevel(0)
            return ads
        if field.fec in ("H1", "L2", "scalar"):
            amg = mfem.HypreBoomerAMG() if A is None else mfem.HypreBoomerAMG(A)
            amg.SetPrintLevel(0)
            if len(blocks) > 1:   # the components as a system: equal blocks by nodes
                amg.SetSystemsOptions(len(blocks), True)
            return amg
        raise SolveError(f"field {field.name}: no preconditioner for {field.fec} yet")

    def gradient_kernel(self, A: Any, ess: np.ndarray, weights: dict[str, float]) -> GradientKernel:
        """The gradient kernel of an eliminated step matrix, made on the first matrix of its kind and kept. Collective.

        Which discrete gradients are in the kernel depends on the essential DOFs (their rows are the identity) and on
        which forms the matrix has (a mass term removes the gradients of its region) - not on the values: dt, theta,
        the laws' coefficients (curl grad = 0 whatever nu; the coupled A-V vectors (G e_i, -e_i) hold for any dt and
        sigma). The steps of a transient, the static steps and the Newton iterations of a set of fixed DOFs share one.

        Args:
            A: The eliminated matrix, or a function making it (called only when none is kept).
            ess: The essential DOFs.
            weights: The forms of the matrix and their weights (K alone, K + C, ...).

        Returns:
            The kernel (the oldest of more than four dropped). Collective: made again when it is not kept on
            every rank (the essential DOFs are local).
        """
        forms = tuple(sorted({f[0] for f, w in weights.items() if w}))
        key = (np.asarray(ess, dtype=np.int64).tobytes(), forms)
        kernel = self._kernels.get(key)
        if not self.comm.allreduce(int(kernel is not None), op=MPI.MIN):   # (the key is local: a miss anywhere)
            kernel = None
            if len(self._kernels) >= 4:     # (boundary conditions changing from step to step: the oldest dropped)
                self._kernels.pop(next(iter(self._kernels)))
            start = time.perf_counter()
            kernel = self._kernels[key] = GradientKernel(self, A() if callable(A) else A)
            if kernel.size:
                LOGGER.info("Gradient kernel of the step matrix (%s): %s discrete gradients, the right-hand sides "
                            "are made orthogonal to them (%.2f s).", " + ".join(forms), f"{kernel.size:,}",
                            time.perf_counter() - start)
            else:
                LOGGER.debug("No gradient kernel in the step matrix (%s) (%.2f s).", " + ".join(forms),
                             time.perf_counter() - start)
        return kernel

    def mixed(self) -> bool:
        """Whether the system has several fields (GMRES with the field split)."""
        return len(self.layout.fields) > 1

    def linear_solver(self, A: Any | None = None, singular: bool = True,
                      weights: dict[str, float] | None = None) -> Any:
        """The Krylov solver of a step's matrix, its preconditioner kept alive by it.

        Args:
            A: The matrix; None: set up by SetOperator.
            singular: One field: no mass-type term (AMS).
            weights: Several fields: the forms of the matrix and their weights (their mass terms per field).

        Returns:
            One field: preconditioned CG; several: FGMRES (right preconditioned: the tolerance on the true residual)
            with the field split.
        """
        if self.mixed():
            # right preconditioned (FGMRES): the tolerance on the true residual (fields of very different scales)
            prec = FieldSplit(self, weights or {"K": 1.0}, A)
            cg = mfem.FGMRESSolver(self.comm)
            cg.SetKDim(100)
        else:
            prec = self.preconditioner(A, singular)
            cg = mfem.CGSolver(self.comm)
        cg.SetPreconditioner(prec)
        cg.SetRelTol(self.rel_tol)
        cg.SetAbsTol(0.0)
        cg.SetMaxIter(self.max_iter)
        cg.SetPrintLevel(self.print_level)
        if A is not None:
            cg.SetOperator(A)
        cg._prec = prec
        return cg

    def norm(self, v: Any) -> float:
        """The global Euclidean norm of a vector of true DOFs."""
        a = np.asarray(v.GetDataArray())
        return float(np.sqrt(self.comm.allreduce(float(a @ a))))

    def gridfunction(self, block: str, x: Any | None = None) -> Any:
        """A grid function of one block of a vector: its local DOFs from the true DOFs.

        Args:
            block: The block's name.
            x: A block vector of true DOFs; default: the solution.

        Returns:
            The ParGridFunction (a new one).
        """
        return self.layout.block(block).gridfunction(self.x if x is None else x)


@dataclass(frozen=True)
class CoilState:
    """The state of a stranded coil after a step (System.coil): of the whole coil."""

    #: Its material.
    material: int
    #: Its current (A), along its direction T.
    current: float
    #: The flux it links (Wb): N / S int T . A dV.
    linkage: float
    #: Its EMF (V): the rate of the linked flux.
    emf: float
    #: Its resistance as the formulation solves it (ohm): R scaled by the modelled volume over the nominal one.
    resistance: float

    @property
    def voltage(self) -> float:
        """Its terminal voltage (V): R I + EMF."""
        return self.resistance * self.current + self.emf


class LinearSystem(System):
    """(K + c_v C + c_a M) u = F - C h_v - M h_a (static: K u = F); time-harmonic: (K + j omega C) U = F."""

    def solve_harmonic(self, frequency: float) -> Any:
        """The sinusoidal steady state at a frequency: the phasors U of (K + j omega C - omega^2 M) U = F, u(t) =
        Re(U e^(j omega t)). Collective.

        The analysis data now are the amplitudes at phase 0 (a cosine): the loads, the fixed values (the imaginary
        part fixed to zero on the same DOFs), the circuit's sources; time histories are not evaluated. The state is
        then the real part (phase 0; :meth:`set_phase` shows another instant, :meth:`phasor` gives a result's
        phasor). Solved in real form by FGMRES with the system's own preconditioner on each part (pytec3d._harmonic).

        Args:
            frequency: The frequency (Hz), > 0.

        Returns:
            The phasors (also :attr:`harmonic`): a pytec3d._harmonic.HarmonicSolution.

        Raises:
            ModelError: If no model is loaded.
            ValueError: If the frequency is not positive.
            SolveError: If the solve does not converge.
        """
        from . import _harmonic
        self._require_model()
        if not float(frequency) > 0.0:
            raise ValueError(f"solve_harmonic: the frequency must be positive, got {frequency}")
        start = time.perf_counter()
        self.harmonic = _harmonic.solve(self, float(frequency))
        self._step_cache = None   # (the matrices of a later step set up again)
        self.set_phase(0.0)
        LOGGER.info("Time-harmonic solution at %g Hz in %.2f s.", frequency, time.perf_counter() - start)
        return self.harmonic

    def _solve(self, dt: float | None) -> Any:
        """Solve a step by the linear solver (see :meth:`System.solve`).

        Raises:
            SolveError: If the linear solve does not converge.
        """
        scheme = self.scheme(dt)
        ess, values = self.essential()
        report = self.start_report(scheme, dt, ess)
        with report.timed("loads"):
            self.forms.update(("F",))           # the loads of this step; the matrices are kept
            h_v, h_a = self.history(scheme)
            b = self.rhs(scheme, h_v, h_a)
        if self.predicts(scheme, dt):
            self.predict(scheme, dt)
            report.start = "extrapolated"
        elif not scheme.static:
            report.start = "previous solution"
        self.x.GetDataArray()[ess] = values
        setups = self.setups
        with report.timed("step matrix"):
            step = self._step_matrix(scheme, ess)
        report.matrix = "set up" if self.setups != setups else "reused"
        x = self.x
        with report.timed("elimination"):
            mfem.EliminateBC(step.A, step.Ae, step.ess_list, x, b)
        with report.timed("gradient kernel"):   # the right-hand side made consistent with the matrix's kernel
            kernel = self.gradient_kernel(step.A, ess, self.weights(scheme))
            kernel.clean(b, step.ess_list)
        report.kernel = kernel.size
        self.current_matrix = step.A
        self.last_system = (step.A, b)
        # from the previous step's solution (extrapolated, x: its essential values set), to the target of a solve from
        # zero: MFEM's relative test would refer to the smaller initial residual. Its norm: the preconditioned one for
        # CG (MFEM's CG tests sqrt(r . B r)), the true one for FGMRES (right preconditioned)
        with report.timed("linear solve"):
            reference = self._reference_norm(step.solver, b, step.ess_list)
            s = step.solver
            if reference == 0.0:   # no load on the free rows: the solution is zero there (no target to reach)
                free = np.ones(x.Size(), dtype=bool)
                if step.ess_list.Size():
                    free[np.asarray(step.ess_list.GetDataArray(), dtype=np.int64)] = False
                x.GetDataArray()[free] = 0.0
                self.info = SolveInfo(True, 0, 0.0)
            else:
                s.iterative_mode = True
                s.SetRelTol(0.0)
                s.SetAbsTol(self.rel_tol * reference)
                s.Mult(b, x)
                self.info = SolveInfo(bool(s.GetConverged()), int(s.GetNumIterations()), float(s.GetFinalNorm()))
        report.linear_solves, report.linear_iterations = 1, self.info.iterations
        report.linear_norm, report.converged = self.info.final_norm, self.info.converged
        if not self.info.converged:
            raise SolveError(f"the linear solve did not converge: {self.info}")
        self.advance(scheme, h_v, h_a, dt)
        return self.x

    def _reference_norm(self, solver: Any, b: Any, ess: Any = None) -> float:
        """The norm of a right-hand side on its free rows in the convergence test of a solver. Collective.

        Args:
            solver: The Krylov solver.
            b: The eliminated right-hand side.
            ess: The eliminated rows (they hold the fixed values, of another scale): excluded.

        Returns:
            sqrt(b . B b) for CG (B its preconditioner), ||b|| for FGMRES.
        """
        free = mfem.Vector(b.Size())
        free.GetDataArray()[:] = b.GetDataArray()
        if ess is not None and ess.Size():
            free.GetDataArray()[np.asarray(ess.GetDataArray())] = 0.0
        if not isinstance(solver, mfem.CGSolver):
            return self.norm(free)
        z = mfem.Vector(b.Size())
        solver._prec.Mult(free, z)
        dot = float(np.dot(np.asarray(free.GetDataArray()), np.asarray(z.GetDataArray())))
        return float(np.sqrt(max(self.comm.allreduce(dot), 0.0)))

    def _step_matrix(self, scheme: TimeScheme, ess: np.ndarray) -> _StepMatrix:
        """The step's eliminated matrix with its solver and preconditioner: made again only when what defines it
        changes - the weights of the forms (dt, theta: rounded to 12 digits, the same step to the rounding of the step
        times) or the essential DOFs (not their values); else the previous step's, set up once (``setups`` counts
        them). Collective: reused only if it is unchanged on every rank (the essential DOFs are local - a scalar DOF
        fixed or freed changes those of the first rank only)."""
        weights = self.weights(scheme)
        key = (tuple((f, float(f"{w:.12g}")) for f, w in weights.items()), ess.tobytes())
        same = self._step_cache is not None and self._step_cache.key == key
        if self.comm.allreduce(int(same), op=MPI.MIN):
            return self._step_cache
        self._step_cache = None   # (the previous matrix and its preconditioner released first)
        A = self.forms.combined(weights)
        ess_list = MfemHelpers.int_array(ess)
        Ae = A.EliminateRowsCols(ess_list)
        self.current_matrix = A   # (read by the field split when the solver sets its operator)
        solver = self.linear_solver(A, self.singular(scheme), weights)
        self.setups += 1
        self._step_cache = _StepMatrix(key, A, Ae, ess_list, solver)
        return self._step_cache


@dataclass
class _StepMatrix:
    """The matrix of a linear system's steps, eliminated, its Krylov solver and preconditioner."""

    #: What defines it: the weights of the forms, the essential DOFs.
    key: tuple
    #: The eliminated matrix.
    A: Any
    #: Its eliminated part.
    Ae: Any
    #: Its essential DOFs, as an mfem.intArray.
    ess_list: Any
    #: Its Krylov solver (with its preconditioner).
    solver: Any


class NonlinearSystem(System):
    """MFEM's NewtonSolver on R(u) = K u + C v(u) + M a(u) - F with the tangent K_t + c_v C_t + c_a M_t: converged
    when ||R|| <= newton_rel_tol times the largest residual of the analysis so far (``max_residual``: of the steps
    before, of this step's start - the previous solution with the step's essential values; a transient step starts
    from it extrapolated with ``extrapolate=True``, ``System.predict``, when that lowers the residual) or <=
    newton_abs_tol: the test of pyTEC3D 0.5 (libMesh's relative residual tolerance), which a step near steady state,
    of a small residual, does not hold to round-off."""

    nonlinear: ClassVar[bool] = True
    #: not by default: Newton (undamped) may diverge from the extrapolated state where it converges from the previous
    #: one (bean_slab, a power law of exponent 100 at the field reversal: MFEM aborts on the NaN), though it saves a
    #: quarter to a third of the iterations elsewhere
    EXTRAPOLATE: ClassVar[bool] = False

    def __init__(self, formulation: Formulation | str | int | _library.ElementType, order: int = 1,
                 out_of_plane_length: float = 1.0,
                 newton_rel_tol: float = 1e-10, newton_abs_tol: float = 0.0, newton_max_iter: int = 20,
                 newton_line_search: int = 0, **kwargs: Any) -> None:
        """Create the nonlinear system of a formulation.

        Args:
            formulation: See :class:`System`.
            order: See :class:`System`.
            out_of_plane_length: See :class:`System`.
            newton_rel_tol: Newton's relative tolerance (to the largest residual of the analysis so far).
            newton_abs_tol: Newton's absolute tolerance.
            newton_max_iter: Newton's maximum number of iterations.
            newton_line_search: The most halvings of a Newton step (a backtracking line search: the step halved until
                the residual norm decreases; _native.py); 0: the full steps (MFEM's Newton).
            **kwargs: The other arguments of :class:`System`.
        """
        #: The nonlinear laws of the model data (registered when the model is loaded).
        self.laws: Laws | None = None
        #: Newton's tolerances and maximum number of iterations.
        self.newton_rel_tol, self.newton_abs_tol, self.newton_max_iter = newton_rel_tol, newton_abs_tol, newton_max_iter
        #: The most halvings of a Newton step (0: none).
        self.newton_line_search = int(newton_line_search)
        #: The outcome of the last Newton solve.
        self.newton_info: SolveInfo | None = None
        #: The step being solved: its scheme and history (h_v, h_a).
        self.step_state: tuple[TimeScheme, Any, Any] | None = None
        #: The forms whose residual is the rate of a law output (_newton.py), found when the model is loaded.
        self.output_rates: OutputRates | None = None
        #: The largest residual norm of the analysis so far: the reference of the relative test.
        self.max_residual = 0.0
        super().__init__(formulation, order, out_of_plane_length, **kwargs)

    def _options(self) -> dict[str, Any]:
        return {**super()._options(), "newton_rel_tol": self.newton_rel_tol, "newton_abs_tol": self.newton_abs_tol,
                "newton_max_iter": self.newton_max_iter, "newton_line_search": self.newton_line_search}

    def _forms(self, model: Model, coefficients: Coefficients) -> Forms:
        """The forms of a loaded model, its laws registered first: they override their coefficients."""
        self.laws = Laws(model, coefficients)
        return Forms(model, coefficients)

    def _loaded(self) -> None:
        """Find the output-rate forms of the loaded model.

        Raises:
            SolveError: If a form has law coefficients of inputs with and without rates.
        """
        self.output_rates = OutputRates(self)

    def update(self, x: Any) -> None:
        """Evaluate the laws at an iterate and re-evaluate the coefficients, before an assembly. Collective.

        Args:
            x: The iterate (its rates v(x), a(x) by the step's scheme).
        """
        if self.laws is not None and self.laws.selections:
            scheme, h_v, h_a = self.step_state
            u = np.asarray(x.GetDataArray())
            v, a = self.layout.vector(), self.layout.vector()
            v.GetDataArray()[:] = scheme.c_v * u + h_v.GetDataArray()
            a.GetDataArray()[:] = scheme.c_a * u + h_a.GetDataArray()
            self.laws.update((x, v, a))
        self.forms.update()

    def residual(self, x: Any, ess: np.ndarray) -> Any:
        """The residual R(u) = K u + C v(u) + M a(u) - F (the forms as last updated). Collective.

        Args:
            x: The iterate u.
            ess: The essential DOFs: zero there.

        Returns:
            R, a block vector of true DOFs.
        """
        scheme, h_v, h_a = self.step_state
        u = x.GetDataArray()
        r = self.forms.vector("F")
        data = r.GetDataArray()
        data *= -1.0
        data += self.forms.apply("K", x).GetDataArray()
        for form, c, h, order in (("C", scheme.c_v, h_v, 1), ("M", scheme.c_a, h_a, 2)):
            if not c:
                continue
            if form in self.output_rates.forms:   # the rate of Q(u) = C(u) u by the time scheme
                data += self.output_rates.rate(form, scheme, order, x)
                continue
            rate = self.layout.vector()
            rate.GetDataArray()[:] = c * u + h.GetDataArray()
            data += self.forms.apply(form, rate).GetDataArray()
        data[ess] = 0.0
        return r

    def jacobian(self, ess: np.ndarray) -> Any:
        """The tangent K_t + c_v C_t + c_a M_t (the forms as last updated), essential rows and columns eliminated.
        Collective.

        Args:
            ess: The essential DOFs.

        Returns:
            The HypreParMatrix (its eliminated part kept with it).
        """
        J = self.forms.combined(self.weights(self.step_state[0], tangent=True))
        J._eliminated = J.EliminateRowsCols(MfemHelpers.int_array(ess))
        return J

    def _solve(self, dt: float | None) -> Any:
        """Solve a step by Newton's method (see :meth:`System.solve`).

        Raises:
            SolveError: If Newton does not converge.
        """
        start_time = time.perf_counter()
        scheme = self.scheme(dt)
        x = self.x
        ess, values = self.essential()
        report = self.start_report(scheme, dt, ess)
        report.matrix = "tangent per iteration"
        h_v, h_a = self.history(scheme)
        self.output_rates.start(scheme)
        self.step_state = (scheme, h_v, h_a)
        # PyMFEM does not keep the operator and the solver of a NewtonSolver alive: held here during the solve
        residual = Residual(self, ess)
        if not scheme.static:
            report.start = "previous solution"
        if self.predicts(scheme, dt):
            self._start(scheme, dt, residual, ess, values)
        x.GetDataArray()[ess] = values
        solver = self.linear_solver(singular=self.singular(scheme), weights=self.weights(scheme, tangent=True))
        residual.watch(solver, report)
        if self.newton_line_search:   # (the trial residuals of the line search: recorded nowhere)
            trial = Residual(self, ess, record=False)
            newton = Native.backtracking_newton(self.model.mesh, trial, self.newton_line_search)
        else:
            newton = mfem.NewtonSolver(self.comm)
        newton.iterative_mode = True
        newton.SetSolver(solver)
        newton.SetOperator(residual)
        # ||R|| <= newton_rel_tol max(||R(u_0)||, the largest residual of the analysis so far) or <= newton_abs_tol
        newton.SetRelTol(self.newton_rel_tol)
        newton.SetAbsTol(max(self.newton_abs_tol, self.newton_rel_tol * self.max_residual))
        newton.SetMaxIter(self.newton_max_iter)
        newton.SetPrintLevel(-1 if not self.print_level else 1)
        reference = self.max_residual
        newton_start = time.perf_counter()
        report.timings["start"] = newton_start - start_time   # (the first phase of the table)
        newton.Mult(mfem.Vector(), x)
        # the linear solves: Newton's time but the residuals and the tangents (the preconditioners' set up included)
        report.timings["linear solves"] = (time.perf_counter() - newton_start - report.timings.get("residuals", 0.0)
                                           - report.timings.get("tangents", 0.0))
        self.newton_info = SolveInfo(bool(newton.GetConverged()), int(newton.GetNumIterations()),
                                     float(newton.GetFinalNorm()))
        report.linear_solves = len(report.newton) - 1
        report.linear_iterations = sum(k for _, _, k in report.newton)
        report.linear_norm = float(solver.GetFinalNorm()) if report.linear_solves else float("nan")
        report.converged = self.newton_info.converged
        first = report.newton[0][0] if report.newton else 0.0
        report.newton_tolerance = max(self.newton_abs_tol, self.newton_rel_tol * max(reference, first))
        if not self.newton_info.converged:
            raise SolveError(f"Newton did not converge: {self.newton_info}")
        self.output_rates.store(scheme)
        self.advance(scheme, h_v, h_a, dt)
        return x

    def _start(self, scheme: TimeScheme, dt: float, residual: Residual, ess: np.ndarray, values: np.ndarray) -> None:
        """The start of a transient step: the state extrapolated, kept only if its residual is finite and smaller than
        at the previous solution (a steep law - a power law of high exponent - may overflow beyond the previous state).
        The residual at the previous solution enters the reference of the test (a better guess is not held to a
        stricter test); the extrapolated one does not. Collective."""
        x = self.x
        x.GetDataArray()[ess] = values
        previous = np.array(x.GetDataArray(), copy=True)
        norms = []
        for k in range(2):
            if k:
                self.predict(scheme, dt)
                x.GetDataArray()[ess] = values
            r = mfem.Vector(x.Size())
            residual.record = not k
            residual.Mult(x, r)
            norms.append(self.norm(r))
        residual.record = True
        if not np.isfinite(norms[1]) or norms[1] >= norms[0]:
            x.GetDataArray()[:] = previous
            LOGGER.debug("Extrapolated start rejected: ||R|| %.3e, at the previous solution %.3e.", norms[1], norms[0])
        else:
            self.report.start = "extrapolated"


def _elements(model: Model, on: Any) -> Any:
    """Elements as an Entities: an Entities of elements, an attribute set name, or attribute(s)."""
    from .entities import Entities
    if isinstance(on, Entities):
        if on.kind != "elements":
            raise ValueError(f"elements expected, not {on.kind} (.elements())")
        return on
    if isinstance(on, str):
        return model.elements.in_set(on)
    return model.elements.attribute(on)


def _key(on: Any) -> Any:
    """A target as a key of the time histories: itself if hashable (an Entities, a name, a number), else its values
    (a list of attributes) or its identity."""
    try:
        hash(on)
        return on
    except TypeError:
        try:
            return ("values", np.asarray(on).tobytes())
        except Exception:   # noqa: BLE001 (any other object: its identity)
            return ("id", id(on))
