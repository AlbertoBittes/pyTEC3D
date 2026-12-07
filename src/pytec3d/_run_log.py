"""The log of an analysis (System): its log file, the summary of the loaded model, a table per step, the run summary.

As pyTEC3D 0.5 did (its Python log and its C++ solver tables):

* the log file of the run (``<name>.log`` in the working directory by default; the environment variable
  ``PYTEC3D_LOG_FILE`` gives another path, or ``0`` / ``false`` / ``off`` for none): the package log and the tables;
* at the load: the provenance of the run (``Run``: command, host, versions, checksums of the model files and of the
  script), the formulation (``Analysis``), the mesh (``Mesh``: elements by geometry, distribution over the ranks,
  bounding box), the materials (``Model: materials``) and the unknowns (``Fields``: spaces, true DOFs);
* per step: ``Step k solved`` (scheme, essential DOFs by block, step matrix set up or reused, start of
  the step, gradient kernel, linear solves, Newton, wall time by phase) and, for Newton, ``Newton iterations``;
* at the end (System.close, or the exit of the interpreter): ``Run summary`` (a row per step) and ``Run totals``, and
  the steps as a CSV file next to the log file.

The figures that need collective operations are computed on every rank; the tables are built on rank 0 only. The
standard output of the other ranks is silenced while the log is open (``root_only_output``).

``SolveInfo`` and ``StepReport`` are what a solve and a step of the system report to it.
"""

from __future__ import annotations

import atexit
import csv
import dataclasses
import os
import sys
import time
import weakref
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from ._logging import Log
from ._mfem import MPI, mfem
from ._report import Report, Table
from .errors import LibraryError
from .formulations import Formulation

#: The log of the analyses.
LOGGER = Log.get("pytec3d.system")


@dataclass
class SolveInfo:
    """The outcome of an iterative solve (Krylov or Newton)."""

    #: Whether it converged.
    converged: bool
    #: Its number of iterations.
    iterations: int
    #: The norm of its final residual (in the solver's test).
    final_norm: float


@dataclass
class StepReport:
    """What a step did, for the log and the run summary (``System.report``, made by ``solve``)."""

    #: The time step (None: a static step).
    dt: float | None
    #: The time scheme: "static", "theta = 1", "Newmark beta = 0.25, gamma = 0.5".
    scheme: str
    #: The essential true DOFs (fixed and inactive) of each block, over all the ranks.
    essential: dict[str, int] = dataclasses.field(default_factory=dict)
    #: The step matrix: "set up", "reused" (linear systems), "tangent per iteration" (Newton).
    matrix: str = "-"
    #: The start of a transient step: "extrapolated", "previous solution" (extrapolation rejected or off), "-".
    start: str = "-"
    #: The discrete gradients the right-hand sides are made orthogonal to (the gradient kernel; 0: none).
    kernel: int = 0
    #: The number of linear solves.
    linear_solves: int = 0
    #: Their iterations, in all.
    linear_iterations: int = 0
    #: The final norm of the last linear solve (in its test).
    linear_norm: float = float("nan")
    #: Newton's iterates: (||R||, ||du||, linear iterations of the solve before; nan / 0 for the start).
    newton: list[tuple[float, float, int]] = dataclasses.field(default_factory=list)
    #: The tolerance of Newton's test on ||R|| (newton_rel_tol times the largest residual of the analysis, or
    #: newton_abs_tol).
    newton_tolerance: float = float("nan")
    #: Whether the step converged.
    converged: bool = False
    #: The wall time of the phases of the step, by phase (seconds).
    timings: dict[str, float] = dataclasses.field(default_factory=dict)

    @contextmanager
    def timed(self, phase: str) -> Iterator[None]:
        """Add the wall time of a block to a phase.

        Args:
            phase: The phase.
        """
        start = time.perf_counter()
        try:
            yield
        finally:
            self.timings[phase] = self.timings.get(phase, 0.0) + time.perf_counter() - start


class RunLog:
    """The log of one analysis (see the module documentation)."""

    #: The environment variable of the log file: a path, or 0 / false / off / no for none.
    FILE_VARIABLE: ClassVar[str] = "PYTEC3D_LOG_FILE"
    #: The values of :attr:`FILE_VARIABLE` that disable the log file.
    OFF: ClassVar[tuple[str, ...]] = ("", "0", "false", "off", "no")
    #: MFEM's geometry names, by its Geometry::Type.
    GEOMETRIES: ClassVar[dict[int, str]] = {0: "POINT", 1: "SEGMENT", 2: "TRIANGLE", 3: "QUADRILATERAL",
                                            4: "TETRAHEDRON", 5: "HEXAHEDRON", 6: "PRISM", 7: "PYRAMID"}
    #: The columns of the steps CSV file.
    CSV_COLUMNS: ClassVar[tuple[str, ...]] = ("index", "time", "dt", "scheme", "matrix", "start", "kernel",
                                              "newton_iterations", "linear_solves", "linear_iterations",
                                              "linear_norm", "converged", "wall_seconds", "output", "phases")

    #: The logs not closed yet: closed (their run summary) at the exit of the interpreter.
    _open: ClassVar[weakref.WeakSet] = weakref.WeakSet()
    #: Whether the exit hook is registered.
    _hooked: ClassVar[bool] = False

    def __init__(self, log_file: bool | str | os.PathLike = True, root_only_output: bool = True) -> None:
        """Create the log of an analysis; nothing is written until a model is loaded.

        Args:
            log_file: The log file: True for ``<name>.log`` in the working directory (unless ``PYTEC3D_LOG_FILE``
                says otherwise), a path, or False for none.
            root_only_output: Silence ``sys.stdout`` on the MPI ranks other than 0 until :meth:`close`.

        Raises:
            TypeError: If ``log_file`` is not a bool or a path.
        """
        if not isinstance(log_file, (bool, str, os.PathLike)):
            raise TypeError(f"log_file must be a bool or a path, got {type(log_file).__name__}")
        #: The log file option.
        self.option = log_file
        #: The name of the run (the stem of the model files, else of the script): the log file and the summary.
        self.name = self.script_stem()
        #: The log file of the run (None: none, or not started).
        self.path: Path | None = None
        #: One record per step (the summary, the CSV file).
        self.steps: list[dict[str, Any]] = []
        #: The wall and CPU (rank 0) times at the start.
        self.start = (time.perf_counter(), time.process_time())
        #: The warnings and errors logged before the run.
        self.counts_at_start = Log.counts()
        #: The true DOFs of the loaded model, over all the ranks.
        self.dofs = 0
        #: The standard output replaced on the other ranks (restored by close).
        self._saved_stdout: Any = None
        #: Whether the log is closed.
        self.closed = False
        if root_only_output and Log.rank() != 0:
            self._saved_stdout = sys.stdout
            sys.stdout = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115 - closed by close()
        RunLog._open.add(self)
        if not RunLog._hooked:
            # after mpi4py's own exit hook is registered (it finalizes MPI): this one runs first
            from ._mfem import MPI  # noqa: F401
            atexit.register(RunLog._close_all)
            RunLog._hooked = True

    # ---- the log file ------------------------------------------------------------------------------------------------

    @staticmethod
    def script_stem() -> str:
        """The stem of the script run (``pytec3d`` in an interactive session).

        Returns:
            The stem.
        """
        script = sys.argv[0] if sys.argv and sys.argv[0] not in ("", "-c") else ""
        return Path(script).stem or "pytec3d"

    def open(self, name: str | None = None) -> None:
        """Start the log file of the run, once: the package log and the tables are written to it (rank 0).

        Args:
            name: The name of the run (the stem of the model files); default: the script's.
        """
        if name:
            self.name = name
        if self.path is not None:
            return
        option: bool | str | os.PathLike = self.option
        if option is True:
            variable = os.environ.get(self.FILE_VARIABLE)
            if variable is not None:
                option = False if variable.strip().lower() in self.OFF else variable
        if option is False:
            return
        self.path = Path(f"{self.name}.log" if option is True else os.fspath(option)).absolute()
        Log.open_file(self.path)
        LOGGER.info("Logging to '%s'.", self.path)

    def close(self) -> None:
        """Print the run summary (if a step was solved), write the steps CSV file, close the log file and restore the
        standard output. Idempotent; not collective (rank 0 prints)."""
        if self.closed:
            return
        self.closed = True
        RunLog._open.discard(self)
        try:
            if self.steps:
                self.summary()
        finally:
            Log.close_file()
            if self._saved_stdout is not None:
                sys.stdout.close()
                sys.stdout, self._saved_stdout = self._saved_stdout, None

    @classmethod
    def _close_all(cls) -> None:
        """Close the logs left open (the exit of the interpreter)."""
        for log in list(cls._open):
            log.close()

    # ---- the loaded model --------------------------------------------------------------------------------------------

    def load_summary(self, system: Any, model_files: Path | None, seconds: float) -> None:
        """Log the loaded model: the provenance, the formulation, the mesh, the materials, the fields. Collective.

        Args:
            system: The system, its model loaded.
            model_files: The root file of the model files (None: a model made in the script).
            seconds: The wall time of the load.
        """
        model = system.model
        comm, mesh = model.comm, model.mesh
        layout = system.layout
        # ---- the figures of every rank (collective)
        ne = mesh.GetNE()
        per_rank = comm.allgather(ne)
        attributes = np.bincount(model._attributes, minlength=model._n_attributes + 1)[: model._n_attributes + 1]
        attributes = comm.allreduce(attributes.astype(np.int64))
        geometries = model._spaces.element_geometries()
        by_geometry = comm.allreduce(np.bincount(geometries, minlength=mfem.Geometry.NUM_GEOMETRIES).astype(np.int64))
        box = self._bounding_box(mesh, comm)
        sizes = comm.allreduce(np.array([[b.size, len(b.inactive_tdofs) + b.removed] for b in layout.blocks],
                                        dtype=np.int64))
        mesh_order = mesh.GetNodes().FESpace().GetMaxElementOrder() if mesh.GetNodes() is not None else 1
        local = np.unique(np.stack([model.materials, model._frames], axis=1), axis=0).tolist() if ne else []
        frames: dict[int, set[int]] = {}   # the frames of each material's elements
        for m, k in (pair for part in comm.allgather(local) for pair in part):
            frames.setdefault(m, set()).add(k)
        self.dofs = int(sizes[:, 0].sum()) if len(sizes) else 0
        if not Report.printing():
            LOGGER.info("Model loaded in %.2f s.", seconds)
            return
        # ---- the tables (rank 0)
        script = os.path.abspath(sys.argv[0]) if sys.argv and sys.argv[0] else None
        inputs = {"Model files": model_files, "Script": script if script and os.path.isfile(script) else None}
        etype = model.element_type
        analysis = Table("Analysis")
        try:
            named = f"{Formulation.of(etype)} = "
        except LibraryError:
            named = ""
        analysis.row(["Formulation", f"{named}{etype.name}: {etype.description}"])
        analysis.row(["Geometry", f"{etype.geometry}{', axisymmetric' if etype.axisymmetric else ''}"])
        analysis.row(["Order", model.order])
        analysis.row(["Time order", f"{etype.time_order} (0 static, 1 first order, 2 second order)"])
        if mesh.Dimension() == 2:
            analysis.row(["Out-of-plane length", f"{model.lz:g}"])
        analysis.row(["Solution", "Newton's method (nonlinear laws)" if system.nonlinear else "linear"])
        analysis.row(["Linear solver", "FGMRES + field split" if system.mixed() else "PCG + hypre"])
        analysis.row(["Linear tolerance", f"relative {system.rel_tol:.1e}, at most {system.max_iter} iterations"])
        if system.nonlinear:
            analysis.row(["Newton tolerance", f"relative {system.newton_rel_tol:.1e} (to the largest residual), "
                                              f"absolute {system.newton_abs_tol:.1e}, at most "
                                              f"{system.newton_max_iter} iterations"])
            analysis.row(["Newton line search", f"backtracking, at most {system.newton_line_search} halvings"
                          if system.newton_line_search else "none (full steps)"])
        analysis.row(["Start of transient steps", "extrapolated" if system.extrapolate else "previous solution"])

        mesh_table = Table("Mesh")
        mesh_table.row(["Dimension", f"{mesh.Dimension()} (space {mesh.SpaceDimension()})"])
        mesh_table.row(["Geometry order", mesh_order])
        mesh_table.row(["Elements", f"{sum(per_rank):,}"])
        mesh_table.row(["By geometry", ", ".join(f"{self.GEOMETRIES.get(g, g)} {int(n):,}"
                                                 for g, n in enumerate(by_geometry) if n)])
        mesh_table.row(["Non-conforming", "yes" if mesh.Nonconforming() else "no"])
        mesh_table.row(["MPI ranks", comm.Get_size()])
        if comm.Get_size() > 1:
            mesh_table.row(["Elements by rank", f"min {min(per_rank):,}, max {max(per_rank):,}, mean "
                                                f"{sum(per_rank) / len(per_rank):,.0f}"])
        mesh_table.section("Bounding box")
        for axis, (lo, hi) in zip("xyz", box):
            mesh_table.row([axis, f"[{lo:.6g}, {hi:.6g}]"])

        materials = Table("Model: materials (MATERIAL ids)")
        materials.header(["MATERIAL", "Domain", "Elements", "Properties", "Nonlinear law", "Frames"])
        laws = model.data.get("nonlinear_laws", {})
        rows: dict[int, list[Any]] = {}
        for r in model._regions:
            count = int(attributes[r.attribute])
            if r.material in rows:
                rows[r.material][2] += count
                continue
            props = model._material(r.material)
            rows[r.material] = [r.material, r.domain, count, self._properties(props),
                                self._law_names(model, laws.get(str(r.material))),
                                self._frames(model, frames.get(r.material, {0}))]
        for row in rows.values():
            materials.row([row[0], row[1], f"{row[2]:,}", *row[3:]])

        fields = Table("Fields")
        fields.header(["Field", "Space", "Order", "Blocks", "True DOFs", "Inactive"])
        total = 0
        for name, f in layout.fields.items():
            blocks = layout.field_blocks(name)
            n = int(sum(sizes[b.index, 0] for b in blocks))
            inactive = int(sum(sizes[b.index, 1] for b in blocks))
            total += n
            order = "-" if f.fec in ("scalar", "circuit") else blocks[0].fes.GetMaxElementOrder()
            fields.row([name, f.fec, order, ", ".join(b.name for b in blocks), f"{n:,}", f"{inactive:,}"])
        fields.section(f"All fields: {total:,} true DOFs")
        Report.print(Report.provenance(inputs, comm.Get_size()), analysis, mesh_table, materials, fields)
        LOGGER.info("Model loaded in %.2f s: %s elements, %s true DOFs, %d rank(s).", seconds, f"{sum(per_rank):,}",
                    f"{total:,}", comm.Get_size())

    @staticmethod
    def _bounding_box(mesh: Any, comm: Any) -> np.ndarray:
        """The bounding box of a mesh over all the ranks, from its nodes (its vertices without nodes: those of a
        periodic mesh are not its points). Collective.

        Args:
            mesh: The (Par)Mesh.
            comm: Its communicator.

        Returns:
            Shape (space dimension, 2): the lower and upper bounds.
        """
        sdim = mesh.SpaceDimension()
        nodes = mesh.GetNodes()
        if nodes is not None:
            data = np.asarray(nodes.GetDataArray())
            by_vdim = nodes.FESpace().GetOrdering() == 1   # (mfem.Ordering.byVDIM)
            points = data.reshape(-1, sdim) if by_vdim else data.reshape(sdim, -1).T
        else:
            points = np.asarray(mesh.GetVertexArray(), dtype=float).reshape(mesh.GetNV(), -1)[:, :sdim]
        lo = points.min(axis=0) if len(points) else np.full(sdim, np.inf)
        hi = points.max(axis=0) if len(points) else np.full(sdim, -np.inf)
        glo, ghi = np.empty(sdim), np.empty(sdim)
        comm.Allreduce(np.ascontiguousarray(lo, dtype=float), glo, op=MPI.MIN)
        comm.Allreduce(np.ascontiguousarray(hi, dtype=float), ghi, op=MPI.MAX)
        return np.stack([glo, ghi], axis=1)

    @staticmethod
    def _law_names(model: Any, entries: Any) -> str:
        """The laws of a material the formulation uses (an entry or a list of them; "-" for none)."""
        from . import _library
        if not entries:
            return "-"
        bindings = _library.Library.law_bindings()
        names = []
        for entry in entries if isinstance(entries, (list, tuple)) else [entries]:
            name = str(entry.get("type", "-"))
            b = bindings.get(name)
            if b is None or b.element_types is None or model.element_type.name in b.element_types:
                names.append(name)
        return ", ".join(names) or "-"

    @staticmethod
    def _frames(model: Any, indices: set[int]) -> str:
        """The frames of a material's elements: "global", or the type of each coordinate system (Model._frames)."""
        names = [("global" if k == 0 else type(model._coordinate_systems[k]).__name__.replace("CoordinateSystem", ""))
                 for k in sorted(indices)]
        return ", ".join(names)

    @staticmethod
    def _properties(props: Any) -> str:
        """The material properties as text: ``mur = 1000; rho = 1e-08 I`` (an isotropic tensor: its value times I).

        Args:
            props: The material's properties (domain excluded).

        Returns:
            The text ("-" for none).
        """
        out = []
        for key, value in props.items():
            if key == "domain":
                continue
            if isinstance(value, Mapping):   # (an orientation, a computed direction: its kind / its attributes)
                out.append(f"{key} = " + " ".join(f"{k} {v}" for k, v in value.items() if k != "matrix"))
                continue
            a = np.asarray(value, dtype=float) if not isinstance(value, str) else None
            if a is None:
                text = str(value)
            elif a.ndim == 2 and a.shape[0] == a.shape[1] and np.allclose(a, a[0, 0] * np.eye(len(a))):
                text = f"{a[0, 0]:g} I"
            elif a.ndim == 0:
                text = f"{float(a):g}"
            else:
                text = np.array2string(a, separator=", ", formatter={"float_kind": lambda v: f"{v:g}"})
                text = " ".join(text.split())
            out.append(f"{key} = {text}")
        return "; ".join(out) or "-"

    # ---- the steps ---------------------------------------------------------------------------------------------------

    def step(self, system: Any, seconds: float) -> None:
        """Record the step just solved (or failed) and print its tables.

        Args:
            system: The system.
            seconds: The wall time of the step.
        """
        report = system.report
        if report is None:
            return
        index = len(self.steps)
        newton = len(report.newton) - 1 if system.nonlinear else None
        self.steps.append({
            "index": index, "time": system.time, "dt": report.dt, "scheme": report.scheme, "matrix": report.matrix,
            "start": report.start, "kernel": report.kernel, "newton_iterations": newton,
            "linear_solves": report.linear_solves, "linear_iterations": report.linear_iterations,
            "linear_norm": report.linear_norm, "converged": report.converged, "wall_seconds": seconds,
            "output": None, "phases": "; ".join(f"{k} {v:.3f}" for k, v in report.timings.items()),
        })
        state = "solved" if report.converged else "NOT CONVERGED"
        LOGGER.info("Step %d %s: t = %.6g (%s), %s, %.2f s.", index, state, system.time, report.scheme,
                    f"{newton} Newton iteration(s), {report.linear_iterations} linear iteration(s)"
                    if newton is not None else f"{report.linear_iterations} linear iteration(s)", seconds)
        if not Report.printing():
            return
        tables = []
        if report.newton:
            r0 = report.newton[0][0] or 1.0
            newton_table = Table(f"Newton iterations: t = {system.time:.4e} (tolerance ||R|| <= "
                                 f"{report.newton_tolerance:.3e})")
            newton_table.header(["Iterate", "Residual ||R||", "Reduction", "Step ||du||", "Linear its"])
            for k, (norm, step, its) in enumerate(report.newton):
                newton_table.row([k, f"{norm:.3e}", f"{norm / r0:.3e}", "-" if k == 0 else f"{step:.3e}",
                                  "-" if k == 0 else its])
            tables.append(newton_table)
        table = Table(f"Step {index} {state}: t = {system.time:.4e}")
        table.row(["Scheme", report.scheme])
        table.row(["dt", "-" if report.dt is None else f"{report.dt:.4e}"])
        table.row(["True DOFs", f"{self.dofs:,}"])
        table.row(["Essential DOFs (fixed, inactive)", ", ".join(f"{b} {n:,}" for b, n in report.essential.items())])
        table.row(["Step matrix", report.matrix])
        if report.dt is not None:
            table.row(["Start", report.start])
        table.row(["Gradient kernel", f"{report.kernel:,} gradients (right-hand sides projected)" if report.kernel
                   else "-"])
        if newton is not None:
            table.row(["Newton iterations", newton])
        table.row(["Linear solves", report.linear_solves])
        table.row(["Linear iterations", report.linear_iterations])
        table.row(["Final linear norm", f"{report.linear_norm:.3e}"])
        table.row(["Converged", "yes" if report.converged else "no"])
        table.section("Wall time (s)")
        for phase, t in report.timings.items():
            table.row([phase, f"{t:.3f}"])
        table.row(["Total", f"{seconds:.3f}"])
        tables.append(table)
        Report.print(*tables)

    def output(self, text: str) -> None:
        """Note the output written after the last step.

        Args:
            text: What was written (``<collection> cycle <n>``).
        """
        if self.steps and self.steps[-1]["output"] is None:
            self.steps[-1]["output"] = text

    # ---- the end -----------------------------------------------------------------------------------------------------

    def summary(self) -> None:
        """Print the run summary and totals, and write the steps CSV file next to the log file (rank 0)."""
        if Log.rank() != 0:
            return
        wall = time.perf_counter() - self.start[0]
        cpu = time.process_time() - self.start[1]
        warnings, errors = (now - then for now, then in zip(Log.counts(), self.counts_at_start))
        csv_path = None
        if self.path is not None:
            csv_path = self.path.with_name(f"{self.path.stem}_steps.csv")
            with open(csv_path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=self.CSV_COLUMNS, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(self.steps)
        table = Table(f"Run summary: {self.name}")
        table.header(["Step", "Time", "Scheme", "Newton its", "Linear its", "Converged", "Wall (s)", "Output"])
        for s in self.steps:
            table.row([s["index"], f"{s['time']:.4e}", s["scheme"],
                       "-" if s["newton_iterations"] is None else s["newton_iterations"], s["linear_iterations"],
                       "yes" if s["converged"] else "NO", f"{s['wall_seconds']:.2f}", s["output"] or "-"])
        totals = Table(f"Run totals: {self.name}")
        totals.row(["Steps", len(self.steps)])
        totals.row(["Wall time (s)", f"{wall:.2f}"])
        totals.row(["CPU time, rank 0 (s)", f"{cpu:.2f}"])
        totals.row(["Warnings", warnings])
        totals.row(["Errors", errors])
        totals.row(["Log file", self.path or "-"])
        totals.row(["Steps (CSV)", csv_path or "-"])
        Report.print(table, totals)
