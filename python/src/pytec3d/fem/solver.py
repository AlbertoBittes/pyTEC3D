"""The solver: the orchestrator of an analysis - the formulation, loading the model, the steps, the results.

A typical analysis::

    from pytec3d.fem import selection as sel
    from pytec3d.fem.solver import Solver

    solver = Solver("Elem8", order=2)                  # the formulation (element type) and the order
    model = solver.load_model("coil")                  # the model files (or a Model): distributed, materials fixed
    sel.select_all(model)
    sel.select_ext(model, "edge")
    sel.set_boundary_condition(model, "A", 0.0)        # boundary conditions, loads: on the loaded model
    sel.select(model, "MATERIAL", 2, location="elem")
    sel.set_load(model, "Js", [0.0, 0.0, 1e6])
    solver.solve()                                     # a static step; solver.solve(dt): a transient one
    solver.write_output("coil")                        # the solution and the output fields (ParaView)

A model is serial until it is loaded (every rank holds all of it: the setup - materials, components, selections,
periodic boundaries - works on the whole mesh); ``load_model`` distributes it (MFEM's partitioning) and clears the
selection. The solver makes the system of the model (system.py): Newton's method (NonlinearSystem) with
``nonlinear=True`` (the nonlinear laws of the model data are evaluated), else the linear system; the options of the
solves (tolerances, theta, ...) are given to the solver. Before ``load_model`` the model can be edited (materials,
coordinate systems);
after it only loads (e.g. Js: every step takes the values set on the model then), boundary conditions and couplings
change, between the steps.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from . import library
from .model import Model, ModelError
from .system import LinearSystem, NonlinearSystem, System

#: the options of the nonlinear system only
_NEWTON = ("newton_rel_tol", "newton_abs_tol", "newton_max_iter")


class Solver:
    """The orchestrator of an analysis (see the module documentation)."""

    def __init__(self, formulation: str | int, order: int = 1, out_of_plane_length: float = 1.0,
                 nonlinear: bool = False, **options: Any):
        """@p formulation: an element type of the library (``"Elem8"``, 8); @p order: of the finite elements;
        @p out_of_plane_length: ``lz`` of the 2D formulations; @p nonlinear: Newton's method (the nonlinear laws of
        the model data); @p options: of the system (rel_tol, max_iter, print_level, theta, beta, gamma,
        quadrature_order, newton_rel_tol, newton_abs_tol, newton_max_iter)."""
        self.element_type = library.element_type(formulation)
        self.order = int(order)
        self.out_of_plane_length = float(out_of_plane_length)
        self.nonlinear = bool(nonlinear)
        self.options = options
        self._system: System | None = None
        self._writers: dict[tuple[str, str, str], Any] = {}

    # ---- the model ---------------------------------------------------------------------------------------------

    def load_model(self, model: Model | str | os.PathLike, comm: Any = None) -> Model:
        """Loads @p model (a Model, or its model files - storage.py) into the solver: its materials and coordinate
        systems are fixed, it is distributed over @p comm (default COMM_WORLD; MFEM's partitioning: the selection is
        cleared), its system is made. Returns the model. Collective."""
        if self._system is not None:
            raise ModelError("the solver has a model already")
        if not isinstance(model, Model):
            model = Model.read(model)
        options = dict(self.options)
        if not self.nonlinear:
            unused = sorted(set(options) & set(_NEWTON))
            if unused:
                raise ModelError(f"the options {unused} are for a nonlinear analysis (nonlinear=True)")
        cls = NonlinearSystem if self.nonlinear else LinearSystem
        self._system = cls(self.element_type.name, self.order, self.out_of_plane_length, **options)
        self._system.load_model(model, comm=comm)
        return model

    @property
    def system(self) -> System:
        """The system of the loaded model."""
        if self._system is None:
            raise ModelError("no model loaded: Solver.load_model(model) first")
        return self._system

    @property
    def model(self) -> Model:
        return self.system.model

    # ---- the steps -------------------------------------------------------------------------------------------

    def solve(self, dt: float | None = None) -> Any:
        """A static step (@p dt None) or a transient step of @p dt, with the loads and boundary conditions set on the
        model now; returns the solution (a block vector of true DOFs). Collective."""
        return self.system.solve(dt)

    @property
    def time(self) -> float:
        """The time of the analysis (the sum of the transient steps)."""
        return self.system.t

    # ---- results ---------------------------------------------------------------------------------------------

    def write_output(self, name: str, directory: str | os.PathLike = "output", format: str = "paraview",
                     fields: tuple[str, ...] | None = None) -> None:
        """Writes the current state (the DOF fields, the output fields of the formulation or @p fields) as the next
        cycle of the collection @p name in @p directory (output.py: ParaView or VisIt). Collective."""
        from .output import Writer
        key = (name, str(Path(directory)), format)
        if key not in self._writers:
            self._writers[key] = Writer(self.system, name, directory, format, fields)
        self._writers[key].write()

    def write_model(self, stem: str | os.PathLike) -> Path:
        """Writes the model files (Model.write: the mesh, arrays, boundary conditions, loads, model data).
        Collective."""
        return self.model.write(stem)
