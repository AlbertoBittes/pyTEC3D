"""The loads and boundary conditions a system applies (pytec3d.LinearSystem.boundary_condition, boundary_flux,
vertex_load, vertex_constraint, element_constraint, body_load): plain records of what was applied. Boundary
conditions, boundary fluxes and body loads act on whole attributes: they are given on attribute sets, by name
(Model.add_set); the others on selections, made on the system's (distributed) model, after the system.

A value: a number or a vector (constant), a Python function ``f(x)`` or ``f(x, t)`` (numba-compiled by PyMFEM's
``mfem.jit`` as an MFEM coefficient: NumPy operations on the point ``x``, the time ``t``; the globals it reads are
frozen when it is compiled), or an MFEM coefficient (its time set by the steps: SetTime). On scalar unknowns (one per
material: ICOIL, ...) and vertex loads: a number or a function of time ``g(t)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .field import Field
from .selection import Selection

__all__ = ["BodyLoad", "BoundaryCondition", "BoundaryFlux", "ElementConstraint", "VertexConstraint", "VertexLoad"]


@dataclass(eq=False)
class BoundaryCondition:
    """A DOF field fixed (Dirichlet) on a boundary attribute set (a scalar unknown: at the materials of an attribute
    set): ``dofs``, its local true DOFs (a scalar unknown: the materials)."""

    field: Field
    on: str
    value: Any
    coefficient: Any = None
    dofs: np.ndarray | None = None


@dataclass(eq=False)
class BoundaryFlux:
    """A flux (Neumann) entering through a boundary attribute set."""

    field: Field
    on: str
    value: Any
    coefficient: Any = None


@dataclass(eq=False)
class VertexLoad:
    """A load at the vertices of a selection (a scalar unknown: at the materials of its elements): its local true
    DOFs (a scalar unknown: the materials); the value (a number or g(t)) is added there with the formulation's sign."""

    field: Field
    on: Selection
    value: Any
    dofs: np.ndarray | None = None


@dataclass(eq=False)
class VertexConstraint:
    """An H1 field fixed (Dirichlet) at the vertices of a selection to a value (a number or g(t)): ``dofs``, its local
    true DOFs."""

    field: Field
    on: Selection
    value: Any
    dofs: np.ndarray | None = None


@dataclass(eq=False)
class ElementConstraint:
    """A DOF field fixed (Dirichlet) on every DOF of a selection's elements (their closure) to a value projected on
    the field's space (MFEM's ProjectCoefficient): ``dofs``, its local true DOFs."""

    field: Field
    on: Selection
    value: Any
    coefficient: Any = None
    dofs: np.ndarray | None = None


@dataclass(eq=False)
class BodyLoad:
    """A load per unit volume (Js) on an attribute set."""

    field: Field
    on: str
    value: Any
    coefficient: Any = None
