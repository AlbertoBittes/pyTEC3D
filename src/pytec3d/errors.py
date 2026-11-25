"""Exceptions raised by pytec3d.

Every exception of the package derives from :class:`PyTEC3DError`, so ``except PyTEC3DError`` catches them all. Each
also derives from the built-in exception that describes it (``ValueError``, ``RuntimeError``), so code written against
the built-in types keeps working.
"""


class PyTEC3DError(Exception):
    """Base class of the pytec3d exceptions."""


class ModelError(PyTEC3DError, ValueError):
    """A model the solver cannot build: its mesh, data, materials or loads."""


class LibraryError(PyTEC3DError, ValueError):
    """An element library definition the solver cannot use."""


class ExpressionError(PyTEC3DError, ValueError):
    """An expression that cannot be compiled or evaluated."""


class LayoutError(PyTEC3DError, ValueError):
    """A model whose fields cannot be laid out in blocks."""


class CouplingError(PyTEC3DError, ValueError):
    """A coupling of DOFs the solver cannot make."""


class LoweringError(PyTEC3DError, ValueError):
    """A kernel of the formulation without an MFEM integrator for its operands."""


class SolveError(PyTEC3DError, RuntimeError):
    """A system the solver cannot handle, or a solve that did not converge."""
