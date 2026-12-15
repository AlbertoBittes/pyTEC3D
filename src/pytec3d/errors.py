"""Exceptions raised by pytec3d.

Every exception of the package derives from :class:`PyTEC3DError`, so ``except PyTEC3DError`` catches them all. Each
also derives from the built-in exception that describes it (``ValueError``, ``RuntimeError``), so code written against
the built-in types keeps working.
"""


class PyTEC3DError(Exception):
    """Base class of the pytec3d exceptions."""


class ModelError(PyTEC3DError, ValueError):
    """A model the solver cannot build: its mesh, data, materials or loads."""






class SolveError(PyTEC3DError, RuntimeError):
    """A system the solver cannot handle, or a solve that did not converge."""


class BuildError(PyTEC3DError, RuntimeError):
    """The native helpers (compiled on first use against MFEM) cannot be compiled or loaded."""
