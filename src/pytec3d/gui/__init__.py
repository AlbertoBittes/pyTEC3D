"""The viewer of pyTEC3D: the MFEM mesh of a model and its grid functions, live (optional: needs pygfx; the window also
PySide6 and qtconsole)::

    pytec3d-gui coil.mesh                    # the window: view, lists, Python console
    pytec3d-gui script.py                    # ... after running a script in its console

    from pytec3d.gui import View             # the view alone, e.g. images from a script
    view = View()
    view.system = system
    view.field = Field.B
    view.snapshot("b.png")

:class:`View` has plain attributes - what to show - and :meth:`View.replot`, that reads the mesh and the fields again;
the window's buttons and picks only write such lines in its console.
"""

from .quality import quality
from .view import View

__all__ = ["View", "quality"]
