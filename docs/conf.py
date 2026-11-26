"""Sphinx configuration of the pyTEC3D documentation (docs/; build: sphinx-build -b html docs docs/_build/html)."""

import os
import sys

project = "pyTEC3D"
author = "pyTEC3D Team"
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "VERSION")) as _f:
    release = _f.read().strip()  # the single source of the version (tools/set_version.py)
version = release

# the package from the sources, for autodoc
sys.path.insert(0, os.path.abspath("../src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import element_library_page  # noqa: E402

element_library_page.write()   # user_manual/element_library.rst, from the JSON element library

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "sphinx.ext.intersphinx",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "design_pymfem_api.md"]
numfig = True

autosummary_generate = True
autosummary_imported_members = False
napoleon_use_ivar = True
# MFEM / MPI / numba / VTK are not needed to read the docstrings (the builders of the documentation have none of them)
autodoc_mock_imports = ["mfem", "mpi4py", "numba", "scipy", "vtk", "vtkmodules", "paraview", "pyvista", "swig"]
autodoc_default_options = {"members": True, "undoc-members": False, "show-inheritance": True}
autodoc_member_order = "bysource"

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
}

html_theme = "sphinx_rtd_theme"
html_title = f"pyTEC3D {release}"
