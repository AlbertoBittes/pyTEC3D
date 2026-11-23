"""Generated numba code compiled once per machine, not once per run: the point expressions of the coefficients
(coefficients.py) and the nonlinear laws (laws.py).

A generated source becomes a module file of the cache directory named by the hash of its text (and of the numba and
Python versions), imported once per process; its functions are ``@njit(cache=True)``, so numba keeps their machine code
next to the file and later runs load it instead of compiling. The same text gives the same file: the cache never goes
stale (an edited expression or helper is another text, another file).

The cache directory: ``$PYTEC3D_CACHE_DIR``, else ``~/.cache/pytec3d/jit`` (Windows: ``%LOCALAPPDATA%\\pytec3d\\jit``).
When it cannot be written, the code is compiled in memory (each run compiles it again). Several processes (MPI ranks)
may write the same file at once: each writes a temporary file and renames it (atomic).
"""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import os
import sys
import tempfile
from pathlib import Path
from types import ModuleType
from typing import Any

#: the header of every generated module: NumPy, numba's njit with the disk cache
HEADER = "import numpy as np\nfrom numba import njit\n"
JIT = "@njit(cache=True)"


def cache_dir() -> Path:
    """The directory of the generated modules (see the module documentation)."""
    given = os.environ.get("PYTEC3D_CACHE_DIR")
    if given:
        return Path(given)
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "pytec3d" / "jit"
    return Path.home() / ".cache" / "pytec3d" / "jit"


def function_source(f: Any) -> str:
    """The source of a plain module-level function, decorated for the cache."""
    return JIT + "\n" + inspect.getsource(f)


def load(source: str) -> ModuleType:
    """The module of a generated @p source (its text after HEADER): imported from the cache directory, else executed
    in memory without numba's disk cache."""
    import numba
    text = HEADER + source
    key = hashlib.sha256(f"{numba.__version__} {sys.version}\n{text}".encode()).hexdigest()[:24]
    name = f"pytec3d_jit_{key}"
    if name in sys.modules:
        return sys.modules[name]
    try:
        folder = cache_dir()
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{name}.py"
        if not path.is_file():
            fd, tmp = tempfile.mkstemp(dir=folder, suffix=".tmp")
            with os.fdopen(fd, "w") as f:
                f.write(text)
            os.replace(tmp, path)
    except OSError:
        module = ModuleType(name)
        exec(compile(text.replace(JIT, "@njit"), f"<{name}>", "exec"), module.__dict__)  # noqa: S102
        sys.modules[name] = module
        return module
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


__all__ = ["cache_dir", "function_source", "load"]
