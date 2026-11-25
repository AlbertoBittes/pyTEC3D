"""Generated numba code compiled once per machine, not once per run: the point expressions of the coefficients
(_coefficients.py) and the nonlinear laws (_laws.py). Internal to pyTEC3D.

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
import textwrap
from pathlib import Path
from types import ModuleType
from typing import Any, ClassVar

from ._logging import Log

#: The log of the compiled law code.
LOGGER = Log.get("pytec3d.jit")


class JitCache:
    """The disk cache of the generated numba modules: never instantiated, its methods are class methods."""

    #: The header of every generated module: NumPy, and numba's njit.
    HEADER: ClassVar[str] = "import numpy as np\nfrom numba import njit\n"
    #: The decorator of every function of a generated source: njit with numba's disk cache.
    DECORATOR: ClassVar[str] = "@njit(cache=True)"
    #: The prefix of the names of the generated modules (in sys.modules and of their files).
    PREFIX: ClassVar[str] = "pytec3d_jit_"

    @classmethod
    def cache_dir(cls) -> Path:
        """The directory of the generated modules.

        Returns:
            ``$PYTEC3D_CACHE_DIR`` if set, else ``%LOCALAPPDATA%\\pytec3d\\jit`` on Windows, else
            ``~/.cache/pytec3d/jit``. It may not exist yet.
        """
        given = os.environ.get("PYTEC3D_CACHE_DIR")
        if given:
            return Path(given)
        if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
            return Path(os.environ["LOCALAPPDATA"]) / "pytec3d" / "jit"
        return Path.home() / ".cache" / "pytec3d" / "jit"

    @classmethod
    def function_source(cls, function: Any) -> str:
        """The source of a function, decorated for a generated module.

        Args:
            function: A function whose body numba compiles (no closure): a module-level function or a static method
                (its source dedented, its own decorators dropped).

        Returns:
            :attr:`DECORATOR` followed by the function's source.

        Raises:
            OSError: If the source of the function cannot be retrieved.
        """
        lines = textwrap.dedent(inspect.getsource(function)).splitlines()
        return cls.DECORATOR + "\n" + "\n".join(line for line in lines if not line.startswith("@")) + "\n"

    @classmethod
    def load(cls, source: str) -> ModuleType:
        """The module of a generated source, imported once per process.

        The module is written to the cache directory (if not there yet) and imported from it, so that numba caches
        its machine code next to it. If the directory cannot be written, the source is executed in memory without
        numba's disk cache.

        Args:
            source: The text of the module after :attr:`HEADER`; its functions decorated with :attr:`DECORATOR`.

        Returns:
            The module, also registered in ``sys.modules``.

        Raises:
            ImportError: If numba is not installed.
            SyntaxError: If the source is not valid Python.
        """
        import numba
        text = cls.HEADER + source
        key = hashlib.sha256(f"{numba.__version__} {sys.version}\n{text}".encode()).hexdigest()[:24]
        name = cls.PREFIX + key
        if name in sys.modules:
            return sys.modules[name]
        try:
            folder = cls.cache_dir()
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{name}.py"
            if not path.is_file():
                fd, tmp = tempfile.mkstemp(dir=folder, suffix=".tmp")
                with os.fdopen(fd, "w") as f:
                    f.write(text)
                os.replace(tmp, path)
        except OSError as err:
            LOGGER.warning("Numba cache directory not writable (%s): %s compiled in memory, every run.", err, name)
            module = ModuleType(name)
            exec(compile(text.replace(cls.DECORATOR, "@njit"), f"<{name}>", "exec"), module.__dict__)  # noqa: S102
            sys.modules[name] = module
            return module
        LOGGER.debug("Numba module %s from '%s' (machine code cached by numba next to it).", name, path)
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module
