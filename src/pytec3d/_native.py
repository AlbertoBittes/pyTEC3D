"""The native helpers (_native.cpp): prebuilt in the packages (the module pytec3d._pytec3d_native, by
native/CMakeLists.txt), else compiled on first use and cached, like the numba code of the laws. Internal to pyTEC3D.

* ``Native.geometry_rule(integrator, order)``: any bilinear or linear form integrator integrated on each element with
  the rule of its geometry (``IntRules.Get(geometry, order)``, the rules of a QuadratureSpace of that order): one
  integrator for the elements of several geometries.
* ``Native.checked(qf)``: a QuadratureFunction coefficient (scalar, or vector) evaluated off its quadrature points by an
  integrator gives NaN and records the error, instead of reading wrong values.
* ``Native.backtracking_newton(mesh, trial, halvings)``: MFEM's NewtonSolver with a backtracking line search (the
  hook ComputeScalingFactor, not reachable from Python: no director on NewtonSolver).
* ``Native.quadrature_weights(space)``: the physical weights of a QuadratureSpace of any element geometries.
* ``Native.element_vertices(mesh, boundary)``: the geometry and the ordered vertices of every (boundary) element, in
  one call (PyMFEM gives them one element at a time).
* ``Native.assembling()``: raises the error recorded during the assemblies inside it (no C++ exception may cross
  MFEM and PyMFEM).

The source is compiled with the compiler and the flags MFEM was built with (its ``share/mfem/config.mk``: the MFEM of
PyMFEM, found from the loaded ``libmfem``, else ``$PYTEC3D_MFEM_DIR``), after SWIG's runtime header is generated next
to it (``swig -python -external-runtime``, by the SWIG PyMFEM was built with: the ``swig`` package, or
``$PYTEC3D_SWIG``), into a directory of the cache named by the hash of the source, of MFEM's build and of Python's
version: ``<cache>/native/<hash>`` (the cache of _jit.py: ``$PYTEC3D_CACHE_DIR`` or ``~/.cache/pytec3d/jit``). Once
per machine and MFEM build (a few seconds); later runs load it. The processes (MPI ranks) compiling at once wait for
the first one (a file lock); the module is renamed into place (atomic). When the cache cannot be written, it is
compiled into a temporary directory (every run compiles it again).
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import os
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any, ClassVar

import numpy as np

from ._jit import JitCache
from ._logging import Log
from ._mfem import MPI, mfem
from .errors import BuildError, SolveError

#: The log of the native helpers.
LOGGER = Log.get("pytec3d.native")


class Native:
    """The compiled native helpers: never instantiated, its methods are class methods."""

    #: The name of the compiled module (its init function: PyInit__pytec3d_native).
    MODULE: ClassVar[str] = "_pytec3d_native"
    #: The source of the module.
    SOURCE: ClassVar[str] = "_native.cpp"
    #: The SWIG runtime header the source includes, generated next to the module (``swig -python -external-runtime``).
    RUNTIME: ClassVar[str] = "swigpyrun.h"
    #: The compiled module, loaded once per process.
    _module: ClassVar[ModuleType | None] = None

    # ---- the helpers ---------------------------------------------------------------------------------------------

    @classmethod
    def geometry_rule(cls, integrator: Any, order: int) -> Any:
        """An integrator integrated on each element with the rule of its geometry.

        Args:
            integrator: A bilinear or linear form integrator (PyMFEM), kept alive by the result.
            order: The order of the rules.

        Returns:
            The wrapping integrator, of the same kind.
        """
        module = cls.module()
        if isinstance(integrator, mfem.LinearFormIntegrator):
            out = module.geometry_rule_linear(integrator, int(order))
        else:
            out = module.geometry_rule_bilinear(integrator, int(order))
        out._inner = integrator
        return out

    @classmethod
    def checked(cls, qf: Any) -> Any:
        """A QuadratureFunction coefficient checking its points (off them: NaN, the error recorded): scalar for one
        component, else vector.

        Args:
            qf: The QuadratureFunction, kept alive by the result.

        Returns:
            The coefficient (an mfem.Coefficient or mfem.VectorCoefficient).
        """
        module = cls.module()
        out = module.checked_coefficient(qf) if qf.GetVDim() == 1 else module.checked_vector_coefficient(qf)
        out._qf = qf
        return out

    @classmethod
    def backtracking_newton(cls, mesh: Any, trial: Any, halvings: int) -> Any:
        """MFEM's NewtonSolver with a backtracking line search: the full step, halved until the residual norm
        decreases (at most @p halvings times; none decreases it: the step of the smallest residual tried).

        Args:
            mesh: The ParMesh (its communicator: the norms over the ranks).
            trial: The operator of the trial residuals (an mfem.Operator: F(x); kept alive by the result).
            halvings: The most halvings of a step.

        Returns:
            The solver (an mfem.NewtonSolver).
        """
        out = cls.module().backtracking_newton(mesh, trial, int(halvings))
        out._trial = trial
        return out

    @classmethod
    def element_vertices(cls, mesh: Any, boundary: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The geometry and the ordered vertices of every local element (or boundary element) of a mesh.

        Args:
            mesh: The mfem.Mesh (or ParMesh).
            boundary: The boundary elements instead of the elements.

        Returns:
            (geometries, offsets, vertices): the MFEM geometry of each, the first entry of each in ``vertices`` (then
            their number), its vertices in MFEM's order.
        """
        arrays = [mfem.intArray() for _ in range(3)]
        cls.module().element_vertices(mesh, int(bool(boundary)), *arrays)
        return tuple(np.array(a.GetDataArray(), dtype=np.int64) for a in arrays)

    @classmethod
    def quadrature_weights(cls, space: Any) -> Any:
        """The physical weight of every point of a QuadratureSpace (rule weight times |J|), any element geometries.

        Args:
            space: The mfem.QuadratureSpace.

        Returns:
            An mfem.Vector, one entry per point.
        """
        out = mfem.Vector(space.GetSize())
        cls.module().quadrature_weights(space, out)
        return out

    @classmethod
    @contextlib.contextmanager
    def assembling(cls, comm: Any = None) -> Iterator[None]:
        """Raise, after the assemblies inside the block, the error a checked coefficient recorded (evaluated off its
        quadrature points: it gave NaN). Collective with a communicator: every rank raises if one recorded an error
        (else the others would wait in their next collective call).

        Args:
            comm: The communicator of the assemblies; None: this process only.

        Raises:
            SolveError: The recorded error (or that of another rank).
        """
        cls.error()   # (an earlier error, outside a block: dropped)
        yield
        text = cls.error()
        failed = bool(text) if comm is None else bool(comm.allreduce(int(bool(text)), op=MPI.MAX))
        if failed:
            raise SolveError(text or "an assembly failed on another rank (a QuadratureFunction coefficient evaluated "
                             "off its quadrature points)")

    @classmethod
    def error(cls) -> str:
        """The error recorded by the native helpers since the last call ("" for none); cleared."""
        return cls.module().pop_last_error() if cls._module is not None else ""

    # ---- the compiled module -------------------------------------------------------------------------------------

    @classmethod
    def module(cls) -> ModuleType:
        """The compiled module: the prebuilt one of the packages (pytec3d._pytec3d_native, native/CMakeLists.txt),
        else loaded from the cache, compiled first if needed.

        Raises:
            BuildError: If MFEM's build settings are not found or the compilation fails.
        """
        if cls._module is None:
            if os.name == "nt":   # (Windows packages: libmfem.dll and its DLLs are next to the modules of mfem._par)
                for directory in importlib.import_module("mfem._par").__path__:
                    os.add_dll_directory(directory)
            try:
                cls._module = importlib.import_module(f"{__package__}.{cls.MODULE}")
            except ImportError:
                cls._module = cls._load(cls._compiled())
        return cls._module

    @classmethod
    def _compiled(cls) -> Path:
        """The compiled module file: in the cache (compiled once), else in a temporary directory."""
        config = cls._mfem_config()
        here = Path(__file__).parent
        digest = hashlib.sha256()
        digest.update((here / cls.SOURCE).read_bytes())
        digest.update(config["_text"].encode())
        lib = config["_library"]
        stat = lib.stat()
        digest.update(f"{lib}|{stat.st_size}|{stat.st_mtime_ns}|{sys.version}".encode())
        name = cls.MODULE + (sysconfig.get_config_var("EXT_SUFFIX") or ".so")
        directory = JitCache.cache_dir() / "native" / digest.hexdigest()[:16]
        target = directory / name
        if target.exists():
            return target
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError:
            directory = Path(tempfile.mkdtemp(prefix="pytec3d_native_"))
            target = directory / name
        with cls._lock(directory):
            if not target.exists():
                cls._compile(config, here, directory, target)
        return target

    @staticmethod
    @contextlib.contextmanager
    def _lock(directory: Path) -> Iterator[None]:
        """Hold a file lock of the directory (the other processes wait); none where file locks are not available."""
        try:
            import fcntl
        except ImportError:   # (Windows: no lock; the module is still renamed into place)
            yield
            return
        with open(directory / ".lock", "w") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    @classmethod
    def _compile(cls, config: dict[str, Any], sources: Path, directory: Path, target: Path) -> None:
        """Generate the SWIG runtime header into the directory, then compile the module with MFEM's compiler and
        flags, linked to the MFEM library of PyMFEM, into a temporary file renamed to the target.

        Raises:
            BuildError: If SWIG or the compiler fails.
        """
        LOGGER.info("Compiling the native helpers (once per MFEM build) into %s.", directory)
        start = time.perf_counter()
        cls._run([*cls._swig(), "-python", "-external-runtime", str(directory / cls.RUNTIME)], "SWIG")
        temporary = directory / f".{target.name}.{os.getpid()}.tmp"
        library = config["_library"]
        command = [*shlex.split(config["MFEM_CXX"]), *shlex.split(config["MFEM_CXXFLAGS"]), "-shared", "-fPIC",
                   *shlex.split(config["MFEM_INCFLAGS"]), f"-I{sysconfig.get_paths()['include']}", f"-I{directory}",
                   str(sources / cls.SOURCE), "-o", str(temporary),
                   f"-Wl,-rpath,{library.parent}", str(library)]   # (libmfem carries its own dependencies)
        try:
            cls._run(command, f"MFEM's compiler {config['MFEM_CXX']}")
        except BuildError:
            temporary.unlink(missing_ok=True)
            raise
        os.replace(temporary, target)
        LOGGER.info("Native helpers compiled in %.1f s.", time.perf_counter() - start)

    @staticmethod
    def _run(command: list[str], what: str) -> None:
        """Run a build command.

        Raises:
            BuildError: If it cannot be started or fails (its command line and error output).
        """
        try:
            result = subprocess.run(command, capture_output=True, text=True, check=False)
        except OSError as err:
            raise BuildError(f"the native helpers: {what} cannot be run ({err})") from None
        if result.returncode != 0:
            raise BuildError(f"the native helpers do not build ({what}):\n{shlex.join(command)}\n"
                             f"{(result.stderr or result.stdout).strip()}")

    @staticmethod
    def _swig() -> list[str]:
        """The SWIG command: ``$PYTEC3D_SWIG``, else the ``swig`` Python package (pip), else ``swig`` on the PATH.

        It must be the SWIG version PyMFEM was built with (its runtime finds PyMFEM's types).

        Raises:
            BuildError: If there is no SWIG.
        """
        given = os.environ.get("PYTEC3D_SWIG")
        if given:
            return shlex.split(given)
        if importlib.util.find_spec("swig") is not None:   # its binary (importing it sets SWIG_LIB for it); not by
            import swig  # sys.executable, which may be no Python (pvpython)
            return [os.path.join(swig.BIN_DIR, "swig")]
        found = shutil.which("swig")
        if found:
            return [found]
        raise BuildError("the native helpers need SWIG (the version PyMFEM was built with): pip install swig, or set "
                         "PYTEC3D_SWIG")

    @classmethod
    def _load(cls, path: Path) -> ModuleType:
        """Import the compiled module from its file."""
        spec = importlib.util.spec_from_file_location(cls.MODULE, path)
        if spec is None or spec.loader is None:
            raise BuildError(f"cannot load the native helpers from {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    # ---- MFEM's build settings -----------------------------------------------------------------------------------

    @classmethod
    def _mfem_config(cls) -> dict[str, Any]:
        """The variables of MFEM's ``config.mk`` (expanded), its text (``_text``) and the library (``_library``).

        Raises:
            BuildError: If MFEM's installation is not found.
        """
        library = cls._mfem_library()
        prefix = Path(os.environ["PYTEC3D_MFEM_DIR"]) if os.environ.get("PYTEC3D_MFEM_DIR") else library.parent.parent
        path = prefix / "share" / "mfem" / "config.mk"
        if not path.is_file():
            raise BuildError(f"MFEM's build settings are not at {path} (an installed MFEM: make install; or set "
                             f"PYTEC3D_MFEM_DIR to its prefix)")
        text = path.read_text()
        raw = dict(re.findall(r"^(\w+)\s*=[ \t]*(.*?)\s*$", text, flags=re.MULTILINE))

        def expand(value: str, depth: int = 0) -> str:
            if depth > 20:
                return value
            return re.sub(r"\$\((\w+)\)", lambda m: expand(raw.get(m.group(1), ""), depth + 1), value)

        out: dict[str, Any] = {key: expand(value) for key, value in raw.items()}
        missing = [k for k in ("MFEM_CXX", "MFEM_CXXFLAGS", "MFEM_INCFLAGS") if not out.get(k)]
        if missing:
            raise BuildError(f"{path}: no {', '.join(missing)}")
        out["_text"], out["_library"] = text, library
        return out

    @staticmethod
    def _mfem_library() -> Path:
        """The MFEM library PyMFEM loaded (Linux: from the process's mapped files); else from $PYTEC3D_MFEM_DIR.

        Raises:
            BuildError: If it is not found.
        """
        maps = Path("/proc/self/maps")
        if maps.is_file():
            for line in maps.read_text().splitlines():
                path = line.split()[-1] if line.split() else ""
                if re.search(r"/libmfem\.so(\.|$)", path):
                    return Path(path)
        given = os.environ.get("PYTEC3D_MFEM_DIR")
        if given:
            for candidate in sorted((Path(given) / "lib").glob("libmfem*")):
                return candidate
        raise BuildError("the MFEM library of PyMFEM is not found: set PYTEC3D_MFEM_DIR to MFEM's install prefix")
