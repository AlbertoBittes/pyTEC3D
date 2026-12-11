"""The log of the package: one ``pytec3d`` logger, in the style of the pyTEC3D 0.5 solver log, on MPI rank 0 only.

The level is ``INFO`` unless the environment variable ``PYTEC3D_LOG_LEVEL`` names another one (``DEBUG``,
``WARNING``, ...); :meth:`Log.set_level` (``pytec3d.set_log_level``) changes it. Set ``NO_COLOR`` to disable the
colored level labels.

Every rank runs the same code and logs the same records; the handlers drop them on the ranks other than 0. Hence:

* a value that needs a collective operation (a global count, a norm) is computed on every rank, before the call;
* the level is the same on every rank (environment, ``set_log_level`` on all of them), so a guard
  ``Log.enabled(logging.DEBUG)`` around a collective diagnostic is safe;
* the messages are formatted lazily (``LOGGER.info("%d", n)``): nothing is formatted on the other ranks, and nothing
  below the level anywhere.
"""

from __future__ import annotations

import atexit
import logging
import os
import time
from datetime import datetime
from typing import ClassVar, TextIO


class SolverStyleFormatter(logging.Formatter):
    """``2026-01-01 12:00:00.000 [info] message``: the format of the pyTEC3D 0.5 solver log."""

    #: The escape sequence ending a color.
    RESET: ClassVar[str] = "\x1b[0m"
    #: The color of each level label.
    LEVEL_COLORS: ClassVar[dict[int, str]] = {
        logging.DEBUG: "\x1b[36m",
        logging.INFO: "\x1b[32m",
        logging.WARNING: "\x1b[33m",
        logging.ERROR: "\x1b[31m",
        logging.CRITICAL: "\x1b[1;31m",
    }

    def __init__(self, use_color: bool) -> None:
        """Create the formatter.

        Args:
            use_color: Color the level labels (a terminal).
        """
        super().__init__()
        #: Whether the level labels are colored.
        self.use_color = use_color

    def format(self, record: logging.LogRecord) -> str:
        """The text of a record: its time, level label and message (then its exception and stack, if any).

        Args:
            record: The record.

        Returns:
            The text.
        """
        timestamp = datetime.fromtimestamp(record.created).strftime("%Y-%m-%d %H:%M:%S")
        label = f"[{record.levelname.lower()}]"
        color = self.LEVEL_COLORS.get(record.levelno) if self.use_color else None
        if color is not None:
            label = f"{color}{label}{self.RESET}"
        rendered = f"{timestamp}.{int(record.msecs):03d} {label} {record.getMessage()}"
        if record.exc_info:
            rendered += "\n" + self.formatException(record.exc_info)
        if record.stack_info:
            rendered += "\n" + self.formatStack(record.stack_info)
        return rendered


class RootRankFilter(logging.Filter):
    """Lets the records through on MPI rank 0 only."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Whether this process is rank 0 (MFEM's ``mfem::out`` convention).

        Args:
            record: The record (any).

        Returns:
            True on rank 0.
        """
        return Log.rank() == 0


class CountingHandler(logging.Handler):
    """Counts the warnings and the errors logged (on rank 0), for the run summary."""

    def __init__(self) -> None:
        """Create the counter, at the WARNING level, both counts zero."""
        super().__init__(logging.WARNING)
        #: The warnings logged.
        self.warnings = 0
        #: The errors (and critical records) logged.
        self.errors = 0

    def emit(self, record: logging.LogRecord) -> None:
        """Count a record.

        Args:
            record: A warning or an error.
        """
        if record.levelno >= logging.ERROR:
            self.errors += 1
        else:
            self.warnings += 1


class Log:
    """The package log: never instantiated, its methods are class methods (see the module documentation)."""

    #: The name of the package logger; every module logs to a child of it (``pytec3d.solver``, ...).
    ROOT: ClassVar[str] = "pytec3d"
    #: The environment variables read for the level, the first set wins.
    LEVEL_VARIABLES: ClassVar[tuple[str, ...]] = ("PYTEC3D_LOG_LEVEL", "pyTEC3D_LOG_LEVEL")
    #: The MPI rank of this process in COMM_WORLD (None: not known yet).
    _rank: ClassVar[int | None] = None
    #: Whether the package logger has its handlers.
    _configured: ClassVar[bool] = False
    #: The warning and error counter.
    _counter: ClassVar[CountingHandler | None] = None
    #: The handler of the log file, if any.
    _file_handler: ClassVar[logging.FileHandler | None] = None
    #: Whether the run's summary is registered for the exit.
    _summary: ClassVar[bool] = False

    @classmethod
    def rank(cls) -> int:
        """The MPI rank of this process in COMM_WORLD (0 without mpi4py); computed once.

        Returns:
            The rank.
        """
        if cls._rank is None:
            try:
                from mpi4py import MPI
            except ImportError:
                cls._rank = 0
            else:
                cls._rank = int(MPI.COMM_WORLD.Get_rank())
        return cls._rank

    @classmethod
    def get(cls, name: str) -> logging.Logger:
        """A logger of the package (the package logger configured on first use).

        Args:
            name: Its dotted name, ``pytec3d.<module>``.

        Returns:
            The logger.
        """
        cls._configure()
        return logging.getLogger(name)

    @classmethod
    def enabled(cls, level: int) -> bool:
        """Whether the package log takes records of a level (the same on every rank).

        Args:
            level: A ``logging`` level.

        Returns:
            True if a record of that level would be logged.
        """
        cls._configure()
        return logging.getLogger(cls.ROOT).isEnabledFor(level)

    @classmethod
    def set_level(cls, level: int | str) -> None:
        """Change the level of the package log (on every rank: call it on all of them).

        Args:
            level: A ``logging`` level (``logging.DEBUG``) or its name (``"DEBUG"``).

        Raises:
            ValueError: If ``level`` is not a known level name.
        """
        cls._configure()
        if isinstance(level, str):
            resolved = logging.getLevelName(level.strip().upper())
            if not isinstance(resolved, int):
                raise ValueError(f"unknown log level {level!r}")
            level = resolved
        logger = logging.getLogger(cls.ROOT)
        logger.setLevel(level)
        for handler in logger.handlers:
            if handler is not cls._counter:
                handler.setLevel(level)

    @classmethod
    def counts(cls) -> tuple[int, int]:
        """The warnings and the errors logged so far.

        Returns:
            ``(warnings, errors)`` on rank 0; zeros on the other ranks.
        """
        cls._configure()
        return cls._counter.warnings, cls._counter.errors

    @classmethod
    def open_file(cls, path: str | os.PathLike, truncate: bool = True) -> None:
        """Also write the package log to a file, on rank 0; replaces the previous log file, if any.

        Args:
            path: The file; its directory is created if needed.
            truncate: Start it empty (else append).
        """
        cls._configure()
        cls.close_file()
        if cls.rank() != 0:
            return
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        handler = logging.FileHandler(path, mode="w" if truncate else "a", encoding="utf-8")
        handler.setLevel(logging.getLogger(cls.ROOT).level)
        handler.setFormatter(SolverStyleFormatter(use_color=False))
        logging.getLogger(cls.ROOT).addHandler(handler)
        cls._file_handler = handler
        if not cls._summary:
            cls._summary = True
            atexit.register(cls._run_summary, time.perf_counter())

    @classmethod
    def _run_summary(cls, start: float) -> None:
        """Log the run's end (wall time, warnings, errors) and close the log file."""
        warnings, errors = cls.counts()
        logging.getLogger(cls.ROOT).info("Run finished in %.1f s: %d warning(s), %d error(s).",
                                         time.perf_counter() - start, warnings, errors)
        cls.close_file()

    @classmethod
    def close_file(cls) -> None:
        """Stop writing the package log to a file (nothing if there is none)."""
        handler = cls._file_handler
        if handler is None:
            return
        logging.getLogger(cls.ROOT).removeHandler(handler)
        handler.close()
        cls._file_handler = None

    @classmethod
    def write_file(cls, text: str) -> None:
        """Append a text (a table) to the log file as it is, if there is one.

        Args:
            text: The text; a newline is added.
        """
        handler = cls._file_handler
        if handler is None or handler.stream is None:
            return
        handler.acquire()
        try:
            handler.stream.write(text + "\n")
            handler.flush()
        finally:
            handler.release()

    @classmethod
    def _configure(cls) -> None:
        """Give the package logger its handlers, once: the standard error (rank 0) and the counter."""
        if cls._configured:
            return
        level = cls._level_from_environment()
        handler = logging.StreamHandler()
        handler.setLevel(level)
        handler.addFilter(RootRankFilter())
        handler.setFormatter(SolverStyleFormatter(cls._supports_color(handler.stream)))
        counter = CountingHandler()
        counter.addFilter(RootRankFilter())
        logger = logging.getLogger(cls.ROOT)
        logger.setLevel(level)
        logger.handlers.clear()
        logger.addHandler(handler)
        logger.addHandler(counter)
        logger.propagate = False
        cls._counter = counter
        cls._configured = True

    @classmethod
    def _level_from_environment(cls) -> int:
        """The level named by the first environment variable of :attr:`LEVEL_VARIABLES` set; INFO by default.

        Returns:
            The level.
        """
        for variable in cls.LEVEL_VARIABLES:
            name = os.environ.get(variable)
            if name:
                level = logging.getLevelName(name.strip().upper())
                if isinstance(level, int):
                    return level
        return logging.INFO

    @staticmethod
    def _supports_color(stream: TextIO) -> bool:
        """Whether a stream is a terminal and ``NO_COLOR`` is not set.

        Args:
            stream: The stream.

        Returns:
            True to color the level labels.
        """
        if os.environ.get("NO_COLOR") is not None:
            return False
        isatty = getattr(stream, "isatty", None)
        try:
            return bool(isatty()) if callable(isatty) else False
        except (OSError, ValueError):
            return False
