"""The text tables of the log, in the style of the pyTEC3D 0.5 solver tables, and the provenance of a run.

Tables are printed on MPI rank 0 (standard output) and appended to the log file of the run, if any. Build them only
where they are printed (``Report.printing()``): the other ranks skip the formatting.
"""

from __future__ import annotations

import getpass
import hashlib
import importlib.metadata
import os
import platform
import re
import socket
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import ClassVar

from ._logging import Log


class Table:
    """A text table: a title, optional column headers, rows and section titles; the columns fit their content.

    Numbers are right-aligned, text left-aligned.
    """

    #: A cell that is a number (right-aligned).
    NUMBER: ClassVar[re.Pattern] = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")

    def __init__(self, title: str) -> None:
        """Create an empty table.

        Args:
            title: Its title (the first line).
        """
        #: The title.
        self.title = title
        #: The column headers (none: no header line).
        self.headers: list[str] = []
        #: The lines: (is a section title, cells).
        self.lines: list[tuple[bool, list[str]]] = []

    def header(self, cells: Sequence[object]) -> Table:
        """Set the column headers.

        Args:
            cells: One per column.

        Returns:
            The table.
        """
        self.headers = [str(c) for c in cells]
        return self

    def row(self, cells: Sequence[object]) -> Table:
        """Add a row.

        Args:
            cells: Its cells (fewer than the columns: the others empty).

        Returns:
            The table.
        """
        self.lines.append((False, [str(c) for c in cells]))
        return self

    def section(self, title: str) -> Table:
        """Add a section title, spanning the columns.

        Args:
            title: The title.

        Returns:
            The table.
        """
        self.lines.append((True, [title]))
        return self

    def __str__(self) -> str:
        """The table as text, framed.

        Returns:
            Its lines.
        """
        rows = [cells for is_section, cells in self.lines if not is_section]
        columns = max([len(self.headers), 1, *(len(r) for r in rows)])
        widths = [0] * columns
        for cells in [self.headers, *rows]:
            for c, cell in enumerate(cells):
                widths[c] = max(widths[c], len(cell))
        inner = sum(widths) + 3 * (columns - 1)
        spanning = max([len(self.title), *(len(cells[0]) for is_section, cells in self.lines if is_section)])
        if spanning > inner:
            widths[-1] += spanning - inner
            inner = spanning
        rule = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
        full_rule = "+" + "-" * (inner + 2) + "+"

        def spanning_line(text: str) -> str:
            return f"| {text.ljust(inner)} |"

        def row_line(cells: list[str]) -> str:
            padded = [cells[c] if c < len(cells) else "" for c in range(columns)]
            return "|" + "|".join(f" {cell.rjust(w) if self.NUMBER.match(cell) else cell.ljust(w)} "
                                  for cell, w in zip(padded, widths)) + "|"

        out = [full_rule, spanning_line(self.title), rule]
        if self.headers:
            out += [row_line(self.headers), rule]
        for i, (is_section, cells) in enumerate(self.lines):
            if is_section:
                if i > 0:
                    out.append(rule)
                out += [spanning_line(cells[0]), rule]
            else:
                out.append(row_line(cells))
        if not self.lines or not self.lines[-1][0]:
            out.append(rule)
        return "\n".join(out)


class Report:
    """Printing tables and the provenance of a run: never instantiated, its methods are class methods."""

    #: The distributions whose versions the provenance lists.
    DISTRIBUTIONS: ClassVar[tuple[str, ...]] = ("pytec3d", "mfem", "numba", "mpi4py", "numpy", "scipy")

    @classmethod
    def printing(cls) -> bool:
        """Whether tables are printed here: rank 0, the log at INFO or below.

        Returns:
            True if :meth:`print` would print.
        """
        import logging
        return Log.rank() == 0 and Log.enabled(logging.INFO)

    @classmethod
    def print(cls, *tables: Table | str) -> None:
        """Print tables on rank 0 (standard output) and append them to the log file, at the INFO level.

        Args:
            *tables: The tables (or texts), one after the other.
        """
        if not cls.printing() or not tables:
            return
        text = "\n".join(str(t) for t in tables)
        sys.stdout.write(text + "\n")
        sys.stdout.flush()
        Log.write_file(text)

    @staticmethod
    def sha256(path: str | os.PathLike) -> str:
        """The SHA-256 of a file.

        Args:
            path: The file.

        Returns:
            Its hexadecimal digest.
        """
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        return digest.hexdigest()

    @classmethod
    def provenance(cls, input_files: Mapping[str, str | os.PathLike | None], ranks: int = 1) -> Table:
        """Where and how a run is made, and the checksums of its input files.

        Args:
            input_files: Label -> path; None or a missing file shown as such.
            ranks: The number of MPI ranks.

        Returns:
            The table "Run".
        """
        table = Table("Run")
        table.row(["Started", datetime.now().astimezone().isoformat(timespec="seconds")])
        table.row(["Command", " ".join([os.path.basename(sys.executable), *sys.argv])])
        table.row(["Working directory", os.getcwd()])
        table.row(["Host / user", f"{socket.gethostname()} / {cls._user()}"])
        table.row(["Platform", platform.platform()])
        table.row(["Python", platform.python_version()])
        table.row(["MPI ranks / OpenMP threads", f"{ranks} / {os.environ.get('OMP_NUM_THREADS', '-')}"])
        table.section("Versions")
        for name in cls.DISTRIBUTIONS:
            table.row([name, cls._version(name)])
        table.section("Input files (SHA-256)")
        for label, path in input_files.items():
            if path is None:
                table.row([label, "-"])
            elif not os.path.isfile(path):
                table.row([label, f"{path} (not found)"])
            else:
                table.row([label, os.fspath(path)])
                table.row(["", cls.sha256(path)])
        return table

    @staticmethod
    def _version(distribution: str) -> str:
        """The installed version of a distribution, or of its module (PyMFEM installed with --target).

        Args:
            distribution: Its name.

        Returns:
            The version; "-" if it is not installed, "source tree" for an uninstalled pytec3d.
        """
        try:
            return importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            pass
        module = sys.modules.get(distribution)
        version = getattr(module, "__version__", None)
        if version:
            return str(version)
        return "source tree" if distribution == "pytec3d" else "-"

    @staticmethod
    def _user() -> str:
        """The login name ("-" if unknown)."""
        try:
            return getpass.getuser()
        except (KeyError, OSError):
            return "-"
