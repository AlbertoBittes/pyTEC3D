"""A form for any callable of the public API, made from its signature and documentation: one Python expression per
argument (with suggestions from the console's objects), the line it makes, run in the console."""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable
from enum import Enum
from typing import Any

from PySide6 import QtCore, QtWidgets

import pytec3d

from ..circuit import Circuit
from ..loads_boundary_conditions import __all__ as RECORDS

#: What is not made by the user: the systems make the records, the models the selections.
MADE = {*RECORDS, "Selection"}
#: The classes and functions of the public API, by name.
PUBLIC: dict[str, Any] = {name: getattr(pytec3d, name) for name in pytec3d.__all__ if not name.startswith("_")}
PUBLIC["Circuit"] = Circuit
#: The fields a system's method takes: the formulation's table.
FIELDS = {"boundary_condition": "dof_fields", "vertex_constraint": "dof_fields", "element_constraint": "dof_fields",
          "boundary_flux": "boundary_fluxes", "vertex_load": "vertex_loads", "body_load": "body_loads",
          "integrate": "outputs", "adapt": "outputs"}
PROPERTIES = ['{"mur": np.eye(3)}', '{"mur": np.eye(3), "rho": 1.7e-8 * np.eye(3)}',
              '{"mur": np.eye(3), "M": [0.0, 0.0, 1e6]}',
              '{"mur": np.eye(3), "turns": 100, "cross_section": 1e-2, "resistance": 1.0, "symmetry": 1.0, '
              '"volume": 1e-2}']


def classes() -> list[str]:
    """The classes the user makes (the enumerations apart)."""
    return [n for n, c in PUBLIC.items() if inspect.isclass(c) and not issubclass(c, Enum) and n not in MADE]


def methods(value: Any) -> list[str]:
    """The public methods of an object of the API."""
    cls = type(value)
    if not cls.__module__.startswith("pytec3d"):
        return []
    return [n for n, m in inspect.getmembers(cls, callable) if not n.startswith("_") and not inspect.isclass(m)]


def parameters(function: Callable[..., Any]) -> list[inspect.Parameter]:
    """The arguments of a callable (the communicator apart: the window is serial)."""
    return [p for p in inspect.signature(function).parameters.values() if p.name != "self"]


def _suggestions(parameter: inspect.Parameter, owner: Any, method: str, names: dict[str, Any]) -> list[str]:
    """Expressions for an argument: the console's objects of its type, the model's sets, the formulation's fields."""
    kind, name = str(parameter.annotation), parameter.name
    words = re.findall(r"\w+", kind)
    out: list[str] = []
    model = getattr(owner, "model", owner)
    if name == "field":
        table = getattr(getattr(owner, "formulation", None), FIELDS.get(method, ""), None)
        return [f"Field.{f.name}" for f in (pytec3d.Field if table is None else table) if hasattr(f, "name")]
    if name == "domain":
        return [f"Domain.{d.name}" for d in pytec3d.Domain]
    if "bool" in words:
        return ["True", "False"]
    if name == "kind" and method == "select":
        return ["elements", "boundary", "vertices"]
    if name in ("on", "cut", "entry", "exit", "side") and "str" in words or (method, name) == ("select", "attribute"):
        models = [model] if hasattr(model, "sets") else [v for v in names.values() if isinstance(v, pytec3d.Model)]
        order = (False, True) if method in ("body_load", "select") else (True, False)
        found = [s for m in models for b in order for s in m.sets(boundary=b)]
        return list(dict.fromkeys(f'"{s}"' if name == "attribute" else s for s in found))
    if name == "name" and method.startswith("set_"):   # (a circuit's source)
        return [b.name for b in getattr(owner, "branches", ()) if b.kind in ("source", "voltage", "current")]
    if name == "nodes":
        n = max((max(b.nodes) for b in getattr(owner, "branches", ())), default=0)
        return [f"({a}, 0)" for a in range(1, n + 2)]
    if name == "material":   # (a coil of a circuit)
        coils = (pytec3d.Domain.STRANDED_COIL, pytec3d.Domain.CIRCUIT_COUPLED_CONDUCTOR)
        return [str(a) for v in names.values() if isinstance(v, pytec3d.Model) for a, m in v.materials.items()
                if m.domain in coils]
    if name == "properties":
        return PROPERTIES
    if "Selection" in words or name in ("selection", "other"):
        out += ["view.selection"]
    types = tuple(c for w in words if inspect.isclass(c := PUBLIC.get(w)))
    if types:
        out += [n for n, v in names.items() if not n.startswith("_") and isinstance(v, types)]
        out += [f"{c}()" for c in classes() if c not in words and issubclass(PUBLIC[c], types)]
    if name == "mesh":
        out += ["mfem.Mesh.MakeCartesian3D(8, 8, 8, mfem.Element.HEXAHEDRON, 1.0, 1.0, 1.0)",
                "mfem.Mesh.MakeCartesian2D(8, 8, mfem.Element.QUADRILATERAL, True, 1.0, 1.0)"]
    return out


def expression(parameter: inspect.Parameter, text: str, names: dict[str, Any] | None = None) -> str:
    """The Python expression of what is typed: a string argument needs no quotes; an argument that is a string or an
    object of the API (``Selection | str``) takes the console's objects as they are (``view.selection``)."""
    text = text.strip()
    words = re.findall(r"\w+", str(parameter.annotation))
    head = re.match(r"[A-Za-z_]\w*", text)
    if any(w in PUBLIC for w in words) and head and head.group() in (names or {}):
        return text
    if "str" in words and "dict" not in words and "Callable" not in words and text != "None" \
            and text[:1] not in ("'", '"', "("):
        return '"' + text.replace("\\", "/") + '"'
    return text


def call(target: str, function: Callable[..., Any], values: dict[str, str], result: str = "",
         names: dict[str, Any] | None = None) -> str:
    """The line calling a function: the arguments given (required ones by position, the others by name).

    Raises:
        ValueError: If a required argument is missing.
    """
    arguments, positional = [], True
    for p in parameters(function):
        text = values.get(p.name, "")
        if not text.strip():
            if p.default is p.empty:
                raise ValueError(f"{p.name}: required")
            positional = False
            continue
        e = expression(p, text, names)
        positional &= p.default is p.empty
        arguments.append(e if positional else f"{p.name}={e}")
    return (f"{result} = " if result else "") + f"{target}({', '.join(arguments)})"


class Form(QtWidgets.QDialog):
    """The form of a call. It stays open, beside the view, until its line has run."""

    def __init__(self, window: Any, target: str, function: Callable[..., Any], owner: Any = None, result: str = "",
                 **values: str) -> None:
        """Create a form.

        Args:
            window: The viewer's window (its console runs the line).
            target: The callable, as written in the line: "system.step".
            function: The callable.
            owner: The object of a method.
            result: The name given to what is returned ("": none).
            values: The arguments known, as text.
        """
        super().__init__(window)
        self.window_, self.target, self.function = window, target, function
        self.setWindowTitle(target)
        self.resize(760, 420)
        doc = QtWidgets.QPlainTextEdit(inspect.getdoc(function) or "")
        init = getattr(function, "__init__", None) if inspect.isclass(function) else None
        if init is not None and init.__doc__ and "Args:" in init.__doc__:
            doc.appendPlainText("\n" + (inspect.getdoc(init) or ""))
            doc.moveCursor(doc.textCursor().MoveOperation.Start)
        doc.setReadOnly(True)
        rows = QtWidgets.QFormLayout()
        #: The boxes of the arguments, by name.
        self.boxes: dict[str, QtWidgets.QComboBox] = {}
        method = target.rpartition(".")[2]
        for p in parameters(function):
            box = QtWidgets.QComboBox()
            box.setEditable(True)
            box.setSizeAdjustPolicy(box.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            box.setMinimumContentsLength(28)
            box.addItems(_suggestions(p, owner, method, window.names))
            required = p.default is p.empty
            box.setCurrentText(values.get(p.name, box.itemText(0) if required and box.count() else ""))
            default = p.default if not required and type(p.default).__repr__ is not object.__repr__ else None
            box.lineEdit().setPlaceholderText("required" if required else "default" if default is None else
                                              f"{default}")
            box.setToolTip(str(p.annotation))
            box.currentTextChanged.connect(self._changed)
            if _name_is_path(p):
                row = QtWidgets.QHBoxLayout()
                row.addWidget(box, 1)
                browse = QtWidgets.QPushButton("...")
                browse.setAutoDefault(False)
                browse.clicked.connect(lambda _=False, b=box: self._browse(b))
                row.addWidget(browse)
                rows.addRow(p.name, row)
            else:
                rows.addRow(p.name, box)
            self.boxes[p.name] = box
        self.result_ = QtWidgets.QLineEdit(result)
        self.result_.setPlaceholderText("none")
        self.result_.textChanged.connect(self._changed)
        rows.addRow("its name", self.result_)
        self.line = QtWidgets.QLabel()
        self.line.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self.line.setWordWrap(True)
        self.line.setStyleSheet("font-family: monospace; padding: 6px; background: palette(base)")
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        self.button = buttons.addButton("Run", QtWidgets.QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        top = QtWidgets.QHBoxLayout()
        top.addLayout(rows, 3)
        top.addWidget(doc, 4)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addLayout(top, 1)
        layout.addWidget(self.line)
        layout.addWidget(buttons)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        self._changed()

    def code(self) -> str:
        """The line."""
        return call(self.target, self.function, {n: b.currentText() for n, b in self.boxes.items()},
                    self.result_.text().strip(), self.window_.names)

    def _changed(self) -> None:
        try:
            self.line.setText(self.code())
            self.button.setEnabled(True)
        except ValueError as error:
            self.line.setText(str(error))
            self.button.setEnabled(False)

    def _browse(self, box: QtWidgets.QComboBox) -> None:
        path, _ = (QtWidgets.QFileDialog.getOpenFileName if self.target.endswith("read")
                   else QtWidgets.QFileDialog.getSaveFileName)(self, self.target)
        if path:
            box.setCurrentText(path)

    def accept(self) -> None:
        """Run the line; an error leaves the form open (its message in the console)."""
        if self.window_.run(self.code()):
            super().accept()


def _name_is_path(parameter: inspect.Parameter) -> bool:
    """An argument that is a file."""
    return parameter.name == "path"
