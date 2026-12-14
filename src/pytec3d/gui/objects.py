"""The console's objects as a tree: their public attributes (the API: plain attributes), changed in place, and their
methods, by forms. Every change is a line in the console."""

from __future__ import annotations

import inspect
from enum import Enum
from typing import Any

import numpy as np
from PySide6 import QtCore, QtWidgets

from ..loads_boundary_conditions import BodyLoad, BoundaryCondition, BoundaryFlux
from ..selection import Selection
from .forms import PUBLIC

ROLE = QtCore.Qt.ItemDataRole.UserRole


def literal(value: Any) -> str | None:
    """The expression of a plain value (a number, a name, a small array); None: not one."""
    if isinstance(value, Enum):
        return f"{type(value).__name__}.{value.name}"
    if value is None or isinstance(value, (bool, int, float, str)):
        return repr(value)
    if isinstance(value, np.generic):
        return repr(value.item())
    if isinstance(value, np.ndarray) and value.size <= 9:
        return f"np.array({value.tolist()})"
    if isinstance(value, (tuple, list)) and len(value) <= 9:
        parts = [literal(v) for v in value]
        if all(p is not None for p in parts):
            text = ", ".join(parts)   # type: ignore[arg-type]
            return f"[{text}]" if isinstance(value, list) else f"({text}{',' if len(parts) == 1 else ''})"
    return None


def describe(value: Any) -> str:
    """A value in a few words."""
    text = literal(value)
    if text is not None:
        return text.removeprefix("np.array(").removesuffix(")") if isinstance(value, np.ndarray) else text
    if isinstance(value, np.ndarray):
        return f"array {value.shape}"
    if isinstance(value, (dict, list, tuple, set)):
        return f"{len(value)} item{'s' * (len(value) != 1)}"
    if isinstance(value, Selection):
        return f"Selection of {value.count()} {value.kind}"
    if isinstance(value, (BoundaryCondition, BoundaryFlux, BodyLoad)):
        given = literal(value.value)
        return f"{value.field.name} on {value.on!r}: {given if given is not None else 'f(x, t)'}"
    return type(value).__name__


def children(path: str, value: Any) -> list[tuple[str, str, Any]]:
    """What is inside a value: (name, path, value) of its public attributes or items."""
    if isinstance(value, dict):
        keys = [(k, literal(k)) for k in value]
        return [(t if isinstance(k, (Enum, int)) else str(k), f"{path}[{t}]", value[k]) for k, t in keys
                if t is not None]
    if isinstance(value, (list, tuple)):
        return [(str(k), f"{path}[{k}]", v) for k, v in enumerate(value)] if literal(value) is None else []
    if not type(value).__module__.startswith("pytec3d") or isinstance(value, Enum):
        return []
    out = {n: v for c in reversed(type(value).__mro__[:-1]) for n, v in vars(c).items()
           if not n.startswith("_") and literal(v) is not None}   # (the settings with their defaults)
    out.update({n: v for n, v in vars(value).items() if not n.startswith("_")})
    return [(n, f"{path}.{n}", v) for n, v in out.items() if not inspect.isroutine(v) or n == "function"]


class Objects(QtWidgets.QTreeWidget):
    """The tree of the objects."""

    def __init__(self, window: Any) -> None:
        super().__init__()
        self.window_ = window
        self.setHeaderLabels(["Object", "Value"])
        self.setColumnWidth(0, 170)
        self.setEditTriggers(self.EditTrigger.NoEditTriggers)
        self.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._menu)
        self.itemExpanded.connect(self._fill)
        self.itemDoubleClicked.connect(lambda item, column: self.editItem(item, 1) if column == 1 and
                                       item.data(1, ROLE) else None)
        self.itemChanged.connect(self._edited)
        self._refreshing = False

    def refresh(self) -> None:
        """The objects as they are now (what was open stays open)."""
        self._refreshing = True
        opened = {item.data(0, ROLE)[0] for item in self._items() if item.isExpanded()}
        bar = self.verticalScrollBar().value()
        self.clear()
        for name, value in self.window_.names.items():
            if not name.startswith("_") and name not in ("In", "Out", "window") and not inspect.isclass(value) \
                    and not inspect.ismodule(value) and not callable(value) and PUBLIC.get(name) is not value:
                self._add(self, name, name, value)
        stack = [self.topLevelItem(k) for k in range(self.topLevelItemCount())]
        while stack:
            item = stack.pop()
            if item.data(0, ROLE)[0] in opened:
                item.setExpanded(True)
                self._fill(item)
                stack += [item.child(k) for k in range(item.childCount())]
        self.verticalScrollBar().setValue(bar)
        self._refreshing = False

    def _items(self) -> list[QtWidgets.QTreeWidgetItem]:
        out, stack = [], [self.topLevelItem(k) for k in range(self.topLevelItemCount())]
        while stack:
            item = stack.pop()
            if item.data(0, ROLE) is not None:
                out.append(item)
                stack += [item.child(k) for k in range(item.childCount())]
        return out

    def _add(self, parent: Any, name: str, path: str, value: Any) -> None:
        item = QtWidgets.QTreeWidgetItem(parent, [name, describe(value)])
        item.setData(0, ROLE, (path, value))
        item.setToolTip(1, describe(value))
        if literal(value) is not None:
            item.setData(1, ROLE, literal(value))
            item.setFlags(item.flags() | QtCore.Qt.ItemFlag.ItemIsEditable)
        if children(path, value):
            QtWidgets.QTreeWidgetItem(item, ["..."])   # (filled when opened)

    def _fill(self, item: QtWidgets.QTreeWidgetItem) -> None:
        if item.childCount() != 1 or item.child(0).data(0, ROLE) is not None:
            return
        before, self._refreshing = self._refreshing, True
        item.takeChildren()
        for name, path, value in children(*item.data(0, ROLE)):
            self._add(item, name, path, value)
        self._refreshing = before

    def _edited(self, item: QtWidgets.QTreeWidgetItem, column: int) -> None:
        if self._refreshing or column != 1 or not item.data(0, ROLE):
            return
        path, value = item.data(0, ROLE)
        text = item.text(1).strip()
        if text and text != describe(value):
            if isinstance(value, np.ndarray) and text.startswith("["):
                text = f"np.array({text})"
            QtCore.QTimer.singleShot(0, lambda: self.window_.run(f"{path} = {text}"))   # (the tree is made again)

    def menu(self, item: QtWidgets.QTreeWidgetItem) -> QtWidgets.QMenu:
        """What can be done with an object: show it, call its methods, delete it."""
        path, value = item.data(0, ROLE)
        menu = QtWidgets.QMenu(self)
        what = None
        if isinstance(value, Selection):
            what = path
        elif isinstance(getattr(value, "on", None), Selection):
            what = f"{path}.on"
        elif isinstance(value, (BoundaryCondition, BoundaryFlux, BodyLoad)):
            on = "" if isinstance(value, BodyLoad) else ', kind="boundary"'
            what = f'{self.window_.model}.select(attribute="{value.on}"{on})'
        if what is not None:
            menu.addAction("Show", lambda: self.window_.run(f"view.selection = {what}"))
        self.window_.methods_menu(menu, path, value)
        if item.parent() is None or isinstance(item.parent().data(0, ROLE)[1], (dict, list)):
            menu.addSeparator()
            menu.addAction("Delete", lambda: self.window_.run(f"del {path}"))
        return menu

    def _menu(self, at: QtCore.QPoint) -> None:
        item = self.itemAt(at)
        if item is not None and item.data(0, ROLE):
            self.menu(item).exec(self.viewport().mapToGlobal(at))


__all__ = ["Objects", "children", "describe", "literal"]
