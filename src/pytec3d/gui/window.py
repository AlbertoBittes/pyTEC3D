"""The window: the view, the lists of the model and a Python console. Its widgets only write lines in the console
(:meth:`Window.run`), that act on the same objects a script would: the history of the console is a script."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from qtconsole.inprocess import QtInProcessKernelManager
from qtconsole.rich_jupyter_widget import RichJupyterWidget
from rendercanvas.qt import QRenderWidget

from .. import Model
from ..system import LinearSystem
from .view import DIRECTIONS, PALETTE, View

IMPORTS = "import numpy as np\nfrom pytec3d import *\nfrom pytec3d._mfem import mfem"
KINDS = {"Elements": "elements", "Boundary elements": "boundary", "Vertices": "vertices", "Attributes": "attribute",
         "Boundary attributes": "boundary attribute"}


class Window(QtWidgets.QMainWindow):
    """The viewer's window."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("pyTEC3D")
        self.resize(1500, 950)
        self.canvas = QRenderWidget(self)
        self.view = View(canvas=self.canvas)
        self.setCentralWidget(self.canvas)
        self._refreshing = False
        self._console()
        self._lists()
        self._buttons()
        self._refresh()
        self.statusBar().showMessage("Click: pick; Ctrl + click: add; Shift + drag: select by a box; drag: rotate; "
                                     "right drag: pan; wheel: zoom")
        self._band = QtWidgets.QRubberBand(QtWidgets.QRubberBand.Shape.Rectangle, self.canvas)
        self._press: QtCore.QPoint | None = None
        for widget in (self.canvas, *self.canvas.findChildren(QtWidgets.QWidget)):
            widget.installEventFilter(self)

    # ---- the console -------------------------------------------------------------------------------------------------

    def _console(self) -> None:
        manager = QtInProcessKernelManager()
        manager.start_kernel(show_banner=False)
        self.shell = manager.kernel.shell
        #: The variables of the console.
        self.names: dict[str, Any] = self.shell.user_ns
        client = manager.client()
        client.start_channels()
        self.console = RichJupyterWidget()
        self.console.kernel_manager, self.console.kernel_client = manager, client
        self.console.banner = "pyTEC3D: view.replot() draws again; every button writes its line here\n"
        self.names.update(view=self.view, window=self)
        self.shell.run_cell(IMPORTS, store_history=False)
        self.shell.events.register("post_run_cell", self._ran)
        replot = self.view.replot

        def live() -> None:   # (from a loop of steps: drawn at once)
            replot()
            QtWidgets.QApplication.processEvents(QtCore.QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
        self.view.replot = live   # type: ignore[method-assign]
        dock = self._dock("Console", self.console, QtCore.Qt.DockWidgetArea.BottomDockWidgetArea)
        self.resizeDocks([dock], [230], QtCore.Qt.Orientation.Vertical)

    def run(self, code: str) -> None:
        """Run a line in the console, as if typed."""
        self.console.execute(code)

    def _ran(self, _: Any = None) -> None:
        """After each line: the lists and, when automatic, the view as the objects are now."""
        if self.view.model is None and self.view.system is None:   # (the first model or system made)
            for value in list(self.names.values()):
                if isinstance(value, LinearSystem):
                    self.view.system = value
                elif isinstance(value, Model) and self.view.system is None:
                    self.view.model = value
        if self.automatic.isChecked():
            self._try(self.view.replot)
        self._refresh()

    def _try(self, action: Any) -> None:
        try:
            action()
            if self.statusBar().currentMessage().startswith("Not drawn"):
                self.statusBar().clearMessage()
        except Exception as error:   # noqa: BLE001  (a view that cannot be drawn: told, the console goes on)
            self.statusBar().showMessage(f"Not drawn: {type(error).__name__}: {error}")

    def name(self, value: Any) -> str:
        """The name of an object in the console."""
        for name, other in self.names.items():
            if other is value and not name.startswith("_"):
                return name
        return "view.model" if value is self.view._model() and self.view.model is not None else "view.system.model"

    @property
    def model(self) -> str:
        """The shown model, as written in the console."""
        return self.name(self.view._model())

    # ---- the lists ---------------------------------------------------------------------------------------------------

    def _dock(self, title: str, widget: QtWidgets.QWidget, area: Any) -> QtWidgets.QDockWidget:
        dock = QtWidgets.QDockWidget(title, self)
        dock.setWidget(widget)
        self.addDockWidget(area, dock)
        return dock

    def _lists(self) -> None:
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderLabels(["Model", "Number"])
        self.tree.setColumnWidth(0, 190)
        self.tree.itemClicked.connect(self._clicked)
        self.tree.itemChanged.connect(self._checked)
        dock = self._dock("Model", self.tree, QtCore.Qt.DockWidgetArea.LeftDockWidgetArea)
        self.resizeDocks([dock], [290], QtCore.Qt.Orientation.Horizontal)

    def _refresh(self) -> None:
        """The lists as the model is now."""
        model = self.view._model()
        self._refreshing = True
        self.tree.clear()
        if model is not None:
            mesh = model.mesh
            self._group("Mesh", [(f"{n} {kind}", "", None) for n, kind in (
                (mesh.GetNE(), "elements"), (mesh.GetNBE(), "boundary elements"), (mesh.GetNV(), "vertices"))])
            hidden = np.zeros(mesh.GetNE(), dtype=bool) if self.view.hidden is None else self.view.hidden.mask
            elements = model.select()
            attributes = elements.attributes
            group = self._group("Attributes", [])
            for k, a in enumerate(np.unique(attributes).tolist()):
                material = model.materials.get(a)
                text = f"{a}" if material is None else f"{a}  {material.domain.name.lower().replace('_', ' ')}"
                item = QtWidgets.QTreeWidgetItem(group, [text, str(int((attributes == a).sum()))])
                item.setData(0, QtCore.Qt.ItemDataRole.UserRole, ("attribute", a))
                color = QtGui.QPixmap(12, 12)
                color.fill(QtGui.QColor.fromRgbF(*PALETTE[k % len(PALETTE)]))
                item.setIcon(0, QtGui.QIcon(color))
                item.setCheckState(0, QtCore.Qt.CheckState.Unchecked if hidden[attributes == a].all()
                                   else QtCore.Qt.CheckState.Checked)
            self._group("Attribute sets", [(n, str(len(a)), ("set", n)) for n, a in model.sets().items()])
            boundary = model.select(kind="boundary").attributes
            self._group("Boundary attributes", [(str(a), str(int((boundary == a).sum())), ("boundary", a))
                                                for a in np.unique(boundary).tolist()])
            self._group("Boundary attribute sets", [(n, str(len(a)), ("boundary set", n))
                                                    for n, a in model.sets(boundary=True).items()])
            self._group("Fields", [("(attributes)", "", ("field", "None")), *self._fields(mesh)])
        v = self.view   # (the widgets as the values typed in the console)
        self.component.setCurrentIndex(0 if v.component is None else v.component + 1)
        self.contours.setValue(v.contours)
        self.range.setText("" if v.range is None else ", ".join(f"{x:g}" for x in v.range))
        self.isosurfaces.setText(", ".join(f"{x:g}" for x in v.isosurfaces))
        self.arrows.setText(str(v.vectors) if v.vectors else "")
        self.edges.setChecked(v.edges)
        self.cut.setCurrentText(v.cut)
        if v.plane is None:
            self.axis.setCurrentIndex(0)
        self._refreshing = False

    def _group(self, title: str, rows: list[tuple[str, str, Any]]) -> QtWidgets.QTreeWidgetItem:
        group = QtWidgets.QTreeWidgetItem(self.tree, [title, ""])
        for text, number, data in rows:
            item = QtWidgets.QTreeWidgetItem(group, [text, number])
            item.setData(0, QtCore.Qt.ItemDataRole.UserRole, data)
            if data and data[0] == "field" and data[1] == self._shown_field():
                font = item.font(0)
                font.setBold(True)
                item.setFont(0, font)
        group.setExpanded(True)
        return group

    def _shown_field(self) -> str:
        f = self.view.field
        return "None" if f is None else f"Field.{f.name}" if hasattr(f, "name") else self.name(f)

    def _fields(self, mesh: Any) -> list[tuple[str, str, Any]]:
        """The system's fields and the grid functions of the console on the mesh."""
        rows: list[tuple[str, str, Any]] = []
        system = self.view.system
        if system is not None:
            for fields in (system.outputs, system.solution):
                rows += [(f.name, "", ("field", f"Field.{f.name}")) for f, gf in fields.items()
                         if hasattr(gf, "FESpace") and ("field", f"Field.{f.name}") not in [r[2] for r in rows]]
        for name, value in self.names.items():
            if not name.startswith("_") and hasattr(value, "FESpace") and hasattr(value, "GetDataArray") \
                    and value.FESpace().GetNE() == mesh.GetNE():
                rows.append((name, "", ("field", name)))
        return rows

    def _clicked(self, item: QtWidgets.QTreeWidgetItem, _: int) -> None:
        data = item.data(0, QtCore.Qt.ItemDataRole.UserRole)
        if not data:
            return
        kind, value = data
        if kind == "field":
            self.run(f"view.field = {value}")
        else:
            on = ', kind="boundary"' if kind.startswith("boundary") else ""
            self.run(f"view.selection = {self.model}.select(attribute={value!r}{on})".replace("'", '"'))

    def _checked(self, item: QtWidgets.QTreeWidgetItem, _: int) -> None:
        if self._refreshing:
            return
        group = item.parent()
        off = [group.child(i).data(0, QtCore.Qt.ItemDataRole.UserRole)[1] for i in range(group.childCount())
               if group.child(i).checkState(0) == QtCore.Qt.CheckState.Unchecked]
        self.run(f"view.hidden = {self.model}.select(attribute={off})" if off else "view.hidden = None")

    # ---- the buttons -------------------------------------------------------------------------------------------------

    def _buttons(self) -> None:
        bar = self.addToolBar("Main")
        button = bar.addAction

        def line(text: str, code: str, tip: str = "") -> None:
            action = button(text)
            action.setToolTip(tip or code)
            action.triggered.connect(lambda: self.run(code))
        button("Open...").triggered.connect(self._open)
        button("Save script...").triggered.connect(self._save)
        button("Picture...").triggered.connect(self._picture)
        bar.addSeparator()
        line("Replot", "view.replot()")
        self.automatic = QtWidgets.QCheckBox("auto")
        self.automatic.setToolTip("Replot after each line of the console")
        self.automatic.setChecked(True)
        bar.addWidget(self.automatic)
        line("Fit", "view.fit()")
        for direction in DIRECTIONS:
            line(direction, f'view.fit("{direction}")')
        bar.addSeparator()
        bar.addWidget(QtWidgets.QLabel(" Pick "))
        self.kind = QtWidgets.QComboBox()
        self.kind.addItems(list(KINDS))
        bar.addWidget(self.kind)
        line("Hide", "view.hidden = view.selection if view.hidden is None else view.hidden | view.selection",
             "Hide the elements selected")
        line("Show only", "view.hidden = ~view.selection", "Hide the other elements")
        line("Show all", "view.hidden = None")
        line("Deselect", "view.selection = None")

        self.addToolBarBreak()
        bar = self.addToolBar("Field")
        self.component = self._choice(bar, "Component", ["magnitude", "x", "y", "z"], lambda i: self.run(
            f"view.component = {None if i == 0 else i - 1}"))
        bar.addWidget(QtWidgets.QLabel(" Contours "))
        self.contours = QtWidgets.QSpinBox()
        self.contours.setRange(0, 50)
        self.contours.setSpecialValueText("smooth")
        self.contours.editingFinished.connect(
            lambda: self._changed("view.contours", self.view.contours, self.contours.value()))
        bar.addWidget(self.contours)
        self.range = self._text(bar, "Range", "automatic", "low, high", lambda t: f"view.range = ({t})" if t
                                else "view.range = None")
        self.isosurfaces = self._text(bar, "Isosurfaces", "none", "values: 0.1, 0.2", lambda t: "view.isosurfaces = "
                                      f"[{t}]")
        self.arrows = self._text(bar, "Arrows", "none", "their number", lambda t: f"view.vectors = {t or 0}")
        self.edges = QtWidgets.QCheckBox("Edges")
        self.edges.clicked.connect(lambda on: self.run(f"view.edges = {on}"))
        bar.addWidget(self.edges)
        bar.addSeparator()
        self.axis = self._choice(bar, "Cut", ["no", "x", "y", "z", "-x", "-y", "-z"], lambda i: self._plane())
        self.cut = self._choice(bar, "", ["clip", "slice", "elements"], lambda i: self.run(
            f'view.cut = "{self.cut.currentText()}"'))
        self.slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider.setRange(0, 200)
        self.slider.setValue(100)
        self.slider.setMaximumWidth(220)
        self.slider.setToolTip("The position of the plane")
        self.slider.sliderReleased.connect(self._plane)
        bar.addWidget(self.slider)

    def _choice(self, bar: QtWidgets.QToolBar, label: str, items: list[str], action: Any) -> QtWidgets.QComboBox:
        bar.addWidget(QtWidgets.QLabel(f" {label} "))
        box = QtWidgets.QComboBox()
        box.addItems(items)
        box.activated.connect(action)
        bar.addWidget(box)
        return box

    def _text(self, bar: QtWidgets.QToolBar, label: str, empty: str, tip: str, code: Any) -> QtWidgets.QLineEdit:
        bar.addWidget(QtWidgets.QLabel(f" {label} "))
        box = QtWidgets.QLineEdit()
        box.setPlaceholderText(empty)
        box.setToolTip(tip + " (Enter)")
        box.setMaximumWidth(110)
        box.returnPressed.connect(lambda: self.run(code(box.text().strip())))
        bar.addWidget(box)
        return box

    def _changed(self, name: str, old: Any, new: Any) -> None:
        if old != new:
            self.run(f"{name} = {new!r}")

    def _plane(self) -> None:
        axis = self.axis.currentText()
        if axis == "no" or self.view._model() is None:
            self.run("view.plane = None")
            return
        k, t = "xyz".index(axis[-1]), self.slider.value() / 200
        x = self.view._model().select(kind="vertices").positions
        if k >= x.shape[1]:
            return
        low, high = x[:, k].min(), x[:, k].max()
        point, normal = [0.0, 0.0, 0.0], [0, 0, 0]
        point[k], normal[k] = float(f"{low + t * (high - low):.5g}"), -1 if axis[0] == "-" else 1
        self.run(f"view.plane = ({tuple(point)}, {tuple(normal)})")

    def _open(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open a mesh or a script", "",
                                                        "Mesh or script (*.mesh *.msh *.py);;All files (*)")
        if path:
            self.open(path)

    def open(self, path: str) -> None:
        """Open a mesh as ``model``, or run a script in the console."""
        path = Path(path).resolve().as_posix()
        if path.endswith(".py"):
            self.view.model = self.view.system = None
            self.run(f'exec(open("{path}").read())')
        else:
            self.run(f'model = Model.read("{path}")\nview.model = model\nview.system = None')

    def _save(self) -> None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save the lines of the console", "session.py",
                                                        "Python (*.py)")
        if path:
            self.save(path)

    def save(self, path: str) -> None:
        """Save the lines run in the console as a script (it also runs without the window, by a :class:`View`)."""
        lines = [line for line in self.shell.history_manager.input_hist_raw[1:] if line.strip()]
        Path(path).write_text("\n".join([IMPORTS, "from pytec3d.gui import View", "", "view = View()", *lines, ""]),
                              encoding="utf-8")

    def _picture(self) -> None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save the view", "view.png", "Picture (*.png)")
        if path:
            self.run(f'view.snapshot("{Path(path).as_posix()}")')

    # ---- picking -----------------------------------------------------------------------------------------------------

    def eventFilter(self, watched: Any, event: QtCore.QEvent) -> bool:   # noqa: N802  (Qt's name)
        """A click (no drag) picks; Shift + drag selects by a box; the rest moves the camera."""
        kind = event.type()
        if kind not in (QtCore.QEvent.Type.MouseButtonPress, QtCore.QEvent.Type.MouseMove,
                        QtCore.QEvent.Type.MouseButtonRelease):
            return False
        at = event.position().toPoint()
        if kind == QtCore.QEvent.Type.MouseButtonPress and event.button() == QtCore.Qt.MouseButton.LeftButton:
            self._press = at
            if event.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier:
                self._band.setGeometry(QtCore.QRect(at, QtCore.QSize()))
                self._band.show()
                return True
        elif kind == QtCore.QEvent.Type.MouseMove and self._band.isVisible():
            self._band.setGeometry(QtCore.QRect(self._press, at).normalized())
            return True
        elif kind == QtCore.QEvent.Type.MouseButtonRelease and self._press is not None:
            start, self._press = self._press, None
            add = bool(event.modifiers() & QtCore.Qt.KeyboardModifier.ControlModifier)
            if self._band.isVisible():
                self._band.hide()
                self.pick_box(start.x(), start.y(), at.x(), at.y(), add)
                return True
            if (at - start).manhattanLength() < 4:
                self.pick(at.x(), at.y(), add)
        return False

    def pick(self, x: float, y: float, add: bool = False) -> None:
        """Select what is at a pixel, of the kind chosen."""
        hit = self.view.pick(x, y)
        if hit is None:
            return
        self.statusBar().showMessage(", ".join(
            f"{name} {np.array2string(value, precision=5) if isinstance(value, np.ndarray) else value}"
            for name, value in hit.items() if value is not None))
        kind = KINDS[self.kind.currentText()]
        if kind.startswith("boundary") and hit["boundary"] < 0:
            return
        if kind == "attribute":
            self._select(f"attribute={hit['attribute']}", add)
        elif kind == "boundary attribute":
            model = self.view._model()
            attribute = int(model.select(kind="boundary").attributes[hit["boundary"]])
            self._select(f'attribute={attribute}, kind="boundary"', add)
        else:
            name = {"elements": "element", "vertices": "vertex"}.get(kind, kind)
            self._select(f'indices=[{hit[name]}], kind="{kind}"', add)

    def pick_box(self, x0: float, y0: float, x1: float, y1: float, add: bool = False) -> None:
        """Select the entities of the kind chosen inside a rectangle, at any depth."""
        kind = KINDS[self.kind.currentText()]
        if kind == "attribute":
            kind = "elements"
        kind = kind.split()[0]
        found = self.view.box(x0, y0, x1, y1, kind)
        if len(found):
            self._select(f'indices={found.tolist()}, kind="{kind}"', add)

    def _select(self, what: str, add: bool) -> None:
        before = self.view.selection
        same = before is not None and before.kind == ("boundary" if 'kind="boundary"' in what else "vertices"
                                                      if 'kind="vertices"' in what else "elements")
        self.run(f"view.selection = {'view.selection | ' if add and same else ''}{self.model}.select({what})")


def main() -> None:
    """The command pytec3d-gui."""
    parser = argparse.ArgumentParser(description="The viewer of pyTEC3D: the mesh and fields of a model, live, with a "
                                                 "Python console.")
    parser.add_argument("file", nargs="?", help="a mesh (MFEM, Gmsh) or a Python script, run in the console")
    args = parser.parse_args()
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    window = Window()
    window.show()
    if args.file:
        QtCore.QTimer.singleShot(0, lambda: window.open(args.file))
    sys.exit(app.exec())
