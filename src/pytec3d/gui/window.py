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
from ..circuit import Circuit
from ..system import LinearSystem
from .circuit_view import ELEMENTS, Schematic
from .forms import PUBLIC, Form, classes, methods, parameters
from .objects import Objects
from .quality import summary
from .view import DIRECTIONS, PALETTE, View

IMPORTS = "import numpy as np\nfrom pytec3d import *\nfrom pytec3d.circuit import Circuit\n" \
          "from pytec3d._mfem import mfem\nfrom pytec3d.gui import quality"
KINDS = {"Elements": "elements", "Boundary elements": "boundary", "Vertices": "vertices", "Attributes": "attribute",
         "Boundary attributes": "boundary attribute"}
#: The lines of the last session.
SESSION = Path.home() / ".cache" / "pytec3d" / "session.py"
#: The files opened last, one per line, the latest first.
RECENT = Path.home() / ".cache" / "pytec3d" / "recent.txt"
#: Elements below this scaled Jacobian are listed as distorted.
DISTORTED = 0.2
#: The names given to the new objects.
NAMES = {"LinearSystem": "system", "NonlinearSystem": "system", "NonlinearLaw": "law", "PeriodicBoundary": "periodic"}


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
        self._summary: tuple[Any, Any] = (None, None)
        self._last_pick: np.ndarray | None = None
        self._console()
        self._lists()
        self._circuits()
        self._menus()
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
        self.shell.reset(new_session=False)   # (IPython's shell is one per process: the variables of a closed window)
        #: The variables of the console.
        self.names: dict[str, Any] = self.shell.user_ns
        client = manager.client()
        client.start_channels()
        self.console = RichJupyterWidget()
        self.console.kernel_manager, self.console.kernel_client = manager, client
        self.console.banner = "pyTEC3D: view.replot() draws again; every button writes its line here\n"
        self.names.update(view=self.view, window=self)
        self.shell.run_cell(IMPORTS, store_history=False)
        self.shell.display_formatter.formatters["text/plain"].for_type(
            Circuit, lambda c, p, cycle: p.text(f"Circuit of {len(c.branches)} branches"))
        self._bound: dict[str, Any] = {}
        #: The lines that ran without an error.
        self.lines: list[str] = []
        self.shell.events.register("post_run_cell", self._ran)
        replot = self._replot = self.view.replot   # (after a line: no events processed - the console's own reply
                                                   # would come back into it while it runs: a crash in qtconsole)

        def live() -> None:   # (from a loop of steps: drawn at once)
            replot()
            QtWidgets.QApplication.processEvents(QtCore.QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
        self.view.replot = live   # type: ignore[method-assign]
        dock = self._dock("Console", self.console, QtCore.Qt.DockWidgetArea.BottomDockWidgetArea)
        self.resizeDocks([dock], [230], QtCore.Qt.Orientation.Vertical)

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:   # noqa: N802  (Qt's name)
        """The console no longer tells this window its lines."""
        self.shell.events.unregister("post_run_cell", self._ran)
        super().closeEvent(event)

    def run(self, code: str) -> bool:
        """Run a line in the console, as if typed.

        Returns:
            Whether it ran without an error.
        """
        self.console.execute(code)
        return bool(self.shell.last_execution_succeeded)

    def _ran(self, result: Any) -> None:
        """After each line: the lists and, when automatic, the view as the objects are now; the lines saved (an error
        inside MFEM ends the program)."""
        if result.success and result.info.raw_cell.strip():
            self.lines.append(result.info.raw_cell.rstrip())
        SESSION.parent.mkdir(parents=True, exist_ok=True)
        self.save(SESSION)
        line = self._follow()
        if line:
            QtCore.QTimer.singleShot(0, lambda: self.run(line))
            return
        if self.automatic.isChecked():
            self._try(self._replot)
        self._refresh()

    def _follow(self) -> str:
        """The line showing the system, the model or the circuit that the last line made: the first one, or the one
        that took the name of the one shown."""
        kinds = (LinearSystem, Model, Circuit)
        bound = {n: v for n, v in self.names.items() if not n.startswith("_") and isinstance(v, kinds)}
        new = {n: v for n, v in bound.items() if self._bound.get(n) is not v}
        before, self._bound = self._bound, bound
        view, shown = self.view, self.view._model()
        for name in [n for n, v in new.items() if isinstance(v, Circuit)]:
            self.circuit_name = name
        for name, value in reversed(new.items()):
            if isinstance(value, LinearSystem) and value is not view.system and (
                    shown is None or value.model is shown or before.get(name) is view.system is not None):
                return f"view.system = {name}" if view.model in (None, value.model) else \
                    f"view.model, view.system = None, {name}"
        for name, value in reversed(new.items()):
            if isinstance(value, Model) and value is not shown and (shown is None or before.get(name) is shown):
                return f"view.model = {name}" if view.system is None else f"view.model, view.system = {name}, None"
        return ""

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
        self.tree.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._tree_menu)
        self.objects = Objects(self)
        self.tabifyDockWidget(dock, self._dock("Objects", self.objects, QtCore.Qt.DockWidgetArea.LeftDockWidgetArea))
        dock.raise_()
        self.resizeDocks([dock], [290], QtCore.Qt.Orientation.Horizontal)

    def _refresh(self) -> None:
        """The lists as the model is now."""
        model = self.view._model()
        self._refreshing = True
        self.tree.clear()
        if model is not None:
            mesh = model.mesh
            self._group("Mesh", self._mesh_rows(mesh))
            hidden = np.zeros(mesh.GetNE(), dtype=bool) if self.view.hidden is None else self.view.hidden.mask
            elements = model.select()
            attributes = elements.attributes
            group = self._group("Attributes", [])
            applied = self._applied(model)
            for k, a in enumerate(np.unique(attributes).tolist()):
                material = model.materials.get(a)
                text = f"{a}  no material" if material is None else \
                    f"{a}  {material.domain.name.lower().replace('_', ' ')}"
                text += f"  {applied[False][a]}" if a in applied[False] else ""
                item = QtWidgets.QTreeWidgetItem(group, [text, str(int((attributes == a).sum()))])
                if material is None:
                    item.setForeground(0, QtGui.QColor("#b35c00"))
                    item.setToolTip(0, "No material: right button")
                item.setData(0, QtCore.Qt.ItemDataRole.UserRole, ("attribute", a))
                color = QtGui.QPixmap(12, 12)
                color.fill(QtGui.QColor.fromRgbF(*PALETTE[k % len(PALETTE)]))
                item.setIcon(0, QtGui.QIcon(color))
                item.setCheckState(0, QtCore.Qt.CheckState.Unchecked if hidden[attributes == a].all()
                                   else QtCore.Qt.CheckState.Checked)
            self._group("Attribute sets", [(n, str(len(a)), ("set", n)) for n, a in model.sets().items()])
            boundary = model.select(kind="boundary").attributes
            self._group("Boundary attributes", [(f"{a}  {applied[True].get(a, '')}".rstrip(),
                                                 str(int((boundary == a).sum())), ("boundary", a))
                                                for a in np.unique(boundary).tolist()])
            self._group("Boundary attribute sets", [(n, str(len(a)), ("boundary set", n))
                                                    for n, a in model.sets(boundary=True).items()])
            self._group("Loads and Boundary Conditions", self._loads())
            self._group("Fields", [("(attributes)", "", ("field", "None")), *self._fields(mesh)])
            if self.view.selection is not None:
                self._group("Selection", self._selection_rows(self.view.selection))
        self.objects.refresh()
        self._schematic()
        v = self.view   # (the widgets as the values typed in the console)
        self.component.setCurrentIndex(0 if v.component is None else v.component + 1)
        self.contours.setValue(v.contours)
        self.range.setText("" if v.range is None else ", ".join(f"{x:g}" for x in v.range))
        self.isosurfaces.setText(", ".join(f"{x:g}" for x in v.isosurfaces))
        self.arrows.setText(str(v.vectors) if v.vectors else "")
        self.edges.setChecked(v.edges)
        self.coils.setChecked(v.coils)
        self.cut.setCurrentText(v.cut)
        if v.plane is None:
            self.axis.setCurrentIndex(0)
        self._refreshing = False

    def _mesh_rows(self, mesh: Any) -> list[tuple[str, str, Any]]:
        """The numbers of entities, the geometries, the extent, the edges and the elements' quality (made again when
        the mesh changed)."""
        key = (mesh, mesh.GetSequence(), mesh.GetNE(), mesh.GetNV())
        if self._summary[0] != key:
            t = self.view._tessellation   # (the view's, if it is of this mesh as it is)
            current = t is not None and t.mesh is mesh and len(t.centers) == mesh.GetNE()
            self._summary = (key, summary(mesh, t if current else None))
        s = self._summary[1]
        rows: list[tuple[str, str, Any]] = [(kind, str(n), None) for kind, n in (
            ("elements", mesh.GetNE()), ("boundary elements", mesh.GetNBE()), ("vertices", mesh.GetNV()))]
        rows += [(f"  {name}", str(n), None) for name, n in s["geometries"].items()]
        if s["low"] is not None:
            rows += [(f"{'xyz'[k]}  {lo:.5g} to {hi:.5g}", "", None) for k, (lo, hi) in enumerate(zip(s["low"],
                                                                                                   s["high"]))]
            rows.append((f"edges  {s['edges'][0]:.3g} to {s['edges'][1]:.3g}", "", None))
            q = s["quality"]
            rows.append((f"quality  {np.nanmin(q):.3g} to {np.nanmax(q):.3g}", "", None))
            for text, below in (("inverted", 0.0), (f"distorted (< {DISTORTED:g})", DISTORTED)):
                n = int((q < below).sum())
                if n:
                    rows.append((f"{text} elements", str(n), ("quality", f"< {below:g}")))
        return rows

    def _selection_rows(self, s: Any) -> list[tuple[str, str, Any]]:
        """The selection: its number, attributes and extent."""
        rows: list[tuple[str, str, Any]] = [(s.kind, str(s.count()), None)]
        if s.kind != "vertices" and s.count():
            values = np.unique(s.attributes)
            rows.append(("attributes " + ", ".join(map(str, values[:12].tolist())) + (" ..." if len(values) > 12
                                                                                     else ""), "", None))
        x = s.vertices().positions if s.kind != "vertices" else s.positions
        if len(x):
            rows += [(f"{'xyz'[k]}  {lo:.5g} to {hi:.5g}", "", None)
                     for k, (lo, hi) in enumerate(zip(x.min(axis=0), x.max(axis=0)))]
        return rows

    def _group(self, title: str, rows: list[tuple[str, str, Any]]) -> QtWidgets.QTreeWidgetItem:
        group = QtWidgets.QTreeWidgetItem(self.tree, [title, ""])
        group.setFirstColumnSpanned(True)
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

    def _applied(self, model: Any) -> dict[bool, dict[int, str]]:
        """The fields of the loads and conditions of the system shown on each attribute (False) and boundary
        attribute (True), through their sets."""
        out: dict[bool, dict[int, list[str]]] = {False: {}, True: {}}
        system = self.view.system
        if system is None or system.model is not model:
            return {False: {}, True: {}}
        for table in ("boundary_conditions", "boundary_fluxes", "body_loads"):
            for load in getattr(system, table):
                boundary = table != "body_loads" and load.field not in system.instances
                if isinstance(load.on, str) and load.on in model.sets(boundary):
                    for a in model.sets(boundary)[load.on].tolist():
                        names = out[boundary].setdefault(a, [])
                        if load.field.name not in names:
                            names.append(load.field.name)
        return {k: {a: ", ".join(v) for a, v in d.items()} for k, d in out.items()}

    def _loads(self) -> list[tuple[str, str, Any]]:
        """The loads and conditions of the system shown, the set or the selection each is on."""
        rows: list[tuple[str, str, Any]] = []
        system = self.view.system
        for table in ("boundary_conditions", "boundary_fluxes", "body_loads", "vertex_loads", "vertex_constraints",
                      "element_constraints") if system is not None else ():
            for k, load in enumerate(getattr(system, table)):
                named = isinstance(load.on, str)
                data = ("set" if table == "body_loads" or load.field.name in ("ICOIL", "ICUT") else "boundary set",
                        load.on) if named else ("selection", f"{self.name(system)}.{table}[{k}].on")
                rows.append((f"{load.field.name} on {load.on if named else f'{load.on.count()} {load.on.kind}'}",
                             table.rstrip("s").replace("fluxe", "flux").replace("_", " "), data))
        return rows

    def _clicked(self, item: QtWidgets.QTreeWidgetItem, _: int) -> None:
        data = item.data(0, QtCore.Qt.ItemDataRole.UserRole)
        if not data:
            return
        kind, value = data
        if kind == "field":
            self.run(f"view.field = {value}")
        elif kind == "quality":
            model = self.model
            self.run(f"view.selection = {model}.select(indices=np.flatnonzero(quality({model}.mesh) {value}))")
        elif kind == "selection":
            self.run(f"view.selection = {value}")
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

    def _tree_menu(self, at: QtCore.QPoint) -> None:
        """On an attribute: its material."""
        item = self.tree.itemAt(at)
        data = item.data(0, QtCore.Qt.ItemDataRole.UserRole) if item is not None else None
        if data and data[0] == "attribute":
            menu = QtWidgets.QMenu(self)
            for name in ("Material", "StrandedCoil", "CutLayer"):
                menu.addAction(f"{name}...", lambda n=name: self.form(n, PUBLIC[n], result=f"{self.model}.materials["
                                                                      f"{data[1]}]"))
            menu.exec(self.tree.viewport().mapToGlobal(at))

    # ---- the public API ----------------------------------------------------------------------------------------------

    def _menus(self) -> None:
        """The whole public API: the classes, and the methods of the objects shown."""
        bar = self.menuBar()
        file = bar.addMenu("File")
        file.addAction("Open...", QtGui.QKeySequence.StandardKey.Open, self._open)
        recent = file.addMenu("Recent")
        recent.aboutToShow.connect(lambda: self._recent_menu(recent))
        file.addAction("Save script...", QtGui.QKeySequence.StandardKey.Save, self._save)
        file.addAction("Picture...", self._picture)
        file.addSeparator()
        for name in ("set_log_level", "set_log_file"):
            file.addAction(f"{name}...", lambda n=name: self.form(n, PUBLIC[n]))
        new, module = bar.addMenu("New"), None
        for name in sorted(classes(), key=lambda n: PUBLIC[n].__module__):
            if module not in (None, PUBLIC[name].__module__):
                new.addSeparator()
            module = PUBLIC[name].__module__
            new.addAction(f"{name}...", lambda n=name: self.new(n))
        for title, target in (("Model", lambda: (self.model, self.view._model())),
                              ("Selection", lambda: ("view.selection", self.view.selection)),
                              ("System", lambda: (self.name(self.view.system), self.view.system)),
                              ("Circuit", lambda: (self.circuit_name, self.names.get(self.circuit_name)))):
            menu = bar.addMenu(title)
            menu.aboutToShow.connect(lambda m=menu, t=title, of=target: self._fill_menu(m, t, of))
        self.docks = bar.addMenu("Window")
        for dock in self.findChildren(QtWidgets.QDockWidget):
            self.docks.addAction(dock.toggleViewAction())

    def _fill_menu(self, menu: QtWidgets.QMenu, title: str, target: Any) -> None:
        menu.clear()
        if title == "Model":
            menu.addAction("read...", lambda: self.form("Model.read", Model.read, result="model"))
        path, value = target()
        if value is not None:
            self.methods_menu(menu, path, value)
        elif title == "Circuit":
            menu.addAction("New circuit", lambda: self.new("Circuit"))
        elif title != "Model":
            menu.addAction(f"(no {title.lower()})").setEnabled(False)

    def methods_menu(self, menu: QtWidgets.QMenu, path: str, value: Any) -> None:
        """Add the methods of an object to a menu: each by its form, or run at once if it takes nothing."""
        for name in methods(value):
            function = getattr(value, name)
            if name == "read":
                continue
            target = f"{path}.{name}"
            selects = name == "select" or (path == "view.selection" and name != "count")
            if parameters(function):
                menu.addAction(f"{name}...", lambda t=target, f=function, s=selects: self.form(
                    t, f, value, "view.selection" if s else ""))
            else:
                menu.addAction(name, lambda t=target, s=selects: self.run(f"{'view.selection = ' if s else ''}{t}()"))

    def form(self, target: str, function: Any, owner: Any = None, result: str = "", **values: str) -> Form:
        """Open the form of a call."""
        form = Form(self, target, function, owner, result, **values)
        form.show()
        return form

    def new(self, name: str) -> Form | None:
        """Make an object of the public API: its form (at once if it takes nothing: a circuit)."""
        cls = PUBLIC[name]
        if name == "Circuit":
            self.run("circuit = Circuit()")
            return None
        result = NAMES.get(name, "formulation" if issubclass(cls, PUBLIC["Formulation"]) else name.lower())
        model = self.view._model()
        if issubclass(cls, PUBLIC["Material"]) and model is not None:
            free = np.setdiff1d(model.select().attributes, list(model.materials))
            if len(free):
                result = f"{self.model}.materials[{free[0]}]"
        return self.form(name, cls, None, result)

    # ---- the circuit -------------------------------------------------------------------------------------------------

    def _circuits(self) -> None:
        """The schematic of the circuit, shown once there is one."""
        #: The name of the circuit drawn.
        self.circuit_name = "circuit"
        self.schematic = Schematic()
        self.schematic.picked.connect(self._branch_picked)
        self.schematic.edited.connect(self.edit_branch)
        self.schematic.drawn.connect(self.add_branch)
        bar = QtWidgets.QToolBar()
        bar.addAction("New circuit", lambda: self.new("Circuit"))
        bar.addWidget(QtWidgets.QLabel(" Draw "))
        self.element = QtWidgets.QComboBox()
        self.element.addItems(list(ELEMENTS))
        self.element.setToolTip("The element added by drawing a line from a node to another (dashed: a new node)")
        bar.addWidget(self.element)
        bar.addAction("Value...", lambda: self.edit_branch(self.schematic.marked))
        bar.addAction("Delete", self._delete_branch)
        self.network = QtWidgets.QLabel()
        bar.addWidget(self.network)
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(bar)
        layout.addWidget(self.schematic)
        self._networks: tuple[Any, Any] = (None, None)
        self.circuit_dock = self._dock("Circuit", page, QtCore.Qt.DockWidgetArea.RightDockWidgetArea)
        self.circuit_dock.hide()

    def _schematic(self) -> None:
        """Draw the circuit as it is now: with its solution, if the system shown was made with it."""
        circuit, system = self.names.get(self.circuit_name), self.view.system
        if not isinstance(circuit, Circuit):
            circuit = None if system is None else system.circuit
            if circuit is not None:
                self.circuit_name = f"{self.name(system)}.circuit"
        values, message = None, ""
        if circuit is not None and system is not None and system.circuit is circuit:
            network = [(b.kind, b.name, b.nodes, b.material, b.value if b.kind in ("resistor", "inductor", "capacitor")
                        else None) for b in circuit.branches]
            if self._networks[0] is not system:
                self._networks = (system, network)
            if network == self._networks[1]:
                values = circuit.values(system)
            else:
                message = " Changed: make a new system"
        self.network.setText(message)
        if circuit is not None and self.schematic.circuit is None:
            self.circuit_dock.show()
            self.resizeDocks([self.circuit_dock], [self.width() // 3], QtCore.Qt.Orientation.Horizontal)
        self.schematic.show_circuit(circuit, values)

    def add_branch(self, a: int, b: int) -> Form:
        """The form of a new element between two nodes."""
        method = ELEMENTS[self.element.currentText()]
        circuit = self.schematic.circuit
        return self.form(f"{self.circuit_name}.{method}", getattr(circuit, method), circuit, nodes=f"({a}, {b})")

    def edit_branch(self, index: int | None) -> Form | None:
        """Change the value of a branch: a source's by its form, another's in place."""
        circuit = self.schematic.circuit
        if index is None or circuit is None:
            return None
        branch = circuit.branches[index]
        method = {"voltage": "set_source", "current": "set_source", "source": f"set_{branch.mode}"}.get(branch.kind)
        if method is not None:
            return self.form(f"{self.circuit_name}.{method}", getattr(circuit, method), circuit, name=branch.name)
        what = "material" if branch.kind == "coil" else "value"
        text, ok = QtWidgets.QInputDialog.getText(self, branch.name, f"{branch.kind}: its {what}",
                                                  text=f"{getattr(branch, what)}")
        if ok and text.strip():
            self.run(f"{self.circuit_name}.branches[{index}].{what} = {text.strip()}")
        return None

    def _branch_picked(self, index: int) -> None:
        """A branch marked; a coil: its elements selected in the view."""
        self.schematic.marked = index
        branch, model = self.schematic.circuit.branches[index], self.view._model()
        if branch.kind == "coil" and model is not None:
            QtCore.QTimer.singleShot(0, lambda: self.run(
                f"view.selection = {self.model}.select(attribute={branch.material})"))
        else:
            QtCore.QTimer.singleShot(0, self._schematic)

    def _delete_branch(self) -> None:
        if self.schematic.marked is not None:
            index, self.schematic.marked = self.schematic.marked, None
            self.run(f"del {self.circuit_name}.branches[{index}]")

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
        bar.actions()[-1].setShortcut(QtGui.QKeySequence("F5"))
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
        for key, code in (("F", "view.fit()"), ("Esc", "view.selection = None")):   # (on the view: not the console's)
            shortcut = QtGui.QShortcut(QtGui.QKeySequence(key), self.canvas)
            shortcut.setContext(QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(lambda c=code: self.run(c))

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
        self.coils = QtWidgets.QCheckBox("Coils")
        self.coils.setToolTip("The current direction of the stranded coils (3D), before any step")
        self.coils.clicked.connect(lambda on: self.run(f"view.coils = {on}"))
        bar.addWidget(self.coils)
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
        if k >= x.shape[1] or not len(x):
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

    def _recent_menu(self, menu: QtWidgets.QMenu) -> None:
        menu.clear()
        for path in self.recent():
            menu.addAction(path, lambda p=path: self.open(p))
        if menu.isEmpty():
            menu.addAction("(none)").setEnabled(False)

    @staticmethod
    def recent() -> list[str]:
        """The files opened last that still exist, the latest first."""
        lines = RECENT.read_text(encoding="utf-8").splitlines() if RECENT.is_file() else []
        return [p for p in dict.fromkeys(lines) if Path(p).is_file()][:10]

    def open(self, path: str) -> None:
        """Open a mesh as ``model``, or run a script in the console."""
        path = Path(path).resolve().as_posix()
        RECENT.parent.mkdir(parents=True, exist_ok=True)
        RECENT.write_text("\n".join([path, *self.recent()][:10]) + "\n", encoding="utf-8")
        if path.endswith(".py"):
            self.view.model = self.view.system = None
            self.run(f'__file__ = {path!r}\nexec(open(__file__, encoding="utf-8").read())')
        else:
            self.run(f'model = Model.read({path!r})\nview.model = model\nview.system = None')

    def _save(self) -> None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save the lines of the console", "session.py",
                                                        "Python (*.py)")
        if path:
            self.save(path)

    def save(self, path: str | Path) -> None:
        """Save the lines that ran in the console as a script (it also runs without the window, by a :class:`View`)."""
        Path(path).write_text("\n".join([IMPORTS, "from pytec3d.gui import View", "", "view = View()", *self.lines,
                                         ""]), encoding="utf-8")

    def _picture(self) -> None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save the view", "view.png", "Picture (*.png)")
        if path:
            self.run(f'view.snapshot({Path(path).as_posix()!r})')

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
        last, self._last_pick = self._last_pick, hit["position"]
        far = "" if last is None else f"; {np.linalg.norm(hit['position'] - last):.5g} from the last pick"
        self.statusBar().showMessage(", ".join(
            f"{name} {np.array2string(value, precision=5) if isinstance(value, np.ndarray) else value}"
            for name, value in hit.items() if value is not None) + far)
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
