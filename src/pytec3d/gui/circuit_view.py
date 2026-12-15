"""The schematic of a circuit: each node a horizontal rail (the ground at the bottom), each branch a column between its
two rails; the potentials and the currents of the last step beside them. Drawing a line from a rail to another adds a
branch."""

from __future__ import annotations

from typing import Any

from PySide6 import QtCore, QtGui, QtWidgets

from ..circuit import Branch, Circuit

COLUMN, ROW, LEFT = 120.0, 90.0, 70.0
UNITS = {"resistor": "\N{OHM SIGN}", "inductor": "H", "capacitor": "F", "voltage": "V", "current": "A"}
#: The methods of a circuit that add a branch, by the name of the element.
ELEMENTS = {"Source": "source", "Resistor": "resistor", "Inductor": "inductor", "Capacitor": "capacitor",
            "Coil": "coil", "Voltage source": "voltage_source", "Current source": "current_source"}


def _number(value: float | None, unit: str) -> str:
    """A value with its unit, short: 2.5 mH."""
    if value is None:
        return ""
    size = abs(value)
    for scale, prefix in ((1e9, "G"), (1e6, "M"), (1e3, "k"), (1.0, ""), (1e-3, "m"),
                          (1e-6, "\N{GREEK SMALL LETTER MU}"), (1e-9, "n"), (1e-12, "p")):
        if size >= scale * 0.9999:
            return f"{value / scale:.4g} {prefix}{unit}"
    return f"{value:.3g} {unit}"


class Schematic(QtWidgets.QGraphicsView):
    """The drawing of a circuit; it only tells what was done on it (signals)."""

    #: A branch clicked, double-clicked (its index).
    picked = QtCore.Signal(int)
    edited = QtCore.Signal(int)
    #: A line drawn from a node to another.
    drawn = QtCore.Signal(int, int)

    def __init__(self) -> None:
        super().__init__()
        self.setScene(QtWidgets.QGraphicsScene(self))
        self.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        self.setBackgroundBrush(QtGui.QColor("white"))
        self.setAlignment(QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignTop)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.circuit: Circuit | None = None
        #: The index of the branch marked.
        self.marked: int | None = None
        #: The heights of the rails, by node (the highest: a new node).
        self.rails: dict[int, float] = {}
        self._from: int | None = None
        self._line: QtWidgets.QGraphicsLineItem | None = None

    def show_circuit(self, circuit: Circuit | None, values: dict[str, dict[Any, float]] | None = None) -> None:
        """Draw a circuit, with the potentials and currents of its solution."""
        self.circuit = circuit
        scene = self.scene()
        scene.clear()
        self._line = None
        self.rails = {}
        if circuit is None:
            return
        branches = circuit.branches
        if self.marked is not None and self.marked >= len(branches):
            self.marked = None
        nodes = sorted({0, *(n for b in branches for n in b.nodes)})
        new = next(n for n in range(1, len(nodes) + 1) if n not in nodes)
        levels = [*nodes, new]
        self.rails = {n: ROW * (len(levels) - 1 - k) for k, n in enumerate(levels)}
        x = [LEFT + COLUMN * (k + 0.5) for k in range(len(branches))]
        width = LEFT + COLUMN * max(len(branches), 1)
        wire = QtGui.QPen(QtGui.QColor("#223"), 1.8)
        wire.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
        for node in nodes:
            ends = [x[k] for k, b in enumerate(branches) if node in b.nodes]
            y = self.rails[node]
            scene.addLine(min([LEFT, *ends]), y, max([LEFT + 30, *ends]), y, wire)
            potential = "" if values is None or node not in values["potentials"] or node == 0 \
                else "\n" + _number(values["potentials"][node], "V")
            self._text(f"{node}" + potential, 4, y, "#1f5fd6")
        faint = QtGui.QPen(QtGui.QColor("#aab"), 1.2, QtCore.Qt.PenStyle.DashLine)
        scene.addLine(LEFT, self.rails[new], width, self.rails[new], faint)
        self._text(f"{new} (new)", 4, self.rails[new], "#889")
        ground = self.rails[0]
        for k, half in enumerate((12, 8, 4)):
            scene.addLine(LEFT + 10 - half, ground + 10 + 5 * k, LEFT + 10 + half, ground + 10 + 5 * k, wire)
        scene.addLine(LEFT + 10, ground, LEFT + 10, ground + 10, wire)
        for k, b in enumerate(branches):
            current = None if values is None else values["currents"].get(b.name)
            self._branch(k, b, x[k], wire, current)
        scene.setSceneRect(0, -30, width + 20, ground + 70)
        self._fit()

    def _fit(self) -> None:
        """The whole drawing in the widget, not enlarged."""
        size, rect = self.viewport().size(), self.sceneRect()
        scale = min(1.2, size.width() / max(rect.width(), 1.0), size.height() / max(rect.height(), 1.0))
        self.setTransform(QtGui.QTransform.fromScale(scale, scale))

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:   # noqa: N802  (Qt's name)
        """The drawing follows the widget."""
        super().resizeEvent(event)
        self._fit()

    def _text(self, text: str, x: float, y: float, color: str) -> None:
        item = self.scene().addText(text)
        item.setDefaultTextColor(QtGui.QColor(color))
        item.setPos(x, y - item.boundingRect().height() / 2)

    def _branch(self, k: int, b: Branch, x: float, wire: QtGui.QPen, current: float | None) -> None:
        """The symbol of a branch in the middle of its column, its wires and dots on its rails."""
        scene = self.scene()
        ya, yb = (self.rails[n] for n in b.nodes)
        down = 1.0 if yb > ya else -1.0
        # beside the higher of the two rails, so that it is not on a rail that it only crosses
        middle = min(ya, yb) + ROW / 2
        pen = QtGui.QPen(wire)
        if k == self.marked:
            pen.setColor(QtGui.QColor("#e0541f"))
            pen.setWidthF(2.8)
        half = 18.0
        path = QtGui.QPainterPath()
        path.moveTo(x, min(ya, yb))
        path.lineTo(x, middle - half)
        if b.kind == "resistor":
            path.addRect(x - 8, middle - half, 16, 2 * half)
        elif b.kind in ("inductor", "coil"):
            for j in range(4):
                path.arcTo(x - 4.5, middle - half + 9 * j, 9, 9, 90, -180)
            if b.kind == "coil":   # (its core: the finite element model)
                path.moveTo(x + 10, middle - half)
                path.lineTo(x + 10, middle + half)
                path.moveTo(x + 14, middle - half)
                path.lineTo(x + 14, middle + half)
        elif b.kind == "capacitor":
            path.lineTo(x, middle - 4)
            for s in (-4, 4):
                path.moveTo(x - 13, middle + s)
                path.lineTo(x + 13, middle + s)
            path.moveTo(x, middle + 4)
            path.lineTo(x, middle + half)
        else:
            path.addEllipse(QtCore.QPointF(x, middle), half, half)
            if b.kind == "current" or b.mode == "current":   # an arrow: the current through the source
                s = down * (1 if b.kind == "current" else -1)
                path.moveTo(x, middle - 10 * s)
                path.lineTo(x, middle + 10 * s)
                path.moveTo(x - 5, middle + 4 * s)
                path.lineTo(x, middle + 10 * s)
                path.lineTo(x + 5, middle + 4 * s)
            else:   # + at a, - at b
                for s, plus in ((-8 * down, True), (8 * down, False)):
                    path.moveTo(x - 4, middle + s)
                    path.lineTo(x + 4, middle + s)
                    if plus:
                        path.moveTo(x, middle + s - 4)
                        path.lineTo(x, middle + s + 4)
        path.moveTo(x, middle + half)
        path.lineTo(x, max(ya, yb))
        scene.addPath(path, pen)
        for y in (ya, yb):
            scene.addEllipse(x - 3, y - 3, 6, 6, pen, QtGui.QBrush(pen.color()))
        unit = UNITS.get(b.kind if b.kind != "source" else str(b.mode), "")
        value = f"material {b.material}" if b.kind == "coil" else _number(b.value, unit)
        if b.history is not None:
            value += " g(t)"
        lines = [b.name, value]
        if current is not None and not (b.kind == "current" or b.mode == "current"):
            a, c = b.nodes
            lines.append(_number(current, "A") + (f" ({a}\N{RIGHTWARDS ARROW}{c})" if b.kind != "source" else ""))
        self._text("\n".join(lines), x + 20, middle, "#e0541f" if k == self.marked else "#223")

    # ---- the mouse ---------------------------------------------------------------------------------------------------

    def branch_at(self, at: QtCore.QPointF) -> int | None:
        """The branch at a point of the drawing."""
        if self.circuit is None:
            return None
        k = int((at.x() - LEFT) // COLUMN)
        if not 0 <= k < len(self.circuit.branches) or at.x() < LEFT:
            return None
        top = min(self.rails[n] for n in self.circuit.branches[k].nodes)
        return k if abs(at.y() - top - ROW / 2) < 0.32 * ROW else None

    def node_at(self, at: QtCore.QPointF) -> int | None:
        """The rail at a point of the drawing."""
        return next((n for n, y in self.rails.items() if abs(at.y() - y) < 0.17 * ROW), None)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:   # noqa: N802  (Qt's name)
        """A branch is picked; from a rail a line starts."""
        at = self.mapToScene(event.position().toPoint())
        k, self._from = self.branch_at(at), self.node_at(at)
        if k is not None:
            self._from = None
            self.picked.emit(k)
        elif self._from is not None:
            pen = QtGui.QPen(QtGui.QColor("#e0541f"), 2, QtCore.Qt.PenStyle.DashLine)
            self._line = self.scene().addLine(at.x(), self.rails[self._from], at.x(), at.y(), pen)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:   # noqa: N802
        """The line follows."""
        if self._line is not None:
            at, line = self.mapToScene(event.position().toPoint()), self._line.line()
            self._line.setLine(line.x1(), line.y1(), at.x(), at.y())

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:   # noqa: N802
        """The line ends on another rail: a new branch."""
        if self._line is None:
            return
        self.scene().removeItem(self._line)
        self._line = None
        to = self.node_at(self.mapToScene(event.position().toPoint()))
        if to is not None and to != self._from:
            self.drawn.emit(self._from, to)

    def mouseDoubleClickEvent(self, event: QtGui.QMouseEvent) -> None:   # noqa: N802
        """Change the value of a branch."""
        k = self.branch_at(self.mapToScene(event.position().toPoint()))
        if k is not None:
            self.edited.emit(k)
