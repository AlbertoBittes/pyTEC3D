"""The window of the viewer (pytec3d.gui.window), off-screen: an analysis by its forms, its circuit drawn; the script
saved."""

import os
import runpy

import numpy as np
import pytest

from pytec3d import Field
from pytec3d._mfem import MPI

if MPI.COMM_WORLD.size > 1:
    pytest.skip("the viewer is serial", allow_module_level=True)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
for module in ("pygfx", "PySide6", "qtconsole", "ipykernel"):
    pytest.importorskip(module)

from PySide6 import QtCore, QtTest, QtWidgets  # noqa: E402

from pytec3d.gui import forms  # noqa: E402
from pytec3d.gui import window as gui  # noqa: E402
from pytec3d.gui.objects import children  # noqa: E402

COIL = ('{"mur": np.eye(3), "turns": 10.0, "symmetry": 1.0, "T": [0.0, 0.0, 1.0], "cross_section": 0.5, '
        '"resistance": 2.0}')


@pytest.fixture
def window(tmp_path, monkeypatch):
    monkeypatch.setattr(gui, "SESSION", tmp_path / "session.py")
    monkeypatch.setattr(gui, "RECENT", tmp_path / "recent.txt")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    try:
        w = gui.Window()
    except RuntimeError as error:
        if "No graphics adapter" not in str(error):
            raise
        pytest.skip(str(error))
    w.show()
    yield w
    w.close()
    app.processEvents()


def run(form, **values):
    """Fill a form and run its line."""
    for name, text in values.items():
        form.boxes[name].setCurrentText(text)
    form.accept()
    QtWidgets.QApplication.processEvents()


def test_the_whole_api_has_a_form():
    """Every class the user makes and every method of a system gives a line; a missing argument is told."""
    for name in forms.classes():
        values = {p.name: "x" for p in forms.parameters(forms.PUBLIC[name]) if p.default is p.empty}
        compile(forms.call(name, forms.PUBLIC[name], values, "y"), name, "exec")
    step = forms.PUBLIC["LinearSystem"].step
    assert forms.call("system.step", step, {"to": "0.1", "theta": "0.5"}) == "system.step(0.1, theta=0.5)"
    with pytest.raises(ValueError, match="to: required"):
        forms.call("system.step", step, {})


def test_an_analysis_by_the_forms(window):
    """A mesh, its materials, a circuit drawn with the mouse, a step: I = U / (R + R2); the script saved too."""
    names = window.names
    run(window.new("Model"), mesh="mfem.Mesh.MakeCartesian2D(4, 4, mfem.Element.QUADRILATERAL, True, 1.0, 1.0)")
    model = names["model"]
    assert window.view.model is model   # (the first model: shown)
    run(window.form("model.select", model.select, model, "view.selection"), where="lambda p: p[:, 0] < 0.5")
    run(window.form("model.set_attribute", model.set_attribute, model), selection="view.selection", value="2")
    run(window.form("model.add_set", model.add_set, model), name="outer", on="[1, 2, 3, 4]", boundary="True")
    run(window.new("Material"), domain="Domain.NON_CONDUCTING", properties='{"mur": np.eye(3)}')
    run(window.new("StrandedCoil"), properties=COIL)
    assert sorted(model.materials) == [1, 2]

    window.new("Circuit")
    s, opened = window.schematic, []
    s.drawn.disconnect()
    s.drawn.connect(lambda a, b: opened.append(window.add_branch(a, b)))

    def draw(element, a, b, **values):
        window.element.setCurrentText(element)
        left, none = QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.KeyboardModifier.NoModifier
        start, end = (s.mapFromScene(QtCore.QPointF(90.0, s.rails[n])) for n in (a, b))
        QtTest.QTest.mousePress(s.viewport(), left, none, start)
        QtTest.QTest.mouseRelease(s.viewport(), left, none, end)
        run(opened.pop(), **values)
    draw("Source", 1, 0, voltage="10.0", name="supply")
    draw("Resistor", 1, 2, R="3.0")
    draw("Coil", 2, 0)   # (its material: the only coil, suggested)
    assert [(b.kind, b.nodes) for b in names["circuit"].branches] == [("source", (1, 0)), ("resistor", (1, 2)),
                                                                      ("coil", (2, 0))]
    run(window.new("LinearSystem"), formulation="AV(dim=2, order=2)", circuit="circuit")
    system = names["system"]
    assert window.view.system is system
    run(window.form("system.boundary_condition", system.boundary_condition, system), field="Field.A", on="outer",
        value="0.0")
    run(window.form("system.step", system.step, system), to="1.0", static="True")
    assert names["circuit"].values(system)["currents"]["coil_2"] == pytest.approx(10.0 / (3.0 + 2.0))

    assert not window.run("system.step()") and not window.run("no_such_name")   # (errors: not in the script)
    window.run("circuit.branches[1].value = 4.0")
    assert "new system" in window.network.text()   # (the network is built with the system)
    window.save(gui.SESSION)
    replay = runpy.run_path(str(gui.SESSION))
    np.testing.assert_allclose(replay["system"].solution[Field.ICOIL], system.solution[Field.ICOIL])


def test_the_objects(window):
    """The settings of an object, with their defaults, are in its tree; a value changed there is a line."""
    run(window.new("Curve"), axes="(np.array([0.0, 1.0]),)", values="np.array([0.0, 2.0])")
    assert [name for name, _, _ in children("curve", window.names["curve"])] == ["function", "axes", "values"]
    window.run("formulation = AV(dim=2)")
    tree = window.objects
    item = next(tree.topLevelItem(k) for k in range(tree.topLevelItemCount())
                if tree.topLevelItem(k).text(0) == "formulation")
    item.setExpanded(True)
    order = next(item.child(k) for k in range(item.childCount()) if item.child(k).text(0) == "order")
    order.setText(1, "3")
    QtTest.QTest.qWait(50)
    assert window.names["formulation"].order == 3 and window.lines[-1] == "formulation.order = 3"


def test_open_a_script(window, tmp_path):
    """A script is run in the console, with its own ``__file__``; its model is shown."""
    script = tmp_path / "macro.py"
    script.write_text("from pathlib import Path\nhere = Path(__file__).parent\n"
                      "plate = Model(mfem.Mesh.MakeCartesian2D(2, 2, mfem.Element.TRIANGLE, True, 1.0, 1.0))\n")
    window.open(str(script))
    QtTest.QTest.qWait(50)
    assert window.names["here"] == tmp_path and window.view.model is window.names["plate"]
    assert window.recent() == [script.resolve().as_posix()]   # (the files opened last)
    script.unlink()
    assert window.recent() == []


def test_open_a_mesh_mfem_cannot_read(window, tmp_path):
    """A VTK file of serendipity cells (MFEM aborts on them): an error in the console, the window and its model kept;
    a file name with quotes; opened right after another line (its replot processed no events: no crash)."""
    window.run("model = Model(mfem.Mesh.MakeCartesian2D(2, 2, mfem.Element.QUADRILATERAL, True, 1.0, 1.0))")
    before = window.names["model"]
    quad8 = tmp_path / "a 'quad8'.vtk"  # Windows allows no '"' in a file name
    quad8.write_text("# vtk DataFile Version 4.2\nquad8\nASCII\nDATASET UNSTRUCTURED_GRID\nPOINTS 8 double\n"
                     "0 0 0 1 0 0 1 1 0 0 1 0 0.5 0 0 1 0.5 0 0.5 1 0 0 0.5 0\nCELLS 1 9\n8 0 1 2 3 4 5 6 7\n"
                     "CELL_TYPES 1\n23\n")
    window.open(str(quad8))
    QtTest.QTest.qWait(50)
    assert window.names["model"] is before and "MFEM does not read" in window.console._control.toPlainText()
    assert window.recent() == [quad8.resolve().as_posix()]


def rows(window, title):
    """The texts and numbers of a group of the model's tree."""
    tree = window.tree
    group = next(tree.topLevelItem(k) for k in range(tree.topLevelItemCount()) if tree.topLevelItem(k).text(0) == title)
    return [(group.child(k).text(0), group.child(k).text(1), group.child(k)) for k in range(group.childCount())]


def test_the_mesh_checked(window):
    """The mesh at a glance; its inverted elements selected by a click, as a line; the selection told; the attributes
    without material marked; the distance between two picks; an empty mesh."""
    window.run("mesh = mfem.Mesh.MakeCartesian2D(3, 3, mfem.Element.QUADRILATERAL, True, 3.0, 3.0)\n"
               "x = np.array(mesh.GetVertexArray())\n"
               "x[5] = (2.5, 2.5)\n"   # (the vertex (1, 1) moved past its neighbours: elements inverted)
               "mesh.SetVertices(mfem.Vector(x.T.ravel()))\n"
               "model = Model(mesh)")
    QtTest.QTest.qWait(50)
    texts = {text: number for text, number, _ in rows(window, "Mesh")}
    assert texts["elements"] == "9" and texts["  quadrilaterals"] == "9" and "x  0 to 3" in texts
    inverted = next(item for text, _, item in rows(window, "Mesh") if text == "inverted elements")
    n = inverted.text(1)
    window._clicked(inverted, 0)   # (the tree made again)
    QtTest.QTest.qWait(50)
    q = gui.summary(window.names["model"].mesh)["quality"]
    assert window.lines[-1] == "view.selection = model.select(indices=np.flatnonzero(quality(model.mesh) < 0))"
    assert window.view.selection.indices.tolist() == np.flatnonzero(q < 0).tolist() and int(n) > 0
    assert rows(window, "Selection")[0][:2] == ("elements", n)
    assert rows(window, "Attributes")[0][0] == "1  no material"

    window.view.fit("z")
    window.view._draw()
    w, h = window.view._renderer.logical_size
    window.pick(w / 2, h / 2)
    window.pick(w / 2, h / 2)
    assert "0 from the last pick" in window.statusBar().currentMessage()

    assert window.run("empty = mfem.Mesh(3, 0, 0, 0, 3)\nempty.FinalizeTopology()\nview.model = Model(empty)")
    QtTest.QTest.qWait(50)
    assert [text for text, _, _ in rows(window, "Mesh")] == ["elements", "boundary elements", "vertices"]


def test_coil_box(window):
    """The box of the coils writes its line; the line sets the box."""
    window.coils.click()
    QtTest.QTest.qWait(20)
    assert window.lines[-1] == "view.coils = True" and window.view.coils
    window.run("view.coils = False")
    QtTest.QTest.qWait(20)
    assert not window.coils.isChecked()


def test_what_is_applied_where(window):
    """Each attribute and boundary attribute tells the fields of the loads and conditions on it (through its sets)."""
    window.run("model = Model(mfem.Mesh.MakeCartesian2D(2, 2, mfem.Element.QUADRILATERAL, True, 1.0, 1.0))\n"
               "model.add_set('all', [1])\nmodel.add_set('bottom', [1], boundary=True)\n"
               "model.materials[1] = Material(Domain.STRANDED_CONDUCTOR, {'mur': np.eye(3)})\n"
               "system = LinearSystem(model, AV(dim=2))\n"
               "system.boundary_condition(Field.A, 'bottom', 0.0)\nsystem.body_load(Field.JS, 'all', 1.0)")
    QtTest.QTest.qWait(50)
    assert rows(window, "Attributes")[0][0] == "1  stranded conductor  JS"
    assert [text for text, _, _ in rows(window, "Boundary attributes")] == ["1  A", "2", "3", "4"]


def test_string_or_object_arguments():
    """A string argument is quoted; one that is a string or an object (Selection | str) takes the console's objects
    as they are, other text as a string."""
    import inspect

    from pytec3d.selection import Selection

    def f(on: Selection | str | None = None, name: str = "") -> None: ...
    on, name = inspect.signature(f).parameters.values()
    names = {"view": object(), "air": object()}
    assert forms.expression(on, "view.selection", names) == "view.selection"
    assert forms.expression(on, "coils", names) == '"coils"'
    assert forms.expression(name, "air", names) == '"air"'   # (a string only: a name of the console too)
