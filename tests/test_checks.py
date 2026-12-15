"""Mistakes told as errors, not MFEM's aborts nor wrong results: the model's files, the system's settings, the
materials, the loads, the steps, the circuit's network; and the cases that work (adaptivity in 2D, a set to nothing)."""

import gzip

import numpy as np
import pytest

from pytec3d import AV, Domain, Field, LinearSystem, Material, Model
from pytec3d._mfem import MPI, mfem
from pytec3d.circuit import Circuit
from pytec3d.errors import ModelError, SolveError

COMM = MPI.COMM_WORLD


def square(n=4, kind=mfem.Element.QUADRILATERAL):
    model = Model(mfem.Mesh.MakeCartesian2D(n, n, kind, True, 1.0, 1.0))
    model.add_set("all", [1])
    model.add_set("edges", [1, 2, 3, 4], boundary=True)
    model.materials[1] = Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)})
    return model


def system(model=None, **kwargs):
    s = LinearSystem(model or square(), AV(dim=2), **kwargs)
    s.boundary_condition(Field.A, "edges", 0.0)
    return s


def shared(tmp_path):
    """A folder of rank 0's, the same on every rank."""
    return type(tmp_path)(COMM.bcast(str(tmp_path), root=0))


def test_files(tmp_path):
    """A file MFEM does not read, a Gmsh version it does not, VTK cells it does not (legacy, XML), a gzipped mesh; a
    folder made, one that cannot be."""
    folder = shared(tmp_path)
    if COMM.rank == 0:
        (folder / "notes.txt").write_text("hello\n")
        (folder / "old.msh").write_text("$MeshFormat\n3.0 0 8\n$EndMeshFormat\n")
    COMM.Barrier()
    with pytest.raises(ModelError, match="not a mesh MFEM reads"):
        Model.read(folder / "notes.txt")
    with pytest.raises(ModelError, match="Gmsh version"):
        Model.read(folder / "old.msh")
    points = "0 0 0 1 0 0 1 1 0 0 1 0 0.5 0 0 1 0.5 0 0.5 1 0 0 0.5 0 0.5 0.5 0"   # (a quad8, a quad9: a centre)
    legacy = "# vtk DataFile Version 4.2\nq\nASCII\nDATASET UNSTRUCTURED_GRID\nPOINTS 9 double\n{}\nCELLS 1 {}\n{}\n" \
             "CELL_TYPES 1\n{}\n"
    xml = ('<VTKFile type="UnstructuredGrid"><UnstructuredGrid><Piece NumberOfPoints="9" NumberOfCells="1"><Points>'
           '<DataArray type="Float64" NumberOfComponents="3" format="ascii">{}</DataArray></Points><Cells>'
           '<DataArray type="Int64" Name="connectivity" format="ascii">0 1 2 3 4 5 6 7</DataArray>'
           '<DataArray type="Int64" Name="offsets" format="ascii">8</DataArray>'
           '<DataArray type="UInt8" Name="types" format="ascii">23</DataArray></Cells></Piece></UnstructuredGrid>'
           '</VTKFile>\n')
    if COMM.rank == 0:
        (folder / "quad8.vtk").write_text(legacy.format(points, 9, "8 0 1 2 3 4 5 6 7", 23))
        (folder / "quad9.vtk").write_text(legacy.format(points, 10, "9 0 1 2 3 4 5 6 7 8", 28))
        (folder / "quad8.vtu").write_text(xml.format(points))
    COMM.Barrier()
    for name in ("quad8.vtk", "quad8.vtu"):   # (MFEM's reader aborts on the serendipity cells)
        with pytest.raises(ModelError, match="VTK cell types \\[23\\] MFEM does not read"):
            Model.read(folder / name)
    assert Model.read(folder / "quad9.vtk").mesh.GetNE() == 1
    model = square()
    written = model.write(folder / "new" / "deeper" / "square")
    assert written.is_file()
    if COMM.rank == 0:
        with gzip.open(folder / "square.mesh.gz", "wb") as f:
            f.write(written.read_bytes())
    COMM.Barrier()
    assert Model.read(folder / "square.mesh.gz").mesh.GetNE() == 16
    if COMM.rank == 0:
        (folder / "file").write_text("")
    COMM.Barrier()
    with pytest.raises(ModelError, match="Model.write"):
        model.write(folder / "file" / "square.mesh")   # (a file where the folder would be)
    s = system(model)
    s.step(1.0, static=True)
    with pytest.raises(ModelError, match="write: "):
        s.write("out", str(folder / "file"))   # (MFEM only warns)


def test_settings():
    """The settings MFEM would abort on."""
    cube = Model(mfem.Mesh.MakeCartesian3D(2, 2, 2, mfem.Element.HEXAHEDRON, 1.0, 1.0, 1.0))
    with pytest.raises(ModelError, match=r"AV\(dim=2\) on a 3D mesh"):
        LinearSystem(cube, AV(dim=2))
    with pytest.raises(ModelError, match=r"AV\(dim=3\) on a 2D mesh"):
        LinearSystem(square(), AV(dim=3))
    for order in (0, -1, 1.5):
        with pytest.raises(ModelError, match="order is an integer >= 1"):
            LinearSystem(square(), AV(dim=2, order=order))
    for lz in (0.0, -1.0, np.inf):
        with pytest.raises(ModelError, match="lz"):
            LinearSystem(square(), AV(dim=2), lz=lz)
    with pytest.raises(ModelError, match="threads"):
        LinearSystem(square(), AV(dim=2), threads=0)
    with pytest.raises(ModelError, match="nearest is a point of 2 coordinates"):
        len(square().select(nearest=(0.0, 0.0, 0.0)))


def test_materials():
    """A missing material, a property of a wrong shape, singular or not finite: named."""
    model = square()
    del model.materials[1]
    with pytest.raises(ModelError, match="attribute 1 has no material"):
        LinearSystem(model, AV(dim=2))
    for mur, message in ((1.0, r"MATERIAL 1: the coefficient 'nu'.*mur \(\)"), (np.zeros((3, 3)), "Singular"),
                         (np.eye(3) * np.nan, "mur is not finite")):
        model.materials[1] = Material(Domain.NON_CONDUCTING, {"mur": mur})
        with pytest.raises(ModelError, match=message):
            LinearSystem(model, AV(dim=2))


def test_loads():
    """A field the method does not take, a set of the other kind, a selection where a set is, a selection of
    another model, an attribute set with absent attributes, a function with other arguments or that cannot be
    compiled, values not finite."""
    model = square()
    model.add_set("absent", [1, 99])
    s = LinearSystem(model, AV(dim=2))
    with pytest.raises(ModelError, match="boundary_condition: B is not one of its fields"):
        s.boundary_condition(Field.B, "edges", 0.0)
    with pytest.raises(ModelError, match="body_load: A is not one of its fields"):
        s.body_load(Field.A, "all", 1.0)
    with pytest.raises(ModelError, match="boundary_flux: JS"):
        s.boundary_flux(Field.JS, "edges", 1.0)
    with pytest.raises(ModelError, match="no boundary attribute set 'all'"):
        s.boundary_condition(Field.A, "all", 0.0)
    with pytest.raises(ModelError, match="not a Selection; a selection: vertex_constraint"):
        s.boundary_condition(Field.A, model.select(kind="boundary"), 0.0)
    with pytest.raises(ModelError, match="another model"):
        s.vertex_constraint(Field.A, square().select(nearest=(0.0, 0.0)), 0.0)
    with pytest.raises(ModelError, match=r"has attributes not in the mesh: \[99\]"):
        s.body_load(Field.JS, "absent", 1.0)
    with pytest.raises(ValueError, match="f\\(x\\) or f\\(x, t\\)"):
        s.boundary_condition(Field.A, "edges", lambda: 1.0)
    with pytest.raises(ValueError, match="could not be compiled"):
        s.boundary_condition(Field.A, "edges", lambda x: "zero")
    s.boundary_condition(Field.A, "edges", lambda x: np.nan)
    with pytest.raises(SolveError, match="right-hand side is not finite"):
        s.step(1.0, static=True)
    assert len(s.body_loads) == 0   # (the failed load left nothing)


def test_steps():
    """A time or a frequency not finite, a negative frequency; a step after one that failed."""
    s = system()
    s.body_load(Field.JS, "all", 1.0)
    for to in (np.nan, np.inf):
        with pytest.raises(ValueError, match="finite"):
            s.step(to, static=True)
    for frequency in (-50.0, np.nan):
        with pytest.raises(ValueError, match="frequency >= 0"):
            s.harmonic(frequency)
    s.step(1.0, static=True)
    s.harmonic(0.0)   # (the static state)
    assert np.isfinite(np.asarray(s.solution[Field.A].GetDataArray())).all()


def test_adaptivity_in_2d():
    """The smoothing of a 2D output (three components on a 2D mesh); nothing marked: nothing done; a quadrilateral
    mesh that cannot refine: told."""
    s = system(square(4, mfem.Element.TRIANGLE))
    s.body_load(Field.JS, "all", lambda x: x[0])
    s.step(1.0, static=True)
    n = s.model.comm.allreduce(s.model.mesh.GetNE())
    error = s.adapt(fraction=2.0)   # (nothing above twice the largest)
    assert error > 0.0 and s.model.comm.allreduce(s.model.mesh.GetNE()) == n
    s.adapt(fraction=0.5)
    assert s.model.comm.allreduce(s.model.mesh.GetNE()) > n
    s.step(2.0, static=True)
    with pytest.raises(ModelError, match="adapt: V is not an output field"):
        s.adapt(field=Field.V)
    q = system()
    q.body_load(Field.JS, "all", lambda x: x[0])
    q.step(1.0, static=True)
    with pytest.raises(ModelError, match="refine"):
        q.adapt()


def network(*branches):
    c = Circuit()
    for method, *args in branches:
        getattr(c, method)(*args)
    return c


@pytest.mark.parametrize(("branches", "static", "message"), [
    ((("voltage_source", (1, 0), 1.0), ("resistor", (2, 3), 1.0)), True, r"node\(s\) \[2, 3\] not connected"),
    ((("voltage_source", (1, 0), 1.0), ("voltage_source", (1, 0), 2.0)), False, "loop of voltage sources"),
    ((("voltage_source", (1, 0), 1.0), ("inductor", (1, 0), 1e-3)), True, "inductors"),
    ((("current_source", (1, 0), 1.0),), False, r"node\(s\) \[1\] reached only through current sources"),
    ((("current_source", (1, 2), 1.0), ("current_source", (2, 0), 2.0), ("resistor", (1, 0), 1.0)), False,
     r"\[2\] reached only"),
    ((("voltage_source", (1, 0), 1.0), ("capacitor", (1, 2), 1e-6), ("resistor", (2, 3), 1.0),
      ("capacitor", (3, 0), 1e-6)), True, "capacitors"),
])
def test_networks_without_a_solution(branches, static, message):
    """The networks whose matrix is singular: told before the solve (a static step: inductors short, capacitors
    open)."""
    s = system(circuit=network(*branches))
    with pytest.raises(ModelError, match=message):
        s.step(1.0, static=static)


def test_networks_that_work():
    """An inductor across a source, capacitors in series: fine in a transient step."""
    s = system(circuit=network(("voltage_source", (1, 0), 1.0), ("resistor", (1, 2), 1.0), ("inductor", (2, 0), 1.0)))
    s.step(1e-3)
    assert s.circuit.values(s)["currents"]["L2"] == pytest.approx(1e-3 / (1.0 + 1e-3), rel=1e-6)   # (backward Euler)
    with pytest.raises(ModelError, match="integers"):
        Circuit().resistor((1.5, 0), 1.0)
    with pytest.raises(ModelError, match="two nodes"):
        Circuit().resistor((1, 0, 2), 1.0)


def test_properties_and_laws():
    """Properties of other shapes than documented, a coefficient of other shapes on two materials, a property function
    failing or of another shape; curves that would give wrong values (a NonlinearSystem)."""
    from pytec3d import Curve, NonlinearLaw, NonlinearSystem
    model = square()
    model.materials[1] = Material(Domain.NON_CONDUCTING, {"mur": np.eye(2)})
    with pytest.raises(ModelError, match=r"a 3 x 3 tensor.*\(2, 2\)"):
        LinearSystem(model, AV(dim=2))
    model.materials[1] = Material(Domain.NON_CONDUCTING, {"mur": lambda x: 1 / 0})
    with pytest.raises(ModelError, match="the function of 'mur': ZeroDivisionError"):
        LinearSystem(model, AV(dim=2))
    model.materials[1] = Material(Domain.NON_CONDUCTING, {"mur": lambda x: np.ones((len(x), 2))})
    with pytest.raises(ModelError, match=r"gives \(n,\), \(n, 3\) or \(n, 3, 3\)"):
        LinearSystem(model, AV(dim=2))
    b, h = np.array([0.0, 1.0, 2.0]), np.array([0.0, 100.0, 5000.0])
    for curve, message in ((Curve(axes=(b[::-1],), values=h), "strictly increasing"),
                           (Curve(axes=(b[:1],), values=h[:1]), "2 points or more"),
                           (Curve(axes=(b,), values=h[:2]), "axes' lengths"), (Curve(), "a function or points")):
        model.materials[1] = Material(Domain.SOFT_MAGNETIC, {"mur": np.eye(3)}, [NonlinearLaw("nu", [Field.B], curve)])
        with pytest.raises(ModelError, match=message):
            NonlinearSystem(model, AV(dim=2))


def test_shapes_by_material():
    """A coefficient's values of one shape over the materials."""
    model = square()
    model.set_attribute(model.select(where=lambda p: p[:, 0] < 0.5), 2)
    model.materials[2] = Material(Domain.NON_CONDUCTING, {"mur": 2.0})
    with pytest.raises(ModelError, match="mur"):
        LinearSystem(model, AV(dim=2))


@pytest.mark.skipif(COMM.size > 1, reason="periodicity: the serial model")
def test_a_periodicity_mfem_cannot_make():
    """A rotation identifying the two sides of a corner element: refused (MFEM would abort)."""
    from pytec3d import PeriodicBoundary
    model = square()
    bottom = model.select(where=lambda p: p[:, 1] < 1e-9, kind="vertices")
    with pytest.raises(ModelError, match="touch both sides"):
        model.make_periodic(PeriodicBoundary("rotation", (0.0, 0.0, 1.0), np.pi / 2), bottom)


def test_integrate_on_a_set():
    """integrate on an attribute set's name, as on its selection; a field that is not an output: told."""
    s = system()
    s.body_load(Field.JS, "all", 1.0)
    s.step(1.0, static=True)
    assert s.integrate(Field.B, "all") == pytest.approx(s.integrate(Field.B, s.model.select(attribute="all")))
    with pytest.raises(ModelError, match="integrate: A is not an output field"):
        s.integrate(Field.A)


@pytest.mark.parametrize("change", ["refine", "attribute", "domain", "removed"])
def test_a_model_changed_after_its_system(change):
    """The mesh refined, an attribute set, a material's domain changed or a material removed after the system was made:
    told at its next call (MFEM would abort or the coefficients be the old ones); a property changed: taken."""
    s = system()
    s.body_load(Field.JS, "all", 1.0)
    model = s.model
    model.materials[1].properties["mur"] = 2 * np.eye(3)
    s.step(1.0, static=True)
    if change == "refine":
        model.refine()
    elif change == "attribute":
        model.set_attribute(model.select(where=lambda p: p[:, 0] < 0.5), 2)
    elif change == "domain":
        model.materials[1].domain = Domain.SOFT_MAGNETIC
    else:
        del model.materials[1]
    with pytest.raises(ModelError, match="the model changed after the system was made"):
        s.step(2.0, static=True)


def test_circuit_mistakes():
    """A source that is not a number (named, with the time), a circuit's values read from another system, a branch
    added after the system was made, a coil of no winding direction; a g(t) not finite at 0 only: taken."""
    from pytec3d import StrandedCoil
    with pytest.raises(ModelError, match="the source 'U0': ValueError"):
        Circuit().voltage_source((1, 0), "a")
    with pytest.raises(ModelError, match="the source 'U0' at t = 0: ZeroDivisionError"):
        Circuit().voltage_source((1, 0), lambda t: 1 / t)
    model = square()
    model.set_attribute(model.select(where=lambda p: p[:, 0] < 0.5), 2)
    coil = {"mur": np.eye(3), "turns": 10.0, "symmetry": 1.0, "T": [0.0, 0.0, 1.0], "cross_section": 0.5,
            "resistance": 2.0}
    model.materials[2] = StrandedCoil(properties=coil)
    circuit = Circuit().voltage_source((1, 0), lambda t: np.sin(t) / t if t else np.nan).coil(2, (1, 0))
    s = system(model, circuit=circuit)
    s.step(1.0, static=True)
    assert circuit.values(s)["currents"]["coil_2"] == pytest.approx(np.sin(1.0) / 2.0)
    circuit.set_source("U0", lambda t: np.nan)
    with pytest.raises(ModelError, match="the source 'U0' is not finite"):
        s.step(2.0, static=True)
    with pytest.raises(ModelError, match="another circuit"):
        circuit.values(system())
    circuit.set_source("U0", 1.0)
    circuit.resistor((1, 0), 1.0)
    with pytest.raises(ModelError, match="the model changed after the system was made"):
        s.step(2.0, static=True)
    model.materials[2] = StrandedCoil(properties={**coil, "T": [0.0, 0.0, 0.0]})
    with pytest.raises(ModelError, match="T .its winding direction. is zero"):
        system(model, circuit=Circuit().voltage_source((1, 0), 1.0).coil(2, (1, 0)))


def test_inverted_elements():
    """A mesh of inverted elements (mirrored; MFEM integrates |det J| without a word): refused by the system."""
    model = square()
    model.mesh.Transform(mfem.jit.vector(shape=(2,))(lambda p: np.array([-p[0], p[1]])))
    with pytest.raises(ModelError, match="16 inverted element"):
        system(model)
