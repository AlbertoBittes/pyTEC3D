"""Results written by pytec3d._output: DOF fields in their spaces, output fields L2-projected, data collections."""

from pathlib import Path

import numpy as np
import pytest
from fem_models import cartesian_model, h1_vector_potential, project

from pytec3d._mfem import MPI
from pytec3d._output import Writer
from pytec3d.formulations import AV
from pytec3d.system import LinearSystem

pytest.importorskip("numba")

MU0 = 4e-7 * np.pi
MUR = np.diag([1.0, 2.0, 4.0])
DATA = {"materials": {"1": {"mur": MUR.tolist()}, "2": {"mur": MUR.tolist(), "rho": 1e-7}}}


def _components(gf, n):
    return np.asarray(gf.GetDataArray()).reshape(n, -1)


def test_vector_potential_and_constant_flux_density(tmp_path):
    model = cartesian_model(3, h1_vector_potential(), data=DATA)
    system = LinearSystem.of(model)
    system.x.GetDataArray()[:] = project(system.forms, {"A": lambda p: np.array([-p[1], p[0], 0.0]) / 2}) \
        .GetDataArray()
    writer = Writer(system, "w", tmp_path, fields=("B", "H"))
    writer.update()
    a = _components(writer.gridfunctions["A"], 3)
    for k, c in enumerate("xyz"):
        assert np.allclose(a[k], system.gridfunction(f"A_{c}").GetDataArray())
    assert np.allclose(_components(writer.gridfunctions["B"], 3).T, [0.0, 0.0, 1.0])
    assert np.allclose(_components(writer.gridfunctions["H"], 3).T, [0.0, 0.0, 1.0 / (MU0 * MUR[2, 2])])


def test_planar_component_and_electric_field_from_rates(tmp_path):
    """A_z = x in 2D: B = (0, -1, 0); its rate dA_z/dt = x: E = (0, 0, -x) in the conductor (x < 0.5), zero in the air
    (L2 of order 1 holds both, region by region)."""
    model = cartesian_model(2, AV(dim=2), data=DATA)
    system = LinearSystem.of(model)
    field = project(system.forms, {"A": lambda p: np.array([0.0, 0.0, p[0]])}).GetDataArray()
    system.x.GetDataArray()[:] = field
    system.v.GetDataArray()[:] = field
    writer = Writer(system, "w", tmp_path)
    assert "A_z" in writer.gridfunctions and {"B", "E", "H", "Jt"} <= set(writer.gridfunctions)
    writer.update()
    assert np.allclose(_components(writer.gridfunctions["B"], 3).T, [0.0, -1.0, 0.0])
    # E at the L2 nodes: the projection of (0, 0, -x) inside the conductor, zero elsewhere
    E = _components(writer.gridfunctions["E"], 3)
    l2 = writer.l2
    nodes = np.zeros((l2.GetVSize(), 2))
    for e in range(l2.GetNE()):
        T = l2.GetParMesh().GetElementTransformation(e)
        ir = l2.GetFE(e).GetNodes()
        dofs = np.asarray(l2.GetElementDofs(e))
        for k in range(ir.GetNPoints()):
            ip = ir.IntPoint(k)
            T.SetIntPoint(ip)
            nodes[dofs[k]] = T.Transform(ip)
    conductor = nodes[:, 0] < 0.5
    assert np.allclose(E[2][conductor], -nodes[conductor, 0]) and np.allclose(E[:, ~conductor], 0.0)
    assert np.allclose(E[:2], 0.0)


@pytest.mark.parametrize("fmt", ["paraview", "visit"])
def test_files(tmp_path, fmt):
    directory = Path(MPI.COMM_WORLD.bcast(str(tmp_path), root=0))
    model = cartesian_model(2, AV(dim=2), data=DATA)
    system = LinearSystem.of(model)
    writer = Writer(system, "res", directory, format=fmt, fields=("B",))
    writer.write()
    system.time = 0.5
    writer.write()
    MPI.COMM_WORLD.Barrier()
    assert writer.cycle == 1
    if MPI.COMM_WORLD.rank == 0:
        assert (directory / ("res/res.pvd" if fmt == "paraview" else "res_000001.mfem_root")).exists()


@pytest.mark.parametrize("precision", ["single", "double"])
def test_paraview_precision_and_compression(tmp_path, precision):
    """32- or 64-bit binary data, zlib compressed (level 1 by default, 0 none); an unknown precision is refused."""
    directory = Path(MPI.COMM_WORLD.bcast(str(tmp_path), root=0))
    model = cartesian_model(2, AV(dim=2), data=DATA, n=8)
    system = LinearSystem.of(model)
    sizes = {}
    for level in (0, 1):
        writer = Writer(system, f"res{level}", directory, fields=("B",), precision=precision, compression=level)
        writer.write()
        MPI.COMM_WORLD.Barrier()
        sizes[level] = sum(f.stat().st_size for f in (directory / f"res{level}").rglob("*.vtu"))
        if MPI.COMM_WORLD.rank == 0:
            text = next((directory / f"res{level}").rglob("*.vtu")).read_bytes()
            assert (b"Float32" if precision == "single" else b"Float64") in text
            assert (b"vtkZLibDataCompressor" in text) == bool(level)
    assert sizes[1] < sizes[0]
    with pytest.raises(ValueError, match="precision"):
        Writer(system, "bad", directory, precision="half")
