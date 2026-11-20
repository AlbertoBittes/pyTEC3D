"""Periodic meshes (pytec3d.fem.periodic): vertex maps of translations and rotations, MakePeriodic."""

import numpy as np
import pytest

pytest.importorskip("mfem.par")
from pytec3d.fem import periodic  # noqa: E402
from pytec3d.fem._mfem import mfem  # noqa: E402
from pytec3d.fem.model import ModelError  # noqa: E402


def _square(n=2, size=1.0):
    return mfem.Mesh.MakeCartesian2D(n, n, mfem.Element.QUADRILATERAL, True, size, size)


def test_transforms():
    assert np.allclose(periodic.translation([0.0, 2.0])(np.array([[1.0, 1.0]])), [[1.0, 3.0]])
    r = periodic.rotation([0, 0, 1], np.pi / 2, center=[1.0, 0.0, 0.0])
    assert np.allclose(r(np.array([[2.0, 0.0]])), [[1.0, 1.0]])


def test_translation_map_and_periodic_mesh():
    mesh = _square(n=3)       # at least three elements across the period
    v2v = periodic.vertex_map(mesh, [1], [3], periodic.translation([0.0, 1.0]))   # y = 0 (master) -> y = 1
    x = periodic.vertices(mesh)
    slaves = np.nonzero(np.asarray(v2v) != np.arange(mesh.GetNV()))[0]
    assert len(slaves) == 4
    assert np.allclose(x[slaves], x[np.asarray(v2v)[slaves]] + [0.0, 1.0])
    pmesh = periodic.make_periodic(mesh, v2v)
    assert pmesh.GetNV() == 12 and pmesh.GetNE() == 9
    fes = mfem.FiniteElementSpace(pmesh, mfem.H1_FECollection(2, 2))
    assert fes.GetNDofs() == 7 * 6


def test_rotation_map():
    mesh = _square(size=2.0)
    rot = periodic.rotation([0, 0, 1], np.pi, center=[1.0, 1.0, 0.0])     # y = 0 (master) -> y = 2, reversed
    v2v = np.asarray(periodic.vertex_map(mesh, [1], [3], rot))
    x = periodic.vertices(mesh)
    slaves = np.nonzero(v2v != np.arange(len(v2v)))[0]
    assert len(slaves) == 3
    assert np.allclose(rot(x[v2v[slaves]]), x[slaves])


def test_unmatched_cut():
    mesh = _square()
    with pytest.raises(ModelError, match="no master image"):
        periodic.vertex_map(mesh, [1], [3], periodic.translation([0.0, 0.7]))
