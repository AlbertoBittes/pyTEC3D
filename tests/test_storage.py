"""The model files (pytec3d._storage): one MFEM VisIt data collection, the model data in its root file."""

import json

import numpy as np
import pytest

pytest.importorskip("mfem.par")
from pytec3d._mfem import mfem  # noqa: E402
from pytec3d._storage import ModelFiles  # noqa: E402


def _mesh():
    return mfem.Mesh.MakeCartesian2D(2, 2, mfem.Element.QUADRILATERAL, True, 1.0, 1.0)


def test_round_trip(tmp_path):
    mesh = _mesh()
    fec = mfem.L2_FECollection(0, 2)
    fes = mfem.FiniteElementSpace(mesh, fec, 3, mfem.Ordering.byVDIM)
    gf = mfem.GridFunction(fes)
    gf.GetDataArray()[:] = np.arange(12) / 7.0                 # 17 digits: exact
    data = {"materials": {"1": {"mur": 2.0, "domain": "NON_CONDUCTING"}}}
    root = ModelFiles.write(tmp_path / "m", mesh, data, {"Js": gf})
    assert root == ModelFiles.root_path(tmp_path / "m") and root.name == "m_000000.mfem_root"
    content = json.loads(root.read_text())
    assert "dsets" in content and content[ModelFiles.KEY] == {"data": data, "fields": {"Js": {"array": "elem"}}}
    stored = ModelFiles.read(root)                                 # the stem or the root file
    assert stored.data == data and stored.mesh.GetNE() == 4
    (key, read), = stored.arrays.items()
    assert key == "Js" and read.FESpace().GetVDim() == 3
    assert np.array_equal(np.asarray(read.GetDataArray()), np.arange(12) / 7.0)


def test_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        ModelFiles.read(tmp_path / "none")
    mesh = _mesh()
    fec = mfem.L2_FECollection(0, 2)
    fes = mfem.FiniteElementSpace(mesh, fec)   # (kept alive: PyMFEM does not keep a grid function's space)
    gf = mfem.GridFunction(fes)
    root = ModelFiles.write(tmp_path / "m", mesh, {}, {"a": gf})
    content = json.loads(root.read_text())     # old model files: a field that is not an element array is refused
    content[ModelFiles.KEY]["fields"]["a"] = {"bc": "A", "part": "values"}
    root.write_text(json.dumps(content))
    with pytest.raises(OSError, match="not an element array"):
        ModelFiles.read(root)
