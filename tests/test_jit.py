"""Generated numba code compiled once per machine (pytec3d.jit)."""

import sys

import numpy as np
import pytest

from pytec3d import jit

pytest.importorskip("numba")

SOURCE = "{jit}\ndef _twice(x):\n    return 2.0 * x * {k}\n"


def test_load_writes_the_module_once(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTEC3D_CACHE_DIR", str(tmp_path))
    source = SOURCE.format(jit=jit.JIT, k=1.25)
    module = jit.load(source)
    assert module._twice(2.0) == 5.0
    files = list(tmp_path.glob("pytec3d_jit_*.py"))
    assert len(files) == 1 and files[0].read_text() == jit.HEADER + source
    assert jit.load(source) is module                          # once per process
    del sys.modules[module.__name__]
    again = jit.load(source)                                   # a later run: the same file, its numba cache
    assert again is not module and again.__file__ == module.__file__ and again._twice(np.float64(1.0)) == 2.5


def test_load_without_a_cache_directory(tmp_path, monkeypatch):
    blocked = tmp_path / "file"
    blocked.write_text("")                                     # a file where the directory should be
    monkeypatch.setenv("PYTEC3D_CACHE_DIR", str(blocked / "jit"))
    module = jit.load(SOURCE.format(jit=jit.JIT, k=3.0))       # compiled in memory
    assert module._twice(1.0) == 6.0 and not hasattr(module, "__file__")


def test_cache_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("PYTEC3D_CACHE_DIR", str(tmp_path))
    assert jit.cache_dir() == tmp_path
    monkeypatch.delenv("PYTEC3D_CACHE_DIR")
    assert jit.cache_dir().parts[-2:] == ("pytec3d", "jit")
