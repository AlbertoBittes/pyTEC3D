"""The version copies of the build files agree with VERSION (tools/set_version.py); the thread count of the Windows
package's hypre."""
import ctypes
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_version_copies():
    env = dict(os.environ)
    env.pop("GITHUB_REF", None)
    result = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "set_version.py"), "--check"],
                            capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(sys.platform != "win32", reason="Windows: hypre built with OpenMP")
def test_one_hypre_thread_per_rank():
    """hypre < 3.0 writes out of bounds with more threads than nonzero rows: one thread, whatever thread solves."""
    import mfem._par

    import pytec3d._mfem  # noqa: F401  (sets it)
    count = ctypes.CDLL(os.path.join(mfem._par.__path__[0], "libHYPRE.dll")).hypre_NumThreads
    assert count() == 1
    if os.environ["OMP_NUM_THREADS"] == "1":
        with ThreadPoolExecutor(1) as pool:
            assert pool.submit(count).result() == 1
