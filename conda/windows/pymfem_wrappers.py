"""Generates the SWIG wrappers of PyMFEM's parallel package (mfem._par) in its source tree, as PyMFEM's own build does
(_build_system/build_pymfem.py: generate_wrapper, record_mfem_sha), for conda/build_windows.sh: PyMFEM's build system
refuses Windows. The modules are those of pymfem_modules.py; the wrappers are then compiled by conda/windows/pymfem.

    python pymfem_wrappers.py --pymfem <PyMFEM source> --mfem-source <MFEM source> --mfem-prefix <installed MFEM>
                              [--mfem-sha <commit>] --swig <swig> -I<include dir> ...

The include directories (-I) are those of the third-party headers the interface files reach (hypre, METIS, MPI).
Steps, as PyMFEM's: the list of MFEM's headers (mfem/common/existing_mfem_headers.i); the serial lininteg / bilininteg
proxies, read by the generators of the integrator extensions (mfem/common/generate_*_ext.py); the parallel wrappers.
"""
import argparse
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from pymfem_modules import modules  # noqa: E402

SWIG_FLAGS = ["-Wall", "-c++", "-python", "-std=c++17", "-fastproxy", "-olddefs", "-keyword"]


def existing_headers(mfem_source: Path, out: Path) -> None:
    """``#define FILE_EXISTS_<DIR>_<NAME>`` for every header of MFEM (update_header_exists)."""
    names = []
    for path in sorted(mfem_source.rglob("*.hpp")):
        parts = [*path.relative_to(mfem_source).parent.parts, path.stem]
        name = "FILE_EXISTS_" + "_".join(x.upper() for x in re.split("_|-", "_".join(parts)))
        if name not in names:
            names.append(name)
    out.write_text("".join(f"#define {x}\n" for x in names))


def run(command: list[str], cwd: Path) -> None:
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        sys.exit(f"failed in {cwd}: {' '.join(command)}\n{result.stdout}\n{result.stderr}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pymfem", type=Path, required=True)
    parser.add_argument("--mfem-source", type=Path, required=True)
    parser.add_argument("--mfem-prefix", type=Path, required=True)
    parser.add_argument("--mfem-sha", default="")
    parser.add_argument("--swig", required=True)
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("-I", dest="includes", action="append", default=[])
    args = parser.parse_args()

    # (absolute: SWIG runs in the directories of the interface files)
    root, source, prefix = args.pymfem.resolve(), args.mfem_source.resolve(), args.mfem_prefix.resolve()
    common = root / "mfem" / "common"
    mfem_flags = [f"-I{prefix / 'include'}", f"-I{prefix / 'include' / 'mfem'}", f"-I{source}"]

    existing_headers(source, common / "existing_mfem_headers.i")

    # the serial proxies of the integrators, read by the generators of their extensions (lininteg_ext.i, ...)
    for name in ("lininteg.i", "bilininteg.i"):
        run([args.swig, *SWIG_FLAGS, *mfem_flags, name], root / "mfem" / "_ser")
    for script in ("generate_lininteg_ext.py", "generate_bilininteg_ext.py"):
        run([sys.executable, script], common)

    import mpi4py
    par_flags = [*mfem_flags, *(f"-I{Path(x).resolve()}" for x in args.includes), f"-I{mpi4py.get_include()}"]
    names = modules(root)
    par = root / "mfem" / "_par"
    missing = [x for x in names if not (par / f"{x}.i").is_file()]
    if missing:
        sys.exit(f"no interface file for {missing} in {par}")
    print(f"SWIG: {len(names)} modules of mfem._par ({args.jobs} jobs)", flush=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(lambda x: run([args.swig, *SWIG_FLAGS, *par_flags, f"{x}.i"], par), names))

    # (record_mfem_sha: the commit of the MFEM release, which a source tarball does not carry)
    (root / "mfem" / "__sha__.py").write_text(f'mfem = "{args.mfem_sha}"\n' if args.mfem_sha else "mfem = None\n")


if __name__ == "__main__":
    main()
