#!/usr/bin/env bash
# Builds the parallel MFEM and PyMFEM pyTEC3D runs on: GSLIB, MFEM (MPI, hypre, METIS, MUMPS, GSLIB, OpenMP, zlib, shared
# libraries) and PyMFEM (parallel only) against it, with the MPI, compilers and libraries of a conda environment.
#
#   conda create -n pytec3d -c conda-forge python=3.12 compilers cmake make openmpi mpi4py hypre metis \
#       mumps-mpi scalapack libblas liblapack zlib numpy numba scipy pytest
#   conda activate pytec3d
#   tools/build_mfem.sh [--prefix DIR] [--jobs N] [--force]
#
# Installs into DIR (default: .deps of the repository): gslib/, mfem-<version>/ and, for Python, PyMFEM into the active
# environment (pip; --target DIR/pymfem-site with --site). Each stage is skipped when its result exists (--force: all
# rebuilt). The release packages build the same stages.
#
# Pitfalls (seen on the development machines):
# * Intel oneAPI on PATH / LD_LIBRARY_PATH: CMake picks its mpif90 for MUMPS's Fortran MPI, libmfem then links Intel's
#   libmpi next to Open MPI (MUMPS fails, INFO(1) = -3, or segfaults): oneAPI is removed from the environment here and
#   the MPI compilers are the conda ones; the check at the end looks for an Intel libmpi in libmfem.
# * GSLIB is built with MPI and -fPIC (MFEM links it into its shared library).
# * PyMFEM: parallel only (-C no-serial=Yes): importing mfem.ser fails and then blocks mfem.par in that process.
set -euo pipefail

MFEM_VERSION=4.10
GSLIB_VERSION=1.0.9
PYMFEM_VERSION=v_4.10.0.1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PREFIX="$ROOT/.deps"
JOBS="$(nproc)"
FORCE=0
SITE=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --prefix) PREFIX="$(realpath -m "$2")"; shift 2 ;;
        --jobs) JOBS="$2"; shift 2 ;;
        --force) FORCE=1; shift ;;
        --site) SITE=1; shift ;;
        -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done

ENV="${CONDA_PREFIX:?activate the conda environment of the build (its MPI and libraries)}"
SRC="$PREFIX/src"
GSLIB_DIR="$PREFIX/gslib"
MFEM_DIR="$PREFIX/mfem-$MFEM_VERSION"
mkdir -p "$SRC"

# the conda toolchain only (no Intel oneAPI MPI)
strip_paths() { tr ':' '\n' <<<"${1:-}" | grep -viE 'intel|oneapi' | paste -sd: -; }
export PATH="$ENV/bin:$(strip_paths "$PATH")"
export LD_LIBRARY_PATH="$(strip_paths "${LD_LIBRARY_PATH:-}")"
export CC="$ENV/bin/mpicc" CXX="$ENV/bin/mpicxx" FC="$ENV/bin/mpifort"
for tool in "$CC" "$CXX" "$FC" cmake make; do
    command -v "$tool" >/dev/null || { echo "missing $tool (see the conda environment above)" >&2; exit 1; }
done

fetch() {   # fetch URL FILE: download once
    [[ -f "$2" ]] || curl -L --fail -o "$2" "$1"
}

# ---- 1. GSLIB ---------------------------------------------------------------------------------------------------------
if [[ $FORCE == 1 || ! -f "$GSLIB_DIR/lib/libgs.a" ]]; then
    echo "== GSLIB $GSLIB_VERSION -> $GSLIB_DIR"
    fetch "https://github.com/Nek5000/gslib/archive/refs/tags/v$GSLIB_VERSION.tar.gz" "$SRC/gslib-$GSLIB_VERSION.tar.gz"
    rm -rf "$SRC/gslib-$GSLIB_VERSION"
    tar -xzf "$SRC/gslib-$GSLIB_VERSION.tar.gz" -C "$SRC"
    make -C "$SRC/gslib-$GSLIB_VERSION" CC="$CC" MPI=1 CFLAGS="-O2 -fPIC" DESTDIR="$GSLIB_DIR" -j"$JOBS"
    make -C "$SRC/gslib-$GSLIB_VERSION" CC="$CC" MPI=1 CFLAGS="-O2 -fPIC" DESTDIR="$GSLIB_DIR" install
    cp "$GSLIB_DIR"/include/gslib/*.h "$GSLIB_DIR/include/"   # MFEM looks for <GSLIB_DIR>/include/gslib.h
fi

# ---- 2. MFEM ----------------------------------------------------------------------------------------------------------
if [[ $FORCE == 1 || ! -f "$MFEM_DIR/lib/libmfem.so" ]]; then
    echo "== MFEM $MFEM_VERSION -> $MFEM_DIR"
    fetch "https://github.com/mfem/mfem/archive/refs/tags/v$MFEM_VERSION.tar.gz" "$SRC/mfem-$MFEM_VERSION.tar.gz"
    [[ -d "$SRC/mfem-$MFEM_VERSION" ]] || tar -xzf "$SRC/mfem-$MFEM_VERSION.tar.gz" -C "$SRC"
    scalapack="$(ls -d "$ENV"/lib/cmake/scalapack-* 2>/dev/null | head -1 || true)"
    cmake -S "$SRC/mfem-$MFEM_VERSION" -B "$SRC/mfem-$MFEM_VERSION/build" \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$MFEM_DIR" -DBUILD_SHARED_LIBS=ON \
        -DMFEM_USE_MPI=ON -DMFEM_USE_METIS=ON -DMFEM_USE_MUMPS=ON -DMFEM_USE_GSLIB=ON -DMFEM_USE_OPENMP=ON -DMFEM_USE_ZLIB=ON \
        -DMFEM_ENABLE_TESTING=OFF -DMFEM_ENABLE_EXAMPLES=OFF -DMFEM_ENABLE_MINIAPPS=OFF \
        -DMPI_C_COMPILER="$CC" -DMPI_CXX_COMPILER="$CXX" -DMPI_Fortran_COMPILER="$FC" \
        -DZLIB_ROOT="$ENV" -DZLIB_LIBRARY="$ENV/lib/libz.so" -DZLIB_INCLUDE_DIR="$ENV/include" \
        -DHYPRE_DIR="$ENV" -DMETIS_DIR="$ENV" -DMUMPS_DIR="$ENV" -DGSLIB_DIR="$GSLIB_DIR" \
        ${scalapack:+-DScaLAPACK_DIR="$scalapack"} \
        -DBLAS_LIBRARIES="$ENV/lib/libblas.so" -DLAPACK_LIBRARIES="$ENV/lib/liblapack.so"
    cmake --build "$SRC/mfem-$MFEM_VERSION/build" -j"$JOBS"
    cmake --install "$SRC/mfem-$MFEM_VERSION/build"
fi
if ldd "$MFEM_DIR/lib/libmfem.so" | grep -qi 'intel'; then
    echo "libmfem.so links an Intel library (Intel MPI?): rebuild without oneAPI in the environment" >&2
    ldd "$MFEM_DIR/lib/libmfem.so" | grep -i intel >&2
    exit 1
fi

# ---- 3. PyMFEM --------------------------------------------------------------------------------------------------------
if [[ ! -d "$SRC/PyMFEM" ]]; then
    git clone --depth 1 --branch "$PYMFEM_VERSION" https://github.com/mfem/PyMFEM.git "$SRC/PyMFEM"
fi
target=()
[[ $SITE == 1 ]] && target=(--target "$PREFIX/pymfem-site")
if [[ $FORCE == 1 ]] || ! python -c "import mfem.par, mfem._par.gslib" 2>/dev/null; then
    echo "== PyMFEM $PYMFEM_VERSION (parallel)"
    python -m pip install --no-build-isolation -v "${target[@]}" "$SRC/PyMFEM" \
        -C"with-parallel=Yes" -C"no-serial=Yes" -C"mfem-prefix=$MFEM_DIR" -C"mfem-source=$SRC/mfem-$MFEM_VERSION" \
        -C"hypre-prefix=$ENV" -C"metis-prefix=$ENV" -C"with-gslib=Yes" -C"gslib-prefix=$GSLIB_DIR" \
        -C"CC=$CC" -C"CXX=$CXX" -C"MPICC=$CC" -C"MPICXX=$CXX"
fi

# ---- 4. check ---------------------------------------------------------------------------------------------------------
check_path=()
[[ $SITE == 1 ]] && check_path=(env PYTHONPATH="$PREFIX/pymfem-site${PYTHONPATH:+:$PYTHONPATH}")
"${check_path[@]}" python - <<'EOF'
from mpi4py import MPI  # noqa: F401
import mfem.par as mfem
import mfem._par.gslib as gslib
mesh = mfem.Mesh.MakeCartesian2D(2, 2, mfem.Element.QUADRILATERAL, True, 1.0, 1.0)
pmesh = mfem.ParMesh(MPI.COMM_WORLD, mesh)
assert pmesh.GetGlobalNE() == 4 and hasattr(gslib, "FindPointsGSLIB")
print("MFEM / PyMFEM ready:", mfem.__file__)
EOF
