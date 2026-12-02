#!/bin/bash
# Windows build of MFEM, PyMFEM (parallel) and the native helpers of pyTEC3D, in an MSYS2 UCRT64 shell (GitHub Actions:
# .github/workflows/conda.yml), as pyTEC3D 0.5 built its solver (main: conda/build_windows.sh).
#
# PyMFEM's build system refuses Windows, and conda-forge has no Windows hypre with MPI: everything is compiled here with
# the MinGW-w64 GCC of MSYS2, against the MS-MPI, hypre and METIS packages of MSYS2.
#
#   gslib   GSLIB (static, MPI), linked into libmfem
#   mfem    MFEM as a DLL (MPI, hypre, METIS, GSLIB, OpenMP, zlib; no MUMPS: pyTEC3D does not use it and PyMFEM does not
#           wrap it); one libmfem.dll shared by every module of PyMFEM and by the native helpers
#   pymfem  per Python: the SWIG wrappers of mfem._par (conda/windows/pymfem_wrappers.py, the steps of PyMFEM's build),
#           compiled by conda/windows/pymfem/CMakeLists.txt against that Python, NumPy and mpi4py
#   native  per Python: the native helpers (native/CMakeLists.txt), the module pytec3d._pytec3d_native
#
# libmfem.dll and the DLLs of MSYS2 the modules need (hypre, METIS, OpenBLAS, the GCC, C++, Fortran and OpenMP
# runtimes...) are copied next to the modules of mfem._par: Python finds a module's DLLs in its directory. msmpi.dll
# comes from the conda package msmpi, the rest from Windows. Staged for conda/recipe.yaml
# (install_pymfem_windows.bat, install_pytec3d_windows.bat):
#
#   $STAGE_DIR/py<XY>/mfem/...                                   the package mfem (PyMFEM), parallel only
#   $STAGE_DIR/py<XY>/pytec3d/_pytec3d_native.cp<XY>-win_amd64.pyd
#
# Usage: build_windows.sh [gslib|mfem|pymfem|native|all]   (default all; the CI runs them as separate steps, to cache
#                                                           GSLIB and MFEM)
#
# Environment:
#   DEPS_DIR    prefix of the GSLIB and MFEM builds (cached between runs): $DEPS_DIR/{gslib,mfem}, MFEM's source in
#               $DEPS_DIR/mfem/source; the other sources and builds in $DEPS_DIR/src
#   STAGE_DIR   receives the staged packages
#   PYTHONS     the python.exe of each conda environment to build for (Windows paths, separated by ';'); each has
#               numpy >= 2, mpi4py >= 4 (its MS-MPI build) and SWIG 4.5.1 (conda-forge swig: the SWIG of the Linux
#               packages, whose runtime the native helpers share with PyMFEM)
#   CPU_COUNT   parallel jobs (default: all cores)
# The versions and checksums of MFEM, GSLIB and PyMFEM are read from conda/recipe.yaml (the Linux build's).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RECIPE="${ROOT}/conda/recipe.yaml"
# Windows paths (C:/..., C:\...) as POSIX paths of MSYS2 (/c/...), for the shell and the makefile builds.
DEPS_DIR="$(cygpath -u "${DEPS_DIR:?prefix of the GSLIB / MFEM builds}")"
STAGE_DIR="$(cygpath -u "${STAGE_DIR:?stage directory}")"
PYTHONS="${PYTHONS:?python.exe of each target Python, separated by ;}"
CPU_COUNT="${CPU_COUNT:-$(nproc)}"
GSLIB_PREFIX="${DEPS_DIR}/gslib"
MFEM_PREFIX="${DEPS_DIR}/mfem"
MINGW="${MINGW_PREFIX:-/ucrt64}"

[ "${MSYSTEM:-}" = "UCRT64" ] || { echo "ERROR: run in an MSYS2 UCRT64 shell (MSYSTEM=${MSYSTEM:-unset})."; exit 1; }
mkdir -p "${DEPS_DIR}/src" "${STAGE_DIR}"

STAGE="${1:-all}"
case "${STAGE}" in gslib|mfem|pymfem|native|all) ;; *) echo "ERROR: unknown stage '${STAGE}'."; exit 1 ;; esac
want() { [ "${STAGE}" = "all" ] || [ "${STAGE}" = "$1" ]; }

# --- The versions of conda/recipe.yaml ---------------------------------------------------------------------------------
context() {  # <key>: the value of the key of the recipe's context
  sed -n "s/^  $1: \"\(.*\)\"\s*$/\1/p" "${RECIPE}" | head -n1
}
checksum() {  # <part of a source url>: the sha256 of that source of the recipe
  awk -v pat="$1" 'index($0, "url:") && index($0, pat) { found = 1; next }
                   found && /sha256:/ { print $2; exit }' "${RECIPE}"
}
MFEM_VERSION="$(context mfem_version)"
GSLIB_VERSION="$(context gslib_version)"
PYMFEM_VERSION="$(context pymfem_version)"
for v in MFEM_VERSION GSLIB_VERSION PYMFEM_VERSION; do
  [ -n "${!v}" ] || { echo "ERROR: no ${v} in ${RECIPE}."; exit 1; }
done
# The commit of the MFEM release (PyMFEM records it in mfem/__sha__.py; a source tarball does not carry it)
MFEM_SHA="$(case "${MFEM_VERSION}" in 4.10) echo d964264cdb9a13e94a201b6c236c7721e0c8765f ;; esac)"

fetch() {  # <url> <sha256> <directory>: the tarball unpacked into the directory (its top folder stripped)
  local archive="${DEPS_DIR}/src/$(basename "$3").tar.gz"
  curl -fsSL -o "${archive}" "$1"
  echo "$2  ${archive}" | sha256sum -c -
  rm -rf "$3" && mkdir -p "$3"
  tar xzf "${archive}" -C "$3" --strip-components=1
}
# kept in MFEM's prefix (one cached directory): PyMFEM's wrappers include some of its files
MFEM_SOURCE="${MFEM_PREFIX}/source"

# --- MPI: the import library and headers of MS-MPI of MSYS2 (mingw-w64-ucrt-x86_64-msmpi) -----------------------------
command -v mpicc >/dev/null || { echo "ERROR: mpicc not found (pacman -S mingw-w64-ucrt-x86_64-msmpi)."; exit 1; }
MSMPI_LIBRARY="${MINGW}/lib/libmsmpi.dll.a"
HYPRE_LIBRARY="${MINGW}/lib/libHYPRE.dll.a"
# zlib: MFEM's header-only zstr streams (MFEM_USE_ZLIB) call it from every module that wraps them
ZLIB_LIBRARY="${MINGW}/lib/libz.dll.a"
for f in "${MSMPI_LIBRARY}" "${HYPRE_LIBRARY}" "${ZLIB_LIBRARY}" "${MINGW}/include/HYPRE.h" "${MINGW}/lib/libmetis.dll.a"; do
  [ -f "${f}" ] || { echo "ERROR: ${f} not found (the MSYS2 packages msmpi, hypre, metis, zlib)."; exit 1; }
done
# the libraries the modules call directly besides libmfem: MFEM's exported link interface names its static GSLIB
EXTRA_LIBS="$(cygpath -m "${HYPRE_LIBRARY}");$(cygpath -m "${MSMPI_LIBRARY}");$(cygpath -m "${ZLIB_LIBRARY}")"
# FindMPI without compiler wrappers: MS-MPI's headers and library given
MPI_ARGS=(
  -DMPI_C_INCLUDE_PATH="$(cygpath -m "${MINGW}/include")" -DMPI_CXX_INCLUDE_PATH="$(cygpath -m "${MINGW}/include")"
  -DMPI_C_LIB_NAMES=msmpi -DMPI_CXX_LIB_NAMES=msmpi -DMPI_msmpi_LIBRARY="$(cygpath -m "${MSMPI_LIBRARY}")"
  -DMPI_CXX_SKIP_MPICXX=ON
)

# --- GSLIB, static, MPI --------------------------------------------------------------------------------------------------
if want gslib && [ ! -f "${GSLIB_PREFIX}/lib/libgs.a" ]; then
  echo "==> Building GSLIB ${GSLIB_VERSION}"
  src="${DEPS_DIR}/src/gslib"
  fetch "https://github.com/Nek5000/gslib/archive/refs/tags/v${GSLIB_VERSION}.tar.gz" \
        "$(checksum Nek5000/gslib)" "${src}"
  make -C "${src}" CC=mpicc MPI=1 CFLAGS=-O2 DESTDIR="${GSLIB_PREFIX}" -j"${CPU_COUNT}"
  make -C "${src}" CC=mpicc MPI=1 CFLAGS=-O2 DESTDIR="${GSLIB_PREFIX}" install
  cp "${GSLIB_PREFIX}"/include/gslib/*.h "${GSLIB_PREFIX}/include/"   # (where MFEM and PyMFEM look for gslib.h)
fi

# --- MFEM, a DLL ---------------------------------------------------------------------------------------------------------
if want mfem && [ ! -f "${MFEM_PREFIX}/bin/libmfem.dll" ]; then
  [ -f "${GSLIB_PREFIX}/lib/libgs.a" ] || { echo "ERROR: build GSLIB first (stage gslib)."; exit 1; }
  echo "==> Building MFEM ${MFEM_VERSION}"
  fetch "https://github.com/mfem/mfem/archive/refs/tags/v${MFEM_VERSION}.tar.gz" "$(checksum mfem/mfem)" "${MFEM_SOURCE}"
  build="${DEPS_DIR}/src/build-mfem"
  rm -rf "${build}"
  # (find_library prefers the import libraries .dll.a of MSYS2's hypre and METIS to their static libraries)
  cmake -G Ninja -S "${MFEM_SOURCE}" -B "${build}" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$(cygpath -m "${MFEM_PREFIX}")" \
    -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DCMAKE_PREFIX_PATH="$(cygpath -m "${MINGW}")" \
    -DBUILD_SHARED_LIBS=ON \
    -DMFEM_USE_MPI=ON -DMFEM_USE_METIS=ON -DMFEM_USE_GSLIB=ON -DMFEM_USE_OPENMP=ON -DMFEM_USE_ZLIB=ON \
    -DMFEM_USE_MUMPS=OFF \
    -DMFEM_ENABLE_TESTING=OFF -DMFEM_ENABLE_EXAMPLES=OFF -DMFEM_ENABLE_MINIAPPS=OFF \
    "${MPI_ARGS[@]}" \
    -DHYPRE_DIR="$(cygpath -m "${MINGW}")" -DMETIS_DIR="$(cygpath -m "${MINGW}")" \
    -DGSLIB_DIR="$(cygpath -m "${GSLIB_PREFIX}")" -DZLIB_ROOT="$(cygpath -m "${MINGW}")"
  cmake --build "${build}" -j"${CPU_COUNT}"
  cmake --install "${build}"
  rm -rf "${build}"
fi

want pymfem || want native || exit 0
[ -f "${MFEM_PREFIX}/bin/libmfem.dll" ] || { echo "ERROR: build MFEM first (stage mfem)."; exit 1; }

# Copies into <directory> the DLLs that <binary> needs from MFEM's bin/ and MSYS2, recursively (their import tables,
# read with objdump: ldd would load them); fails on a DLL found nowhere. Already copied DLLs are not copied again.
bundle_dlls() {  # <directory> <binary>...
  local directory="$1"
  shift
  local -a pending=("$@")
  local binary dll lower source
  while [ "${#pending[@]}" -gt 0 ]; do
    binary="${pending[0]}"
    pending=("${pending[@]:1}")
    while read -r dll; do
      lower="${dll,,}"
      [ -n "${BUNDLED[${lower}]:-}" ] && continue
      BUNDLED[${lower}]=1
      case "${lower}" in
        api-ms-win-*|ext-ms-*|msmpi.dll|python3*.dll) continue ;;
      esac
      if [ -f "/c/Windows/System32/${dll}" ] || [ -f "/c/Windows/System32/${lower}" ]; then
        continue
      fi
      source=""
      for d in "${MFEM_PREFIX}/bin" "${MINGW}/bin"; do
        [ -f "${d}/${dll}" ] && { source="${d}/${dll}"; break; }
      done
      [ -n "${source}" ] || { echo "ERROR: $(basename "${binary}") needs ${dll}, found nowhere."; exit 1; }
      cp "${source}" "${directory}/"
      echo "    bundled ${dll}"
      pending+=("${source}")
    done < <(objdump -p "${binary}" | sed -n 's/^\s*DLL Name: //p' | tr -d '\r')
  done
}

swig_of() {  # <python>: the SWIG 4.5.1 of that Python's environment
  local prefix swig
  prefix="$(dirname "$1")"
  for swig in "${SWIG:-}" "${prefix}/Library/bin/swig.exe" "${prefix}/Scripts/swig.exe"; do
    [ -n "${swig}" ] && [ -f "${swig}" ] && break
    swig=""
  done
  [ -n "${swig}" ] || { echo "ERROR: no SWIG in the environment of $1 (conda install swig==4.5.1)." >&2; exit 1; }
  "${swig}" -version | tr -d '\r' | grep -q "SWIG Version 4.5.1" \
    || { echo "ERROR: ${swig} is not SWIG 4.5.1 (the SWIG of the Linux packages)." >&2; exit 1; }
  echo "${swig}"
}

IFS=';' read -r -a pythons <<< "${PYTHONS}"
for python in "${pythons[@]}"; do
  [ -n "${python}" ] || continue
  python="$(cygpath -u "${python}")"
  [ -f "${python}" ] || { echo "ERROR: PYTHONS: '${python}' is not a python.exe."; exit 1; }
  tag="$("${python}" -c 'import sys; print(f"{sys.version_info[0]}{sys.version_info[1]}")' | tr -d '\r')"
  swig="$(swig_of "${python}")"
  stage="${STAGE_DIR}/py${tag}"

  # --- PyMFEM: wrappers generated, compiled, staged with its Python files and the DLLs ----------------------------------
  if want pymfem; then
    echo "==> PyMFEM ${PYMFEM_VERSION} for Python ${tag} (${python})"
    src="${DEPS_DIR}/src/pymfem-py${tag}"
    fetch "https://github.com/mfem/PyMFEM/archive/refs/tags/v_${PYMFEM_VERSION}.tar.gz" "$(checksum mfem/PyMFEM)" "${src}"
    for p in "${ROOT}"/conda/patches/pymfem-*.patch; do   # (the recipe's patches of PyMFEM)
      patch -d "${src}" -p1 < "${p}"
    done
    "${python}" "$(cygpath -m "${ROOT}/conda/windows/pymfem_wrappers.py")" \
      --pymfem "$(cygpath -m "${src}")" --mfem-source "$(cygpath -m "${MFEM_SOURCE}")" \
      --mfem-prefix "$(cygpath -m "${MFEM_PREFIX}")" --mfem-sha "${MFEM_SHA}" --swig "$(cygpath -m "${swig}")" \
      --jobs "${CPU_COUNT}" -I"$(cygpath -m "${MINGW}/include")" -I"$(cygpath -m "${GSLIB_PREFIX}/include")"
    modules="$("${python}" "$(cygpath -m "${ROOT}/conda/windows/pymfem_modules.py")" "$(cygpath -m "${src}")" | tr -d '\r')"
    build="${ROOT}/build/windows-pymfem-py${tag}"
    rm -rf "${build}"
    cmake -G Ninja -S "${ROOT}/conda/windows/pymfem" -B "${build}" \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++ \
      -DPYMFEM_SOURCE="$(cygpath -m "${src}")" -DPYMFEM_MODULES="${modules}" \
      -DMFEM_DIR="$(cygpath -m "${MFEM_PREFIX}/lib/cmake/mfem")" -DMFEM_SOURCE="$(cygpath -m "${MFEM_SOURCE}")" \
      -DPython_EXECUTABLE="$(cygpath -m "${python}")" \
      -DPYMFEM_EXTRA_INCLUDES="$(cygpath -m "${GSLIB_PREFIX}/include")" \
      -DPYMFEM_EXTRA_LIBS="${EXTRA_LIBS}"
    cmake --build "${build}" -j"${CPU_COUNT}" -- -k 0   # (every module tried: all the failures in one log)

    # the package mfem as PyMFEM installs it, parallel only: its Python files (the proxies of mfem._par generated
    # above), the modules, then the DLLs
    rm -rf "${stage}/mfem"
    mkdir -p "${stage}/mfem/_par" "${stage}/mfem/common"
    cp "${src}"/mfem/{__init__.py,par.py,__sha__.py} "${stage}/mfem/"
    cp "${src}"/mfem/common/*.py "${stage}/mfem/common/"
    find "${src}/mfem/_par" -maxdepth 1 -name '*.py' ! -name setup.py -exec cp {} "${stage}/mfem/_par/" \;
    cmake --install "${build}" --prefix "${stage}/mfem/_par"
    cp "${MFEM_PREFIX}/bin/libmfem.dll" "${stage}/mfem/_par/"
    declare -A BUNDLED=([libmfem.dll]=1)
    bundle_dlls "${stage}/mfem/_par" "${stage}/mfem/_par/libmfem.dll" "${stage}"/mfem/_par/*.pyd
    unset BUNDLED
    echo "Staged $(ls "${stage}"/mfem/_par/*.pyd | wc -l) modules of mfem._par in ${stage}/mfem"
  fi

  # --- The native helpers ---------------------------------------------------------------------------------------------
  if want native; then
    [ -f "${stage}/mfem/_par/libmfem.dll" ] || { echo "ERROR: build PyMFEM first (stage pymfem)."; exit 1; }
    echo "==> The native helpers for Python ${tag}"
    build="${ROOT}/build/windows-native-py${tag}"
    rm -rf "${build}" "${stage}/pytec3d"
    cmake -G Ninja -S "${ROOT}/native" -B "${build}" \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++ \
      -DMFEM_DIR="$(cygpath -m "${MFEM_PREFIX}/lib/cmake/mfem")" -DPython_EXECUTABLE="$(cygpath -m "${python}")" \
      -DSWIG_EXECUTABLE="$(cygpath -m "${swig}")" \
      -DPYTEC3D_NATIVE_INSTALL_DIR="$(cygpath -m "${stage}/pytec3d")" \
      -DPYTEC3D_NATIVE_EXTRA_LIBS="${EXTRA_LIBS}"
    cmake --build "${build}"
    cmake --install "${build}"
    # its DLLs are those of mfem._par (libmfem.dll ...): pytec3d._native loads them from there
    module="$(ls "${stage}"/pytec3d/_pytec3d_native*.pyd)"
    while read -r dll; do
      case "${dll,,}" in api-ms-win-*|ext-ms-*|msmpi.dll|python3*.dll) continue ;; esac
      [ -f "${stage}/mfem/_par/${dll}" ] || [ -f "/c/Windows/System32/${dll}" ] \
        || { echo "ERROR: $(basename "${module}") needs ${dll}, not among the DLLs of mfem._par."; exit 1; }
    done < <(objdump -p "${module}" | sed -n 's/^\s*DLL Name: //p' | tr -d '\r')
    echo "Staged ${module}"
  fi
done
