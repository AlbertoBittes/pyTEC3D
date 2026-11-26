#!/bin/bash
# conda build of pytec3d-mfem on Linux: GSLIB (static, MPI, -fPIC: linked into libmfem), then MFEM as a shared library
# with MPI, hypre, METIS, MUMPS, GSLIB, OpenMP and zlib, against the host environment (Open MPI, conda-forge libraries).
set -euxo pipefail

export OMPI_CC="${CC}" OMPI_CXX="${CXX}" OMPI_FC="${FC}"
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1

source "${RECIPE_DIR}/build_gslib.sh"   # (outside include/ and lib/: CMAKE_ARGS confines the searches to them,
                                        #  the FIND_ROOT_PATH modes below let MFEM find it)

scalapack="$(ls -d "${PREFIX}"/lib/cmake/scalapack-* 2>/dev/null | head -1 || true)"
cmake -S "${SRC_DIR}/mfem" -B build-mfem -G Ninja ${CMAKE_ARGS:-} \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="${PREFIX}" -DCMAKE_PREFIX_PATH="${PREFIX}" \
  -DCMAKE_FIND_ROOT_PATH_MODE_LIBRARY=BOTH -DCMAKE_FIND_ROOT_PATH_MODE_INCLUDE=BOTH \
  -DBUILD_SHARED_LIBS=ON \
  -DMFEM_USE_MPI=ON -DMFEM_USE_METIS=ON -DMFEM_USE_MUMPS=ON -DMFEM_USE_GSLIB=ON -DMFEM_USE_OPENMP=ON \
  -DMFEM_USE_ZLIB=ON \
  -DMFEM_ENABLE_TESTING=OFF -DMFEM_ENABLE_EXAMPLES=OFF -DMFEM_ENABLE_MINIAPPS=OFF \
  -DMPI_C_COMPILER="${PREFIX}/bin/mpicc" -DMPI_CXX_COMPILER="${PREFIX}/bin/mpicxx" \
  -DMPI_Fortran_COMPILER="${PREFIX}/bin/mpifort" \
  -DHYPRE_DIR="${PREFIX}" -DMETIS_DIR="${PREFIX}" -DMUMPS_DIR="${PREFIX}" -DGSLIB_DIR="${GSLIB_DIR}" \
  -DZLIB_ROOT="${PREFIX}" ${scalapack:+-DScaLAPACK_DIR="${scalapack}"} \
  -DBLAS_LIBRARIES="${PREFIX}/lib/libblas.so" -DLAPACK_LIBRARIES="${PREFIX}/lib/liblapack.so"
cmake --build build-mfem -j"${CPU_COUNT}"
cmake --install build-mfem
