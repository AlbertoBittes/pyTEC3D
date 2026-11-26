#!/bin/bash
# conda build of pytec3d-pymfem on Linux: PyMFEM, parallel only (no-serial: mfem.ser would block mfem.par in a
# process), against pytec3d-mfem of the host environment (mfem-prefix: no MFEM build here).
set -euxo pipefail

export OMPI_CC="${CC}" OMPI_CXX="${CXX}"
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
export SWIG="${BUILD_PREFIX}/bin/swig"   # (PyMFEM's SWIG; the native helpers of pytec3d use the same version)

source "${RECIPE_DIR}/build_gslib.sh"

cd "${SRC_DIR}/pymfem"
"${PYTHON}" -m pip install . -vv --no-deps --no-build-isolation \
  -C"with-parallel=Yes" -C"no-serial=Yes" \
  -C"mfem-prefix=${PREFIX}" -C"mfem-source=${SRC_DIR}/mfem" \
  -C"hypre-prefix=${PREFIX}" -C"metis-prefix=${PREFIX}" \
  -C"with-gslib=Yes" -C"gslib-prefix=${GSLIB_DIR}" \
  -C"CC=${PREFIX}/bin/mpicc" -C"CXX=${PREFIX}/bin/mpicxx" -C"MPICC=${PREFIX}/bin/mpicc" -C"MPICXX=${PREFIX}/bin/mpicxx"
