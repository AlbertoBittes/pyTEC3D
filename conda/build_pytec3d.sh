#!/bin/bash
# conda build of pytec3d on Linux: the Python package, then its native helpers prebuilt (native/CMakeLists.txt) into the
# installed package, against pytec3d-mfem.
set -euxo pipefail

export OMPI_CC="${CC}" OMPI_CXX="${CXX}"

cd "${SRC_DIR}/pytec3d"
"${PYTHON}" -m pip install . -vv --no-deps --no-build-isolation
cmake -S native -B build-native -G Ninja ${CMAKE_ARGS:-} -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER="${PREFIX}/bin/mpicxx" -DCMAKE_PREFIX_PATH="${PREFIX}" \
  -DMFEM_DIR="${PREFIX}/lib/cmake/mfem" -DPython_EXECUTABLE="${PYTHON}" \
  -DSWIG_EXECUTABLE="${BUILD_PREFIX}/bin/swig" -DPYTEC3D_NATIVE_INSTALL_DIR="${SP_DIR}/pytec3d"
cmake --build build-native
cmake --install build-native
