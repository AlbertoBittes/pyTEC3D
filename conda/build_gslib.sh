# Sourced by build_mfem.sh and build_pymfem.sh: GSLIB (static, MPI, -fPIC: linked into libmfem) in
# ${PREFIX}/lib/mfem-gslib, shipped with pytec3d-mfem: MFEM's CMake package refers to its headers. pytec3d-pymfem finds
# it there, in its host environment. The headers also at include/ (where MFEM and PyMFEM look for gslib.h).
GSLIB_DIR="${PREFIX}/lib/mfem-gslib"
if [[ ! -f "${GSLIB_DIR}/lib/libgs.a" ]]; then
  make -C "${SRC_DIR}/gslib" CC="${PREFIX}/bin/mpicc" MPI=1 CFLAGS="-O2 -fPIC" DESTDIR="${GSLIB_DIR}" -j"${CPU_COUNT}"
  make -C "${SRC_DIR}/gslib" CC="${PREFIX}/bin/mpicc" MPI=1 CFLAGS="-O2 -fPIC" DESTDIR="${GSLIB_DIR}" install
  cp "${GSLIB_DIR}"/include/gslib/*.h "${GSLIB_DIR}/include/"
fi
export GSLIB_DIR
