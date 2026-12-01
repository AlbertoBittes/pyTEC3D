:: conda (rattler-build) build of pytec3d-pymfem on Windows: packages PyMFEM compiled in MSYS2 (conda/build_windows.sh)
:: and staged in %PYTEC3D_WINDOWS_STAGE%\py<XY>\mfem (with libmfem.dll and the DLLs it needs), with the metadata of
:: PyMFEM's distribution mfem.
@echo on
setlocal EnableDelayedExpansion
if "%PYTEC3D_WINDOWS_STAGE%"=="" (
  echo ERROR: PYTEC3D_WINDOWS_STAGE is not set: build PyMFEM with conda\build_windows.sh first.
  exit 1
)
set "STAGE=%PYTEC3D_WINDOWS_STAGE:/=\%\py%PY_VER:.=%"
if not exist "%STAGE%\mfem\par.py" (
  echo ERROR: no PyMFEM staged for Python %PY_VER% in %STAGE%.
  exit 1
)
robocopy "%STAGE%\mfem" "%SP_DIR%\mfem" /E /NFL /NDL /NJH /NJS
if %ERRORLEVEL% GEQ 8 exit 1

set "DIST=%SP_DIR%\mfem-%PKG_VERSION%.dist-info"
mkdir "%DIST%"
(
  echo Metadata-Version: 2.1
  echo Name: mfem
  echo Version: %PKG_VERSION%
  echo Summary: PyMFEM ^(parallel^) on MFEM %MFEM_VERSION%, built in MSYS2 for pyTEC3D
  echo Requires-Dist: numpy
  echo Requires-Dist: mpi4py
) > "%DIST%\METADATA"
echo conda> "%DIST%\INSTALLER"
type nul > "%DIST%\RECORD"
exit 0
