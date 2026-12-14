:: conda (rattler-build) build of pytec3d on Windows: the Python package, then its native helpers compiled in MSYS2
:: (conda/build_windows.sh) and staged in %PYTEC3D_WINDOWS_STAGE%\py<XY>\pytec3d (they load libmfem.dll from the
:: package mfem of pytec3d-pymfem).
@echo on
setlocal EnableDelayedExpansion
if "%PYTEC3D_WINDOWS_STAGE%"=="" (
  echo ERROR: PYTEC3D_WINDOWS_STAGE is not set: build the native helpers with conda\build_windows.sh first.
  exit 1
)
set "STAGE=%PYTEC3D_WINDOWS_STAGE:/=\%\py%PY_VER:.=%"
if not exist "%STAGE%\pytec3d\_pytec3d_native*.pyd" (
  echo ERROR: no native helpers staged for Python %PY_VER% in %STAGE%.
  exit 1
)
cd pytec3d
"%PYTHON%" -m pip install . -vv --no-deps --no-build-isolation
if errorlevel 1 exit 1
:: pip's launcher names this prefix's python.exe and is never relocated: rattler-build writes its own (recipe
:: build.python.entry_points)
del /F /Q "%PREFIX%\Scripts\pytec3d-convert.exe" "%PREFIX%\Scripts\pytec3d-convert-script.py" "%PREFIX%\Scripts\pytec3d-gui.exe" "%PREFIX%\Scripts\pytec3d-gui-script.py" 2>nul
copy /Y "%STAGE%\pytec3d\_pytec3d_native*.pyd" "%SP_DIR%\pytec3d\"
if errorlevel 1 exit 1
exit 0
