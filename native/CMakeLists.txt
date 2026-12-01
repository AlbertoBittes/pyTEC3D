# The native helpers of pytec3d (src/pytec3d/_native.cpp) prebuilt as the extension module pytec3d._pytec3d_native, for
# the packages (conda/recipe.yaml): no compiler, SWIG or MFEM headers on the user's machine. Without it, _native.py
# compiles the same source on first use (development).
#
#   cmake -S native -B build/native -DMFEM_DIR=<prefix>/lib/cmake/mfem -DPython_EXECUTABLE=$(which python) \
#         -DPYTEC3D_NATIVE_INSTALL_DIR=<site-packages>/pytec3d
#   cmake --build build/native --config Release && cmake --install build/native --config Release
#
# Windows (conda/build_windows.sh, MSYS2 UCRT64): PYTEC3D_NATIVE_EXTRA_LIBS names the import libraries of the DLLs
# MFEM's headers call (hypre, MS-MPI): a DLL resolves every symbol when it is linked.
#
# SWIG generates the runtime header of the SWIG version PyMFEM was built with (swig_runtime_data5: the type table it
# shares with PyMFEM).
cmake_minimum_required(VERSION 3.21)
project(pytec3d_native LANGUAGES CXX)

find_package(MFEM REQUIRED CONFIG)
find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
find_program(SWIG_EXECUTABLE NAMES swig swig4.0 REQUIRED)

set(PYTEC3D_NATIVE_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/../src/pytec3d/_native.cpp")
set(PYTEC3D_NATIVE_INSTALL_DIR "" CACHE PATH "The installed package directory pytec3d (the module goes next to _native.py)")
set(PYTEC3D_NATIVE_EXTRA_LIBS "" CACHE STRING "More libraries the module links (Windows: hypre, MS-MPI)")
if(NOT PYTEC3D_NATIVE_INSTALL_DIR)
  message(FATAL_ERROR "set PYTEC3D_NATIVE_INSTALL_DIR to the installed pytec3d package directory")
endif()

set(runtime "${CMAKE_CURRENT_BINARY_DIR}/swigpyrun.h")
add_custom_command(OUTPUT "${runtime}"
                   COMMAND "${SWIG_EXECUTABLE}" -python -external-runtime "${runtime}"
                   COMMENT "SWIG runtime header")

Python_add_library(_pytec3d_native MODULE WITH_SOABI "${PYTEC3D_NATIVE_SOURCE}" "${runtime}")
# MFEM's headers (and those of its dependencies), and libmfem itself: not the target's link interface, which names
# MFEM's own dependencies by the paths of its build (libmfem carries them: NEEDED entries)
get_target_property(mfem_includes mfem INTERFACE_INCLUDE_DIRECTORIES)
find_library(MFEM_LIBRARY NAMES mfem HINTS "${MFEM_LIBRARY_DIR}" "${MFEM_DIR}/../.." NO_CMAKE_FIND_ROOT_PATH REQUIRED)
target_include_directories(_pytec3d_native PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" ${mfem_includes})
target_link_libraries(_pytec3d_native PRIVATE "${MFEM_LIBRARY}" ${PYTEC3D_NATIVE_EXTRA_LIBS})
if(MINGW)
  # the 64-bit settings of CPython's pyconfig.h (defined there for MSVC only)
  target_compile_definitions(_pytec3d_native PRIVATE MS_WIN64)
endif()
target_compile_features(_pytec3d_native PRIVATE cxx_std_17)
# Linux: libmfem from the environment's lib/ (the module is in lib/python3.12/site-packages/pytec3d)
set_target_properties(_pytec3d_native PROPERTIES INSTALL_RPATH "$ORIGIN/../../.." BUILD_WITH_INSTALL_RPATH OFF)

install(TARGETS _pytec3d_native LIBRARY DESTINATION "${PYTEC3D_NATIVE_INSTALL_DIR}"
        RUNTIME DESTINATION "${PYTEC3D_NATIVE_INSTALL_DIR}")
