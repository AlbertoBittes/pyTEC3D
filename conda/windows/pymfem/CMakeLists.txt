# The extension modules of PyMFEM's parallel package (mfem._par) compiled from the SWIG wrappers that
# conda/windows/pymfem_wrappers.py generates, for conda/build_windows.sh (MSYS2 UCRT64: PyMFEM's build system refuses
# Windows). The same sources, flags and libraries as mfem/_par/setup.py of PyMFEM:
#
#   cmake -S conda/windows/pymfem -B <build> -DPYMFEM_SOURCE=<PyMFEM source> -DPYMFEM_MODULES="<a;b;...>"
#         -DMFEM_DIR=<MFEM prefix>/lib/cmake/mfem -DMFEM_SOURCE=<MFEM source> -DPython_EXECUTABLE=<python>
#         -DPYMFEM_EXTRA_INCLUDES="<gslib/include;...>" -DPYMFEM_EXTRA_LIBS="<libHYPRE.dll.a;libmsmpi.dll.a;libz.dll.a>"
#   cmake --build <build> && cmake --install <build> --prefix <PyMFEM source>/mfem/_par
#
# Each module links libmfem (a DLL: one MFEM in the process, shared by every module) and the import libraries of the
# DLLs its wrappers call directly (hypre, MS-MPI, zlib). Not MFEM's exported link interface, which names its static GSLIB.
cmake_minimum_required(VERSION 3.21)
project(pymfem_par LANGUAGES CXX)

set(PYMFEM_SOURCE "" CACHE PATH "PyMFEM's source tree, with the generated wrappers in mfem/_par")
set(PYMFEM_MODULES "" CACHE STRING "The modules of mfem._par (conda/windows/pymfem_modules.py)")
set(MFEM_SOURCE "" CACHE PATH "MFEM's source tree (PyMFEM's wrappers include some of its files)")
set(PYMFEM_EXTRA_INCLUDES "" CACHE STRING "More include directories (GSLIB)")
set(PYMFEM_EXTRA_LIBS "" CACHE STRING "More libraries every module links (hypre, MS-MPI, zlib)")
foreach(var PYMFEM_SOURCE PYMFEM_MODULES MFEM_SOURCE)
  if(NOT ${var})
    message(FATAL_ERROR "set ${var}")
  endif()
endforeach()

find_package(MFEM REQUIRED CONFIG)
find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module NumPy)
execute_process(COMMAND "${Python_EXECUTABLE}" -c "import mpi4py; print(mpi4py.get_include())"
                OUTPUT_VARIABLE MPI4PY_INCLUDE OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
get_target_property(mfem_includes mfem INTERFACE_INCLUDE_DIRECTORIES)
get_filename_component(mfem_prefix "${MFEM_DIR}/../../.." ABSOLUTE)
find_library(MFEM_LIBRARY NAMES mfem HINTS "${mfem_prefix}/lib" NO_DEFAULT_PATH REQUIRED)

set(par "${PYMFEM_SOURCE}/mfem/_par")
foreach(name IN LISTS PYMFEM_MODULES)
  set(target "_${name}")
  Python_add_library(${target} MODULE WITH_SOABI "${par}/${name}_wrap.cxx")
  target_include_directories(${target} PRIVATE
    "${par}" "${mfem_prefix}/include" "${mfem_prefix}/include/mfem" "${MFEM_SOURCE}"
    "${Python_NumPy_INCLUDE_DIRS}" "${MPI4PY_INCLUDE}" ${mfem_includes} ${PYMFEM_EXTRA_INCLUDES})
  target_compile_definitions(${target} PRIVATE SWIG_TYPE_TABLE=PyMFEM TARGET_PY3=1
                             NPY_NO_DEPRECATED_API=NPY_1_7_API_VERSION)
  if(MINGW)
    # MS_WIN64: the 64-bit settings of CPython's pyconfig.h (defined there for MSVC only); -mbig-obj: a wrapper has
    # more sections than the default COFF object holds
    target_compile_definitions(${target} PRIVATE MS_WIN64)
    target_compile_options(${target} PRIVATE -Wa,-mbig-obj)
  endif()
  target_compile_features(${target} PRIVATE cxx_std_17)
  target_link_libraries(${target} PRIVATE "${MFEM_LIBRARY}" ${PYMFEM_EXTRA_LIBS})
  install(TARGETS ${target} LIBRARY DESTINATION . RUNTIME DESTINATION .)
endforeach()
