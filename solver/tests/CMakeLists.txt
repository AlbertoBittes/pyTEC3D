# The C++ unit tests: one program, without Python (ctest, or run it: it prints the checks that fail).
add_executable(pytec3d_unit_tests main.cpp test_curve.cpp test_expression.cpp test_kernels.cpp test_symmetry.cpp
               test_time_scheme.cpp)
target_link_libraries(pytec3d_unit_tests PRIVATE pytec3d_core)
target_compile_options(pytec3d_unit_tests PRIVATE ${pyTEC3D_WARNING_OPTIONS})
pytec3d_set_rpath(pytec3d_unit_tests)
add_test(NAME unit_tests COMMAND pytec3d_unit_tests)
