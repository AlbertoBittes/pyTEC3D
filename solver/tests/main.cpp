/**
 * @file main.cpp
 * @brief Runs the unit tests; the exit code is the number of failed checks (at most 1).
 */
#include "check.h"

#include <libmesh/libmesh.h>

int main(int argc, char **argv)
{
    const libMesh::LibMeshInit init(argc, argv); // MPI and PETSc
    for (const unit::Test &test : unit::tests())
    {
        const int before = unit::failures();
        try
        {
            test.run();
        }
        catch (const std::exception &error)
        {
            unit::check(false, error.what(), test.name, 0);
        }
        std::printf("%s %s\n", unit::failures() == before ? "ok    " : "FAILED", test.name);
    }
    std::printf("%zu tests, %d failed checks\n", unit::tests().size(), unit::failures());
    return unit::failures() > 0 ? 1 : 0;
}
