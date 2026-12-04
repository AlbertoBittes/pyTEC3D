#include "check.h"
#include "solver_diagnostics.h"

namespace
{
    /** @brief A tridiagonal matrix on all the ranks: the diagonal 2 scale_i scale_i, the neighbours -scale_i scale_j; the
     * entry (0, 1) times @p factor. */
    Mat tridiagonal(const std::vector<double> &scale, double factor, bool drop = false)
    {
        Mat A = nullptr;
        const PetscInt n = static_cast<PetscInt>(scale.size());
        PetscCallAbort(PETSC_COMM_WORLD, MatCreateAIJ(PETSC_COMM_WORLD, PETSC_DECIDE, PETSC_DECIDE, n, n, 3, nullptr, 3, nullptr, &A));
        PetscInt first = 0, end = 0;
        PetscCallAbort(PETSC_COMM_WORLD, MatGetOwnershipRange(A, &first, &end));
        for (PetscInt i = first; i < end; ++i)
            for (PetscInt j = std::max<PetscInt>(0, i - 1); j <= std::min(n - 1, i + 1); ++j)
            {
                if (drop && i == 1 && j == 0)
                    continue; // only one of the two entries is stored
                const double value = (i == j ? 2.0 : -1.0) * scale[static_cast<std::size_t>(i)] * scale[static_cast<std::size_t>(j)];
                PetscCallAbort(PETSC_COMM_WORLD, MatSetValue(A, i, j, i == 0 && j == 1 ? factor * value : value, INSERT_VALUES));
            }
        PetscCallAbort(PETSC_COMM_WORLD, MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY));
        PetscCallAbort(PETSC_COMM_WORLD, MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY));
        return A;
    }

    bool symmetric(const std::vector<double> &scale, double factor, bool drop = false)
    {
        Mat A = tridiagonal(scale, factor, drop);
        const bool result = pytec3d::diagnostics::is_symmetric(A);
        PetscCallAbort(PETSC_COMM_WORLD, MatDestroy(&A));
        return result;
    }
} // namespace

TEST(symmetry_of_a_matrix)
{
    const std::vector<double> ones(6, 1.0);
    CHECK(symmetric(ones, 1.0));
    CHECK(symmetric(ones, 1.0 + 1e-14)); // rounding
    CHECK(!symmetric(ones, 1.0 + 1e-9));
    CHECK(!symmetric(ones, -1.0));
    CHECK(!symmetric(ones, 1.0, true));
}

TEST(symmetry_with_entries_of_very_different_sizes)
{
    // The first equations are 1e8 times smaller: a difference in them counts as much as in the others.
    const std::vector<double> scale{1e-8, 1e-8, 1.0, 1.0, 1.0, 1.0};
    CHECK(symmetric(scale, 1.0));
    CHECK(!symmetric(scale, 1.0 + 1e-9));
}
