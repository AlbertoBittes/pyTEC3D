/**
 * @file solver_diagnostics.cpp
 * @brief True residual of a linear solve and MUMPS factorization statistics.
 */
#include "solver_diagnostics.h"

#include "logging.h"

#include <libmesh/petsc_solver_exception.h>
#include <libmesh/wrapped_petsc.h>

#include <petscmat.h>

#include <algorithm>
#include <cstring>

using libMesh::libmesh_ignore; // used by the LibmeshPetscCall macros

namespace pytec3d::diagnostics
{
    namespace
    {
        /** @brief True residuals above this are reported: a direct solve of a well-posed system is far below. */
        constexpr libMesh::Real kTrueResidualWarning = 1e-6;

        /** @brief MUMPS gives large counts as minus the count in millions. */
        double mumps_count(PetscInt value)
        {
            return value < 0 ? -static_cast<double>(value) * 1e6 : static_cast<double>(value);
        }
    } // namespace

    libMesh::Real relative_true_residual(Mat A, Vec x, Vec b)
    {
        Vec r = nullptr;
        LibmeshPetscCallA(PETSC_COMM_WORLD, VecDuplicate(b, &r));
        LibmeshPetscCallA(PETSC_COMM_WORLD, MatMult(A, x, r));
        LibmeshPetscCallA(PETSC_COMM_WORLD, VecAYPX(r, -1.0, b));
        PetscReal residual = 0.0, rhs = 0.0;
        LibmeshPetscCallA(PETSC_COMM_WORLD, VecNorm(r, NORM_2, &residual));
        LibmeshPetscCallA(PETSC_COMM_WORLD, VecNorm(b, NORM_2, &rhs));
        LibmeshPetscCallA(PETSC_COMM_WORLD, VecDestroy(&r));
        return rhs > 0.0 ? residual / rhs : residual;
    }

    FactorizationReport factorization_report(KSP ksp)
    {
        FactorizationReport report;
#if defined(PETSC_HAVE_MUMPS)
        if (!ksp)
            return report;
        PC pc = nullptr;
        LibmeshPetscCallA(PETSC_COMM_WORLD, KSPGetPC(ksp, &pc));
        PetscBool factor = PETSC_FALSE;
        LibmeshPetscCallA(PETSC_COMM_WORLD, PetscObjectTypeCompareAny(reinterpret_cast<PetscObject>(pc), &factor,
                                                                      PCLU, PCCHOLESKY, ""));
        if (!factor)
            return report;
        Mat F = nullptr;
        LibmeshPetscCallA(PETSC_COMM_WORLD, PCFactorGetMatrix(pc, &F));
        MatSolverType type = nullptr;
        LibmeshPetscCallA(PETSC_COMM_WORLD, MatFactorGetSolverType(F, &type));
        if (!type || std::strcmp(type, MATSOLVERMUMPS) != 0)
            return report;

        const auto infog = [F](PetscInt i)
        {
            PetscInt value = 0;
            LibmeshPetscCallA(PETSC_COMM_WORLD, MatMumpsGetInfog(F, i, &value));
            return value;
        };
        report.available = true;
        PetscBool cholesky = PETSC_FALSE;
        LibmeshPetscCallA(PETSC_COMM_WORLD, PetscObjectTypeCompare(reinterpret_cast<PetscObject>(pc), PCCHOLESKY, &cholesky));
        report.symmetric = cholesky == PETSC_TRUE;
        report.status = static_cast<int>(infog(1));
        report.status_detail = static_cast<int>(infog(2));
        if (report.status < 0)
            return report;
        PetscReal flops = 0.0;
        LibmeshPetscCallA(PETSC_COMM_WORLD, MatMumpsGetRinfog(F, 3, &flops));
        report.flops = flops;
        report.memory_max_mb = static_cast<int>(infog(21));
        report.memory_total_mb = static_cast<int>(infog(22));
        report.factor_entries = mumps_count(infog(29));
        report.delayed_pivots = static_cast<int>(infog(13));
        PetscInt null_pivot_detection = 0;
        LibmeshPetscCallA(PETSC_COMM_WORLD, MatMumpsGetIcntl(F, 24, &null_pivot_detection));
        if (null_pivot_detection == 1)
            report.null_pivots = static_cast<int>(infog(28));

        Mat A = nullptr;
        LibmeshPetscCallA(PETSC_COMM_WORLD, PCGetOperators(pc, &A, nullptr));
        MatInfo info;
        LibmeshPetscCallA(PETSC_COMM_WORLD, MatGetInfo(A, MAT_GLOBAL_SUM, &info));
        report.matrix_entries = info.nz_used;
#else
        (void)ksp;
#endif
        return report;
    }

    void check_linear_solve(const FactorizationReport &factorization, libMesh::Real true_residual)
    {
        if (factorization.available)
        {
            if (factorization.status < 0)
                logging::warn("The MUMPS factorization failed: INFOG(1) = {}, INFOG(2) = {} (see the MUMPS users' guide; "
                              "-9 or -13: not enough memory, -10: the matrix is singular).",
                              factorization.status, factorization.status_detail);
            else if (factorization.status > 0)
                logging::warn("MUMPS warning: INFOG(1) = {}, INFOG(2) = {}.", factorization.status,
                              factorization.status_detail);
            if (factorization.null_pivots > 0)
                logging::warn("MUMPS found {} null pivot(s): the matrix is singular (a missing constraint or a floating "
                              "region?).",
                              factorization.null_pivots);
        }
        if (true_residual > kTrueResidualWarning)
            logging::warn("Large true residual of the linear solve: ||b - Ax|| / ||b|| = {:.3e}; the system may be "
                          "ill-conditioned or singular.",
                          true_residual);
    }
} // namespace pytec3d::diagnostics

namespace
{
    /// |a_ij - a_ji| of a symmetric matrix, relative to the largest entries of the rows i and j: the rounding of the
    /// element integrals and of their sums.
    constexpr PetscReal kSymmetryTolerance = 1e-12;
}

bool pytec3d::diagnostics::is_symmetric(Mat A)
{
    const MPI_Comm comm = PetscObjectComm(reinterpret_cast<PetscObject>(A));
    libMesh::WrappedPetsc<Mat> T;
    LibmeshPetscCallA(comm, MatTranspose(A, MAT_INITIAL_MATRIX, T.get()));
    PetscInt first = 0, end = 0;
    LibmeshPetscCallA(comm, MatGetOwnershipRange(A, &first, &end));
    int symmetric = 1;
    for (PetscInt row = first; row < end && symmetric; ++row)
    {
        PetscInt na = 0, nt = 0;
        const PetscInt *ca = nullptr, *ct = nullptr;
        const PetscScalar *va = nullptr, *vt = nullptr;
        LibmeshPetscCallA(comm, MatGetRow(A, row, &na, &ca, &va));
        LibmeshPetscCallA(comm, MatGetRow(T, row, &nt, &ct, &vt));
        PetscReal largest = 0.0, difference = 0.0;
        for (PetscInt k = 0; k < na; ++k)
            largest = std::max(largest, PetscAbsScalar(va[k]));
        // Both rows in column order; an entry that only one of them has is compared with zero.
        for (PetscInt a = 0, t = 0; a < na || t < nt;)
        {
            const bool from_a = t >= nt || (a < na && ca[a] <= ct[t]);
            const bool from_t = a >= na || (t < nt && ct[t] <= ca[a]);
            difference = std::max(difference, PetscAbsScalar((from_a ? va[a] : 0.0) - (from_t ? vt[t] : 0.0)));
            a += from_a ? 1 : 0;
            t += from_t ? 1 : 0;
        }
        if (!(difference <= kSymmetryTolerance * largest))
            symmetric = 0;
        LibmeshPetscCallA(comm, MatRestoreRow(T, row, &nt, &ct, &vt));
        LibmeshPetscCallA(comm, MatRestoreRow(A, row, &na, &ca, &va));
    }
    LibmeshPetscCallA(comm, MPIU_Allreduce(MPI_IN_PLACE, &symmetric, 1, MPI_INT, MPI_MIN, comm));
    return symmetric != 0;
}
