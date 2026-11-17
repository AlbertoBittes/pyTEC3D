/**
 * @file krylov_reduced_model.cpp
 * @brief KrylovReducedModel: the rational Krylov basis and the Galerkin solve of a step (krylov_reduced_model.h).
 */
#include "krylov_reduced_model.h"

#include <chrono>
#include <cmath>
#include <cstring>

#include <libmesh/dense_vector.h>
#include <libmesh/petsc_solver_exception.h>

#include "logging.h"
#include "reduced_linear_solver.h"

using libMesh::libmesh_ignore; // used by the LibmeshPetscCall macros

namespace
{
    using Clock = std::chrono::steady_clock;

    double seconds_since(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

    /** @brief A copy of @p a grown to n x n (the new rows and columns zero). */
    libMesh::DenseMatrix<libMesh::Number> grown(const libMesh::DenseMatrix<libMesh::Number> &a, unsigned int n)
    {
        libMesh::DenseMatrix<libMesh::Number> out(n, n);
        for (unsigned int i = 0; i < a.m(); ++i)
            for (unsigned int j = 0; j < a.n(); ++j)
                out(i, j) = a(i, j);
        return out;
    }
} // namespace

void KrylovReducedModel::reset()
{
    V_.clear();
    raw_.clear();
    C_.reset_to_zero();
    Kr_.resize(0, 0);
    Cr_.resize(0, 0);
    s_ = 0.0;
    ready_ = false;
}

void KrylovReducedModel::apply_inverse(ReducedPetscLinearSolver &solver, Vec x, Vec y)
{
    const KSP ksp = solver.ksp();
    KSPType type = nullptr;
    LibmeshPetscCall(KSPGetType(ksp, &type));
    if (type && std::strcmp(type, KSPPREONLY) == 0)
    {
        // A direct solver: the factors applied, without the monitors and views of KSPSolve.
        PC pc = nullptr;
        LibmeshPetscCall(KSPGetPC(ksp, &pc));
        LibmeshPetscCall(PCApply(pc, x, y));
    }
    else
        LibmeshPetscCall(KSPSolve(ksp, x, y));
}

bool KrylovReducedModel::append(ReducedPetscLinearSolver &solver, Vec x, const ReducedOrderSettings &settings,
                                ReducedOrderReport &report)
{
    auto clock = Clock::now();
    const auto k = static_cast<PetscInt>(V_.size());
    PetscReal norm0 = 0.0;
    LibmeshPetscCall(VecNorm(x, NORM_2, &norm0));
    if (!(norm0 > 0.0) || !std::isfinite(norm0))
        return false;

    // Classical Gram-Schmidt, twice (enough for orthogonality to rounding).
    std::vector<PetscScalar> h(static_cast<std::size_t>(k));
    for (int pass = 0; pass < 2 && k > 0; ++pass)
    {
        LibmeshPetscCall(VecMDot(x, k, raw_.data(), h.data()));
        for (auto &value : h)
            value = -value;
        LibmeshPetscCall(VecMAXPY(x, k, h.data(), raw_.data()));
    }
    PetscReal norm1 = 0.0;
    LibmeshPetscCall(VecNorm(x, NORM_2, &norm1));
    if (!(norm1 > settings.orthogonality_tolerance * norm0))
    {
        report.seconds_basis += seconds_since(clock);
        return false;
    }
    libMesh::WrappedPetsc<Vec> v;
    LibmeshPetscCall(VecDuplicate(x, v.get()));
    LibmeshPetscCall(VecCopy(x, v));
    LibmeshPetscCall(VecScale(v, 1.0 / norm1));
    raw_.push_back(static_cast<Vec>(v));
    V_.push_back(std::move(v));
    report.seconds_basis += seconds_since(clock);

    // The new row and column of Kr = V^T K^ V = V^T A* V - s V^T C^ V and of Cr = V^T C^ V. Both sides (no symmetry
    // assumed): column k from A* v_k, C^ v_k; row k from A*^T v_k, C^T v_k.
    clock = Clock::now();
    const Vec vk = raw_.back();
    const Mat A = solver.reduced_matrix();
    const auto n = static_cast<PetscInt>(V_.size());
    libMesh::WrappedPetsc<Vec> a, c, at, ct;
    for (auto *t : {&a, &c, &at, &ct})
        LibmeshPetscCall(VecDuplicate(vk, t->get()));
    LibmeshPetscCall(MatMult(A, vk, a));
    LibmeshPetscCall(MatMult(C_, vk, c));
    LibmeshPetscCall(MatMultTranspose(A, vk, at));
    LibmeshPetscCall(MatMultTranspose(C_, vk, ct));
    std::vector<PetscScalar> da(n), dc(n), dat(n), dct(n);
    LibmeshPetscCall(VecMDot(a, n, raw_.data(), da.data()));
    LibmeshPetscCall(VecMDot(c, n, raw_.data(), dc.data()));
    LibmeshPetscCall(VecMDot(at, n, raw_.data(), dat.data()));
    LibmeshPetscCall(VecMDot(ct, n, raw_.data(), dct.data()));
    Kr_ = grown(Kr_, static_cast<unsigned int>(n));
    Cr_ = grown(Cr_, static_cast<unsigned int>(n));
    const auto kk = static_cast<unsigned int>(k);
    for (unsigned int i = 0; i < static_cast<unsigned int>(n); ++i)
    {
        // VecMDot(x, n, y, val): val_i = y_i^H x, so da[i] = v_i^T A* v_k (column k) and dat[i] = v_k^T A* v_i (row k).
        Cr_(i, kk) = dc[i];
        Kr_(i, kk) = da[i] - s_ * dc[i];
        Cr_(kk, i) = dct[i];
        Kr_(kk, i) = dat[i] - s_ * dct[i];
    }
    report.seconds_projection += seconds_since(clock);
    return true;
}

void KrylovReducedModel::build(ReducedPetscLinearSolver &solver, Mat C, libMesh::Real s,
                               const ReducedOrderSettings &settings, ReducedOrderReport &report)
{
    reset();
    auto clock = Clock::now();
    solver.reduce_matrix(C, C_.get());
    report.seconds_projection += seconds_since(clock);
    s_ = s;

    // w* = A*^-1 b*: the solution of the step, then the vectors (A*^-1 C^)^j w*.
    libMesh::WrappedPetsc<Vec> x, y;
    LibmeshPetscCall(VecDuplicate(solver.reduced_solution(), x.get()));
    LibmeshPetscCall(VecDuplicate(solver.reduced_solution(), y.get()));
    LibmeshPetscCall(VecCopy(solver.reduced_solution(), x));
    if (!append(solver, x, settings, report))
        return; // a zero solution: no basis yet (the next transient step tries again)
    for (unsigned int j = 0; j < settings.krylov_vectors; ++j)
    {
        clock = Clock::now();
        LibmeshPetscCall(MatMult(C_, raw_.back(), x));
        apply_inverse(solver, x, y);
        report.seconds_basis += seconds_since(clock);
        if (!append(solver, y, settings, report))
            break; // an invariant subspace: the basis is exact for b*
    }
    ready_ = true;
    report.basis_built = true;
    report.basis_size = size();
    pytec3d::logging::info("Reduced order: Krylov basis of {} vector(s) about 1/(theta dt) = {:.6e} 1/s.", size(), s);
}

void KrylovReducedModel::refactorized(ReducedPetscLinearSolver &solver, libMesh::Real s, Vec w,
                                      const ReducedOrderSettings &settings, ReducedOrderReport &report)
{
    if (!ready_)
        return;
    s_ = s;
    libMesh::WrappedPetsc<Vec> x;
    LibmeshPetscCall(VecDuplicate(w, x.get()));
    LibmeshPetscCall(VecCopy(w, x));
    if (append(solver, x, settings, report))
        ++report.enrichments;
    report.basis_size = size();
}

void KrylovReducedModel::galerkin(Vec b, libMesh::Real c, Vec w)
{
    const auto n = static_cast<PetscInt>(V_.size());
    std::vector<PetscScalar> rhs(static_cast<std::size_t>(n));
    LibmeshPetscCall(VecMDot(b, n, raw_.data(), rhs.data()));
    libMesh::DenseMatrix<libMesh::Number> A(static_cast<unsigned int>(n), static_cast<unsigned int>(n));
    for (unsigned int i = 0; i < A.m(); ++i)
        for (unsigned int j = 0; j < A.n(); ++j)
            A(i, j) = Kr_(i, j) + c * Cr_(i, j);
    libMesh::DenseVector<libMesh::Number> br(static_cast<unsigned int>(n)), z;
    for (unsigned int i = 0; i < br.size(); ++i)
        br(i) = rhs[i];
    A.lu_solve(br, z);
    std::vector<PetscScalar> coefficients(z.get_values().begin(), z.get_values().end());
    LibmeshPetscCall(VecZeroEntries(w));
    LibmeshPetscCall(VecMAXPY(w, n, coefficients.data(), raw_.data()));
}

bool KrylovReducedModel::solve(ReducedPetscLinearSolver &solver, Vec b, libMesh::Real c, Vec w,
                               const ReducedOrderSettings &settings, ReducedOrderReport &report)
{
    PetscReal norm_b = 0.0;
    LibmeshPetscCall(VecNorm(b, NORM_2, &norm_b));
    if (norm_b == 0.0)
    {
        LibmeshPetscCall(VecZeroEntries(w));
        report.residual = 0.0;
        report.basis_size = size();
        return true;
    }
    libMesh::WrappedPetsc<Vec> r, t;
    LibmeshPetscCall(VecDuplicate(b, r.get()));
    LibmeshPetscCall(VecDuplicate(b, t.get()));
    for (;;)
    {
        auto clock = Clock::now();
        galerkin(b, c, w);
        report.seconds_reduced += seconds_since(clock);
        report.basis_size = size();
        if (!settings.check_residual)
            return true;

        // r = b - A* w - (c - s) C^ w: the residual of (K^ + c C^) w = b.
        clock = Clock::now();
        LibmeshPetscCall(MatMult(solver.reduced_matrix(), w, r));
        LibmeshPetscCall(MatMult(C_, w, t));
        LibmeshPetscCall(VecAXPY(r, c - s_, t));
        LibmeshPetscCall(VecAYPX(r, -1.0, b));
        PetscReal norm_r = 0.0;
        LibmeshPetscCall(VecNorm(r, NORM_2, &norm_r));
        report.residual = norm_r / norm_b;
        report.seconds_residual += seconds_since(clock);
        if (report.residual <= settings.residual_tolerance)
            return true;
        // Without fallback the reduced solution is kept above the tolerance (its residual reported).
        if (report.enrichments >= settings.max_enrichments)
            return !settings.fallback;

        // The rational Krylov enrichment: A*^-1 r.
        clock = Clock::now();
        apply_inverse(solver, r, t);
        report.seconds_basis += seconds_since(clock);
        if (!append(solver, t, settings, report))
            return !settings.fallback;
        ++report.enrichments;
    }
}
