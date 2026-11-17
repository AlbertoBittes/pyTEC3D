/**
 * @file krylov_reduced_model.h
 * @brief KrylovReducedModel: Galerkin model order reduction of the transient steps of a linear first-order system on a
 *        rational Krylov basis, with one factorization kept for any time step size.
 *
 * Reduced (constrained) operators: K^ = P^T K P, C^ = P^T C P (ReducedPetscLinearSolver). A step of the theta method
 * solves (K^ + c C^) w = b, c = 1 / (theta dt). The factorization of the solver is A* = K^ + s C^ (the matrix of the
 * step that built it, s = its c). The basis V (Euclidean orthonormal columns, n_free x r) spans
 *
 *     A*^-1 b*, (A*^-1 C^) A*^-1 b*, (A*^-1 C^)^2 A*^-1 b*, ...
 *
 * (b* the right-hand side of the building step): the moments about s of the transfer (K^ + c C^)^-1 b*, so the
 * Galerkin solution w = V z, (V^T K^ V + c V^T C^ V) z = V^T b, is accurate for a range of c around s, i.e. of dt.
 * Its full-order residual r = b - (K^ + c C^) w = b - A* w - (c - s) C^ w costs two sparse products; when it is above
 * the tolerance the basis grows by A*^-1 r (a solve with the kept factorization, the rational Krylov enrichment) and the
 * step is solved again. The projections are kept as Kr = V^T K^ V and Cr = V^T C^ V (small dense, replicated on every
 * rank), with V^T K^ V computed as V^T A* V - s V^T C^ V, so that K^ itself is never stored.
 *
 * The solver's factorization may change (a full-order fallback solve at another c): refactorized() records its new
 * shift; the basis and the projections stay valid (they do not depend on s).
 */
#pragma once

#include <vector>

#include <libmesh/dense_matrix.h>
#include <libmesh/parallel.h>
#include <libmesh/wrapped_petsc.h>
#include <petscksp.h>

#include "solver_configuration.h"
#include "time_step.h"

class ReducedPetscLinearSolver;

class KrylovReducedModel
{
public:
    explicit KrylovReducedModel(const libMesh::Parallel::Communicator &comm) : comm_(comm) {}

    /** @brief Forget the basis (another P, other settings). */
    void reset();
    bool ready() const { return ready_; }
    unsigned int size() const { return static_cast<unsigned int>(V_.size()); }

    /**
     * @brief Build the basis after a full-order solve of @p solver (its factorization A* = K^ + s C^, its reduced
     * solution w*), with C the global damping matrix: w*, then settings.krylov_vectors vectors A*^-1 C^ v.
     */
    void build(ReducedPetscLinearSolver &solver, Mat C, libMesh::Real s, const ReducedOrderSettings &settings,
               ReducedOrderReport &report);

    /** @brief After a full-order solve of another matrix (A* = K^ + s C^ now): its solution w joins the basis. */
    void refactorized(ReducedPetscLinearSolver &solver, libMesh::Real s, Vec w, const ReducedOrderSettings &settings,
                      ReducedOrderReport &report);

    /**
     * @brief Solve (K^ + c C^) w = b on the basis, growing it while the residual is above the tolerance.
     * @return false when the tolerance is missed after settings.max_enrichments vectors (w is then the last reduced
     * solution): the caller solves the step in full order.
     */
    bool solve(ReducedPetscLinearSolver &solver, Vec b, libMesh::Real c, Vec w, const ReducedOrderSettings &settings,
               ReducedOrderReport &report);

private:
    const libMesh::Parallel::Communicator &comm() const { return comm_; } ///< For LibmeshPetscCall.
    /** @brief y = A*^-1 x with the kept factorization (no KSP monitors / views for a direct solve). */
    void apply_inverse(ReducedPetscLinearSolver &solver, Vec x, Vec y);
    /** @brief Orthonormalize x against the basis (twice) and append it with its projections; false if dependent. */
    bool append(ReducedPetscLinearSolver &solver, Vec x, const ReducedOrderSettings &settings, ReducedOrderReport &report);
    /** @brief z of (Kr + c Cr) z = V^T b, w = V z. */
    void galerkin(Vec b, libMesh::Real c, Vec w);

    const libMesh::Parallel::Communicator &comm_;
    std::vector<libMesh::WrappedPetsc<Vec>> V_;
    std::vector<Vec> raw_;                         ///< The Vecs of V_, for VecMDot / VecMAXPY.
    libMesh::WrappedPetsc<Mat> C_;                 ///< C^ = P^T C P.
    libMesh::DenseMatrix<libMesh::Number> Kr_, Cr_; ///< V^T K^ V, V^T C^ V (the leading size() x size() block).
    libMesh::Real s_ = 0.0;                        ///< The shift of the factorization: A* = K^ + s C^.
    bool ready_ = false;
};
