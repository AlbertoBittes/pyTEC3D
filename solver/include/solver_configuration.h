/**
 * @file solver_configuration.h
 * @brief PETSc linear-solver configuration for the pyTEC3D DOF system.
 *
 * Derives from libMesh::SolverConfiguration and applies the solver settings (KSP type, preconditioner,
 * tolerances) to the PETSc KSP object before each solve. Direct factorisations (LU, Cholesky) use MUMPS.
 */
#pragma once

#include <string>
#include <utility>
#include <vector>

#include <libmesh/linear_solver.h>
#include <libmesh/solver_configuration.h>

/** @brief pc_type of a direct solve that follows the matrix: cholesky (LDL^T) with MUMPS when it is symmetric, else lu. */
constexpr const char *kAutoPcType = "auto";

/** @brief Settings of the PETSc linear solver (KSP), used alone or inside each Newton iteration. */
struct LinearSolverSettings
{
    std::string ksp_type = "preonly";
    std::string pc_type = kAutoPcType;
    double relative_tolerance = 1e-6;
    double absolute_tolerance = 1e-10;
    double divergence_tolerance = 0.0; ///< <= 0: the PETSc default.
    int max_iterations = 100;
    bool initial_guess_nonzero = false;
    std::string factor_solver_type = "mumps"; ///< Of the lu and cholesky preconditioners; empty: the PETSc default.
    bool block_low_rank = false; ///< MUMPS compresses the factors (BLR, ICNTL(35) = 1, precision CNTL(7) = 1e-10).

    bool operator==(const LinearSolverSettings &other) const
    {
        return ksp_type == other.ksp_type && pc_type == other.pc_type && relative_tolerance == other.relative_tolerance &&
               absolute_tolerance == other.absolute_tolerance && divergence_tolerance == other.divergence_tolerance &&
               max_iterations == other.max_iterations && initial_guess_nonzero == other.initial_guess_nonzero &&
               factor_solver_type == other.factor_solver_type && block_low_rank == other.block_low_rank;
    }
    bool operator!=(const LinearSolverSettings &other) const { return !(*this == other); }
};

/** @brief Settings of the libMesh Newton solver of the nonlinear (law) systems. */
struct NewtonSettings
{
    unsigned int max_iterations = 50;
    double absolute_residual_tolerance = 1e-35;
    double relative_residual_tolerance = 1e-8;
    double absolute_step_tolerance = 1e-8;
    double relative_step_tolerance = 1e-8;
    bool require_residual_reduction = false;
    bool require_finite_residual = true;
    bool brent_line_search = true;
    /// Picard iteration: the Jacobian of the laws is their secant (the tangent part is dropped), u+ = K_s(u)^-1 f.
    bool picard = false;
    double minimum_step_length = 1e-5;
    double linear_tolerance_multiplier = 1e-3;
    bool continue_after_max_iterations = true;
    bool continue_after_backtrack_failure = false;
    bool verbose = true;
};

/**
 * @brief Krylov model order reduction of the transient steps of a linear first-order model (no laws, no mass).
 *
 * The factorization of the first transient step, A* = P^T (K + C / (theta dt*)) P, is kept; the basis spans
 * A*^-1 b, (A*^-1 C) A*^-1 b, ... (a rational Krylov space about s* = 1 / (theta dt*), the right-hand side b of that
 * step). Every later step, of any dt or theta, is the Galerkin solution on the basis (a dense system of the basis
 * size), checked by its full-order residual: above residual_tolerance the basis grows by A*^-1 r (no factorization)
 * and the step is solved again; after max_enrichments the step is solved in full order (a numeric factorization of
 * its own matrix, which becomes A*) and its solution added to the basis. Other constrained DOFs (another P) rebuild the
 * model at the next transient step.
 */
struct ReducedOrderSettings
{
    bool enabled = false;
    unsigned int krylov_vectors = 10;     ///< Basis vectors built after the first step (A*^-1 C applied to the last).
    double residual_tolerance = 1e-8;     ///< ||b - A u|| / ||b|| of each step (A, b reduced by the constraints).
    unsigned int max_enrichments = 10;    ///< Basis vectors added by one step before its full-order solve.
    double orthogonality_tolerance = 1e-10; ///< A new vector shorter than this (relative) after orthogonalization: dropped.
    bool check_residual = true;           ///< False: no residual check (no enrichment, no fallback).
    /// False: a step still above residual_tolerance after max_enrichments (or with no new direction) keeps its reduced
    /// solution and the factorization of A* is kept: one factorization for the whole transient, at a larger residual.
    bool fallback = true;
    /// The step size of the kept factorization A* = K + s C, s = 1 / (theta shift_dt): 0 for the dt of the first
    /// transient step; > 0 for that dt (e.g. the smallest of the transient), the first transient step then solved on
    /// the basis as the later ones.
    double shift_dt = 0.0;

    bool operator==(const ReducedOrderSettings &o) const
    {
        return enabled == o.enabled && krylov_vectors == o.krylov_vectors && residual_tolerance == o.residual_tolerance &&
               max_enrichments == o.max_enrichments && orthogonality_tolerance == o.orthogonality_tolerance &&
               check_residual == o.check_residual && fallback == o.fallback && shift_dt == o.shift_dt;
    }
    bool operator!=(const ReducedOrderSettings &o) const { return !(*this == o); }
};

/** @brief The solver settings of a solve (the Python solver_settings dict); they may change from one solve to the next. */
struct SolverSettings
{
    LinearSolverSettings linear;
    NewtonSettings nonlinear;
    ReducedOrderSettings reduced_order;
    /// PETSc options set before each linear solve, name ("-ksp_monitor") and value ("" for a flag).
    std::vector<std::pair<std::string, std::string>> petsc_options = {
        {"-ksp_monitor", ""}, {"-ksp_view", ""}, {"-ksp_converged_reason", ""}, {"-log_view", ""},
        {"-ksp_monitor_true_residual", ""}, {"-ksp_monitor_solution", ""}, {"-mat_mumps_icntl_4", "2"}};
};

/**
 * @brief Applies PETSc KSP/PC options to the linear solver before each solve.
 *
 * Prints the configuration table to the log at the first solve and whenever the settings change.
 */
class PetscSolverConfiguration : public libMesh::SolverConfiguration
{
public:
    /** @param nonlinear The linear solver of the Newton iterations (for the report of the settings). */
    PetscSolverConfiguration(libMesh::LinearSolver<libMesh::Number> *linear_solver, bool nonlinear = false);

    /**
     * @brief The settings of the next solves.
     *
     * Sets their PETSc options now, and clears those of the previous settings they leave out, so that the
     * KSPSetFromOptions() of the next solve sees them.
     * @return True when the linear solver settings or the PETSc options differ from those of the previous call (not on
     * the first call): a factorization of the previous settings must not be reused.
     */
    bool set_settings(const SolverSettings &settings);

    /** @brief Applies KSP and PC settings to the attached linear solver. */
    void configure_solver() override;

private:
    libMesh::LinearSolver<libMesh::Number> *linear_solver_ = nullptr; ///< Non-owning.
    SolverSettings settings_;
    bool has_settings_ = false;
    bool report_pending_ = true; ///< Print the configuration table at the next configure_solver().
    bool nonlinear_ = false;
};
