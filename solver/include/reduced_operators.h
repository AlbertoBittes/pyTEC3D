/**
 * @file reduced_operators.h
 * @brief The constrained operators of a linear model, exported for use outside the solver (e.g. model order reduction
 *        studies): K^ = P^T K P, C^ = P^T C P, M^ = P^T M P, the reduced loads P^T F, the constraint terms, and what each
 *        unknown is. P and g are the constraints u = P w + g of ReducedPetscLinearSolver: a step of the theta method is
 *        (K^ + c_v C^) w = P^T F - Kg - c_v Cg - C^ h_v (h_v the history in w), u = P w + g.
 */
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace pytec3d
{
    /** @brief A sparse matrix in compressed rows (0-based). */
    struct CsrMatrix
    {
        std::int64_t rows = 0, cols = 0;
        std::vector<std::int64_t> indptr, indices;
        std::vector<double> values;
    };

    struct ReducedOperators
    {
        CsrMatrix K, C, M;                      ///< M empty without mass.
        std::vector<double> loads;              ///< P^T F of the current load arrays (no history, no constraint terms).
        std::vector<double> Kg, Cg;             ///< P^T K g, P^T C g (zero with homogeneous constraints).
        std::vector<std::int64_t> free_dofs;    ///< The global DOF of each unknown (column of P).
        std::vector<std::int64_t> dof_node;     ///< The node (mesh point id) of each unknown, -1 if not a nodal DOF.
        std::vector<std::string> variables;     ///< The variable names of the system.
        std::vector<std::int32_t> dof_variable; ///< The variable (index in variables) of each unknown.
        std::vector<std::int32_t> dof_component; ///< Its component in the variable (0, 1, 2 of a vector A).
        double keff_c_v = 0.0;                  ///< K was recovered as K_eff - keff_c_v C (rounding of that order).
    };
} // namespace pytec3d
