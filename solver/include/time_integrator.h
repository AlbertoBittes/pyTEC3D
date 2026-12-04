/**
 * @file time_integrator.h
 * @brief TimeIntegrator: the solution and its rates at the start and at the end of a step (time_step.h).
 */
#pragma once

#include <memory>

#include <libmesh/libmesh_common.h>
#include <libmesh/numeric_vector.h>
#include <libmesh/system.h>

#include "solver_state.h"
#include "time_step.h"

namespace pytec3d
{
    /** @brief The rate vectors of a transient DOF system: their advance, their update after a solve, the history. */
    class TimeIntegrator
    {
    public:
        /** @brief Adds the rate vectors to @p system (a libMesh TransientSystem), before its initialization. */
        explicit TimeIntegrator(libMesh::System &system);

        /** @brief The end of the previous step becomes the start of this one. */
        void advance();
        /** @brief The rates at the end of the step, from its solution; zero on a static step. */
        void update_rates(const TimeScheme &scheme);
        /** @brief hu u_n + hv v_n + ha a_n, u_n, v_n, a_n the solution and its rates at the start of the step. */
        std::unique_ptr<libMesh::NumericVector<libMesh::Number>> history(libMesh::Real hu, libMesh::Real hv,
                                                                         libMesh::Real ha) const;

        void get_state(SolverState &state) const;
        void set_state(const SolverState &state);

    private:
        /** @brief The solution at the start of the step. */
        libMesh::NumericVector<libMesh::Number> &old_solution() const;

        libMesh::System &system_;
    };
} // namespace pytec3d
