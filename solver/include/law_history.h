/**
 * @file law_history.h
 * @brief LawHistory: the rates of the law outputs under dt(), per element (the history of the nonlinear terms).
 */
#pragma once

#include <array>
#include <unordered_map>
#include <vector>

#include <libmesh/dense_vector.h>
#include <libmesh/elem.h>
#include <libmesh/id_types.h>

#include "solver_state.h"
#include "time_step.h"

class pyTEC3DEquationSystems;

namespace pytec3d
{
    /** @brief The first and second time derivatives q', q'' of the law outputs of the elements, at the start and at the
     * end of a step. */
    class LawHistory
    {
    public:
        /** @brief The end of the previous step becomes the start of this one. */
        void advance() { old_rates_ = rates_; }
        /** @brief The rates at the end of the step, from its solution; zero on a static step. */
        void update(pyTEC3DEquationSystems &equation_systems);
        /** @brief Adds hv_d q'_n + ha_d q''_n of an element to @p residual (the element builder adds the rest). */
        void add_to_residual(libMesh::dof_id_type elem_id, const TimeScheme &scheme,
                             libMesh::DenseVector<libMesh::Number> &residual) const;

        void get_state(const libMesh::MeshBase &mesh, SolverState &state) const;
        void set_state(const std::vector<const libMesh::Elem *> &local_elements, const libMesh::MeshBase &mesh,
                       const SolverState &state);

    private:
        /** @brief q' and q'' of one element (ElementBuilder::law_output), for the terms with 1 and 2 dt() (index 0, 1). */
        struct Rates
        {
            std::array<libMesh::DenseVector<libMesh::Number>, 2> v; ///< q'
            std::array<libMesh::DenseVector<libMesh::Number>, 2> a; ///< q''
        };
        using RatesByElement = std::unordered_map<libMesh::dof_id_type, Rates>;

        RatesByElement rates_;     ///< At the end of the step.
        RatesByElement old_rates_; ///< At the start of the step.
    };
} // namespace pytec3d
