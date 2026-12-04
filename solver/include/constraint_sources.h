/**
 * @file constraint_sources.h
 * @brief The sources of constraints of the DOF system: Dirichlet values, DOF couplings, time-integration pins.
 *
 * Vector fields: 3 components, or the in-plane x, y of a vector field on 2D elements (whose local frames must then
 * be rotations about z); scalars and single components: one DOF per node.
 */
#pragma once

#include <array>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <libmesh/dof_map.h>
#include <libmesh/id_types.h>
#include <libmesh/libmesh_common.h>
#include <libmesh/node.h>
#include <libmesh/system.h>
#include <libmesh/tensor_value.h>

#include "variables_map.h"

class pyTEC3DEquationSystems;

namespace pytec3d
{
    /** @brief One constraint: u = sum(row coefficient * master) + value. */
    struct ConstraintEntry
    {
        libMesh::DofConstraintRow row;
        libMesh::Real value = 0.0;
    };

    /** @brief The constraints of the local DOFs, by constrained DOF. */
    using Constraints = std::map<libMesh::dof_id_type, ConstraintEntry>;

    /** @brief One source of constraints. */
    class ConstraintSource
    {
    public:
        ConstraintSource(libMesh::System &system, pyTEC3DEquationSystems &equation_systems)
            : system_(system), equation_systems_(equation_systems) {}
        virtual ~ConstraintSource() = default;
        ConstraintSource(const ConstraintSource &) = delete;
        ConstraintSource &operator=(const ConstraintSource &) = delete;

        /** @brief The constraints of the current step, from the arrays of the model. */
        virtual Constraints build() = 0;

    protected:
        libMesh::System &system_;
        pyTEC3DEquationSystems &equation_systems_;
    };

    /** @brief Static step: the DOFs whose fields have no row in K (only C or M, as the element types say) are zero. */
    class TimeIntegrationConstraints final : public ConstraintSource
    {
    public:
        using ConstraintSource::ConstraintSource;
        Constraints build() override;
    };

    /** @brief Dirichlet values of the "_F" point arrays of the model, in the local frames of the nodes. */
    class PointConstraints final : public ConstraintSource
    {
    public:
        using ConstraintSource::ConstraintSource;
        Constraints build() override;

        /** @brief "node=..., variable=..." of a DOF constrained by the last build(), for the messages. */
        std::string owner(libMesh::dof_id_type dof) const;

    private:
        /** @brief A vector variable at a node: its DOFs and prescribed values (invalid, NaN where there is none). */
        struct NodalVector;

        /** @brief Adds a constraint, unless its DOF has one already. */
        void add(Constraints &constraints, libMesh::dof_id_type dof, ConstraintEntry entry, const libMesh::Node &node,
                 unsigned int var_number);
        void constrain_vector(const NodalVector &vector, Constraints &constraints);
        /** @brief All the components: the vector of the values, rotated. */
        void constrain_all(const NodalVector &vector, const libMesh::RealTensorValue &local_to_global,
                           Constraints &constraints);
        /** @brief Two components @p eq of the local frame. @return False when no two free DOFs give them. */
        bool constrain_two(const NodalVector &vector, const libMesh::RealTensorValue &global_to_local,
                           const std::array<unsigned int, 2> &eq, Constraints &constraints);
        /** @brief The component @p eq of the local frame. */
        void constrain_one(const NodalVector &vector, const libMesh::RealTensorValue &global_to_local, unsigned int eq,
                           Constraints &constraints);

        std::unordered_map<libMesh::dof_id_type, std::pair<libMesh::dof_id_type, unsigned int>> owners_; ///< Node, variable.
    };

    /** @brief DOF couplings (periodic boundaries): the CP_k node pairs of the model. */
    class CouplingConstraints final : public ConstraintSource
    {
    public:
        using ConstraintSource::ConstraintSource;
        Constraints build() override;

    private:
        using NodePair = std::pair<libMesh::dof_id_type, libMesh::dof_id_type>; ///< Master, slave.

        /** @brief The edge orientations of the pairs, computed at the first build. */
        void build_edge_orientations();
        void couple_vector(const libMesh::Node &master, const libMesh::Node &slave, const std::string &label,
                           const std::vector<VariablesMap::VectorComponent> &components, Constraints &constraints) const;
        void couple_scalar(const libMesh::Node &master, const libMesh::Node &slave, const std::string &label,
                           Constraints &constraints) const;

        std::map<NodePair, bool> same_orientation_; ///< Of the edges of a pair of edge nodes.
    };
} // namespace pytec3d
