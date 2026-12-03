/**
 * @file solver_state.cpp
 * @brief The status vectors in the order of the mesh.
 */
#include "solver_state.h"

#include <algorithm>
#include <memory>
#include <utility>

#include <libmesh/dof_map.h>
#include <libmesh/mesh_base.h>
#include <libmesh/node.h>

#include "logging.h"

namespace pytec3d
{
    namespace
    {
        using libMesh::dof_id_type;

        /** @brief fn(position, DOF) for the DOFs of the local nodes. @return The size of the vector of positions. */
        template <typename Fn>
        std::size_t for_local_dofs(const libMesh::System &system, Fn &&fn)
        {
            const libMesh::MeshBase &mesh = system.get_mesh();
            const unsigned int number = system.number(), n_vars = system.n_vars();
            // A variable has its components at the nodes where it is active, else none.
            std::vector<unsigned int> components(n_vars, 0);
            for (const libMesh::Node *node : mesh.local_node_ptr_range())
                for (unsigned int var = 0; var < n_vars; ++var)
                    components[var] = std::max(components[var], node->n_comp(number, var));
            system.comm().max(components);
            std::size_t stride = 0;
            for (const unsigned int c : components)
                stride += c;

            dof_id_type found = 0;
            for (const libMesh::Node *node : mesh.local_node_ptr_range())
            {
                std::size_t offset = 0;
                for (unsigned int var = 0; var < n_vars; ++var)
                {
                    for (unsigned int c = 0; c < node->n_comp(number, var); ++c, ++found)
                        fn(node->id() * stride + offset + c, node->dof_number(number, var, c));
                    offset += components[var];
                }
            }
            system.comm().sum(found);
            if (found != system.n_dofs())
                logging::error_and_abort("Solver state: " + std::to_string(system.n_dofs() - found) +
                                         " DOFs of the model are not at the points of the mesh.");
            return static_cast<std::size_t>(mesh.max_node_id()) * stride;
        }
    } // namespace

    const std::vector<double> &state_vector(const SolverState &state, const std::string &name, long long size)
    {
        const auto it = state.find(name);
        if (it == state.end())
            logging::error_and_abort("Solver state: no '" + name + "'.");
        if (size >= 0 && it->second.size() != static_cast<std::size_t>(size))
            logging::error_and_abort("Solver state: '" + name + "' has " + std::to_string(it->second.size()) + " values, " +
                                     std::to_string(size) + " expected.");
        return it->second;
    }

    std::vector<double> point_values(const libMesh::System &system, const libMesh::NumericVector<libMesh::Number> &vector)
    {
        std::vector<std::pair<std::size_t, dof_id_type>> dofs;
        const std::size_t size = for_local_dofs(system, [&](std::size_t position, dof_id_type dof) { dofs.emplace_back(position, dof); });
        std::vector<double> values(size, 0.0);
        for (const auto &[position, dof] : dofs)
            values[position] = vector(dof);
        system.comm().sum(values);
        return values;
    }

    void set_point_values(const libMesh::System &system, const std::vector<double> &values, const std::string &name,
                          libMesh::NumericVector<libMesh::Number> &vector)
    {
        std::vector<std::pair<std::size_t, dof_id_type>> dofs;
        const std::size_t size = for_local_dofs(system, [&](std::size_t position, dof_id_type dof) { dofs.emplace_back(position, dof); });
        if (values.size() != size)
            logging::error_and_abort("Solver state: '" + name + "' has " + std::to_string(values.size()) + " values, " +
                                     std::to_string(size) + " expected: it is of another model.");
        const std::unique_ptr<libMesh::NumericVector<libMesh::Number>> owned = system.solution->zero_clone();
        for (const auto &[position, dof] : dofs)
            owned->set(dof, values[position]);
        owned->close();
        if (vector.type() == libMesh::PARALLEL)
            vector = *owned;
        else
            owned->localize(vector, system.get_dof_map().get_send_list());
        vector.close();
    }
} // namespace pytec3d
