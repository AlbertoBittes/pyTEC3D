/**
 * @file constraint_rotations.h
 * @brief The local frames of the nodes, for the constraints of vector fields.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <string>

#include <libmesh/node.h>
#include <libmesh/tensor_value.h>

#include "logging.h"
#include "pytec3d_equation_systems.h"

namespace pytec3d
{
    /** @brief The local-to-global rotation of a node; aborts when it is missing. */
    inline libMesh::RealTensorValue node_rotation(const pyTEC3DEquationSystems &equation_systems, libMesh::dof_id_type node_id,
                                                  const char *context)
    {
        const auto &rotations = equation_systems.get_node_local_to_global_rotations();
        const auto it = rotations.find(node_id);
        if (it == rotations.end())
            logging::error_and_abort(std::string(context) + ": missing node rotation cache for node id " +
                                     std::to_string(node_id) + ".");
        return it->second;
    }

    /** @brief True when the rotation @p R maps the xy plane onto itself (a rotation about z): the only local frame in
     *  which the in-plane components of a 2D vector field can be constrained or coupled without its absent z. */
    inline bool is_rotation_about_z(const libMesh::RealTensorValue &R)
    {
        const libMesh::Real tol = 1e-10;
        return std::abs(R(0, 2)) < tol && std::abs(R(1, 2)) < tol && std::abs(R(2, 0)) < tol && std::abs(R(2, 1)) < tol;
    }

    /** @brief The physical components of the vector variable @p var on @p node: 3, or 2 (x, y) for the variable of a
     *  vector field on 2D elements, which has only the components of the element dimension. */
    inline unsigned int n_node_components(const libMesh::Node &node, unsigned int sys_num, unsigned int var)
    {
        return std::min(3u, node.n_comp(sys_num, var));
    }
} // namespace pytec3d
