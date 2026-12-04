/**
 * @file point_constraints.cpp
 * @brief PointConstraints: the Dirichlet values of the "_F" point arrays.
 */
#include "constraint_sources.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <sstream>
#include <unordered_set>
#include <utility>

#include <libmesh/elem.h>
#include <libmesh/mesh_base.h>
#include <libmesh/vector_value.h>

#include "constraint_rotations.h"
#include "logging.h"
#include "pytec3d_equation_systems.h"
#include "pytec3d_model.h"

using libMesh::dof_id_type;
using libMesh::Node;
using libMesh::Real;
using libMesh::TensorValue;
using libMesh::VectorValue;

struct pytec3d::PointConstraints::NodalVector
{
    const Node &node;
    const std::string &label;
    const std::vector<VariablesMap::VectorComponent> &components;
    unsigned int max_components = 0;
    /// The variable of a vector field on 2D elements has only the in-plane components x, y on its nodes.
    bool planar = false;
    std::array<dof_id_type, 3> dofs{libMesh::invalid_uint, libMesh::invalid_uint, libMesh::invalid_uint};
    std::array<Real, 3> values{std::numeric_limits<Real>::quiet_NaN(), std::numeric_limits<Real>::quiet_NaN(),
                               std::numeric_limits<Real>::quiet_NaN()};

    NodalVector(const libMesh::System &system, const Node &node_in, const std::string &label_in,
                const std::vector<VariablesMap::VectorComponent> &components_in, const RealArray &array)
        : node(node_in), label(label_in), components(components_in),
          max_components(std::min<unsigned int>(3, components_in.size()))
    {
        const unsigned int sys_num = system.number();
        for (unsigned int i = 0; i < max_components; ++i)
        {
            const auto &component = components[i];
            if (component.var_number == libMesh::invalid_uint || component.var_number >= node.n_vars(sys_num) ||
                node.n_dofs(sys_num, component.var_number) == 0)
                continue;
            if (component.dof_component >= n_node_components(node, sys_num, component.var_number))
            {
                planar = true; // the z component of _F does not apply there
                continue;
            }
            if (component.component_index >= array.n_components())
                continue;
            dofs[component.component_index] = node.dof_number(sys_num, component.var_number, component.dof_component);
            values[component.component_index] = array(static_cast<std::size_t>(node.id()), component.component_index);
        }
    }

    bool free(unsigned int i) const { return dofs[i] != libMesh::invalid_uint; }
    unsigned int n_field_components() const { return planar ? 2 : 3; }
};

std::string pytec3d::PointConstraints::owner(dof_id_type dof) const
{
    const auto it = owners_.find(dof);
    if (it == owners_.end())
        return "node=<unknown>, variable=<unknown>";
    return "node=" + std::to_string(it->second.first) + ", variable=" + system_.variable_name(it->second.second);
}

void pytec3d::PointConstraints::add(Constraints &constraints, dof_id_type dof, ConstraintEntry entry, const Node &node,
                                    unsigned int var_number)
{
    if (constraints.emplace(dof, std::move(entry)).second)
        owners_[dof] = {node.id(), var_number};
}

pytec3d::Constraints pytec3d::PointConstraints::build()
{
    Constraints constraints;
    owners_.clear();
    const ModelArrays &arrays = equation_systems_.model().arrays();

    const auto vector_variables = VariablesMap::get_vector_variables_for_system(system_);
    std::unordered_map<std::string, const RealArray *> vector_arrays;
    std::unordered_set<unsigned int> vector_var_numbers;
    for (const auto &[label, components] : vector_variables)
    {
        vector_arrays.emplace(label, arrays.point_field("_" + label));
        for (const auto &component : components)
            vector_var_numbers.insert(component.var_number);
    }

    struct ScalarArray
    {
        unsigned int var_number;
        const RealArray *array;
        unsigned int component_index;
    };
    std::vector<ScalarArray> scalar_arrays;
    for (unsigned int var_num = 0; var_num < system_.n_vars(); ++var_num)
    {
        if (vector_var_numbers.count(var_num))
            continue;
        const std::string &var_name = system_.variable_name(var_num);
        const GlobalVariableName global_var = VariablesMap::get_key_by_predicate_one(
            [&var_name](const VariableInfo &info) { return info.global_label == var_name; });
        // An edge variable has one value per edge node, in a fixed component of its array.
        const unsigned int component = VariablesMap::is_edge_variable(system_, var_num)
                                           ? VariablesMap::edge_constraint_component
                                           : VariablesMap::get_info_by_key(global_var).component_index;
        scalar_arrays.push_back({var_num, arrays.point_field(VariablesMap::constraint_array_name(system_, var_num)), component});
    }

    const unsigned int sys_num = system_.number();
    for (const auto &node : equation_systems_.get_mesh().local_node_ptr_range())
    {
        for (const auto &[label, components] : vector_variables)
            if (const RealArray *array = vector_arrays.at(label))
                constrain_vector(NodalVector(system_, *node, label, components, *array), constraints);

        for (const ScalarArray &scalar : scalar_arrays)
        {
            if (!scalar.array || scalar.var_number >= node->n_vars(sys_num) || node->n_dofs(sys_num, scalar.var_number) == 0 ||
                scalar.component_index >= scalar.array->n_components())
                continue;
            ConstraintEntry entry;
            entry.value = (*scalar.array)(static_cast<std::size_t>(node->id()), scalar.component_index);
            if (!std::isnan(entry.value))
                add(constraints, node->dof_number(sys_num, scalar.var_number, 0), entry, *node, scalar.var_number);
        }
    }
    return constraints;
}

void pytec3d::PointConstraints::constrain_vector(const NodalVector &vector, Constraints &constraints)
{
    std::array<unsigned int, 3> constrained{};
    unsigned int n_constrained = 0;
    for (unsigned int i = 0; i < vector.max_components; ++i)
        if (!std::isnan(vector.values[i]))
            constrained[n_constrained++] = i;
    if (n_constrained == 0)
        return;

    const TensorValue<Real> local_to_global = node_rotation(equation_systems_, vector.node.id(), "Point constraint rotation");
    const TensorValue<Real> global_to_local(local_to_global.transpose());
    // A planar field has no z: its local frame can only turn about z.
    if (vector.planar && !is_rotation_about_z(local_to_global))
        logging::error_and_abort("Point constraint: node " + std::to_string(vector.node.id()) +
                                 " has a local frame that is not a rotation about z, but the vector field '" + vector.label +
                                 "' has only the in-plane components x, y there (2D elements).");

    // All the components (3, or x and y of a planar field): the rotated values, no linear dependence to care about.
    bool all = vector.max_components == 3;
    for (unsigned int i = 0; i < vector.n_field_components(); ++i)
        all = all && vector.free(i) && !std::isnan(vector.values[i]);
    if (all)
        constrain_all(vector, local_to_global, constraints);
    else if (n_constrained != 2 || !constrain_two(vector, global_to_local, {constrained[0], constrained[1]}, constraints))
        for (unsigned int k = 0; k < n_constrained; ++k)
            constrain_one(vector, global_to_local, constrained[k], constraints);
}

void pytec3d::PointConstraints::constrain_all(const NodalVector &vector, const TensorValue<Real> &local_to_global,
                                              Constraints &constraints)
{
    const VectorValue<Real> local(vector.values[0], vector.values[1], vector.planar ? 0.0 : vector.values[2]);
    const VectorValue<Real> global(local_to_global * local);
    for (unsigned int i = 0; i < vector.n_field_components(); ++i)
    {
        ConstraintEntry entry;
        entry.value = global(i);
        add(constraints, vector.dofs[i], entry, vector.node, vector.components[i].var_number);
    }
}

bool pytec3d::PointConstraints::constrain_two(const NodalVector &vector, const TensorValue<Real> &R,
                                              const std::array<unsigned int, 2> &eq, Constraints &constraints)
{
    // The two free DOFs that give the two equations best (largest determinant).
    Real best = 0.0;
    std::array<unsigned int, 2> slaves{0, 0};
    for (unsigned int a = 0; a < vector.max_components; ++a)
        for (unsigned int b = a + 1; b < vector.max_components; ++b)
        {
            if (!vector.free(a) || !vector.free(b) || constraints.count(vector.dofs[a]) || constraints.count(vector.dofs[b]))
                continue;
            const Real det = std::abs(R(eq[0], a) * R(eq[1], b) - R(eq[0], b) * R(eq[1], a));
            if (det > best)
            {
                best = det;
                slaves = {a, b};
            }
        }
    if (best < std::numeric_limits<Real>::epsilon())
        return false;

    const Real a00 = R(eq[0], slaves[0]), a01 = R(eq[0], slaves[1]);
    const Real a10 = R(eq[1], slaves[0]), a11 = R(eq[1], slaves[1]);
    const Real det = a00 * a11 - a01 * a10;
    const Real inverse[2][2] = {{a11 / det, -a01 / det}, {-a10 / det, a00 / det}};
    for (unsigned int k = 0; k < 2; ++k)
    {
        ConstraintEntry entry;
        for (unsigned int j = 0; j < vector.max_components; ++j)
            if (j != slaves[0] && j != slaves[1] && vector.free(j))
                entry.row[vector.dofs[j]] = -(inverse[k][0] * R(eq[0], j) + inverse[k][1] * R(eq[1], j));
        entry.value = inverse[k][0] * vector.values[eq[0]] + inverse[k][1] * vector.values[eq[1]];
        add(constraints, vector.dofs[slaves[k]], entry, vector.node, vector.components[slaves[k]].var_number);
    }
    return true;
}

void pytec3d::PointConstraints::constrain_one(const NodalVector &vector, const TensorValue<Real> &R, unsigned int eq,
                                              Constraints &constraints)
{
    // The DOF of the component itself, or the one with the largest coefficient.
    const Real tol = std::numeric_limits<Real>::epsilon();
    unsigned int pivot = eq;
    if (!vector.free(pivot) || std::abs(R(eq, pivot)) < tol)
    {
        Real best = 0.0;
        for (unsigned int j = 0; j < vector.max_components; ++j)
            if (vector.free(j) && std::abs(R(eq, j)) > best)
            {
                best = std::abs(R(eq, j));
                pivot = j;
            }
    }
    const Real coefficient = R(eq, pivot);
    if (!vector.free(pivot) || std::abs(coefficient) < tol)
        return;

    ConstraintEntry entry;
    for (unsigned int j = 0; j < vector.max_components; ++j)
        if (j != pivot && vector.free(j))
            entry.row[vector.dofs[j]] = -R(eq, j) / coefficient;
    entry.value = vector.values[eq] / coefficient;
    add(constraints, vector.dofs[pivot], entry, vector.node, vector.components[pivot].var_number);
}
