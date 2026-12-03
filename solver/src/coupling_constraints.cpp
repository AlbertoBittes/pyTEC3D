/**
 * @file coupling_constraints.cpp
 * @brief CouplingConstraints: the DOF couplings of the CP_k node pairs.
 */
#include "constraint_sources.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <set>
#include <sstream>
#include <unordered_map>
#include <utility>

#include <libmesh/elem.h>
#include <libmesh/mesh_base.h>
#include <libmesh/point.h>

#include "augment_sparsity_on_nodes.h"
#include "constraint_rotations.h"
#include "logging.h"
#include "pytec3d_equation_systems.h"
#include "pytec3d_model.h"

using libMesh::dof_id_type;
using libMesh::Node;
using libMesh::Point;
using libMesh::Real;
using libMesh::TensorValue;

pytec3d::Constraints pytec3d::CouplingConstraints::build()
{
    Constraints constraints;
    const auto &couplings = equation_systems_.get_model_data().dof_couplings();
    if (couplings.empty())
        return constraints;
    if (same_orientation_.empty() && VariablesMap::has_edge_variable(system_))
        build_edge_orientations();
    const auto &pairs_by_cp = equation_systems_.model().get_coupling_functor()->cp_pairs_by_cp;
    if (pairs_by_cp.empty())
        return constraints;

    const auto vector_variables = VariablesMap::get_vector_variables_for_system(system_);
    const libMesh::MeshBase &mesh = equation_systems_.get_mesh();
    const unsigned int proc_id = mesh.comm().rank();
    for (const DofCoupling &coupling : couplings)
    {
        const auto pairs = pairs_by_cp.find(coupling.cp_id);
        if (coupling.variable.empty() || pairs == pairs_by_cp.end())
            continue;

        // The vector variables whose components are all coupled, then the other components one by one.
        const auto labels = VariablesMap::get_global_labels_for_label(system_, coupling.variable);
        std::set<std::string> scalars(labels.begin(), labels.end());
        std::vector<const std::pair<const std::string, std::vector<VariablesMap::VectorComponent>> *> vectors;
        for (const auto &entry : vector_variables)
        {
            const auto &components = entry.second;
            if (components.size() < 3 || !std::all_of(components.begin(), components.end(),
                                                      [&](const auto &c) { return scalars.count(c.global_label) > 0; }))
                continue;
            vectors.push_back(&entry);
            for (const auto &component : components)
                scalars.erase(component.global_label);
        }

        for (const auto &pair : pairs->second)
        {
            const Node *slave = mesh.query_node_ptr(pair.second);
            if (!slave || slave->processor_id() != proc_id)
                continue;
            const Node *master = mesh.query_node_ptr(pair.first);
            if (!master)
                logging::error_and_abort("Coupling constraint: slave node " + std::to_string(pair.second) +
                                         " found without master node " + std::to_string(pair.first) + ".");
            for (const auto *entry : vectors)
                couple_vector(*master, *slave, entry->first, entry->second, constraints);
            for (const std::string &label : scalars)
                couple_scalar(*master, *slave, label, constraints);
        }
    }
    return constraints;
}

void pytec3d::CouplingConstraints::couple_vector(const Node &master, const Node &slave, const std::string &label,
                                                 const std::vector<VariablesMap::VectorComponent> &components,
                                                 Constraints &constraints) const
{
    std::array<dof_id_type, 3> dofs_first = {
        libMesh::invalid_uint,
        libMesh::invalid_uint,
        libMesh::invalid_uint};
    std::array<dof_id_type, 3> dofs_second = {
        libMesh::invalid_uint,
        libMesh::invalid_uint,
        libMesh::invalid_uint};

    bool complete = true;
    // The variable of a vector field on 2D elements has only the in-plane components x, y (planar).
    bool planar = false;
    const unsigned int sys_num = system_.number();
    for (const auto &component : components)
    {
        if (component.var_number == libMesh::invalid_uint ||
            component.var_number >= master.n_vars(sys_num) ||
            component.var_number >= slave.n_vars(sys_num) ||
            master.n_dofs(sys_num, component.var_number) == 0 ||
            slave.n_dofs(sys_num, component.var_number) == 0)
        {
            complete = false;
            break;
        }
        const unsigned int n_first = n_node_components(master, sys_num, component.var_number);
        const unsigned int n_second = n_node_components(slave, sys_num, component.var_number);
        if (n_first != n_second)
        {
            std::ostringstream msg;
            msg << "Coupling constraint: the vector field '" << label << "' has " << n_first
                << " components on master node " << master.id() << " but " << n_second
                << " on slave node " << slave.id() << ".";
            pytec3d::logging::error_and_abort(msg.str());
        }
        if (component.dof_component >= n_first)
        {
            planar = true;
            continue;
        }

        dofs_first[component.component_index] =
            master.dof_number(sys_num, component.var_number, component.dof_component);
        dofs_second[component.component_index] =
            slave.dof_number(sys_num, component.var_number, component.dof_component);
    }

    const unsigned int n_field_components = planar ? 2 : 3;
    for (unsigned int i = 0; i < n_field_components; ++i)
    {
        if (dofs_first[i] == libMesh::invalid_uint || dofs_second[i] == libMesh::invalid_uint)
        {
            complete = false;
            break;
        }
    }
    if (!complete)
        return;

    const TensorValue<Real> first_local_to_global =
        node_rotation(equation_systems_, master.id(),
            "Coupling constraint master rotation");
    const TensorValue<Real> first_global_to_local =
        TensorValue<Real>(first_local_to_global.transpose());

    const TensorValue<Real> second_local_to_global =
        node_rotation(equation_systems_, slave.id(),
            "Coupling constraint slave rotation");

    const TensorValue<Real> transform =
        TensorValue<Real>(second_local_to_global * first_global_to_local);

    // A planar field has no z: the transform between the frames of the pair can only turn about z.
    if (planar && !is_rotation_about_z(transform))
    {
        std::ostringstream msg;
        msg << "Coupling constraint: the local frames of master node " << master.id()
            << " and slave node " << slave.id() << " differ by more than a rotation about z, "
            << "but the vector field '" << label
            << "' has only the in-plane components x, y there (2D elements).";
        pytec3d::logging::error_and_abort(msg.str());
    }

    for (unsigned int i = 0; i < n_field_components; ++i)
    {
        ConstraintEntry constraint_entry;
        for (unsigned int j = 0; j < n_field_components; ++j)
            constraint_entry.row[dofs_first[j]] =
                transform(i, j);
        constraints.emplace(dofs_second[i], constraint_entry);
    }
}

void pytec3d::CouplingConstraints::couple_scalar(const Node &master, const Node &slave, const std::string &label,
                                                 Constraints &constraints) const
{
    const unsigned int sys_num = system_.number();
    const unsigned int var_num = system_.variable_number(label);
    if (var_num >= master.n_vars(sys_num) || var_num >= slave.n_vars(sys_num) ||
        master.n_dofs(sys_num, var_num) == 0 || slave.n_dofs(sys_num, var_num) == 0)
        return;

    ConstraintEntry entry;
    Real coefficient = 1.0;
    if (VariablesMap::is_edge_variable(system_, var_num))
    {
        const auto it = same_orientation_.find({master.id(), slave.id()});
        if (it != same_orientation_.end() && !it->second)
            coefficient = -1.0;
    }
    entry.row[master.dof_number(sys_num, var_num, 0)] = coefficient;
    constraints.emplace(slave.dof_number(sys_num, var_num, 0), entry);
}

void pytec3d::CouplingConstraints::build_edge_orientations()
{
    // The CPs that couple an H(curl) variable: its DOFs carry an edge orientation.
    std::set<int> edge_cp_ids;
    for (const DofCoupling &coupling : equation_systems_.get_model_data().dof_couplings())
        if (!coupling.variable.empty())
            for (const auto &label : VariablesMap::get_global_labels_for_label(system_, coupling.variable))
                if (VariablesMap::is_edge_variable(system_, system_.variable_number(label)))
                    edge_cp_ids.insert(coupling.cp_id);
    const auto &pairs_by_cp = equation_systems_.model().get_coupling_functor()->cp_pairs_by_cp;
    if (edge_cp_ids.empty() || pairs_by_cp.empty())
        return;

    const libMesh::MeshBase &mesh = equation_systems_.get_mesh();
    const unsigned int proc_id = mesh.comm().rank();

    struct EdgeInfo
    {
        dof_id_type corner0 = libMesh::invalid_uint;
        dof_id_type corner1 = libMesh::invalid_uint;
    };
    std::unordered_map<dof_id_type, EdgeInfo> edge_info_by_midside_node;

    // Build edge-corner lookup on the distributed mesh view (owned + ghosted elements).
    for (const auto *elem : mesh.element_ptr_range())
    {
        for (const auto edge_idx : elem->edge_index_range())
        {
            const unsigned int corner0_local = elem->local_edge_node(edge_idx, 0);
            const unsigned int corner1_local = elem->local_edge_node(edge_idx, 1);
            const dof_id_type corner0 = static_cast<dof_id_type>(elem->node_id(corner0_local));
            const dof_id_type corner1 = static_cast<dof_id_type>(elem->node_id(corner1_local));

            const auto local_nodes_on_edge = elem->nodes_on_edge(edge_idx);
            for (const unsigned int local_node_idx : local_nodes_on_edge)
            {
                if (elem->is_vertex(local_node_idx))
                    continue;

                const auto node_id =
                    static_cast<dof_id_type>(elem->node_id(local_node_idx));
                edge_info_by_midside_node.emplace(node_id, EdgeInfo{corner0, corner1});
            }
        }
    }

    // Build a per-node CP label map from the already assembled CP pairs.
    // Missing labels are treated as 0 during orientation inference.
    std::unordered_map<dof_id_type, int> node_cp_label;
    for (const auto &cp_entry : pairs_by_cp)
    {
        const int cp_label = cp_entry.first;
        for (const auto &cp_pair : cp_entry.second)
        {
            node_cp_label.emplace(cp_pair.first, cp_label);
            node_cp_label.emplace(cp_pair.second, cp_label);
        }
    }

    const auto cp_of = [&node_cp_label](const dof_id_type node_id) -> int
    {
        const auto it = node_cp_label.find(node_id);
        return it == node_cp_label.end() ? 0 : it->second;
    };

    const auto order_corners_by_point =
        [&mesh](const dof_id_type c0, const dof_id_type c1) -> std::array<dof_id_type, 2>
    {
        const Node *n0 = mesh.query_node_ptr(c0);
        const Node *n1 = mesh.query_node_ptr(c1);
        if (!n0 || !n1)
        {
            std::ostringstream msg;
            msg << "Coupling constraint: missing corner node while ordering edge corners by coordinates ("
                << c0 << ", " << c1 << ").";
            pytec3d::logging::error_and_abort(msg.str());
        }

        // Match libMesh positive-edge-orientation style: compare Point coordinates.
        const Point &p0 = *n0;
        const Point &p1 = *n1;
        return (p0 > p1)
                   ? std::array<dof_id_type, 2>{c0, c1}
                   : std::array<dof_id_type, 2>{c1, c0};
    };

    for (const int cp_id : edge_cp_ids)
    {
        const auto cp_it = pairs_by_cp.find(cp_id);
        if (cp_it == pairs_by_cp.end())
            continue;

        const auto &cp_pairs = cp_it->second;

        for (const auto &pair : cp_pairs)
        {
            const Node *slave_node = mesh.query_node_ptr(pair.second);
            if (!slave_node || slave_node->processor_id() != proc_id)
                continue;

            const Node *master_node = mesh.query_node_ptr(pair.first);
            if (!master_node)
            {
                std::ostringstream msg;
                msg << "Coupling constraint: slave node " << pair.second
                    << " found without master node " << pair.first
                    << ".";
                pytec3d::logging::error_and_abort(msg.str());
            }

            bool same_edge_orientation = true;
            const auto master_it = edge_info_by_midside_node.find(pair.first);
            const auto slave_it = edge_info_by_midside_node.find(pair.second);
            if (master_it != edge_info_by_midside_node.end() &&
                slave_it != edge_info_by_midside_node.end())
            {
                const std::array<dof_id_type, 2> master_corners = order_corners_by_point(
                    master_it->second.corner0,
                    master_it->second.corner1);
                const std::array<dof_id_type, 2> slave_corners = order_corners_by_point(
                    slave_it->second.corner0,
                    slave_it->second.corner1);

                std::array<int, 3> master_tokens = {
                    cp_of(master_corners[0]),
                    cp_of(pair.first),
                    cp_of(master_corners[1]),
                };
                std::array<int, 3> slave_tokens = {
                    cp_of(slave_corners[0]),
                    cp_of(pair.second),
                    cp_of(slave_corners[1]),
                };

                const int master_corner_cp_count =
                    static_cast<int>(master_tokens[0] != 0) +
                    static_cast<int>(master_tokens[2] != 0);
                const int slave_corner_cp_count =
                    static_cast<int>(slave_tokens[0] != 0) +
                    static_cast<int>(slave_tokens[2] != 0);
                if (master_corner_cp_count == 0 && slave_corner_cp_count == 0)
                {
                    std::ostringstream msg;
                    msg << "Coupling constraint: unable to infer the edge orientation because "
                        << "no corner CP label was found for either edge in CP_ID="
                        << cp_id << " (master midside node " << pair.first
                        << ", slave midside node " << pair.second << ").";
                    pytec3d::logging::error_and_abort(msg.str());
                }

                std::array<int, 3> master_cp_sorted = master_tokens;
                std::array<int, 3> slave_cp_sorted = slave_tokens;
                std::sort(master_cp_sorted.begin(), master_cp_sorted.end());
                std::sort(slave_cp_sorted.begin(), slave_cp_sorted.end());
                if (master_cp_sorted != slave_cp_sorted)
                {
                    std::ostringstream msg;
                    msg << "Coupling constraint: incompatible edge CP token triplets for CP_ID="
                        << cp_id << " (master midside node " << pair.first
                        << ", slave midside node " << pair.second << ").";
                    pytec3d::logging::error_and_abort(msg.str());
                }

                const bool direct_match =
                    (master_tokens[0] == slave_tokens[0]) &&
                    (master_tokens[1] == slave_tokens[1]) &&
                    (master_tokens[2] == slave_tokens[2]);
                const bool reversed_match =
                    (master_tokens[0] == slave_tokens[2]) &&
                    (master_tokens[1] == slave_tokens[1]) &&
                    (master_tokens[2] == slave_tokens[0]);

                const bool direct_missing_ok =
                    !((master_tokens[0] == 0 && slave_tokens[0] == 0 && master_corners[0] != slave_corners[0]) ||
                      (master_tokens[2] == 0 && slave_tokens[2] == 0 && master_corners[1] != slave_corners[1]));
                const bool reversed_missing_ok =
                    !((master_tokens[0] == 0 && slave_tokens[2] == 0 && master_corners[0] != slave_corners[1]) ||
                      (master_tokens[2] == 0 && slave_tokens[0] == 0 && master_corners[1] != slave_corners[0]));

                const bool direct_valid = direct_match && direct_missing_ok;
                const bool reversed_valid = reversed_match && reversed_missing_ok;

                if (!direct_valid && !reversed_valid)
                {
                    std::ostringstream msg;
                    msg << "Coupling constraint: unable to infer the edge orientation from CP tokens/coordinates for CP_ID="
                        << cp_id << " (master midside node " << pair.first
                        << ", slave midside node " << pair.second
                        << "). If CP is missing on matched corners, the missing-CP corners must be the same node.";
                    pytec3d::logging::error_and_abort(msg.str());
                }

                same_edge_orientation = direct_valid;
            }

            same_orientation_[{pair.first, pair.second}] = same_edge_orientation;
        }
    }
}
