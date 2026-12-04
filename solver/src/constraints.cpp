/**
 * @file constraints.cpp
 * @brief GlobalConstraintsObject: merges the sources of constraints (constraint_sources.h) into the DofMap.
 */
#include "constraints.h"

#include <algorithm>
#include <unordered_map>
#include <vector>

#include <libmesh/mesh_base.h>

#include "logging.h"
#include "pytec3d_equation_systems.h"
#include "pytec3d_system.h"
#include "report_tables.h"

using libMesh::dof_id_type;
using libMesh::DofMap;
using libMesh::System;
using pytec3d::ConstraintEntry;

namespace
{
    std::unordered_map<dof_id_type, unsigned int> build_dof_to_variable_index_map(const System &system)
    {
        std::unordered_map<dof_id_type, unsigned int> dof_to_var_idx;
        const auto &mesh = system.get_equation_systems().get_mesh();
        const unsigned int n_vars = system.n_vars();

        // Map each local DOF to its variable index for O(1) per-constraint variable lookups.
        for (unsigned int var_num = 0; var_num < n_vars; ++var_num)
        {
            std::vector<dof_id_type> dof_indices;
            system.get_dof_map().local_variable_indices(dof_indices, mesh, var_num);
            for (const dof_id_type dof : dof_indices)
                dof_to_var_idx.emplace(dof, var_num);
        }

        return dof_to_var_idx;
    }
} // namespace

template <typename ImplSystem>
GlobalConstraintsObject<ImplSystem>::GlobalConstraintsObject(pyTEC3DDOFSystem<ImplSystem> &system)
    : couplings_(system, system.get_pytec3d_equation_systems()),
      points_(system, system.get_pytec3d_equation_systems()),
      pins_(system, system.get_pytec3d_equation_systems()),
      system_(system)
{
}

template <typename ImplSystem>
void GlobalConstraintsObject<ImplSystem>::constrain()
{
    if (!system_.is_initialized())
        return;

    pyTEC3DDOFSystem<ImplSystem> *dof_system = &system_;
    const auto *time_step = dof_system->current_time_step();
    const bool time_step_updated = !time_step || time_step->updated;

    if (!time_step_updated && _has_constraint_cache)
    {
        pytec3d::logging::info("Reusing cached DOF constraints (time step unchanged)");
        DofMap &dof_map = system_.get_dof_map();
        for (const auto &entry : _constraint_cache)
        {
            if (!dof_map.is_constrained_dof(entry.first))
                dof_map.add_constraint_row(entry.first, entry.second.row, entry.second.value, true);
        }
        return;
    }

    System &system = system_;
    DofMap &dof_map = system_.get_dof_map();
    pytec3d::logging::info("Computing nodal DOF constraints");

    const unsigned int n_vars = system.n_vars();
    const auto dof_to_var_idx = build_dof_to_variable_index_map(system);
    std::vector<std::size_t> total_constraints_per_variable(n_vars, 0);
    std::vector<std::size_t> applied_constraints_per_variable(n_vars, 0);
    std::size_t unknown_total_constraints = 0;
    std::size_t unknown_applied_constraints = 0;

    const auto count_total_for_dof = [&dof_to_var_idx,
                                      &total_constraints_per_variable,
                                      &unknown_total_constraints](const dof_id_type dof)
    {
        const auto it = dof_to_var_idx.find(dof);
        if (it == dof_to_var_idx.end())
        {
            ++unknown_total_constraints;
            return;
        }
        ++total_constraints_per_variable[it->second];
    };

    const auto count_applied_for_dof = [&dof_to_var_idx,
                                        &applied_constraints_per_variable,
                                        &unknown_applied_constraints](const dof_id_type dof)
    {
        const auto it = dof_to_var_idx.find(dof);
        if (it == dof_to_var_idx.end())
        {
            ++unknown_applied_constraints;
            return;
        }
        ++applied_constraints_per_variable[it->second];
    };

    std::unordered_map<dof_id_type, ConstraintEntry> constraints;
    const auto add_or_update_constraint = [&constraints,
                                           &count_total_for_dof](const dof_id_type dof,
                                                                 const ConstraintEntry &entry)
    {
        const auto insert_result = constraints.emplace(dof, entry);
        if (!insert_result.second)
        {
            insert_result.first->second = entry;
            return;
        }
        count_total_for_dof(dof);
    };

    auto coupling_constraints = couplings_.build();
    for (const auto &entry : coupling_constraints)
        add_or_update_constraint(entry.first, entry.second);

    auto point_constraints = points_.build();
    std::size_t overridden_couplings = 0;
    for (const auto &entry : point_constraints)
    {
        if (constraints.find(entry.first) != constraints.end() &&
            coupling_constraints.find(entry.first) != coupling_constraints.end())
        {
            ++overridden_couplings;
            pytec3d::logging::warn("Point constraint overrides coupling constraint ({}, dof={})", points_.owner(entry.first),
                                   entry.first);
        }
        add_or_update_constraint(entry.first, entry.second);
    }

    auto time_integration_constraints = pins_.build();
    for (const auto &entry : time_integration_constraints)
    {
        // A Dirichlet value wins: a DOF without stiffness in a static step may be given (e.g. a coil as T fixed on the
        // edges of a CUT_LAYER, T-phi).
        if (point_constraints.count(entry.first))
            continue;
        ConstraintEntry forced_zero = entry.second;
        forced_zero.row.clear();
        forced_zero.value = 0.0;
        add_or_update_constraint(entry.first, forced_zero);
    }

    std::size_t applied_constraints = 0;
    for (const auto &entry : constraints)
    {
        if (dof_map.is_constrained_dof(entry.first))
            continue;
        dof_map.add_constraint_row(entry.first, entry.second.row, entry.second.value, true);
        ++applied_constraints;
        count_applied_for_dof(entry.first);
    }

    const auto &comm = dof_map.comm();
    std::size_t global_time_integration_constraints = time_integration_constraints.size();
    std::size_t global_point_constraints = point_constraints.size();
    std::size_t global_coupling_constraints = coupling_constraints.size();
    std::size_t global_total_constraints = constraints.size();
    std::size_t global_applied_constraints = applied_constraints;
    for (unsigned int var_idx = 0; var_idx < n_vars; ++var_idx)
    {
        comm.sum(total_constraints_per_variable[var_idx]);
        comm.sum(applied_constraints_per_variable[var_idx]);
    }
    comm.sum(unknown_total_constraints);
    comm.sum(unknown_applied_constraints);
    comm.sum(global_time_integration_constraints);
    comm.sum(global_point_constraints);
    comm.sum(global_coupling_constraints);
    comm.sum(global_total_constraints);
    comm.sum(global_applied_constraints);

    std::vector<pytec3d::report::ConstraintVariableStat> variable_stats;
    variable_stats.reserve(n_vars);
    for (unsigned int var_idx = 0; var_idx < n_vars; ++var_idx)
    {
        const std::size_t total_count = total_constraints_per_variable[var_idx];
        const std::size_t applied_count = applied_constraints_per_variable[var_idx];
        if (total_count == 0 && applied_count == 0)
            continue;
        variable_stats.push_back({system.variable_name(var_idx), total_count, applied_count});
    }
    std::sort(variable_stats.begin(), variable_stats.end(),
              [](const pytec3d::report::ConstraintVariableStat &lhs,
                 const pytec3d::report::ConstraintVariableStat &rhs)
              {
                  if (lhs.total_count != rhs.total_count)
                      return lhs.total_count > rhs.total_count;
                  return lhs.variable_name < rhs.variable_name;
              });

    // Cache constraints for reuse in subsequent Picard iterations at the same time step.
    _constraint_cache.clear();
    _constraint_cache.insert(constraints.begin(), constraints.end());
    _has_constraint_cache = true;

    pytec3d::logging::table_root(pytec3d::report::format_constraints_summary_table(global_time_integration_constraints,
                                                                                    global_point_constraints,
                                                                                    global_coupling_constraints,
                                                                                    global_total_constraints,
                                                                                    global_applied_constraints,
                                                                                    variable_stats,
                                                                                    unknown_total_constraints,
                                                                                    unknown_applied_constraints));
}

template <typename ImplSystem>
bool GlobalConstraintsObject<ImplSystem>::check_update_boundary_conditions()
{
    DofMap &dof_map = system_.get_dof_map();
    const auto &comm = dof_map.comm();

    // Swap to bring the old constraints to the front
    dof_map.swap_dof_constraints();
    const auto constraints_map_old = dof_map.get_dof_constraints();

    // Swap back to bring the new constraints to the front
    dof_map.swap_dof_constraints();
    const auto &constraints_map_new = dof_map.get_dof_constraints();

    const auto keys_differ = [&constraints_map_new, &constraints_map_old]() -> bool
    {
        const bool has_old = !constraints_map_old.empty();
        const bool has_new = !constraints_map_new.empty();

        if (!has_old && !has_new)
            return false;

        if (has_old != has_new)
            return true;

        if (constraints_map_old.size() != constraints_map_new.size())
            return true;

        for (const auto &entry : constraints_map_new)
        {
            if (!constraints_map_old.count(entry.first))
                return true;
        }
        return false;
    };

    // The same constrained DOFs: the rows (masters and coefficients) must be the same too.
    const auto rows_differ = [&constraints_map_new, &constraints_map_old]() -> bool
    {
        for (const auto &[dof, row] : constraints_map_new)
            if (constraints_map_old.at(dof) != row)
                return true;
        return false;
    };

    bool dofs_changed = keys_differ();
    bool rows_changed = !dofs_changed && rows_differ();
    if (dofs_changed)
        pytec3d::logging::info("Boundary conditions update required: constrained DOF set changed");
    else if (rows_changed)
        pytec3d::logging::info("Boundary conditions update required: constraint rows changed");

    comm.max(dofs_changed);
    comm.max(rows_changed);

    // P and g of the reduced systems: a new P (a full factorization) for other DOFs or rows, else new values only.
    system_.apply_constraints(dofs_changed || rows_changed || !constraints_applied_);
    constraints_applied_ = true;

    return dofs_changed || rows_changed;
}

template class GlobalConstraintsObject<libMesh::LinearImplicitSystem>;
template class GlobalConstraintsObject<libMesh::NonlinearImplicitSystem>;
