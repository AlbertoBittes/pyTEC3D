/**
 * @file time_integration_constraints.cpp
 * @brief TimeIntegrationConstraints: the DOFs without a row in K on a static step.
 */
#include "constraint_sources.h"

#include <unordered_set>
#include <vector>

#include <libmesh/elem.h>
#include <libmesh/mesh_base.h>

#include "model_element_types.h"
#include "pytec3d_equation_systems.h"

using libMesh::dof_id_type;
using libMesh::DofMap;
using libMesh::MeshBase;

pytec3d::Constraints pytec3d::TimeIntegrationConstraints::build()
{
    Constraints constraints;
    const auto *time_step = equation_systems_.current_time_step();
    if (time_step && time_step->transient_effects)
        return constraints;

    DofMap &dof_map = system_.get_dof_map();
    const MeshBase &mesh = equation_systems_.get_mesh();
    const auto &factory = equation_systems_.element_types();

    // A DOF is pinned when no element around it gives its field a row in K: its equation would be empty.
    std::unordered_set<dof_id_type> without_stiffness;
    std::unordered_set<dof_id_type> with_stiffness;
    std::vector<dof_id_type> dof_indices;
    for (const auto *elem : mesh.active_element_ptr_range())
    {
        const ModelElementTypes::Entry &entry = factory.get(elem->subdomain_id());
        const pytec3d::ElementType &type = *entry.type;
        for (std::size_t field = 0; field < type.spec().fields.size(); ++field)
        {
            const pytec3d::FieldSpec &spec = type.field(field);
            if (spec.kind != pytec3d::FieldKind::Dof || !pytec3d::ElementType::active(spec, entry.domain))
                continue;
            auto &target = type.has_stiffness(field, entry.domain) ? with_stiffness : without_stiffness;
            const std::string label(pytec3d::registry::info(spec.variable).label);
            dof_map.dof_indices(elem, dof_indices, system_.variable_number(label));
            target.insert(dof_indices.begin(), dof_indices.end());
        }
    }

    for (const dof_id_type dof : without_stiffness)
        if (!with_stiffness.count(dof) && dof >= dof_map.first_dof() && dof < dof_map.end_dof())
            constraints.emplace(dof, ConstraintEntry{});

    return constraints;
}
