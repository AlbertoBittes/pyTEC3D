/**
 * @file field_output.cpp
 * @brief The explicit systems: the nodal and element fields computed from the solution.
 */
#include "pytec3d_system.h"

#include <vector>

#include <libmesh/petsc_vector.h>

#include "element_builder.h"
#include "logging.h"
#include "parallel_elements.h"
#include "pytec3d_equation_systems.h"

pyTEC3DExplicitSystem::pyTEC3DExplicitSystem(libMesh::EquationSystems &es, const std::string &name, unsigned int number)
    : pyTEC3DSystem<libMesh::ExplicitSystem>(es, name, number)
{
    this->remove_vector("RHS");
}

namespace
{
    /** @brief The nodal or element fields of the local elements, from what the DOF system keeps of the static ones, on the
     * threads. */
    void build_field_system(pyTEC3DEquationSystems &eq_sys, const pytec3d::OperatorAssembler::StaticFields &fields, bool nodal)
    {
        const libMesh::MeshBase &mesh = eq_sys.get_mesh();
        std::vector<const libMesh::Elem *> elements;
        for (const libMesh::Elem *elem : mesh.active_local_element_ptr_range())
            elements.push_back(elem);
        if (fields.size() != elements.size())
            pytec3d::logging::error_and_abort("Static fields: not computed for the local elements of the mesh.");
        // The local array of the field system, written in place by the threads (each DOF by its only element).
        libMesh::System &system = eq_sys.get_system(pyTEC3DSystemBase::system_name_from_type(
            nodal ? pyTEC3DSystemBase::NODAL_SOLUTION : pyTEC3DSystemBase::ELEMENT_SOLUTION));
        auto &solution = libMesh::cast_ref<libMesh::PetscVector<libMesh::Number> &>(*system.solution);
        libMesh::Number *local_array = solution.get_array();
        pytec3d::parallel_elements(0, elements.size(), [&]
                          {
                              ElementBuilder builder(&eq_sys);
                              builder.set_field_output(local_array);
                              return builder;
                          },
                          [&](ElementBuilder &builder, std::size_t i)
                          {
                              builder.set_element_data(elements[i]);
                              builder.set_static_fields(&fields[i]);
                              if (nodal)
                                  builder.build_nodal_solution();
                              else
                                  builder.build_element_solution();
                          });
        solution.restore_array();
    }
} // namespace

void pyTEC3DNodalSolutionSystem::assemble_system()
{
    auto &eq_sys = this->typed_equation_systems();
    pytec3d::logging::ScopedTimer timer("Nodal fields computed", &eq_sys.step_report().seconds_nodal_fields);
    build_field_system(eq_sys, eq_sys.get_dof_solution_system().operators().nodal_fields(), true);
    this->solution->close();
}

void pyTEC3DElementSolutionSystem::assemble_system()
{
    auto &eq_sys = this->typed_equation_systems();
    pytec3d::logging::ScopedTimer timer("Element fields computed", &eq_sys.step_report().seconds_element_fields);
    build_field_system(eq_sys, eq_sys.get_dof_solution_system().operators().element_fields(), false);
    this->solution->close();
}
