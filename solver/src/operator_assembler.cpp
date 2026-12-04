/**
 * @file operator_assembler.cpp
 * @brief OperatorAssembler: the operators of the model and the right-hand side of a step.
 */
#include "operator_assembler.h"

#include <algorithm>
#include <map>
#include <string>
#include <utility>

#include "element_builder.h"
#include "logging.h"
#include "parallel_elements.h"
#include "pytec3d_equation_systems.h"
#include "pytec3d_model.h"
#include "time_integrator.h"
#include "variables_map.h"

namespace
{
    pyTEC3DEquationSystems &equation_systems_of(libMesh::System &system)
    {
        return static_cast<pyTEC3DEquationSystems &>(system.get_equation_systems());
    }

    NodalLoadInjectorElemByVarMap build_nodal_load_injector_map_for_system(
        const libMesh::MeshBase &mesh,
        const libMesh::ImplicitSystem &dof_system,
        const pytec3d::ModelArrays &arrays)
    {
        NodalLoadInjectorElemByVarMap nodal_load_map;

        const auto dof_nodal_load_map =
            VariablesMap::get_dof_variable_nodal_load_map_for_system(dof_system);

        for (const auto &entry : dof_nodal_load_map)
        {
            const std::string &dof_variable_name = entry.first;
            const std::string &nodal_load_array_name = entry.second;

            if (!dof_system.has_variable(dof_variable_name))
                continue;

            const pytec3d::RealArray *load_array = arrays.point_field(nodal_load_array_name);
            if (!load_array)
                continue;

            const unsigned int dof_var_num = dof_system.variable_number(dof_variable_name);
            const unsigned int sys_num = dof_system.number();
            const auto &dof_var = dof_system.variable(dof_var_num);
            const unsigned int n_components = load_array->n_components();

            // One element per loaded node (a node with a non-zero component), which adds all its components.
            std::map<libMesh::dof_id_type, libMesh::dof_id_type> local_injector_elem_by_node;
            for (const auto &elem : mesh.active_local_element_ptr_range())
            {
                if (!dof_var.active_on_subdomain(elem->subdomain_id()))
                    continue;

                for (unsigned int i = 0; i < elem->n_nodes(); ++i)
                {
                    const auto &node = elem->node_ref(i);
                    if (node.n_dofs(sys_num, dof_var_num) == 0)
                        continue;
                    const auto point = static_cast<std::size_t>(node.id());
                    bool loaded = false;
                    for (unsigned int c = 0; c < n_components && !loaded; ++c)
                        loaded = (*load_array)(point, c) != 0.0;
                    if (loaded)
                        local_injector_elem_by_node.emplace(node.id(), static_cast<libMesh::dof_id_type>(elem->id()));
                }
            }

            auto global_injector_elem_by_node = local_injector_elem_by_node;
            mesh.comm().set_union(global_injector_elem_by_node);
            auto &injector_elem_by_node = nodal_load_map[dof_variable_name];
            for (const auto &injector_entry : global_injector_elem_by_node)
                injector_elem_by_node[injector_entry.first] = injector_entry.second;
        }

        return nodal_load_map;
    }
} // namespace

const std::vector<const libMesh::Elem *> &pytec3d::OperatorAssembler::local_elements()
{
    if (local_elements_.empty())
        for (const libMesh::Elem *elem : equation_systems_of(system_).get_mesh().active_local_element_ptr_range())
            local_elements_.push_back(elem);
    return local_elements_;
}

void pytec3d::OperatorAssembler::assemble(libMesh::SparseMatrix<libMesh::Number> &keff)
{
    auto &equation_systems = equation_systems_of(system_);
    const auto &comm = equation_systems.get_mesh().comm();
    StepReport &report = equation_systems.step_report();
    if (assembled_)
    {
        pytec3d::logging::info("Reusing the operators of the model (K, C, M)");
        return;
    }
    report.element_matrices_computed = true;
    const auto &elements = local_elements();
    pytec3d::logging::ScopedTimer timer("Operators assembled (" + std::to_string(elements.size()) + " local elements)",
                                        &report.seconds_element_matrices);

    // K, C, M once, global and unconstrained (the constraints are applied to the global systems, ReducedPetscLinearSolver);
    // the static nodal and element fields kept in memory, applied at each output; the rhs bases of the
    // elements (the integrated test functions of their rhs terms), on which the loads of each step are evaluated.
    nodal_fields_.assign(elements.size(), {});
    element_fields_.assign(elements.size(), {});
    rhs_bases_.assign(elements.size(), {});
    rhs_cached_.assign(elements.size(), 0);
    libMesh::SparseMatrix<libMesh::Number> &K = keff;
    libMesh::SparseMatrix<libMesh::Number> *C = system_.have_matrix("damping") ? &system_.get_matrix("damping") : nullptr;
    libMesh::SparseMatrix<libMesh::Number> *M = system_.have_matrix("mass") ? &system_.get_matrix("mass") : nullptr;
    K.zero();
    if (C)
        C->zero();
    if (M)
        M->zero();
    bool local_damping = false, local_mass = false;

    struct Built
    {
        std::vector<libMesh::dof_id_type> dofs;
        std::vector<libMesh::DenseMatrix<libMesh::Number>> dof;
    };
    std::vector<Built> built;
    for (std::size_t begin = 0; begin < elements.size(); begin += kChunk)
    {
        const std::size_t end = std::min(elements.size(), begin + kChunk);
        built.clear();
        built.resize(end - begin);
        parallel_elements(begin, end, [&] { return ElementBuilder(&equation_systems); },
                          [&](ElementBuilder &builder, std::size_t i)
                          {
                              builder.set_element_data(elements[i]);
                              builder.build_element();
                              rhs_cached_[i] = builder.build_rhs_basis(rhs_bases_[i]) ? 1 : 0;
                              Built &out = built[i - begin];
                              system_.get_dof_map().dof_indices(elements[i], out.dofs);
                              auto &m = builder.get_matrices();
                              out.dof = std::move(m[ElementBuilder::MatricesSet::DOF_SOLUTION_MATRICES]);
                              nodal_fields_[i] = std::move(builder.static_fields(pytec3d::FieldKind::Nodal));
                              element_fields_[i] = std::move(builder.static_fields(pytec3d::FieldKind::Element));
                          });
        for (std::size_t i = begin; i < end; ++i)
        {
            Built &out = built[i - begin];
            K.add_matrix(out.dof[0], out.dofs);
            if (out.dof.size() > 1 && out.dof[1].m() > 0 && C)
            {
                C->add_matrix(out.dof[1], out.dofs);
                local_damping = true;
            }
            if (out.dof.size() > 2 && out.dof[2].m() > 0 && M)
            {
                M->add_matrix(out.dof[2], out.dofs);
                local_mass = true;
            }
        }
    }
    K.close();
    if (C)
        C->close();
    if (M)
        M->close();
    comm.max(local_damping);
    comm.max(local_mass);
    has_damping_ = local_damping;
    has_mass_ = local_mass;
    keff_c_v_ = keff_c_a_ = 0.0; // keff holds K
    assembled_ = true;
}

void pytec3d::OperatorAssembler::update_effective_matrix(libMesh::SparseMatrix<libMesh::Number> &keff, const TimeScheme &scheme)
{
    // K_eff += (c_v - c_v') C + (c_a - c_a') M: the same pattern (all the matrices have the sparsity of the DofMap).
    const libMesh::Real c_v = has_damping_ && scheme.transient() ? scheme.c_v : 0.0;
    const libMesh::Real c_a = has_mass_ && scheme.transient() ? scheme.c_a : 0.0;
    if (c_v != keff_c_v_)
        keff.add(c_v - keff_c_v_, system_.get_matrix("damping"));
    if (c_a != keff_c_a_)
        keff.add(c_a - keff_c_a_, system_.get_matrix("mass"));
    keff_c_v_ = c_v;
    keff_c_a_ = c_a;
}

void pytec3d::OperatorAssembler::set_damping_coefficient(libMesh::SparseMatrix<libMesh::Number> &keff, libMesh::Real c_v)
{
    if (c_v != keff_c_v_)
        keff.add(c_v - keff_c_v_, system_.get_matrix("damping"));
    keff_c_v_ = c_v;
    keff.close();
}

void pytec3d::OperatorAssembler::assemble_rhs(libMesh::NumericVector<libMesh::Number> &F, const TimeIntegrator &time)
{
    auto &equation_systems = equation_systems_of(system_);
    assemble_loads(F);

    // The history of the step: - C h_v - M h_a, h = hu u_n + hv v_n + ha a_n (time_step.h).
    const TimeScheme scheme = equation_systems.time_scheme();
    if (!scheme.transient())
        return;
    const auto history = [&](const char *matrix, libMesh::Real hu, libMesh::Real hv, libMesh::Real ha)
    {
        if (hu == 0.0 && hv == 0.0 && ha == 0.0)
            return;
        const std::unique_ptr<libMesh::NumericVector<libMesh::Number>> h = time.history(hu, hv, ha);
        const std::unique_ptr<libMesh::NumericVector<libMesh::Number>> t = system_.solution->zero_clone();
        system_.get_matrix(matrix).vector_mult(*t, *h);
        F.add(-1.0, *t);
    };
    if (has_damping_)
        history("damping", scheme.hu_v, scheme.hv_v, scheme.ha_v);
    if (has_mass_)
        history("mass", scheme.hu_a, scheme.hv_a, scheme.ha_a);
    F.close();
}

void pytec3d::OperatorAssembler::assemble_loads(libMesh::NumericVector<libMesh::Number> &F)
{
    auto &equation_systems = equation_systems_of(system_);
    const auto *nodal_load_map = this->nodal_load_injector_map();
    const auto &elements = local_elements();
    F.zero();

    // The element right-hand sides on the threads, added in element order.
    struct Built
    {
        std::vector<libMesh::dof_id_type> dofs;
        libMesh::DenseVector<libMesh::Number> rhs;
    };
    std::vector<Built> built;
    for (std::size_t begin = 0; begin < elements.size(); begin += kChunk)
    {
        const std::size_t end = std::min(elements.size(), begin + kChunk);
        built.clear();
        built.resize(end - begin);
        parallel_elements(begin, end,
                          [&]
                          {
                              ElementBuilder builder(&equation_systems);
                              builder.set_nodal_load_map(nodal_load_map);
                              return builder;
                          },
                          [&](ElementBuilder &builder, std::size_t i)
                          {
                              builder.set_element_data(elements[i]);
                              // The loads now on the cached geometry of the rhs (its basis), else the full evaluation.
                              if (rhs_cached_.size() == elements.size() && rhs_cached_[i])
                                  builder.build_element_rhs_from_basis(rhs_bases_[i]);
                              else
                                  builder.build_element_rhs();
                              Built &out = built[i - begin];
                              system_.get_dof_map().dof_indices(elements[i], out.dofs);
                              out.rhs = std::move(builder.get_vectors()[ElementBuilder::VectorsSet::RHS_VECTORS][0]);
                          });
        for (std::size_t i = begin; i < end; ++i)
            F.add_vector(built[i - begin].rhs, built[i - begin].dofs);
    }
    F.close();
}

const NodalLoadInjectorElemByVarMap *pytec3d::OperatorAssembler::nodal_load_injector_map()
{
    if (!nodal_load_injector_map_)
    {
        auto &equation_systems = equation_systems_of(system_);
        nodal_load_injector_map_ = std::make_unique<NodalLoadInjectorElemByVarMap>(
            build_nodal_load_injector_map_for_system(
                equation_systems.get_mesh(),
                system_,
                equation_systems.model().arrays()));
    }

    return nodal_load_injector_map_.get();
}
