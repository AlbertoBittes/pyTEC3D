/**
 * @file law_history.cpp
 * @brief LawHistory: the rates of the law outputs under dt().
 */
#include "law_history.h"

#include <memory>
#include <utility>
#include <vector>

#include <libmesh/mesh_base.h>
#include <libmesh/numeric_vector.h>

#include "element_builder.h"
#include "parallel_elements.h"
#include "pytec3d_equation_systems.h"
#include "pytec3d_system_base.h"

void pytec3d::LawHistory::update(pyTEC3DEquationSystems &equation_systems)
{
    // q' = c_v q(u) + hu_v q(u_n) + hv_v q'_n + ha_v q''_n and q'' likewise (as the DOFs): the rates of the law outputs
    // under dt(), per element; zero on a static step.
    const TimeScheme scheme = equation_systems.time_scheme();
    const libMesh::MeshBase &mesh = equation_systems.get_mesh();
    const libMesh::System &system =
        equation_systems.get_system(pyTEC3DSystemBase::system_name_from_type(pyTEC3DSystemBase::DOF_SOLUTION_SYSTEM));
    const libMesh::NumericVector<libMesh::Number> &u_start = system.get_vector("_transient_old_local_solution");
    std::vector<const libMesh::Elem *> elements;
    for (const libMesh::Elem *elem : mesh.active_local_element_ptr_range())
        elements.push_back(elem);

    // One slot per element, filled by the threads; the map is written by one thread afterwards.
    std::vector<std::unique_ptr<Rates>> computed(elements.size());
    parallel_elements(0, elements.size(), [&] { return ElementBuilder(&equation_systems); },
                      [&](ElementBuilder &builder, std::size_t i)
                      {
                          builder.set_element_data(elements[i]);
                          if (!builder.rate_residual_element())
                              return;
                          auto rates = std::make_unique<Rates>();
                          const auto old = old_rates_.find(elements[i]->id());
                          for (unsigned int d = 0; d < 2; ++d)
                          {
                              const libMesh::DenseVector<libMesh::Number> q =
                                  builder.law_output(*system.current_local_solution, d + 1);
                              const libMesh::DenseVector<libMesh::Number> q_n = builder.law_output(u_start, d + 1);
                              const auto rate = [&](libMesh::Real c, libMesh::Real hu, libMesh::Real hv, libMesh::Real ha)
                              {
                                  libMesh::DenseVector<libMesh::Number> x(q.size());
                                  if (!scheme.transient())
                                      return x;
                                  x.add(c, q);
                                  x.add(hu, q_n);
                                  if (old != old_rates_.end() && old->second.v[d].size() == x.size())
                                  {
                                      x.add(hv, old->second.v[d]);
                                      x.add(ha, old->second.a[d]);
                                  }
                                  return x;
                              };
                              rates->v[d] = rate(scheme.c_v, scheme.hu_v, scheme.hv_v, scheme.ha_v);
                              rates->a[d] = rate(scheme.c_a, scheme.hu_a, scheme.hv_a, scheme.ha_a);
                          }
                          computed[i] = std::move(rates);
                      });
    rates_.clear();
    for (std::size_t i = 0; i < elements.size(); ++i)
        if (computed[i])
            rates_.emplace(elements[i]->id(), std::move(*computed[i]));
}

void pytec3d::LawHistory::get_state(const libMesh::MeshBase &mesh, SolverState &state) const
{
    // By element id: the number of element DOFs n (0: no rates), and 8 n values, v and a of the two orders, new and old.
    const std::size_t n_elem = mesh.max_elem_id();
    std::vector<double> sizes(n_elem, 0.0);
    for (const auto *map : {&rates_, &old_rates_})
        for (const auto &[id, rates] : *map)
            sizes[id] = static_cast<double>(rates.v[0].size());
    mesh.comm().sum(sizes);
    std::vector<std::size_t> offset(n_elem + 1, 0);
    for (std::size_t e = 0; e < n_elem; ++e)
        offset[e + 1] = offset[e] + 8 * static_cast<std::size_t>(sizes[e]);
    std::vector<double> values(offset[n_elem], 0.0);
    std::size_t shift = 0;
    for (const auto *map : {&rates_, &old_rates_})
    {
        for (const auto &[id, rates] : *map)
        {
            std::size_t k = offset[id] + shift * static_cast<std::size_t>(sizes[id]);
            for (const auto *vector : {&rates.v[0], &rates.v[1], &rates.a[0], &rates.a[1]})
                for (const libMesh::Number x : vector->get_values())
                    values[k++] = x;
        }
        shift = 4;
    }
    mesh.comm().sum(values);
    state["LAW_SIZES"] = std::move(sizes);
    state["LAW_RATES"] = std::move(values);
}

void pytec3d::LawHistory::set_state(const std::vector<const libMesh::Elem *> &local_elements,
                                    const libMesh::MeshBase &mesh, const SolverState &state)
{
    const std::size_t n_elem = mesh.max_elem_id();
    const std::vector<double> &sizes = state_vector(state, "LAW_SIZES", static_cast<long long>(n_elem));
    std::vector<std::size_t> offset(n_elem + 1, 0);
    for (std::size_t e = 0; e < n_elem; ++e)
        offset[e + 1] = offset[e] + 8 * static_cast<std::size_t>(sizes[e]);
    const std::vector<double> &values = state_vector(state, "LAW_RATES", static_cast<long long>(offset[n_elem]));

    rates_.clear();
    old_rates_.clear();
    for (const libMesh::Elem *elem : local_elements)
    {
        const std::size_t n = static_cast<std::size_t>(sizes[elem->id()]);
        if (n == 0)
            continue;
        std::size_t k = offset[elem->id()];
        for (auto *map : {&rates_, &old_rates_})
        {
            Rates rates;
            for (auto *vector : {&rates.v[0], &rates.v[1], &rates.a[0], &rates.a[1]})
            {
                vector->resize(static_cast<unsigned int>(n));
                for (unsigned int i = 0; i < n; ++i)
                    (*vector)(i) = values[k++];
            }
            map->emplace(elem->id(), std::move(rates));
        }
    }
}

void pytec3d::LawHistory::add_to_residual(libMesh::dof_id_type elem_id, const TimeScheme &scheme,
                                          libMesh::DenseVector<libMesh::Number> &residual) const
{
    const auto it = old_rates_.find(elem_id);
    if (it == old_rates_.end())
        return;
    const std::array<std::array<libMesh::Real, 2>, 2> h = {{{scheme.hv_v, scheme.ha_v}, {scheme.hv_a, scheme.ha_a}}};
    for (unsigned int d = 0; d < 2; ++d)
    {
        if (it->second.v[d].size() == residual.size())
            residual.add(h[d][0], it->second.v[d]);
        if (it->second.a[d].size() == residual.size())
            residual.add(h[d][1], it->second.a[d]);
    }
}
