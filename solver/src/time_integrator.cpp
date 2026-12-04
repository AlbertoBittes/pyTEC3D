/**
 * @file time_integrator.cpp
 * @brief TimeIntegrator: the rates of the solution of a transient DOF system.
 */
#include "time_integrator.h"

#include "pytec3d_system_base.h"

namespace
{
    constexpr const char *kRateVectors[] = {pyTEC3DSystemBase::kVelocity, pyTEC3DSystemBase::kAcceleration,
                                            pyTEC3DSystemBase::kOldVelocity, pyTEC3DSystemBase::kOldAcceleration};
} // namespace

pytec3d::TimeIntegrator::TimeIntegrator(libMesh::System &system)
    : system_(system)
{
    for (const char *name : kRateVectors)
        system_.add_vector(name, true, libMesh::GHOSTED);
}

libMesh::NumericVector<libMesh::Number> &pytec3d::TimeIntegrator::old_solution() const
{
    return system_.get_vector("_transient_old_local_solution"); // libMesh TransientSystem
}

void pytec3d::TimeIntegrator::advance()
{
    const auto copy = [](libMesh::NumericVector<libMesh::Number> &to, const libMesh::NumericVector<libMesh::Number> &from)
    {
        to = from;
        to.close();
    };
    copy(old_solution(), *system_.current_local_solution);
    copy(system_.get_vector(pyTEC3DSystemBase::kOldVelocity), system_.get_vector(pyTEC3DSystemBase::kVelocity));
    copy(system_.get_vector(pyTEC3DSystemBase::kOldAcceleration), system_.get_vector(pyTEC3DSystemBase::kAcceleration));
}

void pytec3d::TimeIntegrator::update_rates(const TimeScheme &scheme)
{
    // v = c_v u + hu_v u_n + hv_v v_n + ha_v a_n, a likewise (time_step.h); zero on a static step.
    const auto &v_n = system_.get_vector(pyTEC3DSystemBase::kOldVelocity);
    const auto &a_n = system_.get_vector(pyTEC3DSystemBase::kOldAcceleration);
    const auto update = [&](libMesh::NumericVector<libMesh::Number> &x, libMesh::Real c, libMesh::Real hu, libMesh::Real hv,
                            libMesh::Real ha)
    {
        x.zero();
        if (scheme.transient())
        {
            x.add(c, *system_.current_local_solution);
            x.add(hu, old_solution());
            x.add(hv, v_n);
            x.add(ha, a_n);
        }
        x.close();
    };
    update(system_.get_vector(pyTEC3DSystemBase::kVelocity), scheme.c_v, scheme.hu_v, scheme.hv_v, scheme.ha_v);
    update(system_.get_vector(pyTEC3DSystemBase::kAcceleration), scheme.c_a, scheme.hu_a, scheme.hv_a, scheme.ha_a);
}

std::unique_ptr<libMesh::NumericVector<libMesh::Number>>
pytec3d::TimeIntegrator::history(libMesh::Real hu, libMesh::Real hv, libMesh::Real ha) const
{
    std::unique_ptr<libMesh::NumericVector<libMesh::Number>> h = system_.solution->zero_clone();
    h->add(hu, old_solution());
    h->add(hv, system_.get_vector(pyTEC3DSystemBase::kOldVelocity));
    h->add(ha, system_.get_vector(pyTEC3DSystemBase::kOldAcceleration));
    h->close();
    return h;
}

void pytec3d::TimeIntegrator::get_state(SolverState &state) const
{
    state["SOLUTION"] = point_values(system_, *system_.current_local_solution);
    state["OLD_SOLUTION"] = point_values(system_, old_solution());
    for (const char *name : kRateVectors)
        state[name] = point_values(system_, system_.get_vector(name));
}

void pytec3d::TimeIntegrator::set_state(const SolverState &state)
{
    const auto set = [&](const char *name, libMesh::NumericVector<libMesh::Number> &vector)
    { set_point_values(system_, state_vector(state, name), name, vector); };
    set("SOLUTION", *system_.solution);
    system_.update(); // current_local_solution
    set("OLD_SOLUTION", old_solution());
    for (const char *name : kRateVectors)
        set(name, system_.get_vector(name));
}
