/**
 * @file pytec3d_system.cpp
 * @brief pyTEC3DSystem, the DOF system and its linear version.
 */
#include "pytec3d_system.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <utility>

#include <libmesh/enum_to_string.h>

#include "logging.h"
#include "model_element_types.h"
#include "pytec3d_equation_systems.h"
#include "report_tables.h"
#include "solver_diagnostics.h"
#include "variables_map.h"

using libMesh::libmesh_ignore; // LibmeshPetscCall

const std::map<pyTEC3DSystemBase::SystemType, std::string> pyTEC3DSystemBase::SYSTEM_INFO_MAP = {
    {pyTEC3DSystemBase::DOF_SOLUTION_SYSTEM, "DOF Solution"},
    {pyTEC3DSystemBase::NODAL_SOLUTION, "Nodal Solution"},
    {pyTEC3DSystemBase::ELEMENT_SOLUTION, "Element Solution"},
};

const std::string &pyTEC3DSystemBase::system_name_from_type(pyTEC3DSystemBase::SystemType system_type)
{
    auto it = pyTEC3DSystemBase::SYSTEM_INFO_MAP.find(system_type);
    if (it == pyTEC3DSystemBase::SYSTEM_INFO_MAP.end())
        pytec3d::logging::error_and_abort("System type not found.");
    return it->second;
}

pyTEC3DSystemBase::SystemType pyTEC3DSystemBase::system_type_from_name(const std::string &system_name)
{
    for (const auto &pair : pyTEC3DSystemBase::SYSTEM_INFO_MAP)
        if (pair.second == system_name)
            return pair.first;

    pytec3d::logging::error_and_abort("System type not found for system name: " + system_name);
    return pyTEC3DSystemBase::NUM_SYSTEMS;
}

// ---- pyTEC3DSystem ----------------------------------------------------------------------------------------

template <typename SysLike>
pyTEC3DSystem<SysLike>::pyTEC3DSystem(libMesh::EquationSystems &es, const std::string &name, unsigned int number)
    : SysLike(es, name, number),
      system_type_(pyTEC3DSystemBase::system_type_from_name(name))
{
    this->attach_assemble_function(&pyTEC3DSystem<SysLike>::assemble_dispatch);
}

template <typename SysLike>
void pyTEC3DSystem<SysLike>::solve()
{
    SysLike::solve();
}

template <typename SysLike>
bool pyTEC3DSystem<SysLike>::is_nodal() const
{
    return system_type_ != pyTEC3DSystemBase::ELEMENT_SOLUTION;
}

template <typename SysLike>
void pyTEC3DSystem<SysLike>::post_init()
{
}

template <typename SysLike>
pyTEC3DEquationSystems &pyTEC3DSystem<SysLike>::get_pytec3d_equation_systems()
{
    return this->typed_equation_systems();
}

template <typename SysLike>
const pyTEC3DEquationSystems &pyTEC3DSystem<SysLike>::get_pytec3d_equation_systems() const
{
    return this->typed_equation_systems();
}

template <typename SysLike>
const TimeStep *pyTEC3DSystem<SysLike>::current_time_step() const
{
    return this->typed_equation_systems().current_time_step();
}

template <typename SysLike>
const TimeStep *pyTEC3DSystem<SysLike>::previous_time_step() const
{
    return this->typed_equation_systems().previous_time_step();
}

template <typename SysLike>
pyTEC3DEquationSystems &pyTEC3DSystem<SysLike>::typed_equation_systems()
{
    return static_cast<pyTEC3DEquationSystems &>(this->get_equation_systems());
}

template <typename SysLike>
const pyTEC3DEquationSystems &pyTEC3DSystem<SysLike>::typed_equation_systems() const
{
    return static_cast<const pyTEC3DEquationSystems &>(this->get_equation_systems());
}

template <typename SysLike>
void pyTEC3DSystem<SysLike>::assemble_dispatch(libMesh::EquationSystems &es, const std::string &name)
{
    auto *system = dynamic_cast<pyTEC3DSystemBase *>(&es.get_system(name));
    if (!system)
        pytec3d::logging::error_and_abort("pyTEC3DSystem::assemble_dispatch: system is not a pyTEC3DSystemBase.");
    system->assemble_system();
}

// ---- pyTEC3DDOFSystem -------------------------------------------------------------------------------------

template <typename ImplicitSys>
pyTEC3DDOFSystem<ImplicitSys>::pyTEC3DDOFSystem(libMesh::EquationSystems &es, const std::string &name, unsigned int number)
    : pyTEC3DSystem<libMesh::TransientSystem<ImplicitSys>>(es, name, number),
      operators_(*this),
      time_(*this)
{
    global_constraints_object_ = std::make_unique<GlobalConstraintsObject<ImplicitSys>>(*this);
    this->attach_constraint_object(*global_constraints_object_);
}

template <typename ImplicitSys>
pyTEC3DDOFSystem<ImplicitSys>::~pyTEC3DDOFSystem() noexcept = default;

template <typename ImplicitSys>
void pyTEC3DDOFSystem<ImplicitSys>::solve()
{
    libMesh::TransientSystem<ImplicitSys>::solve();
}

template <typename ImplicitSys>
GlobalConstraintsObject<ImplicitSys> *pyTEC3DDOFSystem<ImplicitSys>::get_global_constraints_object() const
{
    return global_constraints_object_.get();
}

template <typename ImplicitSys>
libMesh::LinearSolver<libMesh::Number> *pyTEC3DDOFSystem<ImplicitSys>::get_linear_solver() const
{
    return this->linear_solver.get();
}

template <typename ImplicitSys>
void pyTEC3DDOFSystem<ImplicitSys>::prepare_time_step_solve(const TimeStepInput &time_step)
{
    this->typed_equation_systems().prepare_time_step_solve(time_step);
}

template <typename ImplicitSys>
void pyTEC3DDOFSystem<ImplicitSys>::init_time_step(const TimeStepInput &time_step_input)
{
    this->prepare_time_step_solve(time_step_input);

    const auto *time_step = this->current_time_step();
    if (!time_step)
        pytec3d::logging::error_and_abort("pyTEC3DDOFSystem::init_time_step: time_step is null after prepare_time_step_solve.");

    if (time_step->updated)
    {
        time_.advance();
        pytec3d::logging::info("Advanced to new time step");
        pytec3d::logging::table_root(pytec3d::report::format_time_step_table(*time_step, this->typed_equation_systems().time_order()));
    }

    this->get_dof_map().swap_dof_constraints();
    this->reinit_constraints();
}

template <typename ImplicitSys>
void pyTEC3DDOFSystem<ImplicitSys>::update_time_derivatives()
{
    time_.update_rates(this->typed_equation_systems().time_scheme());
}

template <typename ImplicitSys>
void pyTEC3DDOFSystem<ImplicitSys>::get_state(pytec3d::SolverState &state) const
{
    time_.get_state(state);
}

template <typename ImplicitSys>
void pyTEC3DDOFSystem<ImplicitSys>::set_state(const pytec3d::SolverState &state)
{
    time_.set_state(state);
    state_restored_ = true;
    operators_.invalidate();
}

template <typename ImplicitSys>
void pyTEC3DDOFSystem<ImplicitSys>::assemble_operators()
{
    operators_.assemble(this->effective_matrix());
}

template <typename ImplicitSys>
bool pyTEC3DDOFSystem<ImplicitSys>::check_update_system_matrix()
{
    const bool settings_changed = solver_settings_changed_;
    const bool state_restored = std::exchange(state_restored_, false);
    if (settings_changed)
    {
        solver_settings_changed_ = false;
        // another KSP or PC type: a full factorization
        this->reduced_linear_solver().invalidate_pattern();
        pytec3d::logging::info("New linear solver settings: updating system matrix");
    }

    // the constraints are checked also with new settings: new constrained DOFs restrict the solve
    auto *bc_object = this->get_global_constraints_object();

    if (bc_object && bc_object->check_update_boundary_conditions())
    {
        pytec3d::logging::info("New constraints: updating system matrix");
        return true;
    }
    if (settings_changed)
        return true;
    if (state_restored)
    {
        pytec3d::logging::info("State restored: updating system matrix");
        return true;
    }

    bool update_matrix = false;
    const auto *current_step = this->current_time_step();
    const auto *old_step = this->previous_time_step();

    if (!current_step)
        update_matrix = true;
    else if (current_step->updated)
    {
        if (!old_step)
            update_matrix = true;
        else
        {
            // The same step size to the rounding of the step times: each time carries about eps |t|, so two dt computed
            // from them (e.g. 10.2802 - 10.2800 and 10.2804 - 10.2802) differ by a few eps |t| although the step is the
            // same; times accumulated as t += dt drift further (the relative term). Within this the factorization of the
            // previous step is kept: the matrix differs from it by less than the rounding of the data.
            const libMesh::Real eps = std::numeric_limits<libMesh::Real>::epsilon();
            const libMesh::Real dt_tolerance =
                std::max(8.0 * eps * std::max(std::abs(current_step->time), std::abs(old_step->time)),
                         1e-10 * std::max(std::abs(current_step->dt), std::abs(old_step->dt)));
            // Two static steps: the matrix (K, c_v = c_a = 0) does not depend on dt.
            const bool dt_matters = current_step->transient_effects || old_step->transient_effects;
            const bool dt_differs = dt_matters && std::abs(current_step->dt - old_step->dt) > dt_tolerance;
            const auto differs = [](libMesh::Real a, libMesh::Real b)
            { return std::abs(a - b) > std::numeric_limits<libMesh::Real>::epsilon(); };
            const bool scheme_differs = differs(current_step->theta, old_step->theta) ||
                                        differs(current_step->beta, old_step->beta) ||
                                        differs(current_step->gamma, old_step->gamma);
            const bool transient_effect_differs = current_step->transient_effects != old_step->transient_effects;
            if (dt_differs || scheme_differs || transient_effect_differs)
                update_matrix = true;
        }
    }

    if (update_matrix)
        pytec3d::logging::info("Updating system matrix for current time-step");
    else
        pytec3d::logging::info("Reusing system matrix from previous time step");

    return update_matrix;
}

template <typename ImplicitSys>
void pyTEC3DDOFSystem<ImplicitSys>::apply_constraints(bool rows_changed)
{
    this->reduced_linear_solver().set_constraints(this->get_dof_map(), rows_changed);
}

template <typename ImplicitSys>
void pyTEC3DDOFSystem<ImplicitSys>::apply_solver_settings(const SolverSettings &settings)
{
    if (!solver_config_)
        pytec3d::logging::error_and_abort("pyTEC3DDOFSystem::apply_solver_settings: the system is not initialized.");
    if (solver_config_->set_settings(settings))
        solver_settings_changed_ = true;
}

template <typename ImplicitSys>
void pyTEC3DDOFSystem<ImplicitSys>::post_init()
{
    pytec3d::logging::info("Initializing system matrix");
    this->zero_out_matrix_and_rhs = false;
    this->get_system_matrix().zero();
    pytec3d::logging::info("Setting linear solver configurations");
}

// ---- pyTEC3DLinearSystem ----------------------------------------------------------------------------------

pyTEC3DLinearSystem::pyTEC3DLinearSystem(libMesh::EquationSystems &es, const std::string &name, unsigned int number)
    : pyTEC3DDOFSystem<libMesh::LinearImplicitSystem>(es, name, number)
{
    this->linear_solver = std::make_unique<ReducedPetscLinearSolver>(es.comm());
}

pyTEC3DLinearSystem::~pyTEC3DLinearSystem() noexcept = default;

void pyTEC3DLinearSystem::add_matrices()
{
    // The system matrix holds K_eff; C and M (the transient element types) for its updates and the history of a step.
    libMesh::ImplicitSystem::add_matrices();
    const unsigned int time_order = this->typed_equation_systems().time_order();
    if (time_order >= 1)
        this->add_matrix("damping");
    if (time_order >= 2)
        this->add_matrix("mass");
}

ReducedPetscLinearSolver &pyTEC3DLinearSystem::reduced_linear_solver()
{
    auto *solver = dynamic_cast<ReducedPetscLinearSolver *>(this->linear_solver.get());
    if (!solver)
        pytec3d::logging::error_and_abort("pyTEC3DLinearSystem: the linear solver is not a ReducedPetscLinearSolver.");
    return *solver;
}

void pyTEC3DLinearSystem::solve()
{
    StepReport &report = this->typed_equation_systems().step_report();
    pytec3d::logging::ScopedTimer timer("Linear system assembled and solved", &report.seconds_solve);
    if (this->assemble_before_solve)
        // Assemble the linear system
        this->assemble();

    // Get the user-specified linear solver tolerance
    const auto [maxits, tol] = this->get_linear_solve_parameters();

    // On the unconstrained DOFs; the factorization reused, or only its numeric part, when possible.
    ReducedPetscLinearSolver &solver = this->reduced_linear_solver();
    const ReducedPetscLinearSolver::Counts before = solver.counts();
    const std::pair<unsigned int, libMesh::Real> rval = solver.solve(*this->matrix, *this->solution, *this->rhs, tol, maxits);
    report.full_factorizations += solver.counts().full - before.full;
    report.numeric_factorizations += solver.counts().numeric - before.numeric;
    report.seconds_ptap += solver.counts().seconds_ptap - before.seconds_ptap;
    report.seconds_factorization += solver.counts().seconds_factorization - before.seconds_factorization;
    report.seconds_linear_solve += solver.counts().seconds_linear_solve - before.seconds_linear_solve;
    report.true_residual = pytec3d::diagnostics::relative_true_residual(solver.reduced_matrix(), solver.reduced_solution(),
                                                                        solver.reduced_rhs());
    report.factorization = pytec3d::diagnostics::factorization_report(solver.ksp());
    this->solution->close();

    // Store the number of linear iterations required to
    // solve and the final residual.
    _n_linear_iterations = rval.first;
    _final_linear_residual = rval.second;

    // Update the system after the solve
    this->update();

    this->get_dof_map().enforce_constraints_exactly(*this);
    this->update();
    this->update_time_derivatives();
    const auto reason = solver.get_converged_reason();
    PetscInt local_unconstrained = 0;
    LibmeshPetscCall(VecGetLocalSize(solver.reduced_rhs(), &local_unconstrained));
    std::size_t unconstrained = static_cast<std::size_t>(local_unconstrained);
    this->comm().sum(unconstrained);
    report.linear_iterations = rval.first;
    report.linear_residual = rval.second;
    report.linear_reason = libMesh::Utility::enum_to_string(reason);
    report.unconstrained_dofs = unconstrained;
    pytec3d::logging::info("Linear solve: {} iteration(s), residual {:.3e}, true residual {:.3e}, {} ({} unconstrained "
                           "DOFs on this rank).",
                           rval.first, rval.second, report.true_residual, libMesh::Utility::enum_to_string(reason),
                           local_unconstrained);
    pytec3d::diagnostics::check_linear_solve(report.factorization, report.true_residual);
    if (reason < 0)
        pytec3d::logging::warn("The linear solver did not converge: {}.", libMesh::Utility::enum_to_string(reason));
}

void pyTEC3DLinearSystem::post_init()
{
    pyTEC3DDOFSystem<libMesh::LinearImplicitSystem>::post_init();

    auto *linear_solver = this->get_linear_solver();
    if (!linear_solver)
        pytec3d::logging::error_and_abort("pyTEC3DLinearSystem::post_init: PETSc linear solver not available.");
    if (this->prefix_with_name())
        linear_solver->init(this->prefix().c_str());
    else
        linear_solver->init();
    linear_solver->init_systems(*this);
    this->solver_config_ = std::make_unique<PetscSolverConfiguration>(linear_solver);
}

void pyTEC3DLinearSystem::assemble_system()
{
    // K_eff from the operators of the model (assembled once); only the right-hand side is assembled at each step.
    const bool update_matrix = this->check_update_system_matrix();
    this->typed_equation_systems().step_report().system_matrix_updated |= update_matrix;
    if (update_matrix)
        this->operators_.update_effective_matrix(this->effective_matrix(), this->typed_equation_systems().time_scheme());
    this->get_linear_solver()->reuse_preconditioner(!update_matrix);
    pytec3d::logging::info("Building the right-hand side");
    this->operators_.assemble_rhs(*this->rhs, this->time_);
}

template <typename SysType>
void pyTEC3DSystem<SysType>::init_variables()
{
    auto &equation_systems = this->typed_equation_systems();
    const ModelElementTypes &element_types = equation_systems.element_types();
    const auto type = pyTEC3DSystemBase::system_type_from_name(this->name());

    auto vars_to_subdomain_ids = VariablesMap::associate_variables_with_element_IDs(element_types, type);

    std::set<libMesh::subdomain_id_type> mesh_subdomain_ids;
    this->get_mesh().subdomain_ids(mesh_subdomain_ids);

    for (auto &pair : vars_to_subdomain_ids)
    {
        const auto &variable_string = VariablesMap::get_info_by_key(pair.first).global_label;
        auto &subdomain_ids = pair.second;
        for (auto it = subdomain_ids.begin(); it != subdomain_ids.end();)
        {
            if (!mesh_subdomain_ids.count(*it))
                it = subdomain_ids.erase(it);
            else
                ++it;
        }
        if (subdomain_ids.empty())
            continue;

        const auto &entry = element_types.get(*subdomain_ids.begin());
        const auto system_variables = VariablesMap::get_system_variables_for_element(*entry.type, entry.domain, type);
        const auto variable = std::find_if(system_variables.begin(), system_variables.end(),
                                           [&pair](const VariablesMap::SystemVariable &v)
                                           { return v.key == pair.first; });

        this->add_variable(
            variable_string,
            variable->order,
            variable->family,
            &subdomain_ids);
    }
}

template class pyTEC3DSystem<libMesh::TransientSystem<libMesh::LinearImplicitSystem>>;
template class pyTEC3DSystem<libMesh::TransientSystem<libMesh::NonlinearImplicitSystem>>;
template class pyTEC3DSystem<libMesh::ExplicitSystem>;
template class pyTEC3DDOFSystem<libMesh::LinearImplicitSystem>;
template class pyTEC3DDOFSystem<libMesh::NonlinearImplicitSystem>;
