/**
 * @file pytec3d_nonlinear_system.cpp
 * @brief pyTEC3DNonLinearSystem: the DOF system of a model with laws, solved with Newton.
 */
#include "pytec3d_system.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <utility>

#include <libmesh/diff_solver.h>
#include <libmesh/libmesh_exceptions.h>
#include <libmesh/newton_solver.h>
#include <libmesh/nonlinear_solver.h>
#include <libmesh/petsc_linear_solver.h>

#include "element_builder.h"
#include "logging.h"
#include "parallel_elements.h"
#include "pytec3d_equation_systems.h"
#include "solver_diagnostics.h"

namespace
{
    /** @brief Keeps the norm of each full Newton step (before the line search), for the Newton history. */
    class FullStepMonitor final : public libMesh::LinearSolutionMonitor
    {
    public:
        explicit FullStepMonitor(libMesh::Real &norm) : norm_(norm) {}
        void operator()(const libMesh::NumericVector<libMesh::Number> & /*delta_u*/, const libMesh::Real &norm_delta_u,
                        const libMesh::NumericVector<libMesh::Number> & /*u*/, const libMesh::Real & /*norm_u*/,
                        const libMesh::NumericVector<libMesh::Number> & /*residual*/,
                        const libMesh::Real & /*norm_residual*/, const unsigned int /*iteration*/) override
        {
            norm_ = norm_delta_u;
        }

    private:
        libMesh::Real &norm_;
    };

    /** @brief The Newton solver of libMesh with the linear solver of pyTEC3D (ReducedPetscLinearSolver). */
    class pyTEC3DNewtonSolver : public libMesh::NewtonSolver
    {
    public:
        explicit pyTEC3DNewtonSolver(sys_type &system)
            : libMesh::NewtonSolver(system)
        {
            _linear_solver = std::make_unique<ReducedPetscLinearSolver>(system.comm());
        }
    };
} // namespace

pyTEC3DNonLinearSystem::pyTEC3DNonLinearSystem(libMesh::EquationSystems &es, const std::string &name, unsigned int number)
    : pyTEC3DDOFSystem<libMesh::NonlinearImplicitSystem>(es, name, number)
{
    auto newton_solver = std::make_unique<pyTEC3DNewtonSolver>(*this);
    newton_solver->verbose = true;
    newton_solver->require_residual_reduction = true;
    diff_solver = std::move(newton_solver);
    this->nonlinear_solver->matvec = &pyTEC3DNonLinearSystem::matvec_callback;
    this->nonlinear_solver->residual = &pyTEC3DNonLinearSystem::residual_callback;
    // The Newton steps: homogeneous constraints, the residual projected by the assembly.
    this->reduced_linear_solver().set_homogeneous(true);
    // F - C h_v - M h_a of the step, assembled once per step (it follows the loads, not the iterate).
    this->add_vector("linear_rhs", false);
}

pyTEC3DNonLinearSystem::~pyTEC3DNonLinearSystem() noexcept = default;

ReducedPetscLinearSolver &pyTEC3DNonLinearSystem::reduced_linear_solver()
{
    auto *newton_solver = dynamic_cast<libMesh::NewtonSolver *>(this->diff_solver.get());
    auto *solver = newton_solver ? dynamic_cast<ReducedPetscLinearSolver *>(&newton_solver->get_linear_solver()) : nullptr;
    if (!solver)
        pytec3d::logging::error_and_abort("pyTEC3DNonLinearSystem: the Newton linear solver is not a ReducedPetscLinearSolver.");
    return *solver;
}

void pyTEC3DNonLinearSystem::add_matrices()
{
    // The system matrix holds the Jacobian; linear_stiffness K_eff; C and M as in the linear system.
    libMesh::ImplicitSystem::add_matrices();
    this->add_matrix("linear_stiffness");
    const unsigned int time_order = this->typed_equation_systems().time_order();
    if (time_order >= 1)
        this->add_matrix("damping");
    if (time_order >= 2)
        this->add_matrix("mass");
}

void pyTEC3DNonLinearSystem::matvec_callback(const libMesh::NumericVector<libMesh::Number> & /*X*/,
                                             libMesh::NumericVector<libMesh::Number> *R,
                                             libMesh::SparseMatrix<libMesh::Number> *J,
                                             libMesh::NonlinearImplicitSystem &S)
{
    auto *system = dynamic_cast<pyTEC3DNonLinearSystem *>(&S);
    if (!system)
        pytec3d::logging::error_and_abort("pyTEC3DNonLinearSystem::matvec_callback: system is not pyTEC3DNonLinearSystem.");
    if (R && J)
    {
        system->assemble_system();
        system->residual_ready_from_matvec_ = true;
        R->close();
        system->record_newton_iterate(R->l2_norm());
    }
    else if (J)
    {
        system->assemble_jacobian_only();
        system->residual_ready_from_matvec_ = false;
    }
    else if (R)
    {
        system->assemble_residual_only();
        system->residual_ready_from_matvec_ = false;
    }
}

void pyTEC3DNonLinearSystem::residual_callback(const libMesh::NumericVector<libMesh::Number> & /*X*/,
                                               libMesh::NumericVector<libMesh::Number> & /*R*/,
                                               libMesh::NonlinearImplicitSystem &S)
{
    auto *system = dynamic_cast<pyTEC3DNonLinearSystem *>(&S);
    if (!system)
        pytec3d::logging::error_and_abort("pyTEC3DNonLinearSystem::residual_callback: system is not pyTEC3DNonLinearSystem.");
    if (system->residual_ready_from_matvec_)
    {
        system->residual_ready_from_matvec_ = false;
        return;
    }
    system->assemble_residual_only();
}

void pyTEC3DNonLinearSystem::assemble_system_impl(bool assemble_jacobian, bool assemble_residual)
{
    auto &system = *this;
    auto &equation_systems = this->typed_equation_systems();
    const TimeScheme scheme = equation_systems.time_scheme();
    libMesh::SparseMatrix<libMesh::Number> &jacobian = system.get_system_matrix();
    libMesh::SparseMatrix<libMesh::Number> &keff = this->effective_matrix();

    if (assemble_jacobian)
    {
        const bool update_matrix = this->check_update_system_matrix();
        equation_systems.step_report().system_matrix_updated |= update_matrix;
        if (update_matrix)
            this->operators_.update_effective_matrix(this->effective_matrix(), scheme);
    }
    const auto t_assembly = std::chrono::steady_clock::now();
    if (assemble_jacobian && assemble_residual)
        pytec3d::logging::info("Building global Jacobian and residual");
    else if (assemble_jacobian)
        pytec3d::logging::info("Building global Jacobian");
    else
        pytec3d::logging::info("Building global residual");

    // The law terms of the elements with laws, on the threads: J_laws and R_laws at the current solution.
    struct Built
    {
        std::vector<libMesh::dof_id_type> dofs;
        libMesh::DenseMatrix<libMesh::Number> tangent;
        libMesh::DenseVector<libMesh::Number> residual;
    };
    const std::vector<const libMesh::Elem *> &elements = this->law_elements();
    StepReport &timing = equation_systems.step_report();
    using clock = std::chrono::steady_clock;
    const auto since = [](clock::time_point t0) { return std::chrono::duration<double>(clock::now() - t0).count(); };
    timing.law_elements = elements.size();
    auto t0 = clock::now();
    if (assemble_jacobian)
    {
        // J = K_eff + J_laws: the same pattern (the sparsity of the DofMap).
        jacobian.zero();
        jacobian.close();
        jacobian.add(1.0, keff);
    }
    timing.seconds_assembly_jacobian_init += since(t0);
    t0 = clock::now();
    if (assemble_residual)
    {
        // R = K_eff u - F (+ R_laws): the residual the Newton step u <- u - du drives to zero.
        keff.vector_mult(*system.rhs, *system.solution);
        system.rhs->add(-1.0, system.get_vector("linear_rhs"));
    }
    timing.seconds_assembly_residual_init += since(t0);
    const bool picard = equation_systems.get_solver_settings().nonlinear.picard;
    std::vector<Built> built;
    for (std::size_t begin = 0; begin < elements.size(); begin += pytec3d::kChunk)
    {
        const std::size_t end = std::min(elements.size(), begin + pytec3d::kChunk);
        built.clear();
        built.resize(end - begin);
        t0 = clock::now();
        pytec3d::parallel_elements(begin, end, [&] { return ElementBuilder(&equation_systems); },
                          [&](ElementBuilder &builder, std::size_t i)
                          {
                              const libMesh::Elem *elem = elements[i];
                              builder.set_element_data(elem);
                              builder.build_element_tangent_stiffness_residual(scheme, picard);
                              Built &out = built[i - begin];
                              system.get_dof_map().dof_indices(elem, out.dofs);
                              out.tangent = std::move(builder.get_matrices()[ElementBuilder::MatricesSet::TANGENT_STIFFNESS_MATRICES][0]);
                              out.residual = std::move(builder.get_vectors()[ElementBuilder::VectorsSet::RESIDUAL_VECTORS][0]);
                              // The stored rates of the law outputs under dt(): hv_d q'_n + ha_d q''_n (the builder adds
                              // the rest).
                              if (!scheme.transient())
                                  return;
                              law_history_.add_to_residual(elem->id(), scheme, out.residual);
                          });
        timing.seconds_assembly_elements += since(t0);
        t0 = clock::now();
        for (std::size_t i = begin; i < end; ++i)
        {
            const Built &out = built[i - begin];
            if (assemble_jacobian)
                jacobian.add_matrix(out.tangent, out.dofs);
            if (assemble_residual)
                system.rhs->add_vector(out.residual, out.dofs);
        }
        timing.seconds_assembly_insertion += since(t0);
    }
    t0 = clock::now();
    if (assemble_jacobian)
        jacobian.close();
    if (assemble_residual)
    {
        system.rhs->close();
        // P^T R at the unconstrained DOFs, 0 at the constrained ones: the residual (and its norm) of the reduced system.
        this->reduced_linear_solver().project_residual(*system.rhs);
    }
    timing.seconds_assembly_close += since(t0);
    {
        StepReport &report = equation_systems.step_report();
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_assembly).count();
        if (assemble_jacobian)
        {
            report.seconds_jacobian += dt;
            ++report.jacobian_assemblies;
        }
        else
        {
            report.seconds_residual += dt;
            ++report.residual_assemblies;
        }
    }
    if (assemble_jacobian && assemble_residual)
        pytec3d::logging::info("Newton iteration: Jacobian and residual assembled.");
}

bool pyTEC3DNonLinearSystem::check_update_system_matrix()
{
    if (this->diff_solver->total_inner_iterations() > 0)
    {
        pytec3d::logging::info("Reusing system matrix from previous time step");
        return false;
    }
    else
        return pyTEC3DDOFSystem<libMesh::NonlinearImplicitSystem>::check_update_system_matrix();
}

const std::vector<const libMesh::Elem *> &pyTEC3DNonLinearSystem::law_elements()
{
    if (!law_elements_ready_)
    {
        ElementBuilder builder(&this->typed_equation_systems());
        for (const libMesh::Elem *elem : this->operators_.local_elements())
        {
            builder.set_element_data(elem);
            if (builder.nonlinear_element())
                law_elements_.push_back(elem);
        }
        law_elements_ready_ = true;
    }
    return law_elements_;
}

void pyTEC3DNonLinearSystem::assemble_system()
{
    this->assemble_system_impl(true, true);
}

void pyTEC3DNonLinearSystem::assemble_jacobian_only()
{
    this->assemble_system_impl(true, false);
}

void pyTEC3DNonLinearSystem::assemble_residual_only()
{
    this->assemble_system_impl(false, true);
}

void pyTEC3DNonLinearSystem::init_time_step(const TimeStepInput &time_step)
{
    pyTEC3DDOFSystem<libMesh::NonlinearImplicitSystem>::init_time_step(time_step);
    if (const auto *step = this->current_time_step(); step && step->updated)
        law_history_.advance();
}

void pyTEC3DNonLinearSystem::update_time_derivatives()
{
    pyTEC3DDOFSystem<libMesh::NonlinearImplicitSystem>::update_time_derivatives();
    law_history_.update(this->typed_equation_systems());
}

void pyTEC3DNonLinearSystem::get_state(pytec3d::SolverState &state) const
{
    pyTEC3DDOFSystem<libMesh::NonlinearImplicitSystem>::get_state(state);
    law_history_.get_state(this->get_mesh(), state);
}

void pyTEC3DNonLinearSystem::set_state(const pytec3d::SolverState &state)
{
    pyTEC3DDOFSystem<libMesh::NonlinearImplicitSystem>::set_state(state);
    law_history_.set_state(this->operators_.local_elements(), this->get_mesh(), state);
    residual_ready_from_matvec_ = false;
}

void pyTEC3DNonLinearSystem::record_newton_iterate(libMesh::Real residual)
{
    std::vector<NewtonIteration> &history = this->typed_equation_systems().step_report().newton_history;
    NewtonIteration iteration;
    iteration.residual = residual;
    if (!previous_iterate_)
        previous_iterate_ = this->solution->clone();
    else
    {
        // The step from the previous iterate, line search included.
        previous_iterate_->add(-1.0, *this->solution);
        iteration.step = previous_iterate_->l2_norm();
        const libMesh::Real norm = this->solution->l2_norm();
        iteration.relative_step = norm > 0.0 ? iteration.step / norm : iteration.step;
        if (full_newton_step_ > 0.0)
            iteration.step_length = iteration.step / full_newton_step_;
        *previous_iterate_ = *this->solution;
    }
    full_newton_step_ = -1.0;
    history.push_back(iteration);
}

void pyTEC3DNonLinearSystem::solve()
{
    StepReport &report = this->typed_equation_systems().step_report();
    pytec3d::logging::ScopedTimer timer("Nonlinear system solved", &report.seconds_solve);
    previous_iterate_.reset();
    full_newton_step_ = -1.0;
    const ReducedPetscLinearSolver::Counts before = this->reduced_linear_solver().counts();
    this->operators_.assemble_rhs(this->get_vector("linear_rhs"), this->time_);
    // libMesh throws on an unrecoverable failure (line search, residual not finite), the same on every rank: reported
    // as the result of the step, as the other failures.
    bool unrecoverable = false;
    const std::unique_ptr<libMesh::NumericVector<libMesh::Number>> start = this->solution->clone();
    try
    {
        libMesh::NonlinearImplicitSystem::solve();
    }
    catch (const libMesh::ConvergenceFailure &)
    {
        unrecoverable = true;
        residual_ready_from_matvec_ = false;
    }
    // A failed factorization can leave NaN: back to the start of the solve, so that it can be tried again.
    if (!std::isfinite(this->solution->l2_norm()))
    {
        unrecoverable = true;
        *this->solution = *start;
        this->solution->close();
    }
    this->update();
    const ReducedPetscLinearSolver::Counts &after = this->reduced_linear_solver().counts();
    report.full_factorizations += after.full - before.full;
    report.numeric_factorizations += after.numeric - before.numeric;
    report.seconds_ptap += after.seconds_ptap - before.seconds_ptap;
    report.seconds_factorization += after.seconds_factorization - before.seconds_factorization;
    report.seconds_linear_solve += after.seconds_linear_solve - before.seconds_linear_solve;
    // The last iterate: libMesh stops after the residual of the last step, without assembling the Jacobian again.
    if (previous_iterate_)
    {
        this->rhs->close();
        record_newton_iterate(this->rhs->l2_norm());
        if (report.newton_history.size() >= 2 &&
            report.newton_history.back().step == 0.0) // converged at the start of an iteration: no new iterate
            report.newton_history.pop_back();
    }
    previous_iterate_.reset();
    this->update_time_derivatives();
    if (auto *newton_solver = dynamic_cast<libMesh::NewtonSolver *>(this->diff_solver.get()))
        if (auto *petsc_solver = dynamic_cast<libMesh::PetscLinearSolver<libMesh::Number> *>(
                &newton_solver->get_linear_solver()))
            report.factorization = pytec3d::diagnostics::factorization_report(petsc_solver->ksp());
    pytec3d::diagnostics::check_linear_solve(report.factorization, -1.0);

    const unsigned int result = diff_solver->solve_result();
    std::string reasons;
    for (const auto &[flag, text] : std::initializer_list<std::pair<unsigned int, const char *>>{
             {libMesh::DiffSolver::CONVERGED_ABSOLUTE_RESIDUAL, "absolute residual"},
             {libMesh::DiffSolver::CONVERGED_RELATIVE_RESIDUAL, "relative residual"},
             {libMesh::DiffSolver::CONVERGED_ABSOLUTE_STEP, "absolute step"},
             {libMesh::DiffSolver::CONVERGED_RELATIVE_STEP, "relative step"},
             {libMesh::DiffSolver::DIVERGED_MAX_NONLINEAR_ITERATIONS, "maximum iterations reached"},
             {libMesh::DiffSolver::DIVERGED_BACKTRACKING_FAILURE, "line search failed"},
             {libMesh::DiffSolver::DIVERGED_LINEAR_SOLVER_FAILURE, "linear solver failed"},
             {libMesh::DiffSolver::DIVERGED_NO_REASON, "diverged"}})
        if (result & flag)
            reasons += (reasons.empty() ? "" : ", ") + std::string(text);
    const bool linear_failed = after.failed != before.failed; // libMesh does not stop the iterations on it
    for (const auto &[failed, text] : {std::make_pair(unrecoverable, "diverged"), std::make_pair(linear_failed, "linear solver failed")})
        if (failed && reasons.find(text) == std::string::npos)
            reasons += (reasons.empty() ? "" : ", ") + std::string(text);
    report.newton_iterations = diff_solver->total_outer_iterations();
    report.linear_iterations = diff_solver->total_inner_iterations(); // libMesh counts them per solve
    report.newton_result = reasons.empty() ? "no convergence test met" : reasons;
    pytec3d::logging::info("Newton: {} iteration(s), {} linear iteration(s); {}.", report.newton_iterations,
                           report.linear_iterations, report.newton_result);
    if (unrecoverable || linear_failed || result >= libMesh::DiffSolver::DIVERGED_NO_REASON)
        pytec3d::logging::warn("The Newton solver did not converge ({}); the solution is the last iterate.", reasons);
}

void pyTEC3DNonLinearSystem::post_init()
{
    pyTEC3DDOFSystem<libMesh::NonlinearImplicitSystem>::post_init();

    auto *newton_solver = dynamic_cast<libMesh::NewtonSolver *>(this->diff_solver.get());
    if (!newton_solver)
        pytec3d::logging::error_and_abort("pyTEC3DNonLinearSystem::post_init: Newton solver not available.");
    newton_solver->linear_solution_monitor = std::make_unique<FullStepMonitor>(full_newton_step_);

    this->solver_config_ = std::make_unique<PetscSolverConfiguration>(&newton_solver->get_linear_solver(), true);
}

void pyTEC3DNonLinearSystem::apply_solver_settings(const SolverSettings &settings)
{
    pyTEC3DDOFSystem<libMesh::NonlinearImplicitSystem>::apply_solver_settings(settings);

    auto *newton_solver = dynamic_cast<libMesh::NewtonSolver *>(this->diff_solver.get());
    if (!newton_solver)
        pytec3d::logging::error_and_abort("pyTEC3DNonLinearSystem::apply_solver_settings: Newton solver not available.");
    // The tolerances and limits through the parameters libMesh copies into the solver at every solve
    // (NonlinearImplicitSystem::set_solver_parameters), the others on the solver itself.
    const NewtonSettings &newton = settings.nonlinear;
    libMesh::Parameters &parameters = this->get_equation_systems().parameters;
    parameters.set<unsigned int>("nonlinear solver maximum iterations") = newton.max_iterations;
    parameters.set<libMesh::Real>("nonlinear solver absolute residual tolerance") = newton.absolute_residual_tolerance;
    parameters.set<libMesh::Real>("nonlinear solver relative residual tolerance") = newton.relative_residual_tolerance;
    parameters.set<libMesh::Real>("nonlinear solver absolute step tolerance") = newton.absolute_step_tolerance;
    parameters.set<libMesh::Real>("nonlinear solver relative step tolerance") = newton.relative_step_tolerance;
    newton_solver->require_residual_reduction = newton.require_residual_reduction;
    newton_solver->require_finite_residual = newton.require_finite_residual;
    newton_solver->brent_line_search = newton.brent_line_search;
    newton_solver->minsteplength = newton.minimum_step_length;
    newton_solver->linear_tolerance_multiplier = newton.linear_tolerance_multiplier;
    newton_solver->continue_after_max_iterations = newton.continue_after_max_iterations;
    newton_solver->continue_after_backtrack_failure = newton.continue_after_backtrack_failure;
    newton_solver->verbose = newton.verbose;
}
