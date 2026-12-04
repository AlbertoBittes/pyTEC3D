/**
 * @file pytec3d_system.cpp
 * @brief pyTEC3DSystem, the DOF system and its linear version.
 */
#include "pytec3d_system.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <set>
#include <utility>

#include <libmesh/enum_to_string.h>
#include <libmesh/petsc_matrix_base.h>
#include <libmesh/petsc_vector.h>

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

bool pyTEC3DLinearSystem::reduced_order_step() const
{
    const pyTEC3DEquationSystems &es = this->typed_equation_systems();
    return es.get_solver_settings().reduced_order.enabled && es.time_scheme().transient() && operators_.has_damping() &&
           !operators_.has_mass();
}

void pyTEC3DLinearSystem::report_solver_counts(const ReducedPetscLinearSolver::Counts &before)
{
    StepReport &report = this->typed_equation_systems().step_report();
    const ReducedPetscLinearSolver::Counts &now = this->reduced_linear_solver().counts();
    report.full_factorizations += now.full - before.full;
    report.numeric_factorizations += now.numeric - before.numeric;
    report.seconds_ptap += now.seconds_ptap - before.seconds_ptap;
    report.seconds_factorization += now.seconds_factorization - before.seconds_factorization;
    report.seconds_linear_solve += now.seconds_linear_solve - before.seconds_linear_solve;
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

    ReducedPetscLinearSolver &solver = this->reduced_linear_solver();
    auto &equation_systems = this->typed_equation_systems();
    const ReducedOrderSettings &reduced = equation_systems.get_solver_settings().reduced_order;
    const TimeScheme scheme = equation_systems.time_scheme();
    // Reduced order: transient first-order steps of a linear model (theta method: K + c_v C, no mass).
    const bool use_reduced = reduced_order_step();
    ReducedOrderReport &mor = report.reduced_order;
    mor.enabled = use_reduced;
    if (!reduced_model_)
        reduced_model_ = std::make_unique<KrylovReducedModel>(this->comm());
    // Another P (other constrained DOFs): the basis is of another reduced space.
    if (solver.take_rows_changed() || !reduced.enabled)
        reduced_model_->reset();

    auto *solution = libMesh::cast_ptr<libMesh::PetscVector<libMesh::Number> *>(this->solution.get());
    auto *rhs = libMesh::cast_ptr<libMesh::PetscVector<libMesh::Number> *>(this->rhs);
    auto *keff = libMesh::cast_ptr<libMesh::PetscMatrixBase<libMesh::Number> *>(this->matrix);
    // Only the reduced order uses C (use_reduced needs it): a static system has none.
    const Mat damping =
        use_reduced ? libMesh::cast_ptr<libMesh::PetscMatrixBase<libMesh::Number> *>(&this->get_matrix("damping"))->mat()
                    : nullptr;

    // A chosen shift (shift_dt > 0): the first transient step factorizes A* = K^ + s C^, s = 1 / (theta shift_dt),
    // builds the basis from that solve (A*^-1 of the reduced rhs of the step with A* lifting the Dirichlet values),
    // and is then solved on the basis as any later step. K_eff stays A*; a fallback restores the K_eff of the step.
    if (use_reduced && !reduced_model_->ready() && reduced.shift_dt > 0.0)
    {
        const libMesh::Real s = 1.0 / (this->current_time_step()->theta * reduced.shift_dt);
        auto clock = std::chrono::steady_clock::now();
        operators_.set_damping_coefficient(this->effective_matrix(), s);
        report.seconds_matrix_update += std::chrono::duration<double>(std::chrono::steady_clock::now() - clock).count();
        this->get_linear_solver()->reuse_preconditioner(false);
        const ReducedPetscLinearSolver::Counts before = solver.counts();
        solver.solve(*this->matrix, *this->solution, *this->rhs, tol, maxits);
        factorized_c_v_ = operators_.keff_c_v();
        report_solver_counts(before);
        report.factorization = pytec3d::diagnostics::factorization_report(solver.ksp());
        reduced_model_->build(solver, damping, s, reduced, mor);
        keff_pending_ = true;
        pytec3d::logging::info("Reduced order: factorization at the shift dt {:.6e} (s = {:.6e}), the step at dt {:.6e}.",
                               reduced.shift_dt, s, this->current_time_step()->dt);
    }

    bool solved_reduced = false;
    if (use_reduced && reduced_model_->ready())
    {
        keff->close();
        rhs->close();
        // P^T (F - K_eff(c) g), K_eff(c) = K_eff (as stored, coefficient keff_c_v) + (c - keff_c_v) C.
        const libMesh::Real keff_c_v = operators_.keff_c_v();
        PetscReal g_norm = 0.0;
        LibmeshPetscCall(VecNorm(solver.constraint_values(), NORM_INFINITY, &g_norm));
        if (g_norm > 0.0 && scheme.c_v != keff_c_v)
        {
            libMesh::WrappedPetsc<Vec> cg;
            LibmeshPetscCall(VecDuplicate(rhs->vec(), cg.get()));
            LibmeshPetscCall(MatMult(damping, solver.constraint_values(), cg));
            LibmeshPetscCall(VecAXPY(rhs->vec(), -(scheme.c_v - keff_c_v), cg));
        }
        solver.reduced_rhs(keff->mat(), rhs->vec(), solver.reduced_rhs());
        solved_reduced = reduced_model_->solve(solver, solver.reduced_rhs(), scheme.c_v, solver.reduced_solution(),
                                               reduced, mor);
        if (solved_reduced)
        {
            const auto clock = std::chrono::steady_clock::now();
            solver.prolong(solver.reduced_solution(), solution->vec());
            mor.seconds_reduced += std::chrono::duration<double>(std::chrono::steady_clock::now() - clock).count();
            mor.reduced = true;
            report.true_residual = mor.residual;
            report.linear_iterations = 0;
            report.linear_residual = mor.residual < 0 ? 0.0 : mor.residual;
            report.linear_reason = "REDUCED_ORDER";
            pytec3d::logging::info("Reduced-order solve: basis {} vector(s) (+{}), relative residual {:.3e}.", mor.basis_size,
                                   mor.enrichments, mor.residual);
        }
        else
        {
            mor.fallback = true;
            pytec3d::logging::info("Reduced order: residual {:.3e} above {:.1e} after {} enrichment(s): full-order solve.",
                                   mor.residual, reduced.residual_tolerance, mor.enrichments);
        }
    }

    if (!solved_reduced)
    {
        // On the unconstrained DOFs; the factorization reused, or only its numeric part, when possible. A factorization
        // kept by the reduced order may be of another K_eff: then not reused.
        if (keff_pending_)
        {
            // Back to the F of the step (the reduced attempt corrected it in place for K_eff g), then K_eff of the step.
            if (use_reduced && mor.fallback)
                operators_.assemble_rhs(*this->rhs, this->time_);
            const auto clock = std::chrono::steady_clock::now();
            operators_.update_effective_matrix(this->effective_matrix(), scheme);
            keff_pending_ = false;
            report.seconds_matrix_update += std::chrono::duration<double>(std::chrono::steady_clock::now() - clock).count();
        }
        if (factorized_c_v_ != operators_.keff_c_v())
            this->get_linear_solver()->reuse_preconditioner(false);
        const ReducedPetscLinearSolver::Counts before = solver.counts();
        const std::pair<unsigned int, libMesh::Real> rval = solver.solve(*this->matrix, *this->solution, *this->rhs, tol, maxits);
        factorized_c_v_ = operators_.keff_c_v();
        report_solver_counts(before);
        report.true_residual = pytec3d::diagnostics::relative_true_residual(solver.reduced_matrix(), solver.reduced_solution(),
                                                                            solver.reduced_rhs());
        report.factorization = pytec3d::diagnostics::factorization_report(solver.ksp());
        const auto reason = solver.get_converged_reason();
        // Store the number of linear iterations required to solve and the final residual.
        _n_linear_iterations = rval.first;
        _final_linear_residual = rval.second;
        report.linear_iterations = rval.first;
        report.linear_residual = rval.second;
        report.linear_reason = libMesh::Utility::enum_to_string(reason);
        pytec3d::logging::info("Linear solve: {} iteration(s), residual {:.3e}, true residual {:.3e}, {}.", rval.first,
                               rval.second, report.true_residual, libMesh::Utility::enum_to_string(reason));
        if (reason < 0)
            pytec3d::logging::warn("The linear solver did not converge: {}.", libMesh::Utility::enum_to_string(reason));
        if (use_reduced)
        {
            if (!reduced_model_->ready())
                reduced_model_->build(solver, damping, scheme.c_v, reduced, mor);
            else
                reduced_model_->refactorized(solver, scheme.c_v, solver.reduced_solution(), reduced, mor);
        }
    }
    this->solution->close();

    // Update the system after the solve
    this->update();

    this->get_dof_map().enforce_constraints_exactly(*this);
    this->update();
    this->update_time_derivatives();
    PetscInt local_unconstrained = 0;
    LibmeshPetscCall(VecGetLocalSize(solver.reduced_rhs(), &local_unconstrained));
    std::size_t unconstrained = static_cast<std::size_t>(local_unconstrained);
    this->comm().sum(unconstrained);
    report.unconstrained_dofs = unconstrained;
    pytec3d::diagnostics::check_linear_solve(report.factorization, report.true_residual);
}

pytec3d::ReducedOperators pyTEC3DLinearSystem::export_reduced_operators()
{
    if (this->comm().size() != 1)
        pytec3d::logging::error_and_abort("export_reduced_operators: serial runs only (one MPI rank).");
    if (!operators_.assembled())
        pytec3d::logging::error_and_abort("export_reduced_operators: solve a step first (the operators and the constraints "
                                          "are built by the first solve).");
    ReducedPetscLinearSolver &solver = this->reduced_linear_solver();
    const Mat P = solver.prolongation();
    if (!P)
        pytec3d::logging::error_and_abort("export_reduced_operators: no constraints yet.");
    const auto petsc = [this](libMesh::SparseMatrix<libMesh::Number> &m)
    {
        m.close();
        return libMesh::cast_ptr<libMesh::PetscMatrixBase<libMesh::Number> *>(&m)->mat();
    };
    const auto csr = [this](Mat A)
    {
        pytec3d::CsrMatrix out;
        PetscInt m = 0, n = 0;
        LibmeshPetscCall(MatGetSize(A, &m, &n));
        out.rows = m;
        out.cols = n;
        out.indptr.reserve(static_cast<std::size_t>(m) + 1);
        out.indptr.push_back(0);
        for (PetscInt i = 0; i < m; ++i)
        {
            PetscInt ncols = 0;
            const PetscInt *cols = nullptr;
            const PetscScalar *vals = nullptr;
            LibmeshPetscCall(MatGetRow(A, i, &ncols, &cols, &vals));
            for (PetscInt k = 0; k < ncols; ++k)
            {
                out.indices.push_back(cols[k]);
                out.values.push_back(vals[k]);
            }
            LibmeshPetscCall(MatRestoreRow(A, i, &ncols, &cols, &vals));
            out.indptr.push_back(static_cast<std::int64_t>(out.indices.size()));
        }
        return out;
    };
    const auto values = [this](Vec v)
    {
        PetscInt n = 0;
        LibmeshPetscCall(VecGetSize(v, &n));
        const PetscScalar *a = nullptr;
        LibmeshPetscCall(VecGetArrayRead(v, &a));
        std::vector<double> out(a, a + n);
        LibmeshPetscCall(VecRestoreArrayRead(v, &a));
        return out;
    };

    pytec3d::ReducedOperators out;
    const libMesh::Real keff_c_v = operators_.keff_c_v(), keff_c_a = operators_.keff_c_a();
    out.keff_c_v = keff_c_v;
    const Mat Keff = petsc(this->effective_matrix());
    Mat C = operators_.has_damping() ? petsc(this->get_matrix("damping")) : nullptr;
    Mat M = operators_.has_mass() ? petsc(this->get_matrix("mass")) : nullptr;

    // K^ = P^T K_eff P - c_v C^ - c_a M^ (K itself is held in K_eff).
    libMesh::WrappedPetsc<Mat> Kh, Ch, Mh;
    solver.reduce_matrix(Keff, Kh.get());
    if (C)
    {
        solver.reduce_matrix(C, Ch.get());
        if (keff_c_v != 0.0)
            LibmeshPetscCall(MatAXPY(Kh, -keff_c_v, Ch, DIFFERENT_NONZERO_PATTERN));
        out.C = csr(Ch);
    }
    if (M)
    {
        solver.reduce_matrix(M, Mh.get());
        if (keff_c_a != 0.0)
            LibmeshPetscCall(MatAXPY(Kh, -keff_c_a, Mh, DIFFERENT_NONZERO_PATTERN));
        out.M = csr(Mh);
    }
    out.K = csr(Kh);

    // The loads of the current arrays and the constraint terms.
    libMesh::WrappedPetsc<Vec> w, t, c;
    LibmeshPetscCall(MatCreateVecs(P, w.get(), t.get()));
    LibmeshPetscCall(VecDuplicate(t, c.get()));
    std::unique_ptr<libMesh::NumericVector<libMesh::Number>> F = this->rhs->zero_clone();
    operators_.assemble_loads(*F);
    LibmeshPetscCall(MatMultTranspose(P, libMesh::cast_ptr<libMesh::PetscVector<libMesh::Number> *>(F.get())->vec(), w));
    out.loads = values(w);
    const Vec g = solver.constraint_values();
    LibmeshPetscCall(MatMult(Keff, g, t));
    LibmeshPetscCall(VecZeroEntries(c));
    if (C)
        LibmeshPetscCall(MatMult(C, g, c));
    LibmeshPetscCall(VecAXPY(t, -keff_c_v, c));
    LibmeshPetscCall(MatMultTranspose(P, t, w));
    out.Kg = values(w);
    LibmeshPetscCall(MatMultTranspose(P, c, w));
    out.Cg = values(w);

    // What each unknown is: the global DOF (the row of P that is its column alone), its node and variable.
    PetscInt n_rows = 0, n_free = 0;
    LibmeshPetscCall(MatGetSize(P, &n_rows, &n_free));
    out.free_dofs.assign(static_cast<std::size_t>(n_free), -1);
    const libMesh::DofMap &dof_map = this->get_dof_map();
    for (PetscInt i = 0; i < n_rows; ++i)
    {
        if (dof_map.is_constrained_dof(static_cast<libMesh::dof_id_type>(i)))
            continue;
        PetscInt ncols = 0;
        const PetscInt *cols = nullptr;
        LibmeshPetscCall(MatGetRow(P, i, &ncols, &cols, nullptr));
        if (ncols == 1)
            out.free_dofs[static_cast<std::size_t>(cols[0])] = i;
        LibmeshPetscCall(MatRestoreRow(P, i, &ncols, &cols, nullptr));
    }
    std::vector<std::int64_t> node_of(static_cast<std::size_t>(n_rows), -1);
    std::vector<std::int32_t> var_of(static_cast<std::size_t>(n_rows), -1);
    std::vector<std::int32_t> comp_of(static_cast<std::size_t>(n_rows), -1);
    const unsigned int sys = this->number();
    for (unsigned int v = 0; v < this->n_vars(); ++v)
        out.variables.push_back(this->variable_name(v));
    for (const libMesh::Node *node : this->get_mesh().local_node_ptr_range())
        for (unsigned int v = 0; v < this->n_vars(); ++v)
            for (unsigned int comp = 0; comp < node->n_comp(sys, v); ++comp)
            {
                const auto dof = static_cast<std::size_t>(node->dof_number(sys, v, comp));
                node_of[dof] = static_cast<std::int64_t>(node->id());
                var_of[dof] = static_cast<std::int32_t>(v);
                comp_of[dof] = static_cast<std::int32_t>(comp);
            }
    out.dof_node.resize(out.free_dofs.size(), -1);
    out.dof_variable.resize(out.free_dofs.size(), -1);
    out.dof_component.resize(out.free_dofs.size(), -1);
    for (std::size_t j = 0; j < out.free_dofs.size(); ++j)
        if (out.free_dofs[j] >= 0)
        {
            out.dof_node[j] = node_of[static_cast<std::size_t>(out.free_dofs[j])];
            out.dof_variable[j] = var_of[static_cast<std::size_t>(out.free_dofs[j])];
            out.dof_component[j] = comp_of[static_cast<std::size_t>(out.free_dofs[j])];
        }
    return out;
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
    StepReport &report = this->typed_equation_systems().step_report();
    const bool update_matrix = this->check_update_system_matrix();
    report.system_matrix_updated |= update_matrix;
    auto clock = std::chrono::steady_clock::now();
    // With a reduced-order model the step is first solved on the basis: K_eff is updated only for a full-order solve.
    const bool defer = reduced_model_ && reduced_model_->ready() && reduced_order_step();
    if (update_matrix && defer)
        keff_pending_ = true;
    else if (update_matrix || keff_pending_)
    {
        this->operators_.update_effective_matrix(this->effective_matrix(), this->typed_equation_systems().time_scheme());
        keff_pending_ = false;
    }
    report.seconds_matrix_update += std::chrono::duration<double>(std::chrono::steady_clock::now() - clock).count();
    this->get_linear_solver()->reuse_preconditioner(!update_matrix);
    pytec3d::logging::info("Building the right-hand side");
    clock = std::chrono::steady_clock::now();
    this->operators_.assemble_rhs(*this->rhs, this->time_);
    report.seconds_rhs += std::chrono::duration<double>(std::chrono::steady_clock::now() - clock).count();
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
