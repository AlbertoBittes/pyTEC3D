/**
 * @file pytec3d_system.h
 * @brief pyTEC3D solution system hierarchy.
 *
 * pyTEC3DSystem<SysLike> adds the pyTEC3DSystemBase interface to a libMesh system. The DOF system
 * (pyTEC3DDOFSystem, linear or nonlinear) solves the time step; the nodal and element solution systems are explicit
 * systems holding the fields computed from it (field_output.cpp). The DOF system has an OperatorAssembler (K, C, M, the
 * right-hand side), a TimeIntegrator (the rates of the solution) and, with laws, a LawHistory. The templates are
 * instantiated explicitly in pytec3d_system.cpp for the libMesh systems used here.
 */
#pragma once

#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <libmesh/explicit_system.h>
#include <libmesh/linear_implicit_system.h>
#include <libmesh/linear_solver.h>
#include <libmesh/nonlinear_implicit_system.h>
#include <libmesh/sparse_matrix.h>
#include <libmesh/transient_system.h>
#include <libmesh/wrapped_petsc.h>
#include <petscksp.h>

#include "constraints.h"
#include "krylov_reduced_model.h"
#include "law_history.h"
#include "operator_assembler.h"
#include "pytec3d_system_base.h"
#include "reduced_linear_solver.h"
#include "reduced_operators.h"
#include "solver_configuration.h"
#include "solver_state.h"
#include "time_integrator.h"
#include "time_step.h"

class pyTEC3DDOFSystemBase
{
public:
    virtual ~pyTEC3DDOFSystemBase() noexcept = default;

    virtual void init_time_step(const TimeStepInput &time_step) = 0;
    virtual void prepare_time_step_solve(const TimeStepInput &time_step) = 0;
    /** @brief Computes the time derivatives of the solution at the end of the step from the time scheme. */
    virtual void update_time_derivatives() = 0;
    /** @brief Adds to @p state the solution and its rates, at the start and at the end of the last step. */
    virtual void get_state(pytec3d::SolverState &state) const = 0;
    /** @brief Back to @p state (get_state()); the next solve computes the matrices and their factorization. */
    virtual void set_state(const pytec3d::SolverState &state) = 0;
    virtual bool check_update_system_matrix() = 0;
    /** @brief Computes the operators of the model (K, C, M), once. */
    virtual void assemble_operators() = 0;
    virtual const pytec3d::OperatorAssembler &operators() const = 0;
    virtual libMesh::LinearSolver<libMesh::Number> *get_linear_solver() const = 0;
    /** @brief The solver settings of the next solve; a change of the linear solver settings updates the system matrix. */
    virtual void apply_solver_settings(const SolverSettings &settings) = 0;
};

template <typename SysLike>
class pyTEC3DSystem
    : public SysLike,
      public pyTEC3DSystemBase
{
public:
    pyTEC3DSystem(libMesh::EquationSystems &es, const std::string &name, unsigned int number);

    void init_variables() override;
    void solve() override;
    bool is_nodal() const override;
    void post_init() override;
    void assemble_system() override = 0;

    pyTEC3DEquationSystems &get_pytec3d_equation_systems() override;
    const pyTEC3DEquationSystems &get_pytec3d_equation_systems() const override;
    const TimeStep *current_time_step() const override;
    const TimeStep *previous_time_step() const override;

protected:
    pyTEC3DEquationSystems &typed_equation_systems();
    const pyTEC3DEquationSystems &typed_equation_systems() const;

private:
    static void assemble_dispatch(libMesh::EquationSystems &es, const std::string &name);

    pyTEC3DSystemBase::SystemType system_type_ = pyTEC3DSystemBase::NUM_SYSTEMS;
};

template <typename ImplicitSys>
class pyTEC3DDOFSystem
    : public pyTEC3DSystem<libMesh::TransientSystem<ImplicitSys>>,
      public pyTEC3DDOFSystemBase
{
public:
    pyTEC3DDOFSystem(libMesh::EquationSystems &es, const std::string &name, unsigned int number);
    ~pyTEC3DDOFSystem() noexcept override;

    void prepare_time_step_solve(const TimeStepInput &time_step) override;
    void init_time_step(const TimeStepInput &time_step) override;
    void update_time_derivatives() override;
    void get_state(pytec3d::SolverState &state) const override;
    void set_state(const pytec3d::SolverState &state) override;

    void solve() override;
    void post_init() override;

    bool check_update_system_matrix() override;
    void assemble_operators() override;
    const pytec3d::OperatorAssembler &operators() const override { return operators_; }

    GlobalConstraintsObject<ImplicitSys> *get_global_constraints_object() const;
    libMesh::LinearSolver<libMesh::Number> *get_linear_solver() const override;
    void apply_solver_settings(const SolverSettings &settings) override;

    /** @brief The constraints of the DofMap to the linear solver: P and g (@p rows_changed: other rows, a new P). */
    void apply_constraints(bool rows_changed);
    /** @brief The solver of the linear systems: of the system, or of the Newton iterations. */
    virtual ReducedPetscLinearSolver &reduced_linear_solver() = 0;

protected:
    /** @brief The matrix holding K_eff = K + c_v C + c_a M: the system matrix (linear) or linear_stiffness (Newton). */
    virtual libMesh::SparseMatrix<libMesh::Number> &effective_matrix() = 0;
    std::unique_ptr<GlobalConstraintsObject<ImplicitSys>> global_constraints_object_;
    std::unique_ptr<PetscSolverConfiguration> solver_config_;
    pytec3d::OperatorAssembler operators_;
    pytec3d::TimeIntegrator time_;
    bool state_restored_ = false;          ///< set_state(): the system matrix may be the one of another step.
    bool solver_settings_changed_ = false; ///< The linear solver settings changed: update the system matrix.
};

class pyTEC3DLinearSystem : public pyTEC3DDOFSystem<libMesh::LinearImplicitSystem>
{
public:
    pyTEC3DLinearSystem(libMesh::EquationSystems &es, const std::string &name, unsigned int number);
    ~pyTEC3DLinearSystem() noexcept override;

    void add_matrices() override;
    void assemble_system() override;
    void solve() override;
    void post_init() override;
    ReducedPetscLinearSolver &reduced_linear_solver() override;

    /** @brief The constrained operators and loads of the current arrays (reduced_operators.h); serial runs only. */
    pytec3d::ReducedOperators export_reduced_operators();

protected:
    libMesh::SparseMatrix<libMesh::Number> &effective_matrix() override { return this->get_system_matrix(); }

private:
    /** @brief Reduced order possible for this step: transient, first order (C, no M), asked for. */
    bool reduced_order_step() const;
    /** @brief The factorization counts and seconds of the linear solver since @p before, into the step report. */
    void report_solver_counts(const ReducedPetscLinearSolver::Counts &before);

    std::unique_ptr<KrylovReducedModel> reduced_model_;
    /// c_v of the matrix the linear solver factorized last (NaN: none): a reused factorization must be of K_eff now.
    libMesh::Real factorized_c_v_ = std::numeric_limits<libMesh::Real>::quiet_NaN();
    /// K_eff not yet updated to the scheme of the step: the reduced order does not need it (only K_eff g, corrected
    /// with C g); a full-order solve updates it first.
    bool keff_pending_ = false;
};

class pyTEC3DNonLinearSystem : public pyTEC3DDOFSystem<libMesh::NonlinearImplicitSystem>
{
public:
    pyTEC3DNonLinearSystem(libMesh::EquationSystems &es, const std::string &name, unsigned int number);
    ~pyTEC3DNonLinearSystem() noexcept override;

    void add_matrices() override;
    void assemble_system() override;
    void assemble_jacobian_only();
    void assemble_residual_only();

    bool check_update_system_matrix() override;
    void solve() override;
    void post_init() override;
    void apply_solver_settings(const SolverSettings &settings) override;
    ReducedPetscLinearSolver &reduced_linear_solver() override;

    /** @brief As pyTEC3DDOFSystem, and the law-output rates of the new step become the old ones. */
    void init_time_step(const TimeStepInput &time_step) override;
    /** @brief As pyTEC3DDOFSystem, and the rates of the law outputs under dt() (law_history_). */
    void update_time_derivatives() override;
    /** @brief As pyTEC3DDOFSystem, and the rates of the law outputs. */
    void get_state(pytec3d::SolverState &state) const override;
    void set_state(const pytec3d::SolverState &state) override;

protected:
    libMesh::SparseMatrix<libMesh::Number> &effective_matrix() override { return this->get_matrix("linear_stiffness"); }

private:
    pytec3d::LawHistory law_history_;

    /** @brief Newton callbacks of libMesh: assemble the Jacobian and / or the residual at the current solution. */
    static void matvec_callback(const libMesh::NumericVector<libMesh::Number> &X,
                                libMesh::NumericVector<libMesh::Number> *R,
                                libMesh::SparseMatrix<libMesh::Number> *J,
                                libMesh::NonlinearImplicitSystem &S);
    static void residual_callback(const libMesh::NumericVector<libMesh::Number> &X,
                                  libMesh::NumericVector<libMesh::Number> &R,
                                  libMesh::NonlinearImplicitSystem &S);

    void assemble_system_impl(bool assemble_jacobian, bool assemble_residual);
    /** @brief The local elements with laws selected: the only ones evaluated at each Newton iteration. */
    const std::vector<const libMesh::Elem *> &law_elements();
    std::vector<const libMesh::Elem *> law_elements_;
    bool law_elements_ready_ = false;
    /** @brief Adds the current iterate, of residual norm @p residual, to the Newton history of the step report. */
    void record_newton_iterate(libMesh::Real residual);

    bool residual_ready_from_matvec_ = false;
    std::unique_ptr<libMesh::NumericVector<libMesh::Number>> previous_iterate_; ///< Of the Newton history.
    libMesh::Real full_newton_step_ = -1.0; ///< Norm of the last full Newton step, set by the solver's monitor.
};

class pyTEC3DExplicitSystem : public pyTEC3DSystem<libMesh::ExplicitSystem>
{
public:
    pyTEC3DExplicitSystem(libMesh::EquationSystems &es, const std::string &name, unsigned int number);
};

class pyTEC3DNodalSolutionSystem : public pyTEC3DExplicitSystem
{
public:
    using pyTEC3DExplicitSystem::pyTEC3DExplicitSystem;

    void assemble_system() override;
};

class pyTEC3DElementSolutionSystem : public pyTEC3DExplicitSystem
{
public:
    using pyTEC3DExplicitSystem::pyTEC3DExplicitSystem;

    void assemble_system() override;
};
