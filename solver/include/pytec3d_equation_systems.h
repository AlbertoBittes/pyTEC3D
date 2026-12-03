/**
 * @file pytec3d_equation_systems.h
 * @brief pyTEC3D extension of libMesh::EquationSystems.
 *
 * Owns the full set of solution systems (DOF Solution, Nodal Solution, Element
 * Solution), orchestrates variable initialisation, physics initialisation, and
 * the per-time-step solve sequence.
 */
#pragma once

#include <memory>
#include <string>
#include <unordered_map>

#include <libmesh/equation_systems.h>
#include <libmesh/tensor_value.h>

#include "model_data.h"
#include "model_input.h"
#include "solver_configuration.h"
#include "solver_state.h"
#include "time_step.h"

class ModelElementTypes;
class pyTEC3DSystemBase;
class pyTEC3DModel;
class pyTEC3DDOFSystemBase;

/**
 * @brief Manages all libMesh solution systems for one pyTEC3D simulation.
 *
 * Derives from libMesh::EquationSystems; belongs to a pyTEC3DModel (model()).
 * Responsible for:
 *   - Registering and configuring DOF/nodal/element solution systems.
 *   - Driving variable and physics initialisation (variable adds, mesh prepare, DOF distribute).
 *   - Executing the per-time-step solve via solve_equation_systems(), and compute_output_fields() after it.
 */
class pyTEC3DEquationSystems
    : public libMesh::EquationSystems

{
public:
    using RotationMap = std::unordered_map<libMesh::dof_id_type, libMesh::TensorValue<libMesh::Real>>;

    pyTEC3DEquationSystems(libMesh::MeshBase &mesh, pyTEC3DModel &model);

    /** @brief The model the systems belong to: its arrays and coupling functor. */
    pyTEC3DModel &model() const { return model_; }
    ~pyTEC3DEquationSystems() override;

    /** @brief Reads the model data (model_data.h) and builds the element types it selects. */
    void load_model_data(const nlohmann::json &model_data);

    /**
     * @brief Dry run of the coefficients on one element per (TYPE, MATERIAL, CONSTANT) combination of the mesh.
     *
     * Aborts, naming the element type, domain and material or constants, when a term active in the domain
     * needs a material property or real constant the model data leaves undefined.
     */
    void validate_model_data() const;

    /** @brief The model data of the loaded model. */
    const pytec3d::ModelData &get_model_data() const;

    /** @brief The solver settings of the current (or last) solve. */
    const SolverSettings &get_solver_settings() const;

    /** @brief Updates time-step state and decides whether this solve advances time. */
    void prepare_time_step_solve(const TimeStepInput &time_step);

    /** @brief Solves the DOFs of a single time step with @p settings: prepares constraints, assembles, solves. The output
     * fields are left as they are: compute_output_fields(). */
    void solve_equation_systems(const TimeStepInput &time_step, const SolverSettings &settings);

    /** @brief The nodal and element fields, and the law ranges, of the last solve. */
    void compute_output_fields();

    /** @brief The status vectors after the last solve and its time step; collective. */
    pytec3d::SolverState get_state();
    /** @brief Back to @p state: the next solve advances from its time. Collective. */
    void set_state(const pytec3d::SolverState &state);

    /** @brief Registers each system type with the EquationSystems container. */
    void configure_systems();

    /** @brief Adds physical variables to each registered system. */
    void initialize_systems();

    /** @brief Performs any post-init work that requires variables to already exist. */
    void post_initialize_systems();

    /** @brief Calls libMesh::EquationSystems::init() to distribute DOFs across the mesh. */
    void initialize_physics();

    /** @brief Returns true when the DOF system is configured as nonlinear. */
    bool uses_nonlinear_system() const;

    /** @brief Returns the active DOF solution system (linear or nonlinear). */
    pyTEC3DDOFSystemBase &get_dof_solution_system();

    /** @brief Returns the active DOF solution system (linear or nonlinear). */
    const pyTEC3DDOFSystemBase &get_dof_solution_system() const;

    /** @brief What the current (or last) time-step solve did; filled by the systems. */
    StepReport &step_report() { return step_report_; }
    const StepReport &step_report() const { return step_report_; }

    /** @brief Returns the current time-step state. */
    const TimeStep *current_time_step() const;

    /** @brief Returns the previous (already accepted) time-step state. */
    const TimeStep *previous_time_step() const;

    /** @brief True when a law is selected on an element of the grid: the DOF system is solved with Newton. */
    bool has_nonlinear_elements() const;

    /** @brief Highest time order of the element types of the model data: 0 static, 1, or 2. */
    unsigned int time_order() const;

    /** @brief Scheme of the current time step for the time order of the model (time_step.h). */
    TimeScheme time_scheme() const;

    /** @brief The element types of the model, by TYPE id; aborts before load_model_data(). */
    const ModelElementTypes &element_types() const;

    /** @brief Returns precomputed element-center local-to-global rotations keyed by element id. */
    const RotationMap &get_element_local_to_global_rotations() const;

    /** @brief Returns precomputed node local-to-global rotations keyed by node id. */
    const RotationMap &get_node_local_to_global_rotations() const;

    /**
     * @brief Takes the local-to-global rotations of the local elements and of the nodes from the arrays of the caller
     * (model_input.h: (n_cells, 9) and (n_points, 9); empty for identity).
     */
    void build_rotation_caches(const pytec3d::ConstRealArray &element_rotations, const pytec3d::ConstRealArray &node_rotations);

private:
    /** @brief The largest input of each nonlinear law per id, into the step report; warns on extrapolation. */
    void compute_law_ranges();

    pyTEC3DModel &model_;
    bool use_nonlinear_system_ = false;
    std::unique_ptr<TimeStep> time_step_;
    StepReport step_report_;
    std::unique_ptr<TimeStep> old_time_step_;
    std::unique_ptr<ModelElementTypes> element_types_;
    pytec3d::ModelData model_data_;
    SolverSettings solver_settings_;
    RotationMap element_local_to_global_rotations_;
    RotationMap node_local_to_global_rotations_;
};

