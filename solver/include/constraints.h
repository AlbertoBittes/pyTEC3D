/**
 * @file constraints.h
 * @brief libMesh constraint handler for Dirichlet BCs, DOF couplings, and time-integration pins.
 *
 * GlobalConstraintsObject derives from libMesh::System::Constraint and is invoked
 * automatically each time libMesh needs to rebuild the constraint map.  It merges
 * three constraint sources (constraint_sources.h):
 *   -# Time-integration homogeneous constraints: on a static step, zero the DOFs whose fields have no row in K.
 *   -# Point/nodal Dirichlet constraints read from the "_F" point arrays of the model.
 *   -# DOF-coupling (periodic boundary) constraints derived from CP_* arrays.
 */
#pragma once

#include <libmesh/system.h>

#include "constraint_sources.h"

template <typename ImplicitSys>
class pyTEC3DDOFSystem;

/**
 * @brief Applies all boundary and coupling constraints to the DOF system.
 *
 * Registered with libMesh via System::attach_constraint_object().  On each
 * call to constrain(), the three constraint categories are collected and
 * inserted into the DofMap, then the assembler constrains element matrices
 * before scatter-adding them into the global system.
 */
template <typename ImplSystem>
class GlobalConstraintsObject
    : public libMesh::System::Constraint
{
public:
  explicit GlobalConstraintsObject(pyTEC3DDOFSystem<ImplSystem> &system);

  virtual ~GlobalConstraintsObject() = default;

  /** @brief Called by libMesh to rebuild the active constraint map. */
  void constrain() override;

  /**
   * @brief Returns true if the constraint set has changed since the last time step.
   *
   * When true the system matrix must be refactored; when false it can be reused. Compared: the constrained DOFs
   * and their rows (masters and coefficients), not the prescribed values. Other DOFs restrict the solve to the new
   * unconstrained DOFs; other rows with the same DOFs force a full factorization (the pattern may change).
   */
  bool check_update_boundary_conditions();

private:
  pytec3d::CouplingConstraints couplings_;
  pytec3d::PointConstraints points_;
  pytec3d::TimeIntegrationConstraints pins_;
  /// Constraint cache: populated on first build and whenever the time step advances.
  pytec3d::Constraints _constraint_cache;
  bool _has_constraint_cache = false;
  bool constraints_applied_ = false; ///< The linear solver has a P (apply_constraints()).
  pyTEC3DDOFSystem<ImplSystem> &system_; ///< The DOF system constrained.
};
