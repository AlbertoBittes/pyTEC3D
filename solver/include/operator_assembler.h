/**
 * @file operator_assembler.h
 * @brief OperatorAssembler: the global operators K, C, M of the model, assembled once, and the right-hand side of a step.
 */
#pragma once

#include <memory>
#include <vector>

#include <libmesh/elem.h>
#include <libmesh/implicit_system.h>
#include <libmesh/libmesh_common.h>
#include <libmesh/numeric_vector.h>
#include <libmesh/sparse_matrix.h>

#include "element_evaluator.h"
#include "pytec3d_system_base.h"
#include "time_step.h"

namespace pytec3d
{
    class TimeIntegrator;

    /**
     * @brief K, C, M of a DOF system (global and unconstrained: the constraints are applied by ReducedPetscLinearSolver),
     * the matrix K_eff = K + c_v C + c_a M of a step, its right-hand side, and the static fields of the elements.
     *
     * K is assembled into K_eff, the matrix the system gives; C and M into its matrices "damping" and "mass", if any.
     */
    class OperatorAssembler
    {
    public:
        /// The static nodal / element fields of each local element (in the order of local_elements()).
        using StaticFields = std::vector<ElementEvaluator::StaticFields>;

        explicit OperatorAssembler(libMesh::ImplicitSystem &system) : system_(system) {}

        /** @brief The active local elements, in order (the element loops run over them on the threads). */
        const std::vector<const libMesh::Elem *> &local_elements();

        /** @brief Assembles K (into @p keff), C and M, and keeps the static fields and the rhs bases: once per model. */
        void assemble(libMesh::SparseMatrix<libMesh::Number> &keff);

        /** @brief The next assemble() computes the operators again. */
        void invalidate() { assembled_ = false; }

        /** @brief K_eff of @p scheme, from the K_eff of the previous scheme (+ dc_v C + dc_a M). */
        void update_effective_matrix(libMesh::SparseMatrix<libMesh::Number> &keff, const TimeScheme &scheme);

        /** @brief The right-hand side F - C h_v - M h_a of the step: the element right-hand sides (loads, magnetization,
         * nodal loads) and the history of the step (@p time) as global products. */
        void assemble_rhs(libMesh::NumericVector<libMesh::Number> &F, const TimeIntegrator &time);
        /** @brief The loads only (element right-hand sides and nodal loads), no history. */
        void assemble_loads(libMesh::NumericVector<libMesh::Number> &F);

        /** @brief K_eff with the coefficient @p c_v of C (+ (c_v - c_v') C), the coefficient of M kept: the shifted
         * matrix of the reduced order. */
        void set_damping_coefficient(libMesh::SparseMatrix<libMesh::Number> &keff, libMesh::Real c_v);

        bool assembled() const { return assembled_; }
        bool has_damping() const { return has_damping_; }
        bool has_mass() const { return has_mass_; }
        /// The coefficients of C and M in K_eff now.
        libMesh::Real keff_c_v() const { return keff_c_v_; }
        libMesh::Real keff_c_a() const { return keff_c_a_; }

        const StaticFields &nodal_fields() const { return nodal_fields_; }
        const StaticFields &element_fields() const { return element_fields_; }

    private:
        const NodalLoadInjectorElemByVarMap *nodal_load_injector_map();

        libMesh::ImplicitSystem &system_;
        std::unique_ptr<NodalLoadInjectorElemByVarMap> nodal_load_injector_map_;
        std::vector<const libMesh::Elem *> local_elements_;
        StaticFields nodal_fields_, element_fields_;
        /// The rhs bases of the local elements (ElementEvaluator::rhs_basis()), computed with the operators; an element
        /// without one (rhs_cached_ false) has its rhs built with its FEs at every step.
        std::vector<ElementEvaluator::RhsBasis> rhs_bases_;
        std::vector<char> rhs_cached_;
        bool assembled_ = false;                        ///< K, C, M assembled, the field operators stored.
        bool has_damping_ = false, has_mass_ = false;   ///< C (M) has entries.
        libMesh::Real keff_c_v_ = 0.0, keff_c_a_ = 0.0; ///< The coefficients of C and M in K_eff.
    };
} // namespace pytec3d
