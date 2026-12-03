/**
 * @file element_evaluator.h
 * @brief ElementEvaluator: the evaluations of an element type on one element.
 *
 * Built for one element and one operation (it reinit()s only the FEs that operation needs), it computes on
 * demand, once each:
 *  - the nabla tables of the FEs;
 *  - the coefficients: parameters (ElementParameterValues) and law outputs, one per quadrature point, from
 *    the law's input field at the quadrature points (current solution) and the curve of the element material;
 *  - the kernels (kernels.h).
 * and places them as the evaluations of the spec say (ElementType::uses() decides which terms an operation
 * computes). The laws selected on the element (Inputs::laws) replace the terms whose coefficient they replace
 * by their variants (formulation_spec.h), with the curves of the rows that select them.
 *
 *   Block terms   Linear (K) -> K, C with a dt() trial, M with a dt(dt()) trial. Law variants: Tangent -> Jacobian
 *                 (times c_d, d the dt() on the trial), Residual -> residual (+= block * d^d u / dt^d).
 *   Rhs terms     Linear (F) -> right-hand side. Law variants: Residual -> residual (+= vector).
 *   Quadrature    a field at each quadrature point: sum of the terms' C * trial(u) (or C alone); a law input.
 *   L2Projection  M^-1 * sum of the terms' kernels (tested with the field) applied to u.
 *   Average       mean over the quadrature points of the terms, as Quadrature.
 *
 * A nodal or element field is static where none of its terms is a law variant used on the element: it is then a
 * linear operator on the solution, F u + F_dt du/dt + ..., computed once with the element matrices
 * (field_operators) and only applied at output, plus its source terms, the terms without trial (a load or parameter
 * alone, e.g. Jt = Js): G c, with G computed once too (field_projection) and c the coefficients at the quadrature points,
 * read at every output so that they follow the current loads. Dynamic fields are evaluated at output (field_values),
 * the nodal ones as G times their values at the points.
 *
 * Integration weights are JxW, times the scalar factor of the kernel's coefficient: dl, the out-of-plane measure of
 * the 2D element types, which their kernels name. In field terms, a dt()
 * (dt(dt())) trial acts on the first (second) time derivative of the solution.
 *
 * The work is done by an implementation compiled for each element type (element_evaluator.cpp): its terms,
 * kernels and their value types are compile-time constants of its spec, so every kernel is instantiated with
 * its own test, coefficient and trial types and nothing is dispatched at run time.
 */
#pragma once

#include <array>
#include <memory>

#include <libmesh/dense_matrix.h>
#include <libmesh/dense_vector.h>
#include <libmesh/elem.h>

#include "element_parameters.h"
#include "element_type.h"

namespace pytec3d
{
    class ModelData;

    class ElementEvaluator
    {
    public:
        using Matrix = libMesh::DenseMatrix<libMesh::Number>;
        using Vector = libMesh::DenseVector<libMesh::Number>;

        struct Inputs
        {
            const ElementType *type = nullptr;
            registry::Domain domain = registry::Domain::COUNT;
            Operation operation = Operation::Parameters;          ///< What will be computed: only its FEs are reinit()ed.
            registry::LawMask laws = 0;                          ///< The laws selected on the element (model data "law").
            const libMesh::Elem *elem = nullptr;
            ElementParameterValues *parameters = nullptr;
            const ModelData *model_data = nullptr;
            unsigned int material_id = 0;                        ///< MATERIAL, CONSTANT and TYPE ids: the rows of the
            unsigned int constants_id = 0;                       ///< laws' curves, by the source of each law.
            unsigned int type_id = 0;
            const ElementType::FieldIndices *dofs = nullptr;     ///< Of the DOF fields, in the DOF system element vectors.
            const Vector *solution = nullptr;                    ///< Local DOF solution; needed by laws, residual and fields.
            const Vector *solution_dt = nullptr;                 ///< Its time derivative; needed by dt() field terms.
            const Vector *solution_ddt = nullptr;                ///< Its second time derivative; needed by dt(dt()) field terms.
            /// d(d^k u / dt^k)/du of the time scheme: {1, c_v, c_a}; the law Jacobian blocks with k dt() are scaled by it.
            std::array<libMesh::Real, 3> jacobian_scale = {1.0, 0.0, 0.0};
            bool picard = false; ///< The law Jacobian blocks with the secant of each law instead of its tangent.
        };

        explicit ElementEvaluator(const Inputs &inputs);
        ~ElementEvaluator();

        /** @brief K, C and M of the element: the linear block terms by number of dt() (and the replaced ones on linear
         * elements). @p M is empty for element types of time order below 2. */
        void add_matrices(Matrix &K, Matrix &C, Matrix &M);

        /** @brief Right-hand side of the element: the linear rhs terms (and the replaced ones on linear elements). */
        void add_rhs(Vector &F);

        /**
         * @brief The right-hand side of the element split into geometry and loads: for each rhs term used on the element
         * (Rhs operation), the integrated test functions b_i = sum_qp w test_i (scalar, vector or tensor, the type of
         * its coefficient), so that the term is b_i . C with C its coefficient, constant over the element. Computed
         * once (Rhs operation, with the FEs); false when a term has a coefficient that varies over the element (a law
         * output), which the basis cannot represent.
         */
        struct RhsBasis
        {
            struct Term
            {
                unsigned short term = 0;  ///< TermSpec index.
                unsigned char size = 1;   ///< Values per test function: 1, 3 or 9.
                std::vector<libMesh::Real> b; ///< [test function][value].
            };
            std::vector<Term> terms;
        };
        bool rhs_basis(RhsBasis &basis);
        /** @brief The right-hand side from @p basis and the current coefficients (Parameters operation: no FE). */
        void add_rhs_from_basis(const RhsBasis &basis, Vector &F);

        /** @brief Jacobian (J) and residual (R) terms of the laws selected on the element, at the current solution. */
        void add_nonlinear(Matrix &J, Vector &R);

        /** @brief The outputs of the Stage::RateResidual terms (a law output under dt(), e.g. B(H) of T-phi) at
         * Inputs::solution x: R += scale[k] block(x) x for the terms with k dt() on the trial, the laws evaluated at x.
         * The time scheme applies to these outputs as to the DOFs (ElementBuilder::law_output, the system's history). */
        void add_law_output(Vector &R, const std::array<libMesh::Real, 3> &scale);

        /**
         * @brief Operators of the static nodal or element fields (Matrices operation): the terms with a trial give
         * F[0] u + F[1] du/dt + F[2] d2u/dt2, F of size (field system element DOFs, DOF system element DOFs).
         * All the fields of a kind collapse into these three matrices; those the spec cannot fill on the element
         * (ElementType::field_operators) are left empty. The terms without trial: add_field_sources().
         */
        void field_operators(FieldKind kind, const ElementType::FieldIndices &indices, std::array<Matrix, 3> &F);

        /**
         * @brief From the quadrature points to the fields of one kind: a component of a field is G v, v that component of
         * its value at the quadrature points. Only the geometry: computed once, for the values known at output alone,
         * the source terms (the terms without trial, e.g. Js, -nu_br) of the static fields and the dynamic nodal fields.
         * One G for all the components, and for all the fields projected onto the same FE. Empty where not needed.
         */
        struct FieldProjection
        {
            struct Table
            {
                short mass_kernel = -1;        ///< Nodal fields: of the projection; -1: the element means.
                std::vector<libMesh::Real> g;  ///< [row][quadrature point]: M^-1 N_i w (nodal), w / sum(w) (element, one row).
            };
            std::vector<Table> tables;
            std::size_t nq = 0;
            std::vector<libMesh::Real> radius; ///< At the quadrature points; only for the source terms that depend on it.
        };
        /** @brief G of the fields of a kind (Matrices operation). */
        void field_projection(FieldKind kind, FieldProjection &projection);
        /** @brief Adds the source terms of the static fields to @p values: G times the current coefficients
         * (Parameters operation: no FE). */
        void add_field_sources(const FieldProjection &projection, FieldKind kind, const ElementType::FieldIndices &indices, Vector &values);

        /** @brief What is stored of the static fields of one kind on an element. */
        struct StaticFields
        {
            std::vector<Matrix> operators; ///< F (field_operators()); empty matrices where zero.
            FieldProjection projection;
        };

        /**
         * @brief At output (NodalFields / ElementFields operation): writes the values of the dynamic fields at their
         * positions @p indices in @p values; the nodal ones are G (of @p projection) times the values at the points.
         */
        void field_values(const FieldProjection &projection, FieldKind kind, const ElementType::FieldIndices &indices, Vector &values);

        /** @brief Reads every parameter the terms active in the domain need, so that a missing one aborts now. */
        void check_parameters();

        /** @brief The evaluator of one element type (element_evaluator.cpp). */
        class Implementation
        {
        public:
            virtual ~Implementation() = default;
            virtual void add_matrices(Matrix &K, Matrix &C, Matrix &M) = 0;
            virtual void add_rhs(Vector &F) = 0;
            virtual bool rhs_basis(RhsBasis &basis) = 0;
            virtual void add_rhs_from_basis(const RhsBasis &basis, Vector &F) = 0;
            virtual void add_nonlinear(Matrix &J, Vector &R) = 0;
            virtual void add_law_output(Vector &R, const std::array<libMesh::Real, 3> &scale) = 0;
            virtual void field_operators(FieldKind kind, const ElementType::FieldIndices &indices, std::array<Matrix, 3> &F) = 0;
            virtual void field_projection(FieldKind kind, FieldProjection &projection) = 0;
            virtual void add_field_sources(const FieldProjection &projection, FieldKind kind, const ElementType::FieldIndices &indices,
                                           Vector &values) = 0;
            virtual void field_values(const FieldProjection &projection, FieldKind kind, const ElementType::FieldIndices &indices,
                                      Vector &values) = 0;
            virtual void check_parameters() = 0;
        };

    private:
        std::unique_ptr<Implementation> impl_;
    };
} // namespace pytec3d
