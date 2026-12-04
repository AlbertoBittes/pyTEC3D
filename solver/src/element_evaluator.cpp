/**
 * @file element_evaluator.cpp
 * @brief ElementEvaluator: one implementation per element type, compiled from its spec.
 *
 * Evaluator<Id> walks the constexpr tables of formulation::spec(Id) with compile-time loops (static_for): the
 * index of every term, kernel and evaluation is a template argument, so the value types of each kernel (test,
 * coefficient, trial) are known and the kernel templates of kernels.h are called
 * directly. What remains at run time is per element: the domain of the element, the laws selected there, the values.
 */
#include "element_evaluator.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>

#include "coefficient_evaluator.h"
#include "element_fes.h"
#include "formulations.h"
#include "kernels.h"
#include "logging.h"
#include "operand.h"

namespace pytec3d
{
    using formulation::CoefficientKind;
    using formulation::EvaluationKind;
    using formulation::Stage;
    using formulation::ValueType;
    using libMesh::Real;
    using libMesh::RealTensorValue;
    using libMesh::RealVectorValue;

    namespace
    {
        [[noreturn]] void fail(const std::string &message)
        {
            logging::error_and_abort("ElementEvaluator: " + message);
        }

        template <std::size_t... I, typename F>
        void for_each_index(std::index_sequence<I...>, F &&f)
        {
            (f(std::integral_constant<std::size_t, I>{}), ...);
        }

        /** @brief f(integral_constant<0>) ... f(integral_constant<N - 1>). */
        template <std::size_t N, typename F>
        void static_for(F &&f)
        {
            for_each_index(std::make_index_sequence<N>{}, std::forward<F>(f));
        }

        /** @brief The evaluation a term belongs to. */
        constexpr std::size_t evaluation_of(const formulation::ElementTypeSpec &spec, std::size_t term)
        {
            for (std::size_t e = 0; e < spec.evaluations.size(); ++e)
                if (term >= spec.evaluations[e].first_term && term < spec.evaluations[e].first_term + spec.evaluations[e].n_terms)
                    return e;
            return spec.evaluations.size();
        }

        /** @brief A kernel on the element, in the shape its spec gives (kernels.h). */
        struct KernelResult
        {
            bool done = false;
            libMesh::DenseMatrix<Real> matrix;  ///< Test and trial.
            libMesh::DenseVector<Real> vector;  ///< Test only.
            ValueTable table;                   ///< Trial only.
            std::vector<ParameterValue> values; ///< Neither: per quadrature point.
        };

        template <registry::ElementTypeId Id>
        class Evaluator final : public ElementEvaluator::Implementation
        {
            using Matrix = ElementEvaluator::Matrix;
            using Vector = ElementEvaluator::Vector;
            using Inputs = ElementEvaluator::Inputs;
            using Coefficients = CoefficientEvaluator<Id>;

            static constexpr const formulation::ElementTypeSpec &spec = formulation::kElementTypes[static_cast<std::size_t>(Id)];
            static constexpr std::size_t kTerms = spec.terms.size();
            static constexpr std::size_t kKernels = spec.kernels.size();
            static constexpr std::size_t kEvaluations = spec.evaluations.size();
            static constexpr std::size_t kOperands = spec.operands.size();

        public:
            explicit Evaluator(const Inputs &inputs)
                : in_(inputs), type_(*inputs.type), fes_(ElementFEs::of_thread(type_)),
                  coefficients_(in_, fes_.reinit(*in_.elem, in_.domain, in_.operation, in_.laws)), nq_(coefficients_.nq())
            {
            }

            // ---- evaluations -------------------------------------------------------------------------------

            void add_matrices(Matrix &K, Matrix &C, Matrix &M) override
            {
                for_terms(Operation::Matrices, [&](auto term_index)
                          {
                    if constexpr (spec.evaluations[evaluation_of(spec, term_index)].kind == EvaluationKind::Block)
                    {
                        constexpr formulation::TermSpec term = spec.terms[term_index];
                        Matrix &target = term.trial_dt == 0 ? K : term.trial_dt == 1 ? C : M;
                        scatter(kernel<term.kernel>().matrix, term, target);
                    } });
            }

            void field_operators(FieldKind kind, const ElementType::FieldIndices &indices, std::array<Matrix, 3> &F) override
            {
                if (in_.operation != Operation::Matrices)
                    fail("the evaluator was built for another operation.");
                // Only the operators the spec can fill; the others stay empty (0 x 0).
                const unsigned int operators = type_.field_operators(kind, in_.domain);
                for (std::size_t k = 0; k < F.size(); ++k)
                    F[k].resize(operators & (1u << k) ? indices.n_dofs : 0, operators & (1u << k) ? in_.dofs->n_dofs : 0);
                if (nq_ == 0)
                    return;

                static_for<kEvaluations>([&](auto e)
                                         {
                    constexpr formulation::EvaluationSpec evaluation = spec.evaluations[e];
                    if constexpr (evaluation.kind == EvaluationKind::Average || evaluation.kind == EvaluationKind::L2Projection)
                    {
                        constexpr formulation::FieldSpec field = spec.fields[static_cast<std::size_t>(evaluation.field)];
                        if (field.kind != kind || !ElementType::active(field, in_.domain) ||
                            type_.dynamic(evaluation, in_.domain, in_.laws))
                            return;
                        const auto &ids = indices.field[static_cast<std::size_t>(evaluation.field)];
                        if constexpr (evaluation.kind == EvaluationKind::Average)
                            average_operator<e>(ids, F);
                        else
                            projection_operator<e>(ids, F);
                    } });
            }

            void field_projection(FieldKind kind, ElementEvaluator::FieldProjection &projection) override
            {
                if (in_.operation != Operation::Matrices)
                    fail("the evaluator was built for another operation.");
                projection = {};
                if (nq_ == 0)
                    return;
                bool radius = false;
                // Nodal fields: M^-1 of the projection; element fields: the weights of the mean.
                const auto add_table = [&](auto e)
                {
                    constexpr formulation::EvaluationSpec evaluation = spec.evaluations[e];
                    if (table_of(projection, evaluation.mass_kernel))
                        return;
                    ElementEvaluator::FieldProjection::Table table;
                    table.mass_kernel = evaluation.mass_kernel;
                    if constexpr (evaluation.kind == EvaluationKind::Average)
                        table.g = mean_weights();
                    else
                        table.g = projection_table<e>();
                    projection.tables.push_back(std::move(table));
                };
                for_source_terms(kind, [&](auto e, const auto &c)
                                 {
                    radius = radius || Coefficients::is_point(c);
                    add_table(e); });
                if (kind == FieldKind::Nodal)
                    static_for<kEvaluations>([&](auto e)
                                             {
                        constexpr formulation::EvaluationSpec evaluation = spec.evaluations[e];
                        if constexpr (evaluation.kind == EvaluationKind::L2Projection)
                            if (ElementType::active(spec.fields[static_cast<std::size_t>(evaluation.field)], in_.domain) &&
                                type_.dynamic(evaluation, in_.domain, in_.laws))
                                add_table(e); });
                if (!projection.tables.empty())
                    projection.nq = nq_;
                if (radius)
                    projection.radius = coefficients_.radius();
            }

            void add_field_sources(const ElementEvaluator::FieldProjection &projection, FieldKind kind,
                                   const ElementType::FieldIndices &indices, Vector &values) override
            {
                if (in_.operation != Operation::Parameters)
                    fail("the evaluator was built for another operation.");
                coefficients_.set_points(projection.nq, projection.radius);
                const std::size_t nq = projection.nq;
                for_source_terms(kind, [&](auto e, const auto &spec_c)
                                 {
                    constexpr formulation::EvaluationSpec evaluation = spec.evaluations[e];
                    constexpr formulation::FieldSpec field = spec.fields[static_cast<std::size_t>(evaluation.field)];
                    const auto *table = table_of(projection, evaluation.mass_kernel);
                    if (!table)
                        fail("the source terms of a field were not computed.");
                    const CoefficientValues<cpp_t<field.value>> values_c = coefficient<cpp_t<field.value>>(spec_c);
                    const auto c = values_c.view();
                    add_projected<e>(*table, nq, indices.field[static_cast<std::size_t>(evaluation.field)], [&](std::size_t qp) -> const auto &
                                     { return c[qp]; }, values); });
            }

            void add_rhs(Vector &F) override
            {
                for_terms(Operation::Rhs, [&](auto term_index)
                          {
                    constexpr formulation::TermSpec term = spec.terms[term_index];
                    scatter(kernel<term.kernel>().vector, term, F, 1.0); });
            }

            bool rhs_basis(ElementEvaluator::RhsBasis &basis) override
            {
                basis.terms.clear();
                bool cacheable = true;
                for_terms(Operation::Rhs, [&](auto term_index)
                          {
                    constexpr formulation::TermSpec term = spec.terms[term_index];
                    constexpr formulation::KernelSpec ks = spec.kernels[term.kernel];
                    if constexpr (ks.coefficient.kind == CoefficientKind::LawOutput || ks.test < 0 || Coefficients::is_point(ks.coefficient))
                        cacheable = false;
                    else
                    {
                        constexpr formulation::OperandSpec tn = spec.operands[static_cast<std::size_t>(ks.test)];
                        using Test = cpp_t<tn.output>;
                        const QpDofTable<Test> &test = operand(ks.test).template get<Test>();
                        const std::vector<Real> &weights = coefficients_.scaled_weights(ks.coefficient);
                        const std::size_t n = test.empty() ? 0 : test[0].size();
                        ElementEvaluator::RhsBasis::Term out;
                        out.term = static_cast<unsigned short>(term_index);
                        out.size = std::is_same_v<Test, Real> ? 1 : std::is_same_v<Test, RealVectorValue> ? 3 : 9;
                        out.b.assign(n * out.size, 0.0);
                        // b_i = sum_qp w test_i, w with the factor of the coefficient (dl); what is constant over the
                        // element comes out of the sum.
                        for (std::size_t qp = 0; qp < nq_; ++qp)
                            for (std::size_t i = 0; i < n; ++i)
                            {
                                const Real w = weights[qp];
                                const Test &t = test[qp][i];
                                if constexpr (std::is_same_v<Test, Real>)
                                    out.b[i] += w * t;
                                else if constexpr (std::is_same_v<Test, RealVectorValue>)
                                    for (unsigned int c = 0; c < 3; ++c)
                                        out.b[i * 3 + c] += w * t(c);
                                else
                                    for (unsigned int r = 0; r < 3; ++r)
                                        for (unsigned int c = 0; c < 3; ++c)
                                            out.b[i * 9 + r * 3 + c] += w * t(r, c);
                            }
                        basis.terms.push_back(std::move(out));
                    } });
                return cacheable;
            }

            void add_rhs_from_basis(const ElementEvaluator::RhsBasis &basis, Vector &F) override
            {
                // The rhs terms of the element, from their basis and their coefficients now: no FE.
                std::size_t next = 0;
                static_for<kTerms>([&](auto term_index)
                                   {
                    if (next >= basis.terms.size() || basis.terms[next].term != term_index)
                        return;
                    constexpr formulation::TermSpec term = spec.terms[term_index];
                    constexpr formulation::KernelSpec ks = spec.kernels[term.kernel];
                    const ElementEvaluator::RhsBasis::Term &b = basis.terms[next++];
                    if constexpr (ks.coefficient.kind != CoefficientKind::LawOutput && !Coefficients::is_point(ks.coefficient))
                    {
                        using C = cpp_t<ks.coefficient.type>;
                        const CoefficientValues<C> c = coefficient<C>(ks.coefficient);
                        const C &value = c.values[0];
                        const std::size_t n = b.b.size() / b.size;
                        Vector v(static_cast<unsigned int>(n));
                        for (std::size_t i = 0; i < n; ++i)
                        {
                            const Real *bi = b.b.data() + i * b.size;
                            Real dot = 0.0;
                            if constexpr (std::is_same_v<C, Real>)
                                dot = bi[0] * value;
                            else if constexpr (std::is_same_v<C, RealVectorValue>)
                                dot = bi[0] * value(0) + bi[1] * value(1) + bi[2] * value(2);
                            else
                                for (unsigned int r = 0; r < 3; ++r)
                                    for (unsigned int col = 0; col < 3; ++col)
                                        dot += bi[r * 3 + col] * value(r, col);
                            v(static_cast<unsigned int>(i)) = dot;
                        }
                        scatter(v, term, F, 1.0);
                    } });
            }

            void add_nonlinear(Matrix &J, Vector &R) override
            {
                for_terms(Operation::Nonlinear, [&](auto term_index)
                          {
                    constexpr formulation::TermSpec term = spec.terms[term_index];
                    if constexpr (spec.evaluations[evaluation_of(spec, term_index)].kind == EvaluationKind::Rhs)
                        scatter(kernel<term.kernel>().vector, term, R, 1.0);
                    else if constexpr (term.stage == Stage::Tangent)
                    {
                        // d(dt^d u)/du = c_d of the time scheme; nothing on a static step.
                        const Real scale = in_.jacobian_scale[term.trial_dt];
                        if (scale != 0.0)
                            scatter(kernel<term.kernel>().matrix, term, J, scale);
                    }
                    else if constexpr (term.stage == Stage::RateResidual)
                    {
                        // c_d block(u) u: the law output at the end of the step (its history: ElementBuilder, the system).
                        const Real scale = in_.jacobian_scale[term.trial_dt];
                        if (scale != 0.0)
                            add_block_product<decltype(term_index)::value>(R, scale);
                    }
                    else
                    {
                        // The residual of the term at the current solution (its rates for a dt() trial).
                        if (term.trial_dt > 0 && in_.jacobian_scale[term.trial_dt] == 0.0)
                            return;
                        const Matrix &m = kernel<term.kernel>().matrix;
                        const Vector u = trial_solution(term);
                        const auto &rows = in_.dofs->field[static_cast<std::size_t>(term.test_field)];
                        for (unsigned int i = 0; i < m.m(); ++i)
                        {
                            Real sum = 0.0;
                            for (unsigned int j = 0; j < m.n(); ++j)
                                sum += m(i, j) * u(j);
                            R(rows[i]) += sum;
                        }
                    } });
            }

            void add_law_output(Vector &R, const std::array<Real, 3> &scale) override
            {
                for_terms(Operation::Nonlinear, [&](auto term_index)
                          {
                    constexpr formulation::TermSpec term = spec.terms[term_index];
                    if constexpr (term.stage == Stage::RateResidual)
                    {
                        const Real s = scale[term.trial_dt];
                        if (s != 0.0)
                            add_block_product<decltype(term_index)::value>(R, s);
                    } });
            }

            void field_values(const ElementEvaluator::FieldProjection &projection, FieldKind kind,
                              const ElementType::FieldIndices &indices, Vector &values) override
            {
                const Operation operation = kind == FieldKind::Nodal ? Operation::NodalFields : Operation::ElementFields;
                if (operation != in_.operation)
                    fail("the evaluator was built for another operation.");
                if (nq_ == 0)
                    return; // Nothing to evaluate in this domain.

                static_for<kEvaluations>([&](auto e)
                                         {
                    constexpr formulation::EvaluationSpec evaluation = spec.evaluations[e];
                    if constexpr (evaluation.kind == EvaluationKind::Average || evaluation.kind == EvaluationKind::L2Projection)
                    {
                        constexpr formulation::FieldSpec field = spec.fields[static_cast<std::size_t>(evaluation.field)];
                        if (field.kind != kind || !ElementType::active(field, in_.domain) ||
                            !type_.dynamic(evaluation, in_.domain, in_.laws))
                            return;
                        const auto &ids = indices.field[static_cast<std::size_t>(evaluation.field)];
                        if constexpr (evaluation.kind == EvaluationKind::Average)
                            average<e>(ids, values);
                        else
                            project<e>(projection, ids, values);
                    } });
            }

            void check_parameters() override
            {
                static_for<kTerms>([&](auto term_index)
                                   {
                    constexpr formulation::TermSpec term = spec.terms[term_index];
                    constexpr formulation::CoefficientSpec c = spec.kernels[term.kernel].coefficient;
                    const auto &evaluation = spec.evaluations[evaluation_of(spec, term_index)];
                    if (!type_.uses(evaluation, term, Operation::Parameters, in_.laws, in_.domain))
                        return;
                    if constexpr (c.kind == CoefficientKind::Parameter)
                        coefficients_.check_parameter(static_cast<registry::ParameterId>(c.index));
                    if constexpr (c.scale >= 0)
                        coefficients_.check_parameter(static_cast<registry::ParameterId>(c.scale)); });
            }

        private:
            // ---- terms ----------------------------------------------------------------------------------------

            /** @brief Calls fn(term index) for each term @p operation computes on the element. */
            template <typename Fn>
            void for_terms(Operation operation, Fn &&fn)
            {
                // The FEs reinit()ed are those of the operation of the inputs.
                if (operation != in_.operation)
                    fail("the evaluator was built for another operation.");
                static_for<kTerms>([&](auto term_index)
                                   {
                    const auto &evaluation = spec.evaluations[evaluation_of(spec, term_index)];
                    if (type_.uses(evaluation, spec.terms[term_index], operation, in_.laws, in_.domain))
                        fn(term_index); });
            }

            /** @brief fn(evaluation index, coefficient) for the source terms (without trial) of the static
             * fields of @p kind on the element. */
            template <typename Fn>
            void for_source_terms(FieldKind kind, Fn &&fn)
            {
                static_for<kTerms>([&](auto term_index)
                                   {
                    constexpr formulation::TermSpec term = spec.terms[term_index];
                    constexpr std::size_t e = evaluation_of(spec, term_index);
                    constexpr formulation::EvaluationSpec evaluation = spec.evaluations[e];
                    if constexpr ((evaluation.kind == EvaluationKind::Average || evaluation.kind == EvaluationKind::L2Projection) &&
                                  term.trial_field < 0 &&
                                  spec.kernels[term.kernel].coefficient.kind != CoefficientKind::LawOutput)
                    {
                        constexpr formulation::FieldSpec field = spec.fields[static_cast<std::size_t>(evaluation.field)];
                        if (field.kind == kind && ElementType::active(field, in_.domain) && used(term) &&
                            !type_.dynamic(evaluation, in_.domain, in_.laws))
                            fn(std::integral_constant<std::size_t, e>{}, spec.kernels[term.kernel].coefficient);
                    } });
            }

            static const ElementEvaluator::FieldProjection::Table *table_of(const ElementEvaluator::FieldProjection &projection, short mass_kernel)
            {
                for (const auto &table : projection.tables)
                    if (table.mass_kernel == mass_kernel)
                        return &table;
                return nullptr;
            }

            void scatter(const Matrix &m, const formulation::TermSpec &term, Matrix &target, Real scale = 1.0) const
            {
                const auto &rows = in_.dofs->field[static_cast<std::size_t>(term.test_field)];
                const auto &columns = in_.dofs->field[static_cast<std::size_t>(term.trial_field)];
                for (unsigned int i = 0; i < m.m(); ++i)
                    for (unsigned int j = 0; j < m.n(); ++j)
                        target(rows[i], columns[j]) += scale * m(i, j);
            }

            void scatter(const Vector &v, const formulation::TermSpec &term, Vector &target, Real sign) const
            {
                const auto &rows = in_.dofs->field[static_cast<std::size_t>(term.test_field)];
                for (unsigned int i = 0; i < v.size(); ++i)
                    target(rows[i]) += sign * v(i);
            }

            /** @brief R += scale * block * u, u the trial's field in the solution itself (not its rate). */
            template <std::size_t T>
            void add_block_product(Vector &R, Real scale)
            {
                constexpr formulation::TermSpec term = spec.terms[T];
                const Matrix &m = kernel<term.kernel>().matrix;
                if (!in_.solution || !in_.dofs)
                    fail("a term needs the solution, which was not given.");
                const auto &columns = in_.dofs->field[static_cast<std::size_t>(term.trial_field)];
                const auto &rows = in_.dofs->field[static_cast<std::size_t>(term.test_field)];
                for (unsigned int i = 0; i < m.m(); ++i)
                {
                    Real sum = 0.0;
                    for (unsigned int j = 0; j < m.n(); ++j)
                        sum += m(i, j) * (*in_.solution)(columns[j]);
                    R(rows[i]) += scale * sum;
                }
            }

            Vector trial_solution(const formulation::TermSpec &term) const
            {
                const Vector *solution = term.trial_dt == 0 ? in_.solution : term.trial_dt == 1 ? in_.solution_dt : in_.solution_ddt;
                if (!solution || !in_.dofs)
                    fail("a term needs the solution, which was not given.");
                const auto &ids = in_.dofs->field[static_cast<std::size_t>(term.trial_field)];
                Vector u(static_cast<unsigned int>(ids.size()));
                for (std::size_t j = 0; j < ids.size(); ++j)
                    u(static_cast<unsigned int>(j)) = (*solution)(ids[j]);
                return u;
            }

            /** @brief The term applies on the element: in its domain, and selected by the laws of the element. */
            bool used(const formulation::TermSpec &term) const
            {
                return ElementType::active(term, in_.domain) && ElementType::selected(term, in_.laws);
            }

            // ---- operands -------------------------------------------------------------------------------------

            /** @brief The table of an operand: the sum of its pieces. */
            const ValueTable &operand(std::size_t index)
            {
                ValueTable &table = tables_[index];
                if (!table_done_[index])
                {
                    const formulation::OperandSpec &o = spec.operands[index];
                    const auto pieces = type_.options().axisymmetric ? o.axisymmetric : o.planar;
                    table.type = o.output;
                    for (std::size_t p = 0; p < pieces.size(); ++p)
                        add_piece(pieces[p], fes_.nabla(pieces[p].nabla), pieces[p].over_r ? &coefficients_.inverse_radius() : nullptr, p == 0, table);
                    table_done_[index] = true;
                }
                return table;
            }

            /** @brief The values of a coefficient; a law reads its inputs from the fields at the quadrature points. */
            template <typename C>
            CoefficientValues<C> coefficient(const formulation::CoefficientSpec &c)
            {
                return coefficients_.template values<C>(c, [this](std::size_t evaluation) { return point_values(evaluation); });
            }

            // ---- kernels ------------------------------------------------------------------------------------

            template <std::size_t K>
            const KernelResult &kernel()
            {
                KernelResult &result = kernels_[K];
                if (result.done)
                    return result;

                constexpr formulation::KernelSpec ks = spec.kernels[K];
                using C = cpp_t<ks.coefficient.type>;
                const CoefficientValues<C> c = coefficient<C>(ks.coefficient);

                if constexpr (ks.test >= 0 && ks.trial >= 0)
                {
                    constexpr formulation::OperandSpec tn = spec.operands[static_cast<std::size_t>(ks.test)];
                    constexpr formulation::OperandSpec un = spec.operands[static_cast<std::size_t>(ks.trial)];
                    using Test = cpp_t<tn.output>;
                    using Trial = cpp_t<un.output>;
                    static_assert(kernel::has_block<Test, C, Trial>, "no product for this kernel (checked by the generator)");
                    // The mass matrices of the L2 projections are symmetric: only their upper triangle is computed.
                    constexpr bool symmetric = [] {
                        for (const auto &evaluation : spec.evaluations)
                            if (evaluation.mass_kernel == static_cast<signed short>(K))
                                return true;
                        return false;
                    }();
                    kernel::matrix<symmetric>(operand(ks.test).template get<Test>(), c.view(),
                                              operand(ks.trial).template get<Trial>(), coefficients_.scaled_weights(ks.coefficient), result.matrix);
                }
                else if constexpr (ks.test >= 0)
                {
                    constexpr formulation::OperandSpec tn = spec.operands[static_cast<std::size_t>(ks.test)];
                    using Test = cpp_t<tn.output>;
                    static_assert(kernel::has_source<Test, C>, "no product for this kernel (checked by the generator)");
                    kernel::vector(operand(ks.test).template get<Test>(), c.view(), coefficients_.scaled_weights(ks.coefficient), result.vector);
                }
                else if constexpr (ks.trial >= 0)
                {
                    constexpr formulation::OperandSpec un = spec.operands[static_cast<std::size_t>(ks.trial)];
                    using Trial = cpp_t<un.output>;
                    using Out = cpp_t<ks.output>;
                    static_assert(kernel::has_value<C, Trial>, "no product for this kernel (checked by the generator)");
                    result.table.type = ks.output;
                    kernel::table(c.view(), operand(ks.trial).template get<Trial>(), result.table.template get<Out>());
                }
                else
                {
                    result.values.clear();
                    for (std::size_t qp = 0; qp < nq_; ++qp)
                        result.values.emplace_back(c.values[c.per_qp ? qp : 0]);
                }
                result.done = true;
                return result;
            }

            // ---- field evaluations ----------------------------------------------------------------------------

            /** @brief Sum over the terms of evaluation E of C * trial(u) at each quadrature point. */
            template <std::size_t E>
            std::vector<ParameterValue> point_values()
            {
                constexpr formulation::EvaluationSpec evaluation = spec.evaluations[E];
                constexpr ValueType value = spec.fields[static_cast<std::size_t>(evaluation.field)].value;
                using Out = cpp_t<value>;
                std::vector<ParameterValue> sum(nq_, ParameterValue::zero(value));
                static_for<evaluation.n_terms>([&](auto i)
                                               {
                    constexpr formulation::TermSpec term = spec.terms[evaluation.first_term + i];
                    if (!used(term))
                        return;
                    const KernelResult &k = kernel<term.kernel>();
                    if constexpr (term.trial_field < 0)
                    {
                        for (std::size_t qp = 0; qp < nq_; ++qp)
                            sum[qp] += k.values[qp];
                    }
                    else
                    {
                        const Vector u = trial_solution(term);
                        const auto &table = k.table.template get<Out>();
                        for (std::size_t qp = 0; qp < nq_; ++qp)
                        {
                            Out &s = sum[qp].template get<Out>();
                            for (unsigned int j = 0; j < u.size(); ++j)
                                s += table[qp][j] * u(j);
                        }
                    } });
                return sum;
            }

            std::vector<ParameterValue> point_values(std::size_t evaluation)
            {
                std::vector<ParameterValue> out;
                static_for<kEvaluations>([&](auto e)
                                         {
                    if constexpr (spec.evaluations[e].kind != EvaluationKind::Block && spec.evaluations[e].kind != EvaluationKind::Rhs)
                        if (e == evaluation)
                            out = point_values<e>(); });
                return out;
            }

            template <std::size_t E>
            void average(const ElementType::FieldRange &ids, Vector &values)
            {
                constexpr formulation::FieldSpec field = spec.fields[static_cast<std::size_t>(spec.evaluations[E].field)];
                const std::vector<Real> &w = mean_weights();
                const std::vector<ParameterValue> points = point_values<E>();
                for (std::size_t c = 0; c < ids.size(); ++c)
                {
                    Real total = 0.0;
                    for (std::size_t qp = 0; qp < points.size(); ++qp)
                    {
                        if constexpr (field.value == ValueType::Vector)
                            total += w[qp] * points[qp].vector()(field.components[c]);
                        else
                            total += w[qp] * points[qp].scalar();
                    }
                    values(ids[c]) = total;
                }
            }

            /** @brief A dynamic nodal field: G times its values at the points. */
            template <std::size_t E>
            void project(const ElementEvaluator::FieldProjection &projection, const ElementType::FieldRange &ids, Vector &values)
            {
                constexpr formulation::EvaluationSpec evaluation = spec.evaluations[E];
                constexpr formulation::FieldSpec field = spec.fields[static_cast<std::size_t>(evaluation.field)];
                using Out = cpp_t<field.value>;
                const auto *table = table_of(projection, evaluation.mass_kernel);
                if (!table || projection.nq != nq_)
                    fail("the projection of a field was not computed.");
                std::vector<Out> points(nq_, Out{});
                static_for<evaluation.n_terms>([&](auto i)
                                               {
                    constexpr formulation::TermSpec term = spec.terms[evaluation.first_term + i];
                    if (!used(term))
                        return;
                    constexpr formulation::KernelSpec ks = spec.kernels[term.kernel];
                    const auto values_c = coefficient<cpp_t<ks.coefficient.type>>(ks.coefficient);
                    if constexpr (term.trial_field < 0)
                        kernel::add_source(values_c.view(), points);
                    else
                    {
                        constexpr formulation::OperandSpec un = spec.operands[static_cast<std::size_t>(ks.trial)];
                        kernel::add_applied(values_c.view(), operand(ks.trial).template get<cpp_t<un.output>>(), trial_solution(term), points);
                    } });
                for (std::size_t i = 0; i < ids.size(); ++i)
                    values(ids[i]) = 0.0;
                add_projected<E>(*table, nq_, ids, [&](std::size_t qp) -> const Out &
                                 { return points[qp]; }, values);
            }

            /** @brief values += G v of the field of evaluation E, v(qp) its value at the points. */
            template <std::size_t E, typename V>
            static void add_projected(const ElementEvaluator::FieldProjection::Table &table, std::size_t nq,
                                      const ElementType::FieldRange &ids, V &&v, Vector &values)
            {
                // Value i of the field: row i / n_components of G, component i % n_components (nabla.h).
                constexpr formulation::FieldSpec field = spec.fields[static_cast<std::size_t>(spec.evaluations[E].field)];
                for (std::size_t i = 0; i < ids.size(); ++i)
                {
                    const unsigned int component = field.components[i % field.n_components];
                    const Real *g = table.g.data() + (i / field.n_components) * nq;
                    Real sum = 0.0;
                    for (std::size_t qp = 0; qp < nq; ++qp)
                        sum += g[qp] * component_of(v(qp), component);
                    values(ids[i]) += sum;
                }
            }

            /** @brief Component @p c of the field of a value. */
            template <typename T>
            static Real component_of(const T &value, unsigned int c)
            {
                if constexpr (std::is_same_v<T, RealVectorValue>)
                    return value(c);
                else
                    return value;
            }

            /**
             * @brief G of a nodal field: M^-1 (N_i w), one row per scalar shape function, one column per quadrature
             * point. From the rows and columns of the first component, in the mass matrix and in the test functions: the
             * components are not coupled and have the same shape functions.
             */
            template <std::size_t E>
            std::vector<Real> projection_table()
            {
                constexpr formulation::EvaluationSpec evaluation = spec.evaluations[E];
                constexpr formulation::FieldSpec field = spec.fields[static_cast<std::size_t>(evaluation.field)];
                constexpr auto mass_kernel = static_cast<std::size_t>(evaluation.mass_kernel);
                constexpr formulation::KernelSpec ks = spec.kernels[mass_kernel];
                static_assert(field.family == libMesh::L2_LAGRANGE_VEC || field.family == libMesh::L2_LAGRANGE,
                              "the nodal fields have the same shape functions for each component");
                constexpr unsigned int nc = field.n_components;
                const Matrix &full = kernel<mass_kernel>().matrix;
                const unsigned int n = full.m() / nc;
                Matrix mass(n, n);
                for (unsigned int i = 0; i < n; ++i)
                    for (unsigned int j = 0; j < n; ++j)
                        mass(i, j) = full(i * nc, j * nc);

                const auto &test = operand(static_cast<std::size_t>(ks.test)).template get<cpp_t<spec.operands[static_cast<std::size_t>(ks.test)].output>>();
                const std::vector<Real> &w = coefficients_.scaled_weights(ks.coefficient);
                std::vector<Real> g(n * nq_);
                Vector rhs(n), x;
                for (std::size_t qp = 0; qp < nq_; ++qp)
                {
                    for (unsigned int i = 0; i < n; ++i)
                        rhs(i) = w[qp] * component_of(test[qp][i * nc], field.components[0]);
                    mass.cholesky_solve(rhs, x);
                    for (unsigned int i = 0; i < n; ++i)
                        g[i * nq_ + qp] = x(i);
                }
                return g;
            }

            /** @brief Rows of an element field: the quadrature mean of each term with a trial, by number of dt() on it. */
            template <std::size_t E>
            void average_operator(const ElementType::FieldRange &ids, std::array<Matrix, 3> &F)
            {
                constexpr formulation::EvaluationSpec evaluation = spec.evaluations[E];
                constexpr formulation::FieldSpec field = spec.fields[static_cast<std::size_t>(evaluation.field)];
                using Out = cpp_t<field.value>;
                const std::vector<Real> &w = mean_weights();
                static_for<evaluation.n_terms>([&](auto i)
                                               {
                    constexpr formulation::TermSpec term = spec.terms[evaluation.first_term + i];
                    if constexpr (term.trial_field >= 0)
                    {
                        if (!used(term))
                            return;
                        const auto &table = kernel<term.kernel>().table.template get<Out>();
                        const auto &columns = in_.dofs->field[static_cast<std::size_t>(term.trial_field)];
                        Matrix &target = F[term.trial_dt];
                        for (std::size_t c = 0; c < ids.size(); ++c)
                            for (std::size_t qp = 0; qp < nq_; ++qp)
                                for (std::size_t j = 0; j < columns.size(); ++j)
                                    target(ids[c], columns[j]) += w[qp] * component_of(table[qp][j], field.components[c]);
                    } });
            }

            /**
             * @brief Rows of a nodal field: F_k = M^-1 Y_k. The terms with a trial are first summed by number of dt()
             * into Y_k, one column per DOF of the element (the columns of each term's trial field); then one solve per
             * column a term touches.
             */
            template <std::size_t E>
            void projection_operator(const ElementType::FieldRange &ids, std::array<Matrix, 3> &F)
            {
                constexpr formulation::EvaluationSpec evaluation = spec.evaluations[E];
                const unsigned int n_rows = static_cast<unsigned int>(ids.size());
                std::array<Matrix, 3> Y;
                std::array<std::vector<bool>, 3> touched;
                static_for<evaluation.n_terms>([&](auto i)
                                               {
                    constexpr formulation::TermSpec term = spec.terms[evaluation.first_term + i];
                    if (!used(term))
                        return;
                    if constexpr (term.trial_field >= 0)
                    {
                        const KernelResult &k = kernel<term.kernel>();
                        Matrix &sum = Y[term.trial_dt];
                        std::vector<bool> &columns_used = touched[term.trial_dt];
                        if (sum.m() == 0)
                        {
                            sum.resize(n_rows, in_.dofs->n_dofs);
                            columns_used.assign(in_.dofs->n_dofs, false);
                        }
                        const auto &columns = in_.dofs->field[static_cast<std::size_t>(term.trial_field)];
                        for (unsigned int j = 0; j < k.matrix.n(); ++j)
                        {
                            columns_used[columns[j]] = true;
                            for (unsigned int r = 0; r < n_rows; ++r)
                                sum(r, columns[j]) += k.matrix(r, j);
                        }
                    } });
                if (std::all_of(Y.begin(), Y.end(), [](const Matrix &m) { return m.m() == 0; }))
                    return;

                Matrix &mass = mass_factors<static_cast<std::size_t>(evaluation.mass_kernel)>();
                Vector column(n_rows);
                Vector x;
                for (std::size_t d = 0; d < Y.size(); ++d)
                    for (unsigned int j = 0; j < Y[d].n(); ++j)
                    {
                        if (!touched[d][j])
                            continue;
                        for (unsigned int r = 0; r < n_rows; ++r)
                            column(r) = Y[d](r, j);
                        mass.cholesky_solve(column, x);
                        for (unsigned int r = 0; r < n_rows; ++r)
                            F[d](ids[r], j) += x(r);
                    }
            }

            /**
             * @brief The mass matrix of kernel @p K, factorized by its first solve (DenseMatrix keeps the factors): one
             * factorization per element for all the fields projected onto the same FE. A copy, since the kernel matrix
             * may also be a block term.
             */
            template <std::size_t K>
            Matrix &mass_factors()
            {
                if (!factors_done_[K])
                {
                    factors_[K] = kernel<K>().matrix;
                    factors_done_[K] = true;
                }
                return factors_[K];
            }

            /**
             * @brief Weights of the element means: JxW / sum(JxW), without dl (the area of a 2D
             * cell, the volume of a 3D one), so that the element value times the cell area (2D) or volume (3D) is the
             * integral of the field over the cell (e.g. sum(Jt * area) = the current through a 2D section).
             */
            const std::vector<Real> &mean_weights()
            {
                if (mean_weights_.size() != nq_)
                {
                    mean_weights_.assign(nq_, 0.0);
                    Real total = 0.0;
                    for (std::size_t qp = 0; qp < nq_; ++qp)
                        total += mean_weights_[qp] = coefficients_.weights()[qp];
                    for (Real &v : mean_weights_)
                        v = total > 0.0 ? v / total : 1.0 / static_cast<Real>(nq_);
                }
                return mean_weights_;
            }

            const Inputs in_;
            const ElementType &type_;
            ElementFEs &fes_; ///< Of the calling thread.
            Coefficients coefficients_;
            const std::size_t nq_;
            std::vector<Real> mean_weights_;
            std::array<ValueTable, kOperands> tables_{};
            std::array<bool, kOperands> table_done_{};
            std::array<KernelResult, kKernels> kernels_;
            std::array<Matrix, kKernels> factors_{};
            std::array<bool, kKernels> factors_done_{};
        };

        template <std::size_t... I>
        std::unique_ptr<ElementEvaluator::Implementation> make_implementation(const ElementEvaluator::Inputs &inputs,
                                                                             std::index_sequence<I...>)
        {
            using Maker = std::unique_ptr<ElementEvaluator::Implementation> (*)(const ElementEvaluator::Inputs &);
            static constexpr Maker makers[] = {[](const ElementEvaluator::Inputs &in) -> std::unique_ptr<ElementEvaluator::Implementation>
                                               { return std::make_unique<Evaluator<static_cast<registry::ElementTypeId>(I)>>(in); }...};
            return makers[static_cast<std::size_t>(inputs.type->id())](inputs);
        }
    } // namespace

    ElementEvaluator::ElementEvaluator(const Inputs &inputs)
        : impl_(make_implementation(inputs, std::make_index_sequence<registry::kNumElementTypeId>{}))
    {
    }

    ElementEvaluator::~ElementEvaluator() = default;

    void ElementEvaluator::add_matrices(Matrix &K, Matrix &C, Matrix &M)
    {
        impl_->add_matrices(K, C, M);
    }

    bool ElementEvaluator::rhs_basis(RhsBasis &basis)
    {
        return impl_->rhs_basis(basis);
    }

    void ElementEvaluator::add_rhs_from_basis(const RhsBasis &basis, Vector &F)
    {
        impl_->add_rhs_from_basis(basis, F);
    }

    void ElementEvaluator::add_rhs(Vector &F)
    {
        impl_->add_rhs(F);
    }

    void ElementEvaluator::add_law_output(Vector &R, const std::array<libMesh::Real, 3> &scale)
    {
        impl_->add_law_output(R, scale);
    }

    void ElementEvaluator::add_nonlinear(Matrix &J, Vector &R)
    {
        impl_->add_nonlinear(J, R);
    }

    void ElementEvaluator::field_operators(FieldKind kind, const ElementType::FieldIndices &indices,
                                           std::array<Matrix, 3> &F)
    {
        impl_->field_operators(kind, indices, F);
    }

    void ElementEvaluator::field_projection(FieldKind kind, FieldProjection &projection)
    {
        impl_->field_projection(kind, projection);
    }

    void ElementEvaluator::add_field_sources(const FieldProjection &projection, FieldKind kind,
                                             const ElementType::FieldIndices &indices, Vector &values)
    {
        impl_->add_field_sources(projection, kind, indices, values);
    }

    void ElementEvaluator::field_values(const FieldProjection &projection, FieldKind kind, const ElementType::FieldIndices &indices,
                                        Vector &values)
    {
        impl_->field_values(projection, kind, indices, values);
    }

    void ElementEvaluator::check_parameters()
    {
        impl_->check_parameters();
    }
} // namespace pytec3d
