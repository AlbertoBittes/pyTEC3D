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

#include "formulations.h"
#include "kernels.h"
#include "logging.h"
#include "model_data.h"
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

        /** @brief C++ type of a value type. */
        template <ValueType Type>
        struct cpp_type
        {
            using type = Real;
        };
        template <>
        struct cpp_type<ValueType::Vector>
        {
            using type = RealVectorValue;
        };
        template <>
        struct cpp_type<ValueType::Tensor>
        {
            using type = RealTensorValue;
        };
        template <ValueType Type>
        using cpp_t = typename cpp_type<Type>::type;

        /** @brief The values of a kernel coefficient: one, or one per quadrature point. */
        template <typename C>
        struct TypedCoefficient
        {
            std::vector<C> values;
            bool per_qp = false;
            kernel::Coefficient<C> view() const { return {values.data(), per_qp}; }
        };

        /** @brief The evaluation a term belongs to. */
        constexpr std::size_t evaluation_of(const formulation::ElementTypeSpec &spec, std::size_t term)
        {
            for (std::size_t e = 0; e < spec.evaluations.size(); ++e)
                if (term >= spec.evaluations[e].first_term && term < spec.evaluations[e].first_term + spec.evaluations[e].n_terms)
                    return e;
            return spec.evaluations.size();
        }

        constexpr std::size_t law_position(const formulation::ElementTypeSpec &spec, registry::LawId id)
        {
            for (std::size_t l = 0; l < spec.laws.size(); ++l)
                if (spec.laws[l].id == id)
                    return l;
            return spec.laws.size();
        }

        constexpr std::size_t output_position(const formulation::LawSpec &law, registry::LawOutputId id)
        {
            for (std::size_t o = 0; o < law.outputs.size(); ++o)
                if (law.outputs[o] == id)
                    return o;
            return law.outputs.size();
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

        struct LawState
        {
            const CurveData *curve = nullptr; ///< Of the model data row selecting the law, if the law has a curve.
            std::array<const CurveData *, 2> curves{}; ///< Its named curves, of the same row.
            bool done = false;
            std::vector<std::vector<ParameterValue>> outputs; ///< [output][qp].
        };

        template <registry::ElementTypeId Id>
        class Evaluator final : public ElementEvaluator::Implementation
        {
            using Matrix = ElementEvaluator::Matrix;
            using Vector = ElementEvaluator::Vector;
            using Inputs = ElementEvaluator::Inputs;

            static constexpr const formulation::ElementTypeSpec &spec = formulation::kElementTypes[static_cast<std::size_t>(Id)];
            static constexpr std::size_t kTerms = spec.terms.size();
            static constexpr std::size_t kKernels = spec.kernels.size();
            static constexpr std::size_t kEvaluations = spec.evaluations.size();
            static constexpr std::size_t kLaws = spec.laws.size();
            static constexpr std::size_t kOperands = spec.operands.size();

        public:
            explicit Evaluator(const Inputs &inputs) : in_(inputs), type_(*inputs.type)
            {
                const libMesh::FEAbstract *geometry = type_.reinit(*in_.elem, in_.domain, in_.operation, in_.laws);
                if (geometry)
                    weights_ = geometry->get_JxW();
                nq_ = weights_.size();
                if (geometry && spec.dimension == 2)
                {
                    // Of the point expressions and the cylindrical terms.
                    const auto &xyz = geometry->get_xyz();
                    radius_.resize(nq_);
                    for (std::size_t qp = 0; qp < nq_; ++qp)
                        radius_[qp] = std::sqrt(xyz[qp](0) * xyz[qp](0) + xyz[qp](2) * xyz[qp](2));
                }

                // The curves of the laws selected, keyed by the row that selects each law.
                for (std::size_t l = 0; l < kLaws; ++l)
                {
                    const registry::LawId id = spec.laws[l].id;
                    const registry::LawInfo &info = registry::info(id);
                    if (!(in_.laws & registry::bit(id)))
                        continue;
                    const unsigned int row = info.source == registry::LawSource::Material   ? in_.material_id
                                             : info.source == registry::LawSource::Constant ? in_.constants_id
                                                                                            : in_.type_id;
                    const auto read = [&](registry::CurveId curve) -> const CurveData *
                    {
                        const CurveData *data = in_.model_data ? in_.model_data->curve(curve, row) : nullptr;
                        if (!data)
                            fail("law '" + std::string(registry::name(id)) + "' of id " + std::to_string(row) +
                                 " has no curve '" + std::string(registry::kCurveSources[static_cast<std::size_t>(curve)].y) +
                                 "' in the model data.");
                        return data;
                    };
                    if (info.curve != registry::CurveId::COUNT)
                        laws_[l].curve = read(info.curve);
                    for (std::size_t k = 0; k < info.curves.size(); ++k)
                        if (info.curves[k] != registry::CurveId::COUNT)
                            laws_[l].curves[k] = read(info.curves[k]);
                }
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
                    if constexpr (ks.coefficient.kind == CoefficientKind::LawOutput || ks.test < 0 || point_coefficient(ks.coefficient))
                        cacheable = false;
                    else
                    {
                        constexpr formulation::OperandSpec tn = spec.operands[static_cast<std::size_t>(ks.test)];
                        using Test = cpp_t<tn.output>;
                        const QpDofTable<Test> &test = operand(ks.test).template get<Test>();
                        const std::vector<Real> &weights = scaled_weights(ks.coefficient);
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
                    if constexpr (ks.coefficient.kind != CoefficientKind::LawOutput && !point_coefficient(ks.coefficient))
                    {
                        using C = cpp_t<ks.coefficient.type>;
                        const TypedCoefficient<C> c = coefficient<C>(ks.coefficient);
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

            void field_values(FieldKind kind, const ElementType::FieldIndices &indices, Vector &values) override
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
                        if (field.kind != kind || !ElementType::active(field, in_.domain))
                            return;
                        const auto &ids = indices.field[static_cast<std::size_t>(evaluation.field)];
                        const bool dynamic = type_.dynamic(evaluation, in_.domain, in_.laws);
                        if constexpr (evaluation.kind == EvaluationKind::Average)
                        {
                            if (dynamic)
                                average<e>(ids, values);
                            else
                                add_constant_average<e>(ids, values);
                        }
                        else
                        {
                            if (dynamic)
                                project<e>(ids, values);
                            else
                                add_constant_projection<e>(ids, values);
                        }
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
                        check_parameter(static_cast<registry::ParameterId>(c.index));
                    if constexpr (c.scale >= 0)
                        check_parameter(static_cast<registry::ParameterId>(c.scale)); });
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

            // ---- point expressions ----------------------------------------------------------------------------

            static constexpr bool point_coefficient(const formulation::CoefficientSpec &c)
            {
                return c.kind == CoefficientKind::Parameter && registry::is_point(Id, static_cast<registry::ParameterId>(c.index));
            }

            /** @brief What evaluate_expression() reads at one quadrature point: the point expressions there, the others of
             * the element. */
            struct PointSource
            {
                Evaluator &evaluator;
                std::size_t qp;
                Real radius;

                Real r() const { return radius; }
                bool axisymmetric() const { return evaluator.type_.options().axisymmetric; }
                Real get_scalar(registry::ParameterId id)
                {
                    return registry::is_point(Id, id) ? value(id).scalar() : evaluator.in_.parameters->symbol(id).scalar();
                }
                RealVectorValue get_vector(registry::ParameterId id) { return value(id).vector(); }
                RealTensorValue get_tensor(registry::ParameterId id) { return value(id).tensor(); }
                ParameterValue value(registry::ParameterId id)
                {
                    if (!registry::is_point(Id, id))
                        return evaluator.in_.parameters->symbol(id);
                    return evaluator.nq_ > 0 ? evaluator.point_parameter(id)[qp] : registry::evaluate_expression(Id, id, *this);
                }
            };

            /** @brief The values of a point expression, computed once. */
            const std::vector<ParameterValue> &point_parameter(registry::ParameterId id)
            {
                for (const auto &[known, values] : point_parameters_)
                    if (known == id)
                        return *values;
                auto values = std::make_unique<std::vector<ParameterValue>>();
                values->reserve(nq_);
                for (std::size_t qp = 0; qp < nq_; ++qp)
                {
                    PointSource source{*this, qp, radius_[qp]};
                    values->push_back(registry::evaluate_expression(Id, id, source));
                }
                point_parameters_.emplace_back(id, std::move(values));
                return *point_parameters_.back().second;
            }

            /** @brief Reads a parameter so that a missing one aborts; a point expression at r = 1. */
            void check_parameter(registry::ParameterId id)
            {
                if (registry::is_point(Id, id))
                {
                    PointSource source{*this, 0, 1.0};
                    source.value(id);
                }
                else
                    in_.parameters->symbol(id);
            }

            /** @brief JxW times the factor of the coefficient (dl). One factor serves all the kernels of a type: kept. */
            const std::vector<Real> &scaled_weights(const formulation::CoefficientSpec &c)
            {
                if (c.scale < 0)
                    return weights_;
                if (scaled_by_ != c.scale)
                {
                    const auto id = static_cast<registry::ParameterId>(c.scale);
                    scaled_weights_ = weights_;
                    if (registry::is_point(Id, id))
                    {
                        for (std::size_t qp = 0; qp < nq_; ++qp)
                        {
                            PointSource source{*this, qp, radius_[qp]};
                            scaled_weights_[qp] *= registry::evaluate_expression(Id, id, source).scalar();
                        }
                    }
                    else
                    {
                        const Real value = in_.parameters->symbol(id).scalar();
                        for (Real &w : scaled_weights_)
                            w *= value;
                    }
                    scaled_by_ = c.scale;
                }
                return scaled_weights_;
            }

            // ---- operands, coefficients, laws -----------------------------------------------------------------

            /** @brief 1 / r at the quadrature points: the coefficient of the cylindrical terms. */
            const std::vector<Real> &inverse_radius()
            {
                if (inverse_radius_.size() != nq_)
                {
                    inverse_radius_.resize(nq_);
                    for (std::size_t qp = 0; qp < nq_; ++qp)
                        inverse_radius_[qp] = 1.0 / radius_[qp];
                }
                return inverse_radius_;
            }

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
                        add_piece(pieces[p], type_.nabla(pieces[p].nabla), pieces[p].over_r ? &inverse_radius() : nullptr, p == 0, table);
                    table_done_[index] = true;
                }
                return table;
            }

            template <typename C>
            TypedCoefficient<C> coefficient(const formulation::CoefficientSpec &c)
            {
                TypedCoefficient<C> out;
                switch (c.kind)
                {
                case CoefficientKind::One:
                    if constexpr (std::is_same_v<C, Real>)
                        out.values.push_back(c.sign);
                    break;
                case CoefficientKind::Parameter:
                {
                    const auto id = static_cast<registry::ParameterId>(c.index);
                    if (registry::is_point(Id, id))
                    {
                        out.per_qp = true;
                        for (const ParameterValue &value : point_parameter(id))
                            out.values.push_back(c.sign * value.template get<C>());
                    }
                    else
                        out.values.push_back(c.sign * in_.parameters->symbol(id).template get<C>());
                    break;
                }
                case CoefficientKind::LawOutput:
                {
                    // Only in the law variants, used where the law is selected. Picard: the secant for the tangent.
                    out.per_qp = true;
                    auto id = static_cast<registry::LawOutputId>(c.index);
                    if (in_.picard)
                        id = registry::info(id).secant;
                    for (const ParameterValue &value : law_output(id))
                        out.values.push_back(c.sign * value.template get<C>());
                    break;
                }
                }
                return out;
            }

            const std::vector<ParameterValue> &law_output(registry::LawOutputId id)
            {
                const std::size_t l = law_position(spec, registry::info(id).law);
                const formulation::LawSpec &law = spec.laws[l];
                LawState &state = laws_[l];
                if (!state.done)
                {
                    const std::vector<ParameterValue> input = point_values(static_cast<std::size_t>(law.input));
                    std::array<std::vector<ParameterValue>, 2> extra;
                    for (std::size_t k = 0; k < extra.size(); ++k)
                        if (law.inputs[k] >= 0)
                            extra[k] = point_values(static_cast<std::size_t>(law.inputs[k]));
                    state.outputs.assign(law.outputs.size(), std::vector<ParameterValue>(nq_));
                    std::vector<ParameterValue> point(law.outputs.size());
                    std::array<ParameterValue, 2> inputs;
                    for (std::size_t qp = 0; qp < nq_; ++qp)
                    {
                        for (std::size_t k = 0; k < extra.size(); ++k)
                            if (!extra[k].empty())
                                inputs[k] = extra[k][qp];
                        formulation::evaluate_law(Id, law.id, input[qp], inputs.data(), state.curve, state.curves.data(),
                                                  *in_.parameters, point.data());
                        for (std::size_t o = 0; o < point.size(); ++o)
                            state.outputs[o][qp] = point[o];
                    }
                    state.done = true;
                }
                return state.outputs[output_position(law, id)];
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
                const TypedCoefficient<C> c = coefficient<C>(ks.coefficient);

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
                                              operand(ks.trial).template get<Trial>(), scaled_weights(ks.coefficient), result.matrix);
                }
                else if constexpr (ks.test >= 0)
                {
                    constexpr formulation::OperandSpec tn = spec.operands[static_cast<std::size_t>(ks.test)];
                    using Test = cpp_t<tn.output>;
                    static_assert(kernel::has_source<Test, C>, "no product for this kernel (checked by the generator)");
                    kernel::vector(operand(ks.test).template get<Test>(), c.view(), scaled_weights(ks.coefficient), result.vector);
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

            template <std::size_t E>
            void project(const ElementType::FieldRange &ids, Vector &values)
            {
                constexpr formulation::EvaluationSpec evaluation = spec.evaluations[E];
                constexpr auto mass_kernel = static_cast<std::size_t>(evaluation.mass_kernel);
                Vector rhs(static_cast<unsigned int>(ids.size()));
                static_for<evaluation.n_terms>([&](auto i)
                                               {
                    constexpr formulation::TermSpec term = spec.terms[evaluation.first_term + i];
                    if (!used(term))
                        return;
                    if constexpr (term.trial_field < 0)
                        rhs += kernel<term.kernel>().vector;
                    else
                    {
                        // The kernel applied to the solution at the quadrature points, without its matrix.
                        constexpr formulation::KernelSpec ks = spec.kernels[term.kernel];
                        constexpr formulation::OperandSpec tn = spec.operands[static_cast<std::size_t>(ks.test)];
                        constexpr formulation::OperandSpec un = spec.operands[static_cast<std::size_t>(ks.trial)];
                        using C = cpp_t<ks.coefficient.type>;
                        using Test = cpp_t<tn.output>;
                        using Trial = cpp_t<un.output>;
                        const TypedCoefficient<C> c = coefficient<C>(ks.coefficient);
                        kernel::applied(operand(ks.test).template get<Test>(), c.view(), operand(ks.trial).template get<Trial>(),
                                        trial_solution(term), scaled_weights(ks.coefficient), rhs);
                    } });

                Vector x;
                mass_factors<mass_kernel>().cholesky_solve(rhs, x);
                for (std::size_t r = 0; r < ids.size(); ++r)
                    values(ids[r]) = x(static_cast<unsigned int>(r));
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

            /** @brief The terms without trial of a static element field: their quadrature mean, added to @p values. */
            template <std::size_t E>
            void add_constant_average(const ElementType::FieldRange &ids, Vector &values)
            {
                constexpr formulation::EvaluationSpec evaluation = spec.evaluations[E];
                constexpr formulation::FieldSpec field = spec.fields[static_cast<std::size_t>(evaluation.field)];
                using Out = cpp_t<field.value>;
                const std::vector<Real> &w = mean_weights();
                static_for<evaluation.n_terms>([&](auto i)
                                               {
                    constexpr formulation::TermSpec term = spec.terms[evaluation.first_term + i];
                    if constexpr (term.trial_field < 0)
                    {
                        if (!used(term))
                            return;
                        const KernelResult &k = kernel<term.kernel>();
                        for (std::size_t c = 0; c < ids.size(); ++c)
                            for (std::size_t qp = 0; qp < nq_; ++qp)
                                values(ids[c]) += w[qp] * component_of(k.values[qp].template get<Out>(), field.components[c]);
                    } });
            }

            /** @brief The terms without trial of a static nodal field: M^-1 of their sum, added to @p values. */
            template <std::size_t E>
            void add_constant_projection(const ElementType::FieldRange &ids, Vector &values)
            {
                constexpr formulation::EvaluationSpec evaluation = spec.evaluations[E];
                Vector y;
                static_for<evaluation.n_terms>([&](auto i)
                                               {
                    constexpr formulation::TermSpec term = spec.terms[evaluation.first_term + i];
                    if constexpr (term.trial_field < 0)
                    {
                        if (!used(term))
                            return;
                        if (y.size() == 0)
                            y.resize(static_cast<unsigned int>(ids.size()));
                        y += kernel<term.kernel>().vector;
                    } });
                if (y.size() == 0)
                    return;
                Vector x;
                mass_factors<static_cast<std::size_t>(evaluation.mass_kernel)>().cholesky_solve(y, x);
                for (std::size_t r = 0; r < ids.size(); ++r)
                    values(ids[r]) += x(static_cast<unsigned int>(r));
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
                        total += mean_weights_[qp] = weights_[qp];
                    for (Real &v : mean_weights_)
                        v = total > 0.0 ? v / total : 1.0 / static_cast<Real>(nq_);
                }
                return mean_weights_;
            }

            const Inputs in_;
            const ElementType &type_;
            std::size_t nq_ = 0;
            std::vector<Real> weights_;
            std::vector<Real> radius_;         ///< 2D elements.
            std::vector<Real> inverse_radius_; ///< On first use.
            std::vector<Real> scaled_weights_;
            int scaled_by_ = -1;
            std::vector<std::pair<registry::ParameterId, std::unique_ptr<std::vector<ParameterValue>>>> point_parameters_;
            std::vector<Real> mean_weights_;
            std::array<ValueTable, kOperands> tables_{};
            std::array<bool, kOperands> table_done_{};
            std::array<KernelResult, kKernels> kernels_;
            std::array<Matrix, kKernels> factors_{};
            std::array<bool, kKernels> factors_done_{};
            std::array<LawState, kLaws> laws_{};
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

    void ElementEvaluator::field_values(FieldKind kind, const ElementType::FieldIndices &indices, Vector &values)
    {
        impl_->field_values(kind, indices, values);
    }

    void ElementEvaluator::check_parameters()
    {
        impl_->check_parameters();
    }
} // namespace pytec3d
