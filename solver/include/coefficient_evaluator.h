/**
 * @file coefficient_evaluator.h
 * @brief CoefficientEvaluator: all that varies from one quadrature point to the next on one element.
 *
 *  - the values of the coefficients (values()): constants, parameters, point expressions, law outputs;
 *  - the weights JxW, times the scalar factor of a coefficient (scaled_weights(), dl);
 *  - 1 / r, the coefficient of the cylindrical terms (inverse_radius()).
 * Each is computed on first use, once. Compiled for each element type, as its evaluator (element_evaluator.cpp).
 */
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <libmesh/fe_base.h>

#include "coefficient.h"
#include "element_evaluator.h"
#include "formulations.h"
#include "logging.h"
#include "model_data.h"

namespace pytec3d
{
    template <registry::ElementTypeId Id>
    class CoefficientEvaluator
    {
        using Real = libMesh::Real;
        using CoefficientKind = formulation::CoefficientKind;
        static constexpr const formulation::ElementTypeSpec &spec = formulation::kElementTypes[static_cast<std::size_t>(Id)];
        static constexpr std::size_t kLaws = spec.laws.size();

    public:
        /** @param geometry The FE that gives JxW and the quadrature points; null: no points. */
        CoefficientEvaluator(const ElementEvaluator::Inputs &inputs, const libMesh::FEAbstract *geometry)
            : in_(inputs), axisymmetric_(inputs.type->options().axisymmetric)
        {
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

        std::size_t nq() const { return nq_; }

        /** @brief The radius at the quadrature points (2D elements). */
        const std::vector<Real> &radius() const { return radius_; }

        /** @brief The quadrature points without an FE: their number and radius, kept from an evaluator that had one. */
        void set_points(std::size_t nq, const std::vector<Real> &radius)
        {
            nq_ = nq;
            radius_ = radius;
        }

        /** @brief JxW. */
        const std::vector<Real> &weights() const { return weights_; }

        /** @brief The coefficient is a point expression. */
        static constexpr bool is_point(const formulation::CoefficientSpec &c)
        {
            return c.kind == CoefficientKind::Parameter && registry::is_point(Id, static_cast<registry::ParameterId>(c.index));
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

        /**
         * @brief The values of @p c, sign included (its scale is in scaled_weights()).
         * @param point_values point_values(e): the field of quadrature evaluation e at the points, a law input.
         */
        template <typename C, typename PointValues>
        CoefficientValues<C> values(const formulation::CoefficientSpec &c, PointValues &&point_values)
        {
            CoefficientValues<C> out;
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
                for (const ParameterValue &value : law_output(id, point_values))
                    out.values.push_back(c.sign * value.template get<C>());
                break;
            }
            }
            return out;
        }

    private:
        [[noreturn]] static void fail(const std::string &message)
        {
            logging::error_and_abort("ElementEvaluator: " + message);
        }

        static constexpr std::size_t law_position(const formulation::ElementTypeSpec &spec, registry::LawId id)
        {
            for (std::size_t l = 0; l < spec.laws.size(); ++l)
                if (spec.laws[l].id == id)
                    return l;
            return spec.laws.size();
        }

        static constexpr std::size_t output_position(const formulation::LawSpec &law, registry::LawOutputId id)
        {
            for (std::size_t o = 0; o < law.outputs.size(); ++o)
                if (law.outputs[o] == id)
                    return o;
            return law.outputs.size();
        }

        struct LawState
        {
            const CurveData *curve = nullptr; ///< Of the model data row selecting the law, if the law has a curve.
            std::array<const CurveData *, 2> curves{}; ///< Its named curves, of the same row.
            bool done = false;
            std::vector<std::vector<ParameterValue>> outputs; ///< [output][qp].
        };

        /** @brief What evaluate_expression() reads at one quadrature point: the point expressions there, the others of
         * the element. */
        struct PointSource
        {
            CoefficientEvaluator &evaluator;
            std::size_t qp;
            Real radius;

            Real r() const { return radius; }
            bool axisymmetric() const { return evaluator.axisymmetric_; }
            Real get_scalar(registry::ParameterId id)
            {
                return registry::is_point(Id, id) ? value(id).scalar() : evaluator.in_.parameters->symbol(id).scalar();
            }
            libMesh::RealVectorValue get_vector(registry::ParameterId id) { return value(id).vector(); }
            libMesh::RealTensorValue get_tensor(registry::ParameterId id) { return value(id).tensor(); }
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

        template <typename PointValues>
        const std::vector<ParameterValue> &law_output(registry::LawOutputId id, PointValues &point_values)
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

        const ElementEvaluator::Inputs &in_; ///< Of the element evaluator, which holds this object.
        const bool axisymmetric_;
        std::size_t nq_ = 0;
        std::vector<Real> weights_;
        std::vector<Real> radius_;         ///< 2D elements.
        std::vector<Real> inverse_radius_; ///< On first use.
        std::vector<Real> scaled_weights_;
        int scaled_by_ = -1;
        std::vector<std::pair<registry::ParameterId, std::unique_ptr<std::vector<ParameterValue>>>> point_parameters_;
        std::array<LawState, kLaws> laws_{};
    };
} // namespace pytec3d
