/**
 * @file operand.cpp
 * @brief The pieces of the operands: coefficient x constant x nabla at each quadrature point.
 */
#include "operand.h"

#include <type_traits>

#include "logging.h"

namespace pytec3d
{
    namespace
    {
        using formulation::PieceMap;
        using libMesh::Real;
        using libMesh::RealTensorValue;
        using libMesh::RealVectorValue;

        // out[qp][i] (+)= map(values[i][qp], coefficient[qp] or 1): libMesh's values are [shape function][quadrature point].
        template <typename Out, typename Values, typename Map>
        void add_values(const Values &values, unsigned int nq, const std::vector<Real> *coefficient, bool first,
                        QpDofTable<Out> &out, Map &&map)
        {
            const std::size_t n = values.size();
            if (first)
                out.assign(nq, std::vector<Out>(n));
            for (unsigned int qp = 0; qp < nq; ++qp)
            {
                const Real s = coefficient ? (*coefficient)[qp] : 1.0;
                auto &row = out[qp];
                for (std::size_t i = 0; i < n; ++i)
                    if (first)
                        row[i] = map(values[i][qp], s);
                    else
                        row[i] += map(values[i][qp], s);
            }
        }
    } // namespace

    void add_piece(const formulation::PieceSpec &piece, const Nabla &nabla, const std::vector<Real> *coefficient, bool first,
                   ValueTable &out)
    {
        const unsigned int nq = nabla.n_quadrature_points();
        const auto &c = piece.constant;
        const auto dot = [](const Real *m, const RealVectorValue &v) { return m[0] * v(0) + m[1] * v(1) + m[2] * v(2); };

        const auto scalar = [&](const auto &values)
        {
            if (piece.map == PieceMap::Axis)
                add_values(values, nq, coefficient, first, out.vector,
                           [&](Real v, Real s) { return RealVectorValue(s * v * c[0], s * v * c[1], s * v * c[2]); });
            else
                add_values(values, nq, coefficient, first, out.scalar, [&](Real v, Real s) { return s * c[0] * v; });
        };
        const auto vector = [&](const auto &values)
        {
            if (piece.map == PieceMap::Matrix)
                add_values(values, nq, coefficient, first, out.vector,
                           [&](const RealVectorValue &v, Real s)
                           { return RealVectorValue(s * dot(&c[0], v), s * dot(&c[3], v), s * dot(&c[6], v)); });
            else if (piece.map == PieceMap::Dot)
                add_values(values, nq, coefficient, first, out.scalar, [&](const RealVectorValue &v, Real s) { return s * dot(&c[0], v); });
            else if (c[0] == 1.0 && !coefficient && first)
                add_values(values, nq, coefficient, first, out.vector, [](const RealVectorValue &v, Real) { return v; });
            else
                add_values(values, nq, coefficient, first, out.vector,
                           [&](const RealVectorValue &v, Real s) { return RealVectorValue(s * c[0] * v); });
        };

        const bool defined = nabla.visit([&](const auto &values)
                                         {
            using Value = std::decay_t<decltype(values[0][0])>;
            if constexpr (std::is_same_v<Value, Real>)
                scalar(values);
            else if constexpr (std::is_same_v<Value, RealVectorValue>)
                vector(values);
            else
                add_values(values, nq, coefficient, first, out.tensor,
                           [&](const RealTensorValue &v, Real s) { return RealTensorValue(s * c[0] * v); }); });
        if (!defined)
            logging::error_and_abort("Nabla: operator not defined on a scalar FE.");
    }
} // namespace pytec3d
