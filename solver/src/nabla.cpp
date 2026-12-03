/**
 * @file nabla.cpp
 * @brief Nabla: the derivatives of the scalar and vector FEs; the pieces of the operands.
 */
#include "nabla.h"

#include <string>

#include <libmesh/fe.h>
#include <libmesh/fe_interface.h>

#include "logging.h"

namespace pytec3d
{
    namespace
    {
        using formulation::Operator;
        using formulation::PieceMap;
        using libMesh::Real;
        using libMesh::RealTensorValue;
        using libMesh::RealVectorValue;

        [[noreturn]] void fail(const std::string &message)
        {
            logging::error_and_abort("Nabla: " + message);
        }

        bool is_vector(const libMesh::FEAbstract &fe)
        {
            return libMesh::FEInterface::field_type(fe.get_fe_type().family) == libMesh::TYPE_VECTOR;
        }

        // out[qp][i] (+)= map(values[i][qp], 1 or 1 / r): libMesh's values are [shape function][quadrature point].
        template <typename Out, typename Values, typename Map>
        void add_values(const Values &values, unsigned int nq, const std::vector<Real> *radius, bool first,
                        QpDofTable<Out> &out, Map &&map)
        {
            const std::size_t n = values.size();
            if (first)
                out.assign(nq, std::vector<Out>(n));
            for (unsigned int qp = 0; qp < nq; ++qp)
            {
                const Real s = radius ? 1.0 / (*radius)[qp] : 1.0;
                auto &row = out[qp];
                for (std::size_t i = 0; i < n; ++i)
                    if (first)
                        row[i] = map(values[i][qp], s);
                    else
                        row[i] += map(values[i][qp], s);
            }
        }
    } // namespace

    std::size_t ValueTable::n_dofs() const
    {
        switch (type)
        {
        case formulation::ValueType::Scalar:
            return scalar.empty() ? 0 : scalar.front().size();
        case formulation::ValueType::Vector:
            return vector.empty() ? 0 : vector.front().size();
        case formulation::ValueType::Tensor:
            return tensor.empty() ? 0 : tensor.front().size();
        }
        return 0;
    }

    Nabla::Nabla(const formulation::NablaSpec &spec, libMesh::FEAbstract &fe) : spec_(&spec), fe_(&fe)
    {
        // The FE computes on reinit() only what was requested before.
        if (is_vector(fe))
        {
            auto &vector_fe = static_cast<libMesh::FEVectorBase &>(fe);
            vector_fe.get_phi();
            if (spec.op == Operator::Curl)
                vector_fe.get_curl_phi();
            else if (spec.op == Operator::Div)
                vector_fe.get_div_phi();
            else if (spec.op == Operator::Grad)
                vector_fe.get_dphi();
        }
        else
        {
            auto &scalar_fe = static_cast<libMesh::FEBase &>(fe);
            scalar_fe.get_phi();
            if (spec.op == Operator::Grad)
                scalar_fe.get_dphi();
        }
        fe.get_xyz();
    }

    void Nabla::add(const formulation::PieceSpec &piece, const std::vector<Real> &radius, bool first, ValueTable &out) const
    {
        const unsigned int nq = fe_->n_quadrature_points();
        const std::vector<Real> *r = piece.over_r ? &radius : nullptr;
        const auto &c = piece.constant;
        const auto dot = [](const Real *m, const RealVectorValue &v) { return m[0] * v(0) + m[1] * v(1) + m[2] * v(2); };

        const auto scalar = [&](const auto &values)
        {
            if (piece.map == PieceMap::Axis)
                add_values(values, nq, r, first, out.vector,
                           [&](Real v, Real s) { return RealVectorValue(s * v * c[0], s * v * c[1], s * v * c[2]); });
            else
                add_values(values, nq, r, first, out.scalar, [&](Real v, Real s) { return s * c[0] * v; });
        };
        const auto vector = [&](const auto &values)
        {
            if (piece.map == PieceMap::Matrix)
                add_values(values, nq, r, first, out.vector,
                           [&](const RealVectorValue &v, Real s)
                           { return RealVectorValue(s * dot(&c[0], v), s * dot(&c[3], v), s * dot(&c[6], v)); });
            else if (piece.map == PieceMap::Dot)
                add_values(values, nq, r, first, out.scalar, [&](const RealVectorValue &v, Real s) { return s * dot(&c[0], v); });
            else if (c[0] == 1.0 && !r && first)
                add_values(values, nq, r, first, out.vector, [](const RealVectorValue &v, Real) { return v; });
            else
                add_values(values, nq, r, first, out.vector,
                           [&](const RealVectorValue &v, Real s) { return RealVectorValue(s * c[0] * v); });
        };

        if (is_vector(*fe_))
        {
            const auto &fe = static_cast<const libMesh::FEVectorBase &>(*fe_);
            switch (spec_->op)
            {
            case Operator::Identity:
                return vector(fe.get_phi());
            case Operator::Curl:
                return vector(fe.get_curl_phi());
            case Operator::Div:
                return scalar(fe.get_div_phi());
            case Operator::Grad:
                return add_values(fe.get_dphi(), nq, r, first, out.tensor,
                                  [&](const RealTensorValue &v, Real s) { return RealTensorValue(s * c[0] * v); });
            }
        }
        const auto &fe = static_cast<const libMesh::FEBase &>(*fe_);
        if (spec_->op == Operator::Identity)
            return scalar(fe.get_phi());
        if (spec_->op == Operator::Grad)
            return vector(fe.get_dphi());
        fail("operator not defined on a scalar FE.");
    }
} // namespace pytec3d
