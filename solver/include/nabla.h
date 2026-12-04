/**
 * @file nabla.h
 * @brief Nabla: one derivative (value, grad, curl, div) of the shape functions of one FE, as libMesh gives it.
 *
 *  - scalar FE (FEBase):       phi Real, dphi RealVectorValue;
 *  - vector FE (FEVectorBase): phi RealVectorValue, div_phi Real, curl_phi RealVectorValue, dphi RealTensorValue.
 * Evaluated on the element the FE was last reinit()ed on, it gives libMesh's values [shape function][quadrature
 * point]. It knows
 * nothing of the geometry (axisymmetric, out of plane): the operands of the kernels, curl(A_z) for instance, are sums
 * of nablas times coefficients, which the parser of the element library writes (OperandSpec; operand.h).
 *
 * The shape functions are in libMesh's order: for a vector Lagrange FE, node by node and component by
 * component within a node (shape i is the scalar shape i / dim on component i % dim), the order of the DOFs of a
 * vector variable.
 */
#pragma once

#include <libmesh/fe_base.h>

#include "formulation_spec.h"

namespace pytec3d
{
    class Nabla
    {
    public:
        /** @brief Binds @p spec to @p fe and requests from it the data the operator reads. */
        Nabla(const formulation::NablaSpec &spec, libMesh::FEAbstract &fe);

        const formulation::NablaSpec &spec() const { return *spec_; }

        unsigned int n_quadrature_points() const { return fe_->n_quadrature_points(); }

        /**
         * @brief fn(values), libMesh's values [shape function][quadrature point] on the element the FE was last
         * reinit()ed on, not copied; false: the operator is not defined on the FE.
         */
        template <typename Fn>
        bool visit(Fn &&fn) const
        {
            using formulation::Operator;
            if (vector_)
            {
                const auto &fe = static_cast<const libMesh::FEVectorBase &>(*fe_);
                if (spec_->op == Operator::Identity)
                    fn(fe.get_phi());
                else if (spec_->op == Operator::Curl)
                    fn(fe.get_curl_phi());
                else if (spec_->op == Operator::Div)
                    fn(fe.get_div_phi());
                else
                    fn(fe.get_dphi());
                return true;
            }
            const auto &fe = static_cast<const libMesh::FEBase &>(*fe_);
            if (spec_->op == Operator::Identity)
                fn(fe.get_phi());
            else if (spec_->op == Operator::Grad)
                fn(fe.get_dphi());
            else
                return false;
            return true;
        }

    private:
        const formulation::NablaSpec *spec_;
        libMesh::FEAbstract *fe_;
        bool vector_;
    };

} // namespace pytec3d
