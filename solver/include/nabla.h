/**
 * @file nabla.h
 * @brief Nabla: one derivative (value, grad, curl, div) of the shape functions of one FE, as libMesh gives it.
 *
 *  - scalar FE (FEBase):       phi Real, dphi RealVectorValue;
 *  - vector FE (FEVectorBase): phi RealVectorValue, div_phi Real, curl_phi RealVectorValue, dphi RealTensorValue.
 * Evaluated on the element the FE was last reinit()ed on, it gives a table [quadrature point][shape function]. It knows
 * nothing of the geometry (axisymmetric, out of plane): the operands of the kernels, curl(A_z) for instance, are sums
 * of nablas times constants or constants over r, which the parser of the element library writes (OperandSpec).
 *
 * The shape functions are in libMesh's order: for a vector Lagrange FE, node by node and component by
 * component within a node (shape i is the scalar shape i / dim on component i % dim), the order of the DOFs of a
 * vector variable.
 */
#pragma once

#include <vector>

#include <libmesh/libmesh_common.h>
#include <libmesh/tensor_value.h>
#include <libmesh/vector_value.h>

#include "formulation_spec.h"

namespace libMesh
{
    class FEAbstract;
}

namespace pytec3d
{
    /** @brief Values [quadrature point][shape function]. */
    template <typename T>
    using QpDofTable = std::vector<std::vector<T>>;

    /** @brief A table of one of the three value types. */
    struct ValueTable
    {
        formulation::ValueType type = formulation::ValueType::Scalar;
        QpDofTable<libMesh::Real> scalar;
        QpDofTable<libMesh::RealVectorValue> vector;
        QpDofTable<libMesh::RealTensorValue> tensor;

        template <typename T>
        const QpDofTable<T> &get() const;
        template <typename T>
        QpDofTable<T> &get();

        /** @brief Number of shape functions (columns). */
        std::size_t n_dofs() const;
    };

    template <>
    inline const QpDofTable<libMesh::Real> &ValueTable::get() const { return scalar; }
    template <>
    inline const QpDofTable<libMesh::RealVectorValue> &ValueTable::get() const { return vector; }
    template <>
    inline const QpDofTable<libMesh::RealTensorValue> &ValueTable::get() const { return tensor; }
    template <>
    inline QpDofTable<libMesh::Real> &ValueTable::get() { return scalar; }
    template <>
    inline QpDofTable<libMesh::RealVectorValue> &ValueTable::get() { return vector; }
    template <>
    inline QpDofTable<libMesh::RealTensorValue> &ValueTable::get() { return tensor; }

    class Nabla
    {
    public:
        /** @brief Binds @p spec to @p fe and requests from it the data the operator reads. */
        Nabla(const formulation::NablaSpec &spec, libMesh::FEAbstract &fe);

        const formulation::NablaSpec &spec() const { return *spec_; }

        /**
         * @brief out += the piece of an operand (= it when @p first), on the element the FE was last reinit()ed on.
         * @param radius Of the quadrature points, read by the pieces over r only.
         */
        void add(const formulation::PieceSpec &piece, const std::vector<libMesh::Real> &radius, bool first, ValueTable &out) const;

    private:
        const formulation::NablaSpec *spec_;
        libMesh::FEAbstract *fe_;
    };

} // namespace pytec3d
