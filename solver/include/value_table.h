/**
 * @file value_table.h
 * @brief ValueTable: the values of an operand, [quadrature point][shape function].
 */
#pragma once

#include <vector>

#include <libmesh/libmesh_common.h>
#include <libmesh/tensor_value.h>
#include <libmesh/vector_value.h>

#include "formulation_spec.h"

namespace pytec3d
{
    /** @brief C++ type of a value type. */
    template <formulation::ValueType Type>
    struct cpp_type
    {
        using type = libMesh::Real;
    };
    template <>
    struct cpp_type<formulation::ValueType::Vector>
    {
        using type = libMesh::RealVectorValue;
    };
    template <>
    struct cpp_type<formulation::ValueType::Tensor>
    {
        using type = libMesh::RealTensorValue;
    };
    template <formulation::ValueType Type>
    using cpp_t = typename cpp_type<Type>::type;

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
        std::size_t n_dofs() const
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
} // namespace pytec3d
