/**
 * @file coefficient.h
 * @brief The values of a kernel coefficient on one element (its description: formulation::CoefficientSpec).
 */
#pragma once

#include <cstddef>
#include <vector>

namespace pytec3d
{
    /** @brief What a kernel reads: one value, or one per quadrature point. */
    template <typename C>
    struct CoefficientView
    {
        const C *values = nullptr;
        bool per_qp = false;
        const C &operator[](std::size_t qp) const { return per_qp ? values[qp] : values[0]; }
    };

    /** @brief The values themselves: one, or one per quadrature point. */
    template <typename C>
    struct CoefficientValues
    {
        std::vector<C> values;
        bool per_qp = false;
        CoefficientView<C> view() const { return {values.data(), per_qp}; }
    };
} // namespace pytec3d
