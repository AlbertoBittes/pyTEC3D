/**
 * @file operand.h
 * @brief Operands: an operator on a field, e.g. curl(A_z), from the nablas of its FE.
 *
 * An operand is a sum of pieces coefficient x constant x nabla (OperandSpec, written by the parser of the element
 * library). The nabla is the derivative alone; what depends on the geometry at the quadrature points (1 / r in the
 * cylindrical terms) is the coefficient, given by the evaluator.
 */
#pragma once

#include <vector>

#include "nabla.h"
#include "value_table.h"

namespace pytec3d
{
    /**
     * @brief out += coefficient x @p piece of @p nabla (= when @p first), on the element its FE was last reinit()ed on.
     * @param coefficient One value per quadrature point; null: 1.
     */
    void add_piece(const formulation::PieceSpec &piece, const Nabla &nabla, const std::vector<libMesh::Real> *coefficient,
                   bool first, ValueTable &out);
} // namespace pytec3d
