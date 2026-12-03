/**
 * @file nabla.cpp
 * @brief Nabla: the derivatives of the scalar and vector FEs.
 */
#include "nabla.h"

#include <libmesh/fe.h>
#include <libmesh/fe_interface.h>

namespace pytec3d
{
    using formulation::Operator;

    Nabla::Nabla(const formulation::NablaSpec &spec, libMesh::FEAbstract &fe) : spec_(&spec), fe_(&fe),
          vector_(libMesh::FEInterface::field_type(fe.get_fe_type().family) == libMesh::TYPE_VECTOR)
    {
        // The FE computes on reinit() only what was requested before.
        if (vector_)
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
    }
} // namespace pytec3d
