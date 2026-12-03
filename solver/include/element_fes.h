/**
 * @file element_fes.h
 * @brief ElementFEs: the libMesh FE objects of one element type, for one thread.
 */
#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include <libmesh/elem.h>
#include <libmesh/fe.h>
#include <libmesh/quadrature.h>

#include "element_type.h"
#include "nabla.h"

namespace pytec3d
{
    /**
     * @brief The quadrature rule, the FEs and the nablas (bound to the FEs) of an element type.
     *
     * reinit() changes them, so they cannot be shared: each thread has its own, while the ElementType is the same for
     * all the threads.
     */
    class ElementFEs
    {
    public:
        explicit ElementFEs(const ElementType &type);

        /** @brief Those of the calling thread, built at their first use. */
        static ElementFEs &of_thread(const ElementType &type);

        /**
         * @brief reinit()s on @p elem the FEs @p operation needs in @p domain.
         * @return The FE that gives JxW and the quadrature points; null when the operation computes nothing there.
         */
        const libMesh::FEAbstract *reinit(const libMesh::Elem &elem, registry::Domain domain, Operation operation,
                                          registry::LawMask laws);

        /** @brief Nabla @p index of the spec. */
        const Nabla &nabla(std::size_t index) const { return nablas_[index]; }

    private:
        const ElementType *type_;
        std::unique_ptr<libMesh::QBase> quadrature_;
        std::vector<std::unique_ptr<libMesh::FEAbstract>> fes_;
        std::vector<Nabla> nablas_;
    };
} // namespace pytec3d
