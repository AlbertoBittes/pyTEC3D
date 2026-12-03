/**
 * @file element_fes.cpp
 * @brief ElementFEs: the FE objects of an element type, for one thread.
 */
#include "element_fes.h"

#include <unordered_map>

#include <libmesh/quadrature_gauss.h>

namespace pytec3d
{
    ElementFEs::ElementFEs(const ElementType &type)
        : type_(&type)
    {
        const formulation::ElementTypeSpec &spec = type.spec();
        quadrature_ = std::make_unique<libMesh::QGauss>(type.dimension(), static_cast<libMesh::Order>(type.quadrature_order()));
        for (const formulation::FESpec &fe : spec.fes)
        {
            fes_.push_back(libMesh::FEAbstract::build(type.dimension(), libMesh::FEType(type.order(fe.order), fe.family)));
            fes_.back()->attach_quadrature_rule(quadrature_.get());
        }
        // Any of them can give the geometry of an operation.
        for (auto &fe : fes_)
        {
            fe->get_JxW();
            fe->get_xyz();
        }
        nablas_.reserve(spec.nablas.size());
        for (const formulation::NablaSpec &nabla : spec.nablas)
            nablas_.emplace_back(nabla, *fes_[nabla.fe]);
    }

    ElementFEs &ElementFEs::of_thread(const ElementType &type)
    {
        thread_local std::unordered_map<std::size_t, std::unique_ptr<ElementFEs>> by_type;
        std::unique_ptr<ElementFEs> &fes = by_type[type.instance()];
        if (!fes)
            fes = std::make_unique<ElementFEs>(type);
        return *fes;
    }

    const libMesh::FEAbstract *ElementFEs::reinit(const libMesh::Elem &elem, registry::Domain domain, Operation operation,
                                                  registry::LawMask laws)
    {
        if (operation == Operation::Parameters)
            return nullptr;
        const std::vector<std::size_t> &needed = type_->needed_fes(domain, operation, laws);
        for (const std::size_t fe : needed)
            fes_[fe]->reinit(&elem);
        return needed.empty() ? nullptr : fes_[needed.front()].get();
    }
} // namespace pytec3d
