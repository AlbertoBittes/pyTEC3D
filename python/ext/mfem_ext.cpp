// pytec3d._mfem_ext: what PyMFEM does not wrap, on the PyMFEM objects themselves (one shared libmfem).
//
// PyMFEM objects are borrowed through the SWIG runtime of PyMFEM (type table "PyMFEM"; the header swigpyrun.h is
// generated with `swig -python -external-runtime`, SWIG >= 4.2): type-checked, no copies. Objects created here are
// handed to Python as PyMFEM proxies that own them.
//
//  - mumps_solver(A, symmetric): MFEM's MUMPSSolver on a HypreParMatrix (symmetric: LDL^T, indefinite allowed), as an mfem.Solver.
//  - ams_set_interior_nodes(ams, nodes): hypre AMS for problems with zero-conductivity regions
//    (HYPRE_AMSSetInteriorNodes): nodes = 1 on the H1 true DOFs interior to the regions without mass term.
//  - ams_set_interpolations(ams, pix, piy, piz): replaces the Nedelec interpolations of the vector auxiliary space
//    of an AMS solver before its setup (rotational periodicity: interpolations of a rotation invariant frame).
#include <Python.h>
#define SWIG_TYPE_TABLE PyMFEM
#include "swigpyrun.h"
#include <pybind11/pybind11.h>
#include <mfem.hpp>
#include <stdexcept>
#include <string>

namespace py = pybind11;

template <class T> T *borrow(py::handle obj, const char *type_name)
{
    swig_type_info *ti = SWIG_TypeQuery(type_name);
    void *p = nullptr;
    if (!ti || !SWIG_IsOK(SWIG_ConvertPtr(obj.ptr(), &p, ti, 0)))
        throw py::type_error(std::string("expected a PyMFEM ") + type_name);
    return static_cast<T *>(p);
}

static py::object to_pymfem(void *p, const char *type_name, bool own)
{
    swig_type_info *ti = SWIG_TypeQuery(type_name);
    if (!ti)
        throw std::runtime_error(std::string("SWIG type not registered: ") + type_name);
    return py::reinterpret_steal<py::object>(SWIG_NewPointerObj(p, ti, own ? SWIG_POINTER_OWN : 0));
}

static py::object mumps_solver(py::handle A, bool symmetric)
{
#ifdef MFEM_USE_MUMPS
    auto *a = borrow<mfem::HypreParMatrix>(A, "mfem::HypreParMatrix *");
    auto *s = new mfem::MUMPSSolver(a->GetComm());
    s->SetPrintLevel(0);
    s->SetMatrixSymType(symmetric ? mfem::MUMPSSolver::MatType::SYMMETRIC_INDEFINITE
                                  : mfem::MUMPSSolver::MatType::UNSYMMETRIC);
    s->SetOperator(*a);
    return to_pymfem(static_cast<mfem::Solver *>(s), "mfem::Solver *", true);
#else
    throw std::runtime_error("MFEM was built without MUMPS");
#endif
}

static void ams_set_interior_nodes(py::handle ams, py::handle nodes, int projection_frequency)
{
    auto *s = borrow<mfem::HypreAMS>(ams, "_p_mfem__HypreAMS");  // PyMFEM registers it by its mangled name
    auto *v = borrow<mfem::HypreParVector>(nodes, "mfem::HypreParVector *");
    HYPRE_Solver h = *s;
    HYPRE_AMSSetInteriorNodes(h, static_cast<HYPRE_ParVector>(*v));
    HYPRE_AMSSetProjectionFrequency(h, projection_frequency);
}

static void ams_set_interpolations(py::handle ams, py::handle pix, py::handle piy, py::handle piz)
{
    auto *s = borrow<mfem::HypreAMS>(ams, "_p_mfem__HypreAMS");
    auto *x = borrow<mfem::HypreParMatrix>(pix, "mfem::HypreParMatrix *");
    auto *y = borrow<mfem::HypreParMatrix>(piy, "mfem::HypreParMatrix *");
    auto *z = borrow<mfem::HypreParMatrix>(piz, "mfem::HypreParMatrix *");
    HYPRE_Solver h = *s;
    HYPRE_AMSSetInterpolations(h, nullptr, *x, *y, *z);
}

PYBIND11_MODULE(_mfem_ext, m)
{
    m.def("ams_set_interpolations", &ams_set_interpolations, py::arg("ams"), py::arg("pix"), py::arg("piy"), py::arg("piz"));
    m.def("mumps_solver", &mumps_solver, py::arg("A"), py::arg("symmetric") = false);
    m.def("ams_set_interior_nodes", &ams_set_interior_nodes, py::arg("ams"), py::arg("nodes"),
          py::arg("projection_frequency") = 5);
}
