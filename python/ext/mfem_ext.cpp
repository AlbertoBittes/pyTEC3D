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
//  - set_attributes(mesh, attributes), set_bdr_attributes(mesh, attributes): the attributes of all the elements /
//    boundary elements (int32 arrays), then SetAttributes().
//  - reduced_mumps(A, free, symmetric, ordering, reuse, print_level): MUMPS on the free rows / columns of an
//    eliminated monolithic system (P^T A P, P the selection of the local free true DOFs @p free): the matrix the old
//    solver factorized; Mult: y = P (P^T A P)^-1 P^T x + x on the constrained (identity) rows. SetOperator(A') with the
//    same free set: a numeric refactorization (the symbolic analysis kept when @p reuse).
//  - quadrature_weights(qspace): the physical weights (ip.weight * det J) of all the points of a QuadratureSpace,
//    element by element (QuadratureSpace::GetWeights crashes in GeometricFactors on L2 mesh nodes, periodic meshes).
#include <Python.h>
#define SWIG_TYPE_TABLE PyMFEM
#include "swigpyrun.h"
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <mfem.hpp>
#include <stdexcept>
#include <string>
#include <vector>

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

#ifdef MFEM_USE_MUMPS
class ReducedMUMPS : public mfem::Solver
{
public:
    ReducedMUMPS(const mfem::HypreParMatrix &A, const int *free, int nfree, bool symmetric, const std::string &ordering,
                 bool reuse, int print_level)
        : mfem::Solver(A.Height()), comm(A.GetComm()), mumps(A.GetComm())
    {
        // P: rows = the local true DOFs of A (its row partition), columns = the free ones (a new partition)
        HYPRE_BigInt nloc = nfree, first = 0, total = 0;
        MPI_Scan(&nloc, &first, 1, HYPRE_MPI_BIG_INT, MPI_SUM, comm);
        first -= nloc;
        MPI_Allreduce(&nloc, &total, 1, HYPRE_MPI_BIG_INT, MPI_SUM, comm);
        col_starts[0] = first;
        col_starts[1] = first + nloc;
        row_starts[0] = A.GetRowStarts()[0];
        row_starts[1] = A.GetRowStarts()[1];
        diag = new mfem::SparseMatrix(A.Height(), nfree);
        for (int i = 0; i < nfree; i++)
            diag->Set(free[i], i, 1.0);
        diag->Finalize();
        P = new mfem::HypreParMatrix(comm, A.GetGlobalNumRows(), total, row_starts, col_starts, diag);
        is_free.assign(A.Height(), 0);
        for (int i = 0; i < nfree; i++)
            is_free[free[i]] = 1;
        mumps.SetPrintLevel(print_level);
        mumps.SetMatrixSymType(symmetric ? mfem::MUMPSSolver::MatType::SYMMETRIC_INDEFINITE
                                         : mfem::MUMPSSolver::MatType::UNSYMMETRIC);
        using RS = mfem::MUMPSSolver::ReorderingStrategy;
        RS method = ordering == "metis" ? RS::METIS : ordering == "parmetis" ? RS::PARMETIS
                  : ordering == "scotch" ? RS::SCOTCH : ordering == "ptscotch" ? RS::PTSCOTCH
                  : ordering == "amd" ? RS::AMD : ordering == "pord" ? RS::PORD : RS::AUTOMATIC;
        mumps.SetReorderingStrategy(method);
        mumps.SetReorderingReuse(reuse);
        xf.SetSize(nfree);
        yf.SetSize(nfree);
        SetOperator(A);
    }
    ~ReducedMUMPS() override { delete Ar; delete P; delete diag; }

    void SetOperator(const mfem::Operator &op) override
    {
        auto *A = dynamic_cast<const mfem::HypreParMatrix *>(&op);
        MFEM_VERIFY(A, "ReducedMUMPS: a HypreParMatrix");
        double t0 = MPI_Wtime();
        mfem::HypreParMatrix *R = mfem::RAP(A, P);
        double t1 = MPI_Wtime();
        mumps.SetOperator(*R);   // analysis (unless reused) + numeric factorization
        double t2 = MPI_Wtime();
        delete Ar;
        Ar = R;
        rap_seconds = t1 - t0;
        factor_seconds = t2 - t1;
        reduced_size = Ar->GetGlobalNumRows();
    }

    void Mult(const mfem::Vector &x, mfem::Vector &y) const override
    {
        P->MultTranspose(x, xf);
        mumps.Mult(xf, yf);
        P->Mult(yf, y);
        for (int i = 0; i < y.Size(); i++)
            if (!is_free[i])
                y(i) = x(i);
    }

    double rap_seconds = 0.0, factor_seconds = 0.0;
    HYPRE_BigInt reduced_size = 0;

private:
    MPI_Comm comm;
    mfem::MUMPSSolver mumps;
    mfem::SparseMatrix *diag = nullptr;
    mfem::HypreParMatrix *P = nullptr, *Ar = nullptr;
    HYPRE_BigInt row_starts[2], col_starts[2];
    std::vector<char> is_free;
    mutable mfem::Vector xf, yf;
};
#endif

static py::object reduced_mumps(py::handle A, py::array_t<int, py::array::c_style | py::array::forcecast> free,
                                bool symmetric, std::string ordering, bool reuse, int print_level)
{
#ifdef MFEM_USE_MUMPS
    auto *a = borrow<mfem::HypreParMatrix>(A, "mfem::HypreParMatrix *");
    auto *s = new ReducedMUMPS(*a, free.data(), (int)free.shape(0), symmetric, ordering, reuse, print_level);
    return to_pymfem(static_cast<mfem::Solver *>(s), "mfem::Solver *", true);
#else
    throw std::runtime_error("MFEM was built without MUMPS");
#endif
}

static py::tuple reduced_mumps_stats(py::handle solver)
{
#ifdef MFEM_USE_MUMPS
    auto *s = dynamic_cast<ReducedMUMPS *>(borrow<mfem::Solver>(solver, "mfem::Solver *"));
    if (!s)
        throw py::type_error("not a reduced_mumps solver");
    return py::make_tuple(s->rap_seconds, s->factor_seconds, (long long)s->reduced_size);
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

static void set_attributes(py::handle mesh, py::array_t<int, py::array::c_style | py::array::forcecast> attributes)
{
    auto *m = borrow<mfem::Mesh>(mesh, "mfem::Mesh *");
    if (attributes.ndim() != 1 || attributes.shape(0) != m->GetNE())
        throw py::value_error("set_attributes: one attribute per element");
    const int *a = attributes.data();
    for (int e = 0; e < m->GetNE(); e++)
        m->SetAttribute(e, a[e]);
    m->SetAttributes();
}

static py::array_t<double> quadrature_weights(py::handle qspace)
{
    auto *qs = borrow<mfem::QuadratureSpace>(qspace, "mfem::QuadratureSpace *");
    mfem::Mesh *mesh = qs->GetMesh();
    py::array_t<double> out(qs->GetSize());
    double *w = out.mutable_data();
    for (int e = 0; e < mesh->GetNE(); e++)
    {
        const mfem::IntegrationRule &ir = qs->GetElementIntRule(e);
        mfem::ElementTransformation *T = mesh->GetElementTransformation(e);
        const int offset = qs->Offset(e);
        for (int q = 0; q < ir.GetNPoints(); q++)
        {
            const mfem::IntegrationPoint &ip = ir.IntPoint(q);
            T->SetIntPoint(&ip);
            w[offset + q] = ip.weight * T->Weight();
        }
    }
    return out;
}

static void set_bdr_attributes(py::handle mesh, py::array_t<int, py::array::c_style | py::array::forcecast> attributes)
{
    auto *m = borrow<mfem::Mesh>(mesh, "mfem::Mesh *");
    if (attributes.ndim() != 1 || attributes.shape(0) != m->GetNBE())
        throw py::value_error("set_bdr_attributes: one attribute per boundary element");
    const int *a = attributes.data();
    for (int b = 0; b < m->GetNBE(); b++)
        m->SetBdrAttribute(b, a[b]);
    m->SetAttributes();
}

PYBIND11_MODULE(_mfem_ext, m)
{
    m.def("ams_set_interpolations", &ams_set_interpolations, py::arg("ams"), py::arg("pix"), py::arg("piy"), py::arg("piz"));
    m.def("set_attributes", &set_attributes, py::arg("mesh"), py::arg("attributes"));
    m.def("set_bdr_attributes", &set_bdr_attributes, py::arg("mesh"), py::arg("attributes"));
    m.def("quadrature_weights", &quadrature_weights, py::arg("qspace"));
    m.def("reduced_mumps", &reduced_mumps, py::arg("A"), py::arg("free"), py::arg("symmetric") = false,
          py::arg("ordering") = "auto", py::arg("reuse") = true, py::arg("print_level") = 0);
    m.def("reduced_mumps_stats", &reduced_mumps_stats, py::arg("solver"));
    m.def("mumps_solver", &mumps_solver, py::arg("A"), py::arg("symmetric") = false);
    m.def("ams_set_interior_nodes", &ams_set_interior_nodes, py::arg("ams"), py::arg("nodes"),
          py::arg("projection_frequency") = 5);
}
