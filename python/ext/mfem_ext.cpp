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
//  - matrix_qf_coefficient(qf, height, width): a MatrixCoefficient reading height x width values (row major) per point
//    of a QuadratureFunction (MFEM has scalar / vector QuadratureFunction coefficients only); the integrators must
//    use the rule of its QuadratureSpace.
//  - vector_h1_tensor_integrator(qf, vdim, vdim_trial=vdim): the bilinear integrator of w_v^T D w_t on H1 spaces of
//    vdim (test) and vdim_trial components (a mixed form when they differ: e.g. vector A, scalar V) (element matrix ordered component by component, as MFEM's vector integrators), w = [u_c, d_b u_c]
//    (W = vdim + vdim * dim: values, then the gradient of each component), D (W x W, row major) per point from the
//    QuadratureFunction @p qf (vdim W * W), on the rule of its QuadratureSpace: all the components in one pass.
//  - vector_h1_tensor_lf_integrator(qf, vdim): the linear form of q . w(v) on the same vector H1 space, q (W values per
//    point) from @p qf: the residual S u = int w(v)^T D w(u) of a tensor term without its matrix (q = D w(u)).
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
        this->reuse = reuse;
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
        // the symbolic analysis is valid for the same sparsity only: a pattern hash, the same decision on all ranks
        unsigned long long h = pattern_hash(*R), changed = (h != pattern) ? 1ULL : 0ULL, any = 0;
        MPI_Allreduce(&changed, &any, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, comm);
        pattern = h;
        analysed = !reuse || any || first;
        mumps.SetReorderingReuse(reuse && !analysed);
        mumps.SetOperator(*R);   // analysis (new pattern, or no reuse) + numeric factorization
        mumps.SetReorderingReuse(reuse);
        first = false;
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
    bool analysed = true;

private:
    static unsigned long long pattern_hash(const mfem::HypreParMatrix &M)
    {
        const hypre_ParCSRMatrix *m = M;
        unsigned long long h = 1469598103934665603ULL;
        auto mix = [&h](unsigned long long v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
        for (const hypre_CSRMatrix *c : {hypre_ParCSRMatrixDiag(m), hypre_ParCSRMatrixOffd(m)})
        {
            const HYPRE_Int n = hypre_CSRMatrixNumRows(c), nnz = hypre_CSRMatrixNumNonzeros(c);
            const HYPRE_Int *I = hypre_CSRMatrixI(c), *J = hypre_CSRMatrixJ(c);
            mix((unsigned long long)n);
            mix((unsigned long long)nnz);
            for (HYPRE_Int i = 0; i <= n; i++) mix((unsigned long long)I[i]);
            for (HYPRE_Int k = 0; k < nnz; k++) mix((unsigned long long)J[k]);
        }
        const HYPRE_BigInt *cm = hypre_ParCSRMatrixColMapOffd(m);
        for (HYPRE_Int k = 0; k < hypre_CSRMatrixNumCols(hypre_ParCSRMatrixOffd(m)); k++) mix((unsigned long long)cm[k]);
        return h;
    }
    unsigned long long pattern = 0;
    bool first = true, reuse = true;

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
    return py::make_tuple(s->rap_seconds, s->factor_seconds, (long long)s->reduced_size, s->analysed);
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

class MatrixQFCoefficient : public mfem::MatrixCoefficient
{
public:
    MatrixQFCoefficient(mfem::QuadratureFunction &qf, int h, int w) : mfem::MatrixCoefficient(h, w), qf(qf), tmp(h * w)
    {
        MFEM_VERIFY(qf.GetVDim() == h * w, "matrix_qf_coefficient: vdim != height * width");
    }
    void Eval(mfem::DenseMatrix &K, mfem::ElementTransformation &T, const mfem::IntegrationPoint &ip) override
    {
        const int e = qf.GetSpace()->GetEntityIndex(T);
        K.SetSize(height, width);
        if (e < 0) { K = 0.0; return; }
        qf.GetValues(e, qf.GetSpace()->GetPermutedIndex(e, ip.index), tmp);
        for (int i = 0; i < height; i++)
            for (int j = 0; j < width; j++)
                K(i, j) = tmp(i * width + j);
    }

private:
    mfem::QuadratureFunction &qf;
    mfem::Vector tmp;
};

static py::object matrix_qf_coefficient(py::handle qf, int height, int width)
{
    auto *q = borrow<mfem::QuadratureFunction>(qf, "mfem::QuadratureFunction *");
    return to_pymfem(static_cast<mfem::MatrixCoefficient *>(new MatrixQFCoefficient(*q, height, width)),
                     "mfem::MatrixCoefficient *", true);
}

class VectorH1TensorIntegrator : public mfem::BilinearFormIntegrator
{
public:
    VectorH1TensorIntegrator(mfem::QuadratureFunction &qf, int vdim_test, int vdim_trial)
        : qf(qf), vt(vdim_test), vu(vdim_trial) {}

    /// the same space for test and trial (vdim_test components)
    void AssembleElementMatrix(const mfem::FiniteElement &el, mfem::ElementTransformation &Tr,
                               mfem::DenseMatrix &elmat) override
    {
        assemble(el, el, Tr, elmat);
    }
    /// test and trial spaces of their own (vector H1 test, scalar H1 trial, or the converse)
    void AssembleElementMatrix2(const mfem::FiniteElement &trial, const mfem::FiniteElement &test,
                                mfem::ElementTransformation &Tr, mfem::DenseMatrix &elmat) override
    {
        assemble(trial, test, Tr, elmat);
    }

private:
    void assemble(const mfem::FiniteElement &trial, const mfem::FiniteElement &test, mfem::ElementTransformation &Tr,
                  mfem::DenseMatrix &elmat)
    {
        const int dim = test.GetDim(), ndv = test.GetDof(), ndt = trial.GetDof();
        const int Wv = vt + vt * dim, Wt = vu + vu * dim, K = 1 + dim;
        MFEM_VERIFY(qf.GetVDim() == Wv * Wt, "vector_h1_tensor_integrator: vdim of D != W_test * W_trial");
        const mfem::QuadratureSpaceBase *qs = qf.GetSpace();
        const int e = Tr.ElementNo;
        const mfem::IntegrationRule &ir = qs->GetIntRule(e);
        sv.SetSize(ndv); st.SetSize(ndt);
        dsv.SetSize(ndv, dim); dst.SetSize(ndt, dim);
        Gv.SetSize(ndv, K); Gt.SetSize(ndt, K);
        M.SetSize(K); GM.SetSize(ndv, K); blk.SetSize(ndv, ndt);
        vals.SetSize(Wv * Wt);
        elmat.SetSize(vt * ndv, vu * ndt);
        elmat = 0.0;
        // the operand rows of component c: its value (row c) and gradient (rows vdim + dim c + d); the block (c, c')
        // of the element matrix is G_v M_cc' G_t^T, G = [shape | dshape], M_cc' the K x K part of D of these rows
        auto rv = [&](int c, int k) { return k == 0 ? c : vt + dim * c + (k - 1); };
        auto rt = [&](int c, int k) { return k == 0 ? c : vu + dim * c + (k - 1); };
        for (int q = 0; q < ir.GetNPoints(); q++)
        {
            const mfem::IntegrationPoint &ip = ir.IntPoint(q);
            Tr.SetIntPoint(&ip);
            test.CalcShape(ip, sv);
            test.CalcPhysDShape(Tr, dsv);
            for (int a = 0; a < ndv; a++)
            {
                Gv(a, 0) = sv(a);
                for (int d = 0; d < dim; d++) Gv(a, 1 + d) = dsv(a, d);
            }
            if (&trial != &test)
            {
                trial.CalcShape(ip, st);
                trial.CalcPhysDShape(Tr, dst);
                for (int a = 0; a < ndt; a++)
                {
                    Gt(a, 0) = st(a);
                    for (int d = 0; d < dim; d++) Gt(a, 1 + d) = dst(a, d);
                }
            }
            const mfem::DenseMatrix &G2 = (&trial != &test) ? Gt : Gv;
            qf.GetValues(e, qs->GetPermutedIndex(e, q), vals);
            const double w = ip.weight * Tr.Weight();
            for (int c = 0; c < vt; c++)
                for (int cp = 0; cp < vu; cp++)
                {
                    bool nonzero = false;
                    for (int k = 0; k < K; k++)
                        for (int l = 0; l < K; l++)
                        {
                            M(k, l) = vals(rv(c, k) * Wt + rt(cp, l));
                            nonzero = nonzero || M(k, l) != 0.0;
                        }
                    if (!nonzero)
                        continue;
                    mfem::Mult(Gv, M, GM);
                    mfem::MultABt(GM, G2, blk);
                    for (int a = 0; a < ndv; a++)
                        for (int b = 0; b < ndt; b++)
                            elmat(c * ndv + a, cp * ndt + b) += w * blk(a, b);
                }
        }
    }

    mfem::QuadratureFunction &qf;
    int vt, vu;
    mfem::Vector sv, st, vals;
    mfem::DenseMatrix dsv, dst, Gv, Gt, M, GM, blk;
};

static py::object vector_h1_tensor_integrator(py::handle qf, int vdim, int vdim_trial)
{
    auto *q = borrow<mfem::QuadratureFunction>(qf, "mfem::QuadratureFunction *");
    return to_pymfem(static_cast<mfem::BilinearFormIntegrator *>(
                         new VectorH1TensorIntegrator(*q, vdim, vdim_trial < 0 ? vdim : vdim_trial)),
                     "mfem::BilinearFormIntegrator *", true);
}

class VectorH1TensorLFIntegrator : public mfem::LinearFormIntegrator
{
public:
    VectorH1TensorLFIntegrator(mfem::QuadratureFunction &qf, int vdim) : qf(qf), vdim(vdim) {}
    using mfem::LinearFormIntegrator::AssembleRHSElementVect;
    void AssembleRHSElementVect(const mfem::FiniteElement &el, mfem::ElementTransformation &Tr,
                                mfem::Vector &elvect) override
    {
        const int nd = el.GetDof(), dim = el.GetDim(), W = vdim + vdim * dim;
        MFEM_VERIFY(qf.GetVDim() == W, "vector_h1_tensor_lf_integrator: vdim of q != W");
        const mfem::QuadratureSpaceBase *qs = qf.GetSpace();
        const int e = Tr.ElementNo;
        const mfem::IntegrationRule &ir = qs->GetIntRule(e);
        shape.SetSize(nd);
        dshape.SetSize(nd, dim);
        vals.SetSize(W);
        elvect.SetSize(vdim * nd);
        elvect = 0.0;
        for (int q = 0; q < ir.GetNPoints(); q++)
        {
            const mfem::IntegrationPoint &ip = ir.IntPoint(q);
            Tr.SetIntPoint(&ip);
            el.CalcShape(ip, shape);
            el.CalcPhysDShape(Tr, dshape);
            qf.GetValues(e, qs->GetPermutedIndex(e, q), vals);
            const double w = ip.weight * Tr.Weight();
            for (int c = 0; c < vdim; c++)
                for (int a = 0; a < nd; a++)
                {
                    double v = shape(a) * vals(c);
                    for (int d = 0; d < dim; d++)
                        v += dshape(a, d) * vals(vdim + dim * c + d);
                    elvect(c * nd + a) += w * v;
                }
        }
    }

private:
    mfem::QuadratureFunction &qf;
    int vdim;
    mfem::Vector shape, vals;
    mfem::DenseMatrix dshape;
};

static py::object vector_h1_tensor_lf_integrator(py::handle qf, int vdim)
{
    auto *q = borrow<mfem::QuadratureFunction>(qf, "mfem::QuadratureFunction *");
    return to_pymfem(static_cast<mfem::LinearFormIntegrator *>(new VectorH1TensorLFIntegrator(*q, vdim)),
                     "mfem::LinearFormIntegrator *", true);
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
    m.def("matrix_qf_coefficient", &matrix_qf_coefficient, py::arg("qf"), py::arg("height"), py::arg("width"));
    m.def("vector_h1_tensor_integrator", &vector_h1_tensor_integrator, py::arg("qf"), py::arg("vdim"),
          py::arg("vdim_trial") = -1);
    m.def("vector_h1_tensor_lf_integrator", &vector_h1_tensor_lf_integrator, py::arg("qf"), py::arg("vdim"));
    m.def("reduced_mumps", &reduced_mumps, py::arg("A"), py::arg("free"), py::arg("symmetric") = false,
          py::arg("ordering") = "auto", py::arg("reuse") = true, py::arg("print_level") = 0);
    m.def("reduced_mumps_stats", &reduced_mumps_stats, py::arg("solver"));
    m.def("mumps_solver", &mumps_solver, py::arg("A"), py::arg("symmetric") = false);
    m.def("ams_set_interior_nodes", &ams_set_interior_nodes, py::arg("ams"), py::arg("nodes"),
          py::arg("projection_frequency") = 5);
}
