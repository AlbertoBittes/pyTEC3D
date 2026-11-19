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
//  - newton_step_controller(pmesh, rel_tol, abs_tol=0): an IterativeSolverController for MFEM's NewtonSolver
//    declaring convergence when the step ||x_k - x_{k-1}|| (global norm) is below @p abs_tol or, relative to
//    ||x_k||, below @p rel_tol.
//  - LawAssembler(fes, qspace, elements, terms): the law terms of a vector H1 field in ONE threaded element pass
//    (OpenMP): the Jacobian matrix (D_T = sum P_v^T C_T P_t) and the residual vector (D_S w(u)) together, shape
//    tables precomputed per geometry (MFEM's elements are not thread safe in CalcShape), the element matrices added
//    at precomputed CSR positions (atomics, no row search), the true DOF matrix by ParBilinearForm::ParallelAssemble.
//  - line_search_newton(pmesh, max_evaluations): MFEM's NewtonSolver with a line search (ComputeScalingFactor):
//    the full step when it reduces ||R||, else a golden-section search of min ||R(x - s c)|| on (0, 1].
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
#include <tuple>
#include <map>
#include <algorithm>
#include <cmath>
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

class StepController : public mfem::IterativeSolverController
{
public:
    StepController(MPI_Comm comm, double rel_tol, double abs_tol, double res_tol)
        : comm(comm), tol(rel_tol), atol(abs_tol), rtol_max(res_tol) {}
    void Reset() override { converged = false; prev.SetSize(0); last_step = -1.0; }
    // libMesh's relative residual: ||R|| / (the largest ||R|| seen, kept across the steps)
    void MonitorResidual(int it, mfem::real_t norm, const mfem::Vector &, bool final) override
    {
        if (rtol_max <= 0.0 || final) return;
        max_norm = std::max(max_norm, (double)norm);
        if (it > 0 && norm <= rtol_max * max_norm) converged = true;
    }
    double max_norm = 0.0;
    bool RequiresUpdatedSolution() const override { return true; }
    void MonitorSolution(int it, mfem::real_t, const mfem::Vector &x, bool final) override
    {
        if (final)
            return;
        if (prev.Size() == x.Size() && it > 0)
        {
            double local[2] = {0.0, 0.0}, global[2];
            for (int i = 0; i < x.Size(); i++)
            {
                const double d = x(i) - prev(i);
                local[0] += d * d;
                local[1] += x(i) * x(i);
            }
            MPI_Allreduce(local, global, 2, MPI_DOUBLE, MPI_SUM, comm);
            last_step = global[1] > 0.0 ? std::sqrt(global[0] / global[1]) : 0.0;
            if (last_step <= tol || (atol > 0.0 && std::sqrt(global[0]) <= atol))
                converged = true;
        }
        prev = x;
    }
    double last_step = -1.0;

private:
    MPI_Comm comm;
    double tol, atol, rtol_max;
    mfem::Vector prev;
};

static py::object newton_step_controller(py::handle pmesh, double rel_tol, double abs_tol, double max_rel_tol)
{
    auto *m = borrow<mfem::ParMesh>(pmesh, "mfem::ParMesh *");
    return to_pymfem(static_cast<mfem::IterativeSolverController *>(
                         new StepController(m->GetComm(), rel_tol, abs_tol, max_rel_tol)),
                     "mfem::IterativeSolverController *", true);
}

class LawAssembler
{
public:
    // terms: (P_v (n_v x W), P_t (n_t x W), rank of C: 0 scalar times I, 2 an n_v x n_t tensor)
    LawAssembler(mfem::ParFiniteElementSpace *fes, mfem::QuadratureSpace *qs, std::vector<int> elements,
                 std::vector<std::tuple<std::vector<double>, int, std::vector<double>, int, int>> terms)
        : fes(fes), qs(qs), elements(std::move(elements)), form(fes)
    {
        mfem::Mesh *mesh = fes->GetMesh();
        vdim = fes->GetVDim();
        dim = mesh->Dimension();
        W = vdim + vdim * dim;
        for (auto &t : terms)
        {
            Term tt;
            tt.Pv = std::get<0>(t); tt.nv = std::get<1>(t);
            tt.Pt = std::get<2>(t); tt.nt = std::get<3>(t);
            tt.rank = std::get<4>(t);
            this->terms.push_back(std::move(tt));
        }
        // the sparsity: every element block (zeros kept), finalized, sorted; the CSR positions per element
        const int nl = fes->GetVSize();
        mat = new mfem::SparseMatrix(nl, nl);
        mfem::Array<int> vd;
        for (int e : this->elements)
        {
            fes->GetElementVDofs(e, vd);
            mfem::DenseMatrix z(vd.Size());
            z = 0.0;
            mat->AddSubMatrix(vd, vd, z, 0);
        }
        mat->Finalize(0);
        mat->SortColumnIndices();
        const int *I = mat->GetI(), *J = mat->GetJ();
        offsets.push_back(0);
        vdofs.clear();
        for (int e : this->elements)
        {
            fes->GetElementVDofs(e, vd);
            const int n = vd.Size();
            for (int i = 0; i < n; i++) vdofs.push_back(vd[i]);
            for (int i = 0; i < n; i++)
                for (int j = 0; j < n; j++)
                {
                    const int r = vd[i], c = vd[j];
                    const int *b = J + I[r], *en = J + I[r + 1];
                    const int *f = std::lower_bound(b, en, c);
                    pos.push_back((int)(f - J));
                }
            offsets.push_back((int)vdofs.size());
        }
        residual.SetSize(nl);
        // shape tables per geometry at the rule of the space (reference values and gradients)
        for (int e : this->elements)
        {
            const mfem::Geometry::Type g = mesh->GetElementBaseGeometry(e);
            if (tables.count(g)) continue;
            const mfem::FiniteElement *fe = fes->GetFE(e);
            const mfem::IntegrationRule &ir = qs->GetIntRule(e);
            Table t;
            t.nd = fe->GetDof(); t.nq = ir.GetNPoints();
            t.shape.resize(t.nq * t.nd); t.dshape.resize(t.nq * t.nd * dim);
            mfem::Vector sh(t.nd);
            mfem::DenseMatrix dsh(t.nd, dim);
            for (int q = 0; q < t.nq; q++)
            {
                fe->CalcShape(ir.IntPoint(q), sh);
                fe->CalcDShape(ir.IntPoint(q), dsh);
                for (int a = 0; a < t.nd; a++)
                {
                    t.shape[q * t.nd + a] = sh(a);
                    for (int d = 0; d < dim; d++) t.dshape[(q * t.nd + a) * dim + d] = dsh(a, d);
                }
            }
            tables[g] = std::move(t);
        }
        // the geometry, thread safe: the node coordinates of each element (mesh nodes, or the vertices) and the
        // reference gradients of the geometry's finite element at the points (ElementTransformation::SetIntPoint
        // evaluates a shared finite element whose CalcDShape is not thread safe)
        sdim = mesh->SpaceDimension();
        const mfem::GridFunction *nodes = mesh->GetNodes();
        xoff.push_back(0);
        for (int e : this->elements)
        {
            const mfem::Geometry::Type g = mesh->GetElementBaseGeometry(e);
            const mfem::FiniteElement *gfe = nodes ? nodes->FESpace()->GetFE(e)
                                                   : mesh->GetTransformationFEforElementType(mesh->GetElementType(e));
            const int ng = gfe->GetDof();
            if (!gtables.count(g))
            {
                const mfem::IntegrationRule &ir = qs->GetIntRule(e);
                std::vector<double> dg(ir.GetNPoints() * ng * dim);
                mfem::DenseMatrix dsh(ng, dim);
                for (int q = 0; q < ir.GetNPoints(); q++)
                {
                    gfe->CalcDShape(ir.IntPoint(q), dsh);
                    for (int a = 0; a < ng; a++)
                        for (int d = 0; d < dim; d++) dg[(q * ng + a) * dim + d] = dsh(a, d);
                }
                gtables[g] = std::move(dg);
                gnodes[g] = ng;
            }
            if (nodes)
            {
                mfem::Array<int> gvd;
                nodes->FESpace()->GetElementVDofs(e, gvd);
                mfem::Vector xe;
                nodes->GetSubVector(gvd, xe);   // component by component
                for (int a = 0; a < ng; a++)
                    for (int i = 0; i < sdim; i++) xs.push_back(xe(i * ng + a));
            }
            else
            {
                mfem::DenseMatrix pm;
                mesh->GetPointMatrix(e, pm);   // sdim x vertices
                for (int a = 0; a < ng; a++)
                    for (int i = 0; i < sdim; i++) xs.push_back(pm(i, a));
            }
            xoff.push_back((int)xs.size());
        }
    }
    ~LawAssembler() { delete mat; }

    // tangent[t], secant[t]: per term the law values at all the points of the space (n x 1 or n x n_v*n_t, row
    // major); u: the local DOF values (for the residual); with_matrix / with_residual
    void assemble(const std::vector<const double *> &tangent, const std::vector<const double *> &secant,
                  const double *u, bool with_matrix, bool with_residual)
    {
        mfem::Mesh *mesh = fes->GetMesh();
        double *A = mat->GetData();
        if (with_matrix) std::fill(A, A + mat->NumNonZeroElems(), 0.0);
        residual = 0.0;
        double *R = residual.GetData();
        const int ne = (int)elements.size();
        const int K = 1 + dim;
#pragma omp parallel
        {
            double Jm[9], Ji[9];
            std::vector<double> G, DJ(W * W), DS(W * W), w(W), q(W), elmat, elvec, M(K * K), GM, blk, C(9);
#pragma omp for schedule(dynamic, 64)
            for (int k = 0; k < ne; k++)
            {
                const int e = elements[k];
                const Table &t = tables.at(mesh->GetElementBaseGeometry(e));
                const int nd = t.nd, n = vdim * nd;
                const int *vd = vdofs.data() + offsets[k];
                const mfem::IntegrationRule &ir = qs->GetIntRule(e);
                const mfem::Geometry::Type geom = mesh->GetElementBaseGeometry(e);
                const std::vector<double> &dg = gtables.at(geom);
                const int ng = gnodes.at(geom);
                const double *X = xs.data() + xoff[k];
                G.assign(nd * K, 0.0);
                elmat.assign(with_matrix ? n * n : 0, 0.0);
                elvec.assign(with_residual ? n : 0, 0.0);
                GM.resize(nd * K); blk.resize(nd * nd);
                const int base = qs->Offset(e);
                for (int qp = 0; qp < t.nq; qp++)
                {
                    const mfem::IntegrationPoint &ip = ir.IntPoint(qp);
                    // J(i, r) = sum_a X(a, i) dG(a, r) (sdim == dim), its determinant and inverse
                    for (int i = 0; i < dim * dim; i++) Jm[i] = 0.0;
                    for (int a = 0; a < ng; a++)
                        for (int i = 0; i < dim; i++)
                            for (int r = 0; r < dim; r++)
                                Jm[i * dim + r] += X[a * sdim + i] * dg[(qp * ng + a) * dim + r];
                    double det;
                    if (dim == 3)
                    {
                        const double *m = Jm;
                        det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) +
                              m[2] * (m[3] * m[7] - m[4] * m[6]);
                        Ji[0] = (m[4] * m[8] - m[5] * m[7]) / det; Ji[1] = (m[2] * m[7] - m[1] * m[8]) / det;
                        Ji[2] = (m[1] * m[5] - m[2] * m[4]) / det; Ji[3] = (m[5] * m[6] - m[3] * m[8]) / det;
                        Ji[4] = (m[0] * m[8] - m[2] * m[6]) / det; Ji[5] = (m[2] * m[3] - m[0] * m[5]) / det;
                        Ji[6] = (m[3] * m[7] - m[4] * m[6]) / det; Ji[7] = (m[1] * m[6] - m[0] * m[7]) / det;
                        Ji[8] = (m[0] * m[4] - m[1] * m[3]) / det;
                    }
                    else
                    {
                        det = Jm[0] * Jm[3] - Jm[1] * Jm[2];
                        Ji[0] = Jm[3] / det; Ji[1] = -Jm[1] / det; Ji[2] = -Jm[2] / det; Ji[3] = Jm[0] / det;
                    }
                    const double wt = ip.weight * std::fabs(det);
                    for (int a = 0; a < nd; a++)
                    {
                        G[a * K] = t.shape[qp * nd + a];
                        for (int d = 0; d < dim; d++)
                        {
                            double v = 0.0;   // physical gradient: dref . J^-1 (Ji(r, d) = Ji[r * dim + d])
                            for (int r = 0; r < dim; r++) v += t.dshape[(qp * nd + a) * dim + r] * Ji[r * dim + d];
                            G[a * K + 1 + d] = v;
                        }
                    }
                    const int pt = base + qp;
                    if (with_matrix) build_D(tangent, pt, DJ, C);
                    if (with_residual)
                    {
                        build_D(secant, pt, DS, C);
                        // w(u) = [u_c, d_b u_c] at the point, q = D_S w
                        std::fill(w.begin(), w.end(), 0.0);
                        for (int c = 0; c < vdim; c++)
                            for (int a = 0; a < nd; a++)
                            {
                                const double ua = u[vd[c * nd + a]];
                                w[c] += G[a * K] * ua;
                                for (int d = 0; d < dim; d++) w[vdim + dim * c + d] += G[a * K + 1 + d] * ua;
                            }
                        for (int i = 0; i < W; i++)
                        {
                            double v = 0.0;
                            for (int j = 0; j < W; j++) v += DS[i * W + j] * w[j];
                            q[i] = v;
                        }
                        for (int c = 0; c < vdim; c++)
                            for (int a = 0; a < nd; a++)
                            {
                                double v = G[a * K] * q[c];
                                for (int d = 0; d < dim; d++) v += G[a * K + 1 + d] * q[vdim + dim * c + d];
                                elvec[c * nd + a] += wt * v;
                            }
                    }
                    if (!with_matrix) continue;
                    auto row = [&](int c, int kk) { return kk == 0 ? c : vdim + dim * c + (kk - 1); };
                    for (int c = 0; c < vdim; c++)
                        for (int cp = 0; cp < vdim; cp++)
                        {
                            bool nz = false;
                            for (int a = 0; a < K; a++)
                                for (int b = 0; b < K; b++)
                                {
                                    M[a * K + b] = DJ[row(c, a) * W + row(cp, b)];
                                    nz = nz || M[a * K + b] != 0.0;
                                }
                            if (!nz) continue;
                            for (int a = 0; a < nd; a++)
                                for (int b = 0; b < K; b++)
                                {
                                    double v = 0.0;
                                    for (int l = 0; l < K; l++) v += G[a * K + l] * M[l * K + b];
                                    GM[a * K + b] = v;
                                }
                            for (int a = 0; a < nd; a++)
                                for (int b = 0; b < nd; b++)
                                {
                                    double v = 0.0;
                                    for (int l = 0; l < K; l++) v += GM[a * K + l] * G[b * K + l];
                                    elmat[(c * nd + a) * n + cp * nd + b] += wt * v;
                                }
                        }
                }
                const int *pp = pos.data() + (size_t)k * 0;   // positions start: sum of n_i^2 before k
                (void)pp;
                const size_t p0 = pos_offset(k);
                if (with_matrix)
                    for (int i = 0; i < n * n; i++)
                    {
#pragma omp atomic
                        A[pos[p0 + i]] += elmat[i];
                    }
                if (with_residual)
                    for (int i = 0; i < n; i++)
                    {
#pragma omp atomic
                        R[vd[i]] += elvec[i];
                    }
            }
        }
    }

    // a copy goes to hypre: MakeSquareBlockDiag wraps the local CSR and reorders it in place (the diagonal entry
    // first in each row), which would invalidate the precomputed positions of the next assembly
    mfem::HypreParMatrix *matrix()
    {
        mfem::SparseMatrix copy(*mat);
        return form.ParallelAssemble(&copy);
    }

    // the residual on the true DOFs
    mfem::Vector *true_residual()
    {
        auto *out = new mfem::Vector(fes->GetTrueVSize());
        fes->GetProlongationMatrix()->MultTranspose(residual, *out);
        return out;
    }

private:
    struct Term { std::vector<double> Pv, Pt; int nv, nt, rank; };
    struct Table { int nd = 0, nq = 0; std::vector<double> shape, dshape; };

    size_t pos_offset(int k)
    {
        // prefix of n_i^2 over the elements (n_i = offsets[i+1] - offsets[i]); computed once
        if (pos_prefix.empty())
        {
            pos_prefix.resize(elements.size() + 1, 0);
            for (size_t i = 0; i < elements.size(); i++)
            {
                const size_t n = offsets[i + 1] - offsets[i];
                pos_prefix[i + 1] = pos_prefix[i] + n * n;
            }
        }
        return pos_prefix[k];
    }

    // D = sum over the terms of P_v^T C P_t at a point (C from the law values of the term)
    void build_D(const std::vector<const double *> &vals, int pt, std::vector<double> &D, std::vector<double> &C) const
    {
        std::fill(D.begin(), D.end(), 0.0);
        for (size_t t = 0; t < terms.size(); t++)
        {
            const Term &tt = terms[t];
            if (!vals[t]) continue;
            const int nv = tt.nv, nt = tt.nt;
            C.assign(nv * nt, 0.0);
            if (tt.rank == 0)
                for (int i = 0; i < nv; i++) C[i * nt + i] = vals[t][pt];
            else
                for (int i = 0; i < nv * nt; i++) C[i] = vals[t][(size_t)pt * nv * nt + i];
            for (int i = 0; i < W; i++)
                for (int a = 0; a < nv; a++)
                {
                    const double pva = tt.Pv[a * W + i];
                    if (pva == 0.0) continue;
                    for (int b = 0; b < nt; b++)
                    {
                        const double cab = pva * C[a * nt + b];
                        if (cab == 0.0) continue;
                        for (int j = 0; j < W; j++) D[i * W + j] += cab * tt.Pt[b * W + j];
                    }
                }
        }
    }

    mfem::ParFiniteElementSpace *fes;
    mfem::QuadratureSpace *qs;
    std::vector<int> elements, vdofs, offsets, pos;
    std::vector<size_t> pos_prefix;
    std::vector<Term> terms;
    std::map<int, Table> tables;
    std::map<int, std::vector<double>> gtables;
    std::map<int, int> gnodes;
    std::vector<double> xs;
    std::vector<int> xoff;
    int sdim = 3;
    mfem::ParBilinearForm form;
    mfem::SparseMatrix *mat = nullptr;
    mfem::Vector residual;
    int vdim = 1, dim = 3, W = 4;
};

class LineSearchNewton : public mfem::NewtonSolver
{
public:
    LineSearchNewton(MPI_Comm comm, int max_evaluations) : mfem::NewtonSolver(comm), max_eval(max_evaluations) {}
    int line_searches = 0, evaluations = 0;

protected:
    mfem::real_t ComputeScalingFactor(const mfem::Vector &x, const mfem::Vector &b) const override
    {
        const double n0 = Norm(r);
        mfem::Vector xs(x.Size()), rs(x.Size());
        auto phi = [&](double sc)
        {
            add(x, -sc, c, xs);
            oper->Mult(xs, rs);
            if (b.Size() == rs.Size()) rs -= b;
            const_cast<LineSearchNewton *>(this)->evaluations++;
            return (double)Norm(rs);
        };
        const double n1 = phi(1.0);
        if (n1 < n0 || max_eval <= 0)
            return 1.0;
        const_cast<LineSearchNewton *>(this)->line_searches++;
        // golden section on (0, 1]: the bracket [a, b1] with the inner points p, q
        const double g = 0.5 * (std::sqrt(5.0) - 1.0);
        double a = 0.0, b1 = 1.0, p = b1 - g * (b1 - a), q = a + g * (b1 - a);
        double fp = phi(p), fq = phi(q);
        double best = n1 < fp && n1 < fq ? 1.0 : (fp < fq ? p : q), fbest = std::min(n1, std::min(fp, fq));
        for (int k = 2; k < max_eval; k++)
        {
            if (fp < fq) { b1 = q; q = p; fq = fp; p = b1 - g * (b1 - a); fp = phi(p); }
            else { a = p; p = q; fp = fq; q = a + g * (b1 - a); fq = phi(q); }
            if (fp < fbest) { fbest = fp; best = p; }
            if (fq < fbest) { fbest = fq; best = q; }
        }
        return best;
    }

private:
    int max_eval;
};

static py::object line_search_newton(py::handle pmesh, int max_evaluations)
{
    auto *m = borrow<mfem::ParMesh>(pmesh, "mfem::ParMesh *");
    return to_pymfem(static_cast<mfem::NewtonSolver *>(new LineSearchNewton(m->GetComm(), max_evaluations)),
                     "mfem::NewtonSolver *", true);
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
    m.def("line_search_newton", &line_search_newton, py::arg("pmesh"), py::arg("max_evaluations") = 10);
    py::class_<LawAssembler>(m, "LawAssembler")
        .def(py::init([](py::handle fes, py::handle qs, py::array_t<int, py::array::c_style | py::array::forcecast> elements,
                         py::list terms)
                      {
                          auto *f = borrow<mfem::ParFiniteElementSpace>(fes, "mfem::ParFiniteElementSpace *");
                          auto *q = borrow<mfem::QuadratureSpace>(qs, "mfem::QuadratureSpace *");
                          std::vector<int> el(elements.data(), elements.data() + elements.size());
                          std::vector<std::tuple<std::vector<double>, int, std::vector<double>, int, int>> tt;
                          for (auto item : terms)
                          {
                              auto tup = item.cast<py::tuple>();
                              auto Pv = tup[0].cast<py::array_t<double, py::array::c_style | py::array::forcecast>>();
                              auto Pt = tup[1].cast<py::array_t<double, py::array::c_style | py::array::forcecast>>();
                              tt.emplace_back(std::vector<double>(Pv.data(), Pv.data() + Pv.size()), (int)Pv.shape(0),
                                              std::vector<double>(Pt.data(), Pt.data() + Pt.size()), (int)Pt.shape(0),
                                              tup[2].cast<int>());
                          }
                          return new LawAssembler(f, q, std::move(el), std::move(tt));
                      }),
             py::arg("fes"), py::arg("qspace"), py::arg("elements"), py::arg("terms"))
        .def("assemble", [](LawAssembler &a, py::list tangent, py::list secant,
                            py::array_t<double, py::array::c_style | py::array::forcecast> u, bool with_matrix,
                            bool with_residual)
             {
                 std::vector<py::array_t<double, py::array::c_style | py::array::forcecast>> keep;
                 std::vector<const double *> T, S;
                 for (auto x : tangent)
                 {
                     if (x.is_none()) { T.push_back(nullptr); continue; }
                     keep.push_back(x.cast<py::array_t<double, py::array::c_style | py::array::forcecast>>());
                     T.push_back(keep.back().data());
                 }
                 for (auto x : secant)
                 {
                     if (x.is_none()) { S.push_back(nullptr); continue; }
                     keep.push_back(x.cast<py::array_t<double, py::array::c_style | py::array::forcecast>>());
                     S.push_back(keep.back().data());
                 }
                 py::gil_scoped_release nogil;
                 a.assemble(T, S, u.data(), with_matrix, with_residual);
             },
             py::arg("tangent"), py::arg("secant"), py::arg("u"), py::arg("with_matrix") = true,
             py::arg("with_residual") = true)
        .def("matrix", [](LawAssembler &a) { return to_pymfem(a.matrix(), "mfem::HypreParMatrix *", true); })
        .def("true_residual", [](LawAssembler &a) { return to_pymfem(a.true_residual(), "mfem::Vector *", true); });
    m.def("newton_step_controller", &newton_step_controller, py::arg("pmesh"), py::arg("rel_tol"),
          py::arg("abs_tol") = 0.0, py::arg("max_rel_tol") = 0.0);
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
