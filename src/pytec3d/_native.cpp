// The native helpers of pytec3d: what PyMFEM cannot express in Python at the speed of MFEM's assembly. Compiled on
// first use against the MFEM of PyMFEM and cached (_native.py); Python's C API and the SWIG runtime of PyMFEM.
//
// * Geometry-rule integrators: any (PyMFEM) bilinear or linear form integrator, integrated on each element with the
//   rule of its geometry, IntRules.Get(geometry, order) - the rules of a QuadratureSpace of that order. One
//   integrator then serves elements of several geometries (a material meshed with hexahedra and wedges); an MFEM
//   integrator holds one rule (Integrator::IntRule).
// * Checked QuadratureFunction coefficients: a QuadratureFunction coefficient reads its values by element and point
//   index, whatever the rule of the integrator: with another rule, it reads wrong values silently. The checked ones
//   compare each integration point with the point of the same index of their QuadratureSpace; off their points they
//   give NaN (reading nothing) and record the error, which pytec3d raises after the assembly.
// * Backtracking Newton: MFEM's NewtonSolver with a line search (its hook ComputeScalingFactor): the full step,
//   halved until the residual norm decreases (at most a given number of times; none: the step of the smallest
//   residual tried). The trial residuals are those of a separate operator (pytec3d: one that records nothing).
// * Quadrature weights: the physical weight of every point of a QuadratureSpace (MFEM's GetWeights takes the rule of
//   the first element for all: one geometry).
//
// The wrapped integrators are not owned: Python keeps them alive. No C++ exception may cross MFEM and PyMFEM (the
// process terminates): errors inside an assembly are recorded (last_error) and pytec3d raises them after it.

#include <Python.h>
#define SWIG_TYPE_TABLE PyMFEM
#include "swigpyrun.h"   // (generated: swig -python -external-runtime, by _native.py)
#include <mfem.hpp>

#include <limits>
#include <string>

namespace
{

/// The text of the last error raised inside an assembly (empty: none).
std::string last_error;

/// The C++ object of a PyMFEM proxy, nullptr with a Python TypeError if it is not of the SWIG type.
void *borrow(PyObject *obj, const char *type)
{
   swig_type_info *info = SWIG_TypeQuery(type);
   void *ptr = nullptr;
   if (!info || !SWIG_IsOK(SWIG_ConvertPtr(obj, &ptr, info, 0)))
   {
      PyErr_SetString(PyExc_TypeError, (std::string("expected a PyMFEM ") + type).c_str());
      return nullptr;
   }
   return ptr;
}

/// A new PyMFEM proxy owning a C++ object.
PyObject *give(void *ptr, const char *type)
{
   swig_type_info *info = SWIG_TypeQuery(type);
   if (!info)
   {
      PyErr_SetString(PyExc_RuntimeError, (std::string("SWIG type not registered by PyMFEM: ") + type).c_str());
      return nullptr;
   }
   return SWIG_NewPointerObj(ptr, info, SWIG_POINTER_OWN);
}

/// A bilinear form integrator integrated with the rule of each element's geometry.
class GeometryRuleIntegrator : public mfem::BilinearFormIntegrator
{
   mfem::BilinearFormIntegrator *inner;
   int order;

   void Rule(const mfem::ElementTransformation &T)
   { inner->SetIntRule(&mfem::IntRules.Get(T.GetGeometryType(), order)); }

public:
   GeometryRuleIntegrator(mfem::BilinearFormIntegrator *inner, int order) : inner(inner), order(order) {}

   void AssembleElementMatrix(const mfem::FiniteElement &el, mfem::ElementTransformation &T,
                              mfem::DenseMatrix &elmat) override
   { Rule(T); inner->AssembleElementMatrix(el, T, elmat); }

   void AssembleElementMatrix2(const mfem::FiniteElement &trial, const mfem::FiniteElement &test,
                               mfem::ElementTransformation &T, mfem::DenseMatrix &elmat) override
   { Rule(T); inner->AssembleElementMatrix2(trial, test, T, elmat); }
};

/// A linear form integrator integrated with the rule of each element's geometry.
class GeometryRuleLFIntegrator : public mfem::LinearFormIntegrator
{
   mfem::LinearFormIntegrator *inner;
   int order;

public:
   GeometryRuleLFIntegrator(mfem::LinearFormIntegrator *inner, int order) : inner(inner), order(order) {}

   void AssembleRHSElementVect(const mfem::FiniteElement &el, mfem::ElementTransformation &T,
                               mfem::Vector &elvect) override
   {
      inner->SetIntRule(&mfem::IntRules.Get(T.GetGeometryType(), order));
      inner->AssembleRHSElementVect(el, T, elvect);
   }

   using mfem::LinearFormIntegrator::AssembleRHSElementVect;
};

/// Whether an integration point is the point of the same index of the QuadratureSpace's rule of its element; if not,
/// the error is recorded (the first one).
bool check_point(const mfem::QuadratureSpaceBase &space, const mfem::ElementTransformation &T,
                 const mfem::IntegrationPoint &ip)
{
   const int e = space.GetEntityIndex(T);
   if (e < 0) { return true; }
   const mfem::IntegrationRule &ir = space.GetIntRule(e);
   // (the coordinates of the element's dimension only: MFEM leaves the others of a point unset, e.g. z in 2D)
   const int dim = mfem::Geometry::Dimension[T.GetGeometryType()];
   bool ok = ip.index >= 0 && ip.index < ir.GetNPoints();
   if (ok)
   {
      const mfem::IntegrationPoint &q = ir.IntPoint(ip.index);
      ok = q.x == ip.x && (dim < 2 || q.y == ip.y) && (dim < 3 || q.z == ip.z);
   }
   if (!ok && last_error.empty())
   {
      last_error = "a QuadratureFunction coefficient evaluated off its quadrature points (element "
                   + std::to_string(e) + ", geometry " + std::to_string(T.GetGeometryType()) + ", point "
                   + std::to_string(ip.index) + " of a rule of " + std::to_string(ir.GetNPoints()) + " points)"
                   + "): the integrator does not use the rule of the coefficient's QuadratureSpace (pytec3d wraps "
                     "its integrators with the rule of each element's geometry)";
   }
   return ok;
}

/// Not a number: the value off the quadrature points.
constexpr mfem::real_t nan = std::numeric_limits<mfem::real_t>::quiet_NaN();

/// A scalar QuadratureFunction coefficient checking its points.
class CheckedQuadratureFunctionCoefficient : public mfem::QuadratureFunctionCoefficient
{
public:
   explicit CheckedQuadratureFunctionCoefficient(mfem::QuadratureFunction &qf)
      : mfem::QuadratureFunctionCoefficient(qf) {}

   mfem::real_t Eval(mfem::ElementTransformation &T, const mfem::IntegrationPoint &ip) override
   {
      if (!check_point(*GetQuadFunction().GetSpace(), T, ip)) { return nan; }
      return mfem::QuadratureFunctionCoefficient::Eval(T, ip);
   }
};

/// A vector QuadratureFunction coefficient checking its points.
class CheckedVectorQuadratureFunctionCoefficient : public mfem::VectorQuadratureFunctionCoefficient
{
public:
   explicit CheckedVectorQuadratureFunctionCoefficient(mfem::QuadratureFunction &qf)
      : mfem::VectorQuadratureFunctionCoefficient(qf) {}

   using mfem::VectorQuadratureFunctionCoefficient::Eval;
   void Eval(mfem::Vector &V, mfem::ElementTransformation &T, const mfem::IntegrationPoint &ip) override
   {
      if (!check_point(*GetQuadFunction().GetSpace(), T, ip))
      {
         V.SetSize(GetVDim());
         V = nan;
         return;
      }
      mfem::VectorQuadratureFunctionCoefficient::Eval(V, T, ip);
   }
};

/// MFEM's NewtonSolver with a backtracking line search on the residual norm.
class BacktrackingNewton : public mfem::NewtonSolver
{
   mfem::Operator *trial;
   int halvings;
   mutable mfem::Vector xt, rt;

public:
   BacktrackingNewton(MPI_Comm comm, mfem::Operator *trial, int halvings)
      : mfem::NewtonSolver(comm), trial(trial), halvings(halvings) {}

   /// The scale of the correction c: 1, 1/2, 1/4, ... until ||F(x - s c) - b|| < ||F(x) - b||.
   mfem::real_t ComputeScalingFactor(const mfem::Vector &x, const mfem::Vector &b) const override
   {
      const bool have_b = b.Size() == Height();
      const mfem::real_t norm = Norm(r);   // (r: the residual at x, c: the full correction)
      xt.SetSize(x.Size());
      rt.SetSize(r.Size());
      mfem::real_t scale = 1.0, best_scale = 1.0, best = std::numeric_limits<mfem::real_t>::infinity();
      for (int k = 0; k <= halvings; k++, scale *= 0.5)
      {
         add(x, -scale, c, xt);
         trial->Mult(xt, rt);
         if (have_b) { rt -= b; }
         const mfem::real_t trial_norm = Norm(rt);
         if (!mfem::IsFinite(trial_norm)) { continue; }
         if (trial_norm < norm) { return scale; }
         if (trial_norm < best) { best = trial_norm; best_scale = scale; }
      }
      return best_scale;
   }
};

// ---- the module's functions ------------------------------------------------------------------------------------------

PyObject *geometry_rule_bilinear(PyObject *, PyObject *args)
{
   PyObject *obj;
   int order;
   if (!PyArg_ParseTuple(args, "Oi", &obj, &order)) { return nullptr; }
   auto *inner = static_cast<mfem::BilinearFormIntegrator *>(borrow(obj, "mfem::BilinearFormIntegrator *"));
   if (!inner) { return nullptr; }
   return give(static_cast<mfem::BilinearFormIntegrator *>(new GeometryRuleIntegrator(inner, order)),
               "mfem::BilinearFormIntegrator *");
}

PyObject *geometry_rule_linear(PyObject *, PyObject *args)
{
   PyObject *obj;
   int order;
   if (!PyArg_ParseTuple(args, "Oi", &obj, &order)) { return nullptr; }
   auto *inner = static_cast<mfem::LinearFormIntegrator *>(borrow(obj, "mfem::LinearFormIntegrator *"));
   if (!inner) { return nullptr; }
   return give(static_cast<mfem::LinearFormIntegrator *>(new GeometryRuleLFIntegrator(inner, order)),
               "mfem::LinearFormIntegrator *");
}

PyObject *checked_coefficient(PyObject *, PyObject *args)
{
   PyObject *obj;
   if (!PyArg_ParseTuple(args, "O", &obj)) { return nullptr; }
   auto *qf = static_cast<mfem::QuadratureFunction *>(borrow(obj, "mfem::QuadratureFunction *"));
   if (!qf) { return nullptr; }
   return give(static_cast<mfem::Coefficient *>(new CheckedQuadratureFunctionCoefficient(*qf)),
               "mfem::Coefficient *");
}

PyObject *checked_vector_coefficient(PyObject *, PyObject *args)
{
   PyObject *obj;
   if (!PyArg_ParseTuple(args, "O", &obj)) { return nullptr; }
   auto *qf = static_cast<mfem::QuadratureFunction *>(borrow(obj, "mfem::QuadratureFunction *"));
   if (!qf) { return nullptr; }
   return give(static_cast<mfem::VectorCoefficient *>(new CheckedVectorQuadratureFunctionCoefficient(*qf)),
               "mfem::VectorCoefficient *");
}

PyObject *quadrature_weights(PyObject *, PyObject *args)
{
   PyObject *space_obj, *out_obj;
   if (!PyArg_ParseTuple(args, "OO", &space_obj, &out_obj)) { return nullptr; }
   auto *space = static_cast<mfem::QuadratureSpace *>(borrow(space_obj, "mfem::QuadratureSpace *"));
   auto *out = static_cast<mfem::Vector *>(space ? borrow(out_obj, "mfem::Vector *") : nullptr);
   if (!out) { return nullptr; }
   mfem::Mesh &mesh = *space->GetMesh();
   if (out->Size() != space->GetSize())
   {
      PyErr_SetString(PyExc_ValueError, "quadrature_weights: the vector has not one entry per point");
      return nullptr;
   }
   for (int e = 0; e < mesh.GetNE(); e++)
   {
      const mfem::IntegrationRule &ir = space->GetIntRule(e);
      mfem::ElementTransformation &T = *mesh.GetElementTransformation(e);
      for (int k = 0; k < ir.GetNPoints(); k++)
      {
         const mfem::IntegrationPoint &ip = ir.IntPoint(k);
         T.SetIntPoint(&ip);
         (*out)(space->Offset(e) + k) = ip.weight * T.Weight();
      }
   }
   Py_RETURN_NONE;
}

PyObject *backtracking_newton(PyObject *, PyObject *args)
{
   PyObject *mesh_obj, *trial_obj;
   int halvings;
   if (!PyArg_ParseTuple(args, "OOi", &mesh_obj, &trial_obj, &halvings)) { return nullptr; }
   auto *mesh = static_cast<mfem::ParMesh *>(borrow(mesh_obj, "mfem::ParMesh *"));
   auto *trial = static_cast<mfem::Operator *>(mesh ? borrow(trial_obj, "mfem::Operator *") : nullptr);
   if (!trial) { return nullptr; }
   return give(static_cast<mfem::NewtonSolver *>(new BacktrackingNewton(mesh->GetComm(), trial, halvings)),
               "mfem::NewtonSolver *");
}

PyObject *element_vertices(PyObject *, PyObject *args)
{
   PyObject *mesh_obj, *geometry_obj, *offset_obj, *vertex_obj;
   int boundary;
   if (!PyArg_ParseTuple(args, "OiOOO", &mesh_obj, &boundary, &geometry_obj, &offset_obj, &vertex_obj))
   {
      return nullptr;
   }
   auto *mesh = static_cast<mfem::Mesh *>(borrow(mesh_obj, "mfem::Mesh *"));
   mfem::Array<int> *out[3] = {nullptr, nullptr, nullptr};
   PyObject *objs[3] = {geometry_obj, offset_obj, vertex_obj};
   for (int k = 0; k < 3 && mesh; k++)
   {
      out[k] = static_cast<mfem::Array<int> *>(borrow(objs[k], "mfem::Array< int > *"));
      if (!out[k]) { return nullptr; }
   }
   if (!mesh) { return nullptr; }
   mfem::Array<int> &geometry = *out[0], &offset = *out[1], &vertex = *out[2];
   const int n = boundary ? mesh->GetNBE() : mesh->GetNE();
   geometry.SetSize(n);
   offset.SetSize(n + 1);
   offset[0] = 0;
   for (int e = 0; e < n; e++)
   {
      geometry[e] = boundary ? mesh->GetBdrElementGeometry(e) : mesh->GetElementGeometry(e);
      offset[e + 1] = offset[e] + mfem::Geometry::NumVerts[geometry[e]];
   }
   vertex.SetSize(offset[n]);
   mfem::Array<int> v;
   for (int e = 0; e < n; e++)
   {
      if (boundary) { mesh->GetBdrElementVertices(e, v); } else { mesh->GetElementVertices(e, v); }
      for (int k = 0; k < v.Size(); k++) { vertex[offset[e] + k] = v[k]; }
   }
   Py_RETURN_NONE;
}

PyObject *pop_last_error(PyObject *, PyObject *)
{
   PyObject *out = PyUnicode_FromString(last_error.c_str());
   last_error.clear();
   return out;
}

PyMethodDef methods[] = {
   {"geometry_rule_bilinear", geometry_rule_bilinear, METH_VARARGS,
    "geometry_rule_bilinear(integrator, order): the integrator with the rule of each element's geometry."},
   {"geometry_rule_linear", geometry_rule_linear, METH_VARARGS,
    "geometry_rule_linear(integrator, order): the linear form integrator with the rule of each element's geometry."},
   {"checked_coefficient", checked_coefficient, METH_VARARGS,
    "checked_coefficient(qf): a scalar QuadratureFunction coefficient raising off its quadrature points."},
   {"checked_vector_coefficient", checked_vector_coefficient, METH_VARARGS,
    "checked_vector_coefficient(qf): a vector QuadratureFunction coefficient raising off its quadrature points."},
   {"quadrature_weights", quadrature_weights, METH_VARARGS,
    "quadrature_weights(space, out): the physical weight of every point (rule weight times |J|), any geometries."},
   {"backtracking_newton", backtracking_newton, METH_VARARGS,
    "backtracking_newton(pmesh, trial, halvings): a NewtonSolver (on the mesh's communicator) with a backtracking "
    "line search, its trial residuals by the operator trial."},
   {"element_vertices", element_vertices, METH_VARARGS,
    "element_vertices(mesh, boundary, geometries, offsets, vertices): the geometry and the vertices (in order) of "
    "every element or boundary element, into three Array<int> (CSR)."},
   {"pop_last_error", pop_last_error, METH_NOARGS, "The text of the last error inside an assembly (cleared)."},
   {nullptr, nullptr, 0, nullptr}};

PyModuleDef module = {PyModuleDef_HEAD_INIT, "_pytec3d_native", "The native helpers of pytec3d.", -1, methods};

}  // namespace

PyMODINIT_FUNC PyInit__pytec3d_native() { return PyModule_Create(&module); }
