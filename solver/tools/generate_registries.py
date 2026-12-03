#!/usr/bin/env python3
"""Compiles the JSON registries into C++ headers: enums, compiled expressions and element type tables.

Inputs (the package pytec3d-element-library, element_library/pytec3d_element_library/data): domains.json, fields.json, element_types.json, nonlinear_laws.json.
Outputs:
  registries.h     enums with name tables and lookups (Domain, FieldId, VariableId, ElementTypeId,
                   MaterialProperty, RealConstant, ParameterId, CurveId, LawId, LawOutputId), the
                   parameter tables and evaluate_expression().
  registries.cpp   the definitions of the lookups that are not constexpr (parse_*(), default_value()).
  formulations.h   one formulation::ElementTypeSpec per element type (formulation_spec.h) and evaluate_law().

Everything is checked here, so a formulation that builds is consistent: names, types of every product,
domains of the parameters, operators against the finite elements. Changing any JSON file means rebuilding the
solver module; only the model data JSON is read at run time.

element_types.json, "element_types": { "<name>": {

  "inherits": "<element type>"
      Starts from another element type: each section given here replaces the parent's entries key by key
      (a dof_kernels "K" list, an element_kernels "Jt" list, a parameter...); "dimension" replaces it.
  "dimension": 2 | 3,
  "domains": ["NON_CONDUCTING", ...]
      The domains (domains.json) a TYPE row of the model data may give this element type (option1); every
      domain when missing. The model check rejects the others.
  "time_order": 0 | 1 | 2      highest time derivative of the formulation (default 1): at most that many dt().
  "second_order": false        the type cannot run second order (option2 = 2 is refused by the model check), e.g. a
                               scalar potential whose gradients must lie in the first-order Nedelec space of another
                               field (the Whitney pair). Absent (default): the Lagrange fields take option2.
  "constants":   { "mu0": "4 * pi * 1e-7", "ex[]": "RealVectorValue(1, 0, 0)" }
  "parameters":  { "mat.mur[][]": {}, "rc.turns": {"domain": ["STRANDED_COIL"]}, "me.Js": {}, "mn.AMPS": {},
                   "mat.M[]": {"default": [0, 0, 0]} }
  "expressions": { "nu[][]": "(mu0 * mur).inverse()", "sigma[][]": {"value": "rho.inverse()", "domain": [...]} }
      The suffix of a key gives the type: none Real, [] RealVectorValue, [][] RealTensorValue; me./mn.
      parameters take the type of their field. mat. material property, rc. real constant (keys of the model
      data), me. cell-data array (in the element coordinate system of the cell), mn. point-data array (only usable as
      nodal loads). A "domain" list limits the
      domains where a parameter exists; a "default" (mat. and rc.) is the value used when the model data leaves
      it undefined: a number, its components, or C++ of the constants. Constants and expressions are C++ on the
      libMesh types (the std math functions, outer_product, I the identity tensor, axisymmetric, and r the radius
      of a 2D axisymmetric element, its x); each expression is compiled into evaluate_expression(). Everywhere else a
      parameter is written by name. An expression that names r, or another such expression, is a point expression:
      evaluated at each quadrature point. The others are constant over the element.
      "dl" is the measure of a 2D element type out of its plane, e.g. "thickness * (axisymmetric ? 2 * pi * r : 1.0)":
      the weights of the kernels are those of the (x, y) plane, so the kernels name it. (The nodal fields, projected
      by least squares, are weighted with it by the parser.)

  "dof_fields":     { "A": {"finite_elements": "NEDELEC_ONE", "nodal_loads": "AMPS", "domain": [...]},
                      "A_z": {} }
  "nodal_fields":   { "B": {"domain": [...]} }
  "element_fields": { "Jt_z": {"domain": [...]} }
      Fields of fields.json, with all the components of the dimension, or <vector field>_<x|y|z>: that component alone
      (A_z is the vector A_z e_z, in the array "A"). The kernels name the fields as they are written here.
      DOF fields are LAGRANGE (LAGRANGE_VEC for a vector) unless finite_elements says NEDELEC_ONE; nodal fields
      L2_LAGRANGE(_VEC); element fields MONOMIAL CONSTANT. Lagrange families take the order of the options
      (option2); NEDELEC_ONE is first order.
      Variables: every field is one libMesh variable. A vector with all the components of the element dimension
      (2D or 3D) is a vector variable named like the field (LAGRANGE_VEC, L2_LAGRANGE_VEC, NEDELEC_ONE,
      MONOMIAL_VEC); a single component is a scalar variable <field>_<c> (e.g. A_z of a 2D element). A nodal and an
      element field can share a name.
      nodal_loads is an mn. parameter added to the right-hand side: for a Lagrange DOF field of the same type as the
      field; for a NEDELEC_ONE field a scalar, its value on the midside point of an edge loading the edge DOF (in the
      DOF's orientation, the circulation's), e.g. CSG of A, VLTG of T. Either way it is
      a point value, not an integral. A scalar load goes to the DOF of the node. A vector load has
      3 components in the node coordinate system (the node_angles frame, like the Dirichlet values _F): it is
      rotated to global, f = R f_node, and each global component the field has goes to the DOF of that component;
      the others do no work on the field and are dropped. A field of a single component ignores the node
      frames (as its Dirichlet values and couplings do): its component of the load goes to its DOF as given.

  "dof_kernels": { "K": [kernel, ...], "C": [...], "M": [...], "F": [...] }
      The key says where the kernels go:
        K, C, M  blocks test^T * coeff * trial of the unknowns, of their first and of their second time derivatives.
        F        right-hand side: test^T * coeff.
      The coefficients are linear parameters. Where a law of nonlinear_laws.json replaces one (on the elements whose model
      data selects the law), the term is left out of K / F and the law's terms stand for it (see nonlinear_laws.json).
  "nodal_kernels":   { "B": [kernel, ...] }   L2 projection onto the field: M^-1 * sum of test^T * coeff * trial(u),
                                              the test being the field's shape functions ("test" may name a nodal
                                              field with the same finite elements).
  "element_kernels": { "Jt_z": [kernel, ...] }  mean over the quadrature points of sum of coeff * trial(u).
      A kernel: {"trial": "grad(V)", "coeff": "-sigma", "test": "A", "domain": [...]}. An operand is a DOF
      field with at most one of grad, curl, div and, for the trial of a nodal or element kernel, up to time_order dt():
      dt() and dt(dt()) mean the first and second time derivatives of the solution instead of the solution. A coefficient is an optional sign
      and a parameter or expression; of a kernel with a test, also a scalar factor before it ("dl * nu", "-dl"); none
      means 1 and a sign alone ("-") means -1. A kernel without trial in a field is the
      coefficient itself (e.g. Jt = Js).

} }

nonlinear_laws.json, "nonlinear_laws": { "<name>": {

  "element_types": ["..."],            optional: the element types the law applies to (default: all those having a replaced coefficient).
  "source": "mat" | "rc" | "me",       the ids of the model data "nonlinear_laws" section: MATERIAL, CONSTANT or TYPE ids.
                                       An entry {"type": "<name>", ...} under an id selects the law on those cells.
  "input": "B",                        a nodal or element field, computed at the quadrature points by its kernels
                                       (element kernels if the element type has an element field of that name, else
                                       the nodal ones), neither averaged nor projected.
  "inputs": ["H"],                     optional: more fields read at the quadrature points (at most MAX_LAW_INPUTS),
                                       values only: the Jacobian has no terms of their variation (no cross-coupling).
  "curve": {"x": "B", "y": "H"},       optional: the entry of the law carries the arrays "<x>" and "<y>" of a
                                       curve y(x), extended by its first and last segments (``curve`` in expressions).
  "curves": {"jc": {"x": "Bjc", "y": "jc"}},  optional: more named curves (at most MAX_LAW_CURVES), the same way.
  "args": ["Bt"] in a curve: arguments after x (at most MAX_CURVE_ARGS), the expressions call curve.value(x, bt):
                                       the model data gives the curve as a table on the grid of x and the
                                       arguments, or as an analytic law of them; any curve may be analytic,
                                       "<y>": "<expression>", "d<y>": "<its x derivative>" (curve.h).
  "expressions": { "b": "B.norm()", ... },  C++, in order.
  "coefficients": { "nu[][]": {"secant": "...", "tangent": "..."}, "nu_gauge": {"secant": "..."} } } }
      The coefficients (parameters or expressions of the element types) the law replaces, with their type,
      where the law is selected: secant S(x) and optionally
      tangent d(S(x) x)/dx, x the input (a field that may read time derivatives: Jt = curl(dt(T))). Expressions see the input by its name, the curve (curve.value(x),
      curve.slope(x)), the constants and parameters of the element type.

  Cylindrical components. A 2D axisymmetric element has (x, y, z) = (r, axis, phi), z along +phi (as APDL). The kernels
  are written once: the parser expands each operand into its Cartesian derivatives (NablaSpec) and the terms of the
  cylindrical frame, of the value over r (OperandSpec, expand_operand()), summed at the quadrature points.

  A law applies to the element types that have a parameter it replaces (of its "element_types", if given). Every kernel with such a coefficient
  P gets variants used where the law is selected, in place of the kernel:
      block t^T P L(u) of K, C, M (d = 0, 1, 2):  residual  t^T S L(d^d u / dt^d),
                                                Jacobian  c_d t^T T L, T the tangent if the trial, dt() included,
                                                is a trial of the input with a sign alone as coefficient
                                                (B = curl(A), H = T - grad(PHI), Jt = curl(dt(T))), the secant
                                                otherwise;
      F vector t^T P:                           residual  - t^T S (no Jacobian: its input is not the unknown);
      nodal / element kernel:                   S in place of P; the field is then evaluated at every output.
  c_0 = 1 and c_1, c_2 are the coefficients of v and a on u in the time scheme. The residual of the system is
  K u + C v + M a - F + R, its Jacobian K + c_1 C + c_2 M + J.
"""
import argparse

from registry_parsing import read_registries
from registry_writing import render_formulations, render_registries


def write_if_changed(path, text):
    try:
        with open(path, encoding="utf-8") as handle:
            if handle.read() == text:
                return  # Leave the timestamp alone: nothing recompiles.
    except FileNotFoundError:
        pass
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--resources", required=True, help="Directory with the JSON registries.")
    parser.add_argument("--output", required=True, help="Directory for registries.h, registries.cpp and formulations.h.")
    args = parser.parse_args()

    registries = read_registries(args.resources)
    header, source = render_registries(registries)
    write_if_changed(f"{args.output}/registries.h", header)
    write_if_changed(f"{args.output}/registries.cpp", source)
    write_if_changed(f"{args.output}/formulations.h", render_formulations(registries))


if __name__ == "__main__":
    main()
