"""Writes the C++ of the registries: registries.h, registries.cpp and formulations.h (see generate_registries.py)."""
import json

from registry_checks import (
    CPP_TYPE,
    CURVE_ARGS,
    FIELD_KINDS,
    LAW_SOURCES,
    LIBMESH_NAMES,
    MAX_CURVE_ARGS,
    MAX_LAW_CURVES,
    MAX_LAW_INPUTS,
    STD_FUNCTIONS,
    S,
    V,
    domain_names,
)

# ---- registries.h ----------------------------------------------------------------------------------------


def cpp_string(text):
    return json.dumps(text)


def emit_enum(out, src, enum, names, doc):
    out.append(f"/// {doc}")
    out.append(f"enum class {enum} : unsigned short")
    out.append("{")
    for name in names:
        out.append(f"    {name},")
    out.append("    COUNT")
    out.append("};")
    out.append(f"inline constexpr std::size_t kNum{enum} = {len(names)};")
    out.append("")
    out.append(f"inline constexpr std::array<std::string_view, {len(names)}> k{enum}Names = {{")
    for name in names:
        out.append(f"    {cpp_string(name)},")
    out.append("};")
    out.append(f"inline constexpr std::string_view name({enum} id) {{ return k{enum}Names[static_cast<std::size_t>(id)]; }}")
    out.append(f"/// The {enum} named @p text; nullopt when there is none.")
    out.append(f"std::optional<{enum}> parse_{enum}(std::string_view text);")
    out.append("")
    src.append(f"std::optional<{enum}> parse_{enum}(std::string_view text)")
    src.append("{")
    src.append(f"    for (std::size_t i = 0; i < k{enum}Names.size(); ++i)")
    src.append(f"        if (k{enum}Names[i] == text)")
    src.append(f"            return static_cast<{enum}>(i);")
    src.append("    return std::nullopt;")
    src.append("}")
    src.append("")


def emit_scope(out, indent):
    for name in LIBMESH_NAMES:
        out.append(f"{indent}using libMesh::{name};")
    for name in STD_FUNCTIONS:
        out.append(f"{indent}using std::{name};")
    out.append(f"{indent}[[maybe_unused]] const RealTensorValue I(1, 0, 0, 0, 1, 0, 0, 0, 1);")


def emit_constants(out, element_type, indent):
    for constant in element_type.constants:
        out.append(f"{indent}[[maybe_unused]] const {CPP_TYPE[constant['type']]} {constant['name']} = {constant['text']};")


def emit_expressions(out, types):
    out.append("/**")
    out.append(" * @brief Value of the Expression parameter @p id of the element type @p type.")
    out.append(" *")
    out.append(" * Source gives axisymmetric(), r() (point expressions) and the value of the parameters, get_scalar(), get_vector() and get_tensor()")
    out.append(" * by ParameterId. A parameter is read where the expression names it, so one in a branch that is not taken")
    out.append(" * is not read.")
    out.append(" */")
    out.append("template <typename Source>")
    out.append("inline ParameterValue evaluate_expression(ElementTypeId type, ParameterId id, [[maybe_unused]] Source &source)")
    out.append("{")
    emit_scope(out, "    ")
    out.append("    switch (type)")
    out.append("    {")
    for type_name, element_type in types.items():
        expressions = [e for e in element_type.entries if e["source"] == "Expression"]
        if not expressions:
            continue
        out.append(f"    case ElementTypeId::{type_name}:")
        out.append("    {")
        emit_constants(out, element_type, "        ")
        out.append("        switch (id)")
        out.append("        {")
        for entry in expressions:
            out.append(f"        case ParameterId::{entry['name']}:")
            out.append(f"            // {' '.join(entry['text'].split())}")
            out.append(f"            return expression_support::expression_value<ParameterType::{entry['type']}>({entry['code']});")
        out.append("        default:")
        out.append("            break;")
        out.append("        }")
        out.append("        break;")
        out.append("    }")
    out.append("    default:")
    out.append("        break;")
    out.append("    }")
    out.append("    return ParameterValue();")
    out.append("}")
    out.append("")


def emit_defaults(out, src, types):
    out.append("/**")
    out.append(" * @brief Default value of the mat./rc. parameter @p id of the element type @p type, used when the model data")
    out.append(" * leaves it undefined; nullopt when it has none.")
    out.append(" */")
    out.append("std::optional<ParameterValue> default_value(ElementTypeId type, ParameterId id);")
    out.append("")
    out = src  # the definition goes to registries.cpp
    out.append("std::optional<ParameterValue> default_value(ElementTypeId type, ParameterId id)")
    out.append("{")
    emit_scope(out, "    ")
    out.append("    switch (type)")
    out.append("    {")
    for type_name, element_type in types.items():
        defaults = [e for e in element_type.entries if "default" in e]
        if not defaults:
            continue
        out.append(f"    case ElementTypeId::{type_name}:")
        out.append("    {")
        emit_constants(out, element_type, "        ")
        out.append("        switch (id)")
        out.append("        {")
        for entry in defaults:
            out.append(f"        case ParameterId::{entry['name']}:")
            out.append(f"            return expression_support::expression_value<ParameterType::{entry['type']}>({entry['default']});")
        out.append("        default:")
        out.append("            break;")
        out.append("        }")
        out.append("        break;")
        out.append("    }")
    out.append("    default:")
    out.append("        break;")
    out.append("    }")
    out.append("    return std::nullopt;")
    out.append("}")
    out.append("")


def render_registries(registries):
    """The text of registries.h and of registries.cpp (the definitions of the lookups that are not constexpr)."""
    src = [
        "// Generated by solver/tools/generate_registries.py from the element library (pytec3d-element-library). Do not edit.",
        '#include "registries.h"',
        "",
        "#include <cmath>",
        "",
        "namespace pytec3d::registry",
        "{",
        "",
    ]
    out = [
        "// Generated by solver/tools/generate_registries.py from the element library (pytec3d-element-library). Do not edit.",
        "#pragma once",
        "",
        "#include <array>",
        "#include <cmath>",
        "#include <cstddef>",
        "#include <cstdint>",
        "#include <optional>",
        "#include <string_view>",
        "",
        '#include "expression_support.h"',
        '#include "parameter_value.h"',
        "",
        "namespace pytec3d::registry",
        "{",
        "",
    ]

    emit_enum(out, src, "Domain", registries["domains"], "Physical regions (domains.json).")
    out.append("/// A set of domains: bit i is the Domain with index i.")
    out.append("using DomainMask = std::uint64_t;")
    out.append("inline constexpr DomainMask bit(Domain domain) { return DomainMask(1) << static_cast<unsigned int>(domain); }")
    out.append("")

    emit_enum(out, src, "FieldId", list(registries["fields"]), "Fields and grid arrays (fields.json).")
    out.append("inline constexpr std::array<bool, kNumFieldId> kFieldIsVector = {")
    for kind in registries["fields"].values():
        out.append(f"    {'true' if kind == 'vector' else 'false'},")
    out.append("};")
    out.append("inline constexpr bool is_vector(FieldId id) { return kFieldIsVector[static_cast<std::size_t>(id)]; }")
    out.append("")

    variables = registries["variables"]
    emit_enum(out, src, "VariableId", list(variables), "libMesh variable labels the fields can have, in system order.")
    out.append("enum class VariableKind : unsigned char")
    out.append("{")
    out.append("    Scalar,    ///< A scalar field.")
    out.append("    Vector,    ///< A whole vector field: Lagrange (a DOF per component on each node) or NEDELEC_ONE.")
    out.append("    Component, ///< One component of a vector field.")
    out.append("};")
    out.append("struct VariableInfo")
    out.append("{")
    out.append("    std::string_view label;     ///< Of the libMesh variable.")
    out.append("    std::string_view api_label; ///< Of the grid arrays (solution and _ constraint arrays).")
    out.append("    FieldId field;")
    out.append("    unsigned char component;    ///< Physical component of a Component variable.")
    out.append("    VariableKind kind;")
    out.append("    std::string_view nodal_load; ///< Point array loading it; empty if none.")
    out.append("};")
    out.append(f"inline constexpr std::array<VariableInfo, {len(variables)}> kVariables = {{{{")
    for variable in variables.values():
        load = registries["nodal_loads"].get(variable["label"], "")
        out.append(f"    {{{cpp_string(variable['label'])}, {cpp_string(variable['api'])}, FieldId::{variable['field']}, "
                   f"{variable['component']}, VariableKind::{variable['kind']}, {cpp_string(load)}}},")
    out.append("}};")
    out.append("inline constexpr const VariableInfo &info(VariableId id) { return kVariables[static_cast<std::size_t>(id)]; }")
    out.append("")

    types = registries["types"]
    emit_enum(out, src, "ElementTypeId", list(types), "Element types (element_types.json).")
    out.append("inline constexpr std::array<unsigned int, kNumElementTypeId> kElementTypeDimensions = {")
    for element_type in types.values():
        out.append(f"    {element_type.dimension},")
    out.append("};")
    out.append("inline constexpr unsigned int dimension(ElementTypeId id) { return kElementTypeDimensions[static_cast<std::size_t>(id)]; }")
    out.append("")

    # The material and real-constant properties are a model data key each.
    for enum, key, doc in (("MaterialProperty", "material_properties", 'Material properties ("mat." parameters).'),
                           ("RealConstant", "real_constants", 'Real constants ("rc." parameters).')):
        entries = registries[key]
        emit_enum(out, src, enum, [e["name"] for e in entries], doc)
        out.append(f"inline constexpr std::array<ParameterType, {len(entries)}> k{enum}Types = {{")
        for entry in entries:
            out.append(f"    ParameterType::{entry['type']},")
        out.append("};")
        out.append(f"inline constexpr ParameterType type({enum} id) {{ return k{enum}Types[static_cast<std::size_t>(id)]; }}")
        out.append("")

    out.append("enum class ParameterSource : unsigned char")
    out.append("{")
    out.append("    Material,   ///< Property of the material (MaterialProperty).")
    out.append("    Constant,   ///< Real constant (RealConstant).")
    out.append("    Cell,       ///< Cell-data array of the grid, named like a field.")
    out.append("    Point,      ///< Point-data array of the grid; only usable as the nodal load of a DOF field.")
    out.append("    Expression, ///< Derived from other parameters.")
    out.append("};")
    out.append("")

    parameters = registries["parameters"]
    emit_enum(out, src, "ParameterId", [p["name"] for p in parameters], "Parameters of all the element types: declared first, then expressions.")
    out.append("struct ParameterInfo")
    out.append("{")
    out.append("    ParameterType type;")
    out.append("    ParameterSource source;")
    out.append("    unsigned int property; ///< MaterialProperty or RealConstant, by source.")
    out.append("    FieldId array;         ///< Grid array of Cell and Point parameters.")
    out.append("};")
    out.append(f"inline constexpr std::array<ParameterInfo, {len(parameters)}> kParameters = {{{{")
    for entry in parameters:
        array = f"FieldId::{entry['array']}" if entry.get("array") else "FieldId::COUNT"
        out.append(f"    {{ParameterType::{entry['type']}, ParameterSource::{entry['source']}, {entry.get('property', 0)}u, {array}}},")
    out.append("}};")
    out.append("inline constexpr const ParameterInfo &info(ParameterId id) { return kParameters[static_cast<std::size_t>(id)]; }")
    out.append("")

    out.append("/// The domains where each parameter exists in each element type; none if the type does not have it.")
    out.append("inline constexpr std::array<std::array<DomainMask, kNumParameterId>, kNumElementTypeId> kParameterDomains = {{")
    for type_name, element_type in types.items():
        out.append(f"    {{{{ // {type_name}")
        for parameter, mask in zip(parameters, element_type.masks):
            out.append(f"        {mask}ull, // {parameter['name']}")
        out.append("    }},")
    out.append("}};")
    out.append("inline constexpr DomainMask parameter_domains(ElementTypeId type, ParameterId id)")
    out.append("{")
    out.append("    return kParameterDomains[static_cast<std::size_t>(type)][static_cast<std::size_t>(id)];")
    out.append("}")
    out.append("/// The point expressions of each element type: evaluated at each quadrature point (they depend on r).")
    out.append("inline constexpr std::array<std::array<bool, kNumParameterId>, kNumElementTypeId> kPointParameters = {{")
    for type_name, element_type in types.items():
        out.append(f"    {{{{{', '.join('true' if p else 'false' for p in element_type.points)}}}}}, // {type_name}")
    out.append("}};")
    out.append("inline constexpr bool is_point(ElementTypeId type, ParameterId id)")
    out.append("{")
    out.append("    return kPointParameters[static_cast<std::size_t>(type)][static_cast<std::size_t>(id)];")
    out.append("}")
    out.append("")
    out.append("inline constexpr bool defined(ElementTypeId type, ParameterId id) { return parameter_domains(type, id) != 0; }")
    out.append("inline constexpr bool defined(ElementTypeId type, ParameterId id, Domain domain)")
    out.append("{")
    out.append("    return domain != Domain::COUNT && (parameter_domains(type, id) & bit(domain)) != 0;")
    out.append("}")
    out.append("")

    emit_expressions(out, types)
    emit_defaults(out, src, types)


    curves = registries["curves"]
    emit_enum(out, src, "CurveId", [f"{law}_{x}_{y}" for law, x, y in curves],
              "Curves of the laws: the arrays x and y of a law entry of the model data \"laws\" section.")
    out.append("struct CurveSource")
    out.append("{")
    out.append("    std::string_view law;")
    out.append("    std::string_view x;")
    out.append("    std::string_view y;")
    out.append(f"    std::array<std::string_view, {MAX_CURVE_ARGS}> args; ///< The arguments after x (table axes, law variables).")
    out.append("    unsigned char n_args;")
    out.append("};")
    out.append(f"inline constexpr std::array<CurveSource, {len(curves)}> kCurveSources = {{{{")
    for law, x, y in curves:
        args = CURVE_ARGS.get((law, x, y), [])
        padded = [cpp_string(a) for a in args] + ['""'] * (MAX_CURVE_ARGS - len(args))
        out.append(f"    {{{cpp_string(law)}, {cpp_string(x)}, {cpp_string(y)}, {{{{{', '.join(padded)}}}}}, {len(args)}}},")
    out.append("}};")
    out.append("")

    laws = registries["laws"]
    emit_enum(out, src, "LawId", list(laws), "Nonlinear laws (nonlinear_laws.json).")
    out.append("/// What the ids of the model data \"laws\" section are, for a law: MATERIAL, CONSTANT or TYPE ids.")
    out.append("enum class LawSource : unsigned char")
    out.append("{")
    out.append("    Material, ///< materials (mat.)")
    out.append("    Constant, ///< constants (rc.)")
    out.append("    Cell,     ///< element_types, by TYPE id (me.)")
    out.append("};")
    out.append("struct LawInfo")
    out.append("{")
    out.append("    LawSource source;")
    out.append("    CurveId curve; ///< COUNT for a law without curve.")
    out.append(f"    std::array<CurveId, {MAX_LAW_CURVES}> curves; ///< Its named curves (\"curves\"), COUNT after the last.")
    out.append("    std::string_view input; ///< The field the law is a function of (its curve's x).")
    out.append("};")
    out.append(f"inline constexpr std::array<LawInfo, {len(laws)}> kLaws = {{{{")
    for law in laws.values():
        curve = f"CurveId::{'_'.join(law['curve'])}" if law["curve"] else "CurveId::COUNT"
        extra = [f"CurveId::{'_'.join(c)}" for _, c in law["extra_curves"]]
        extra += ["CurveId::COUNT"] * (MAX_LAW_CURVES - len(extra))
        out.append(f"    {{LawSource::{LAW_SOURCES[law['source']]}, {curve}, {{{{{', '.join(extra)}}}}}, "
                   f"{cpp_string(law['input'])}}},")
    out.append("}};")
    out.append("inline constexpr const LawInfo &info(LawId id) { return kLaws[static_cast<std::size_t>(id)]; }")
    out.append("/// A set of laws: bit i is the LawId with index i.")
    out.append("using LawMask = std::uint32_t;")
    out.append("inline constexpr LawMask bit(LawId law) { return LawMask(1) << static_cast<unsigned int>(law); }")
    out.append("")
    law_outputs = registries["law_outputs"]
    emit_enum(out, src, "LawOutputId", list(law_outputs), "Outputs of the nonlinear laws, used in kernels like a parameter.")
    out.append("struct LawOutputInfo")
    out.append("{")
    out.append("    LawId law;")
    out.append("    ParameterType type;")
    out.append("    LawOutputId secant; ///< The secant of the same coefficient (itself for a secant): the Picard Jacobian.")
    out.append("};")
    out.append(f"inline constexpr std::array<LawOutputInfo, {len(law_outputs)}> kLawOutputs = {{{{")
    for output in law_outputs.values():
        secant = f"{output['law']}_{output['parameter']}_secant"
        out.append(f"    {{LawId::{output['law']}, ParameterType::{output['type']}, LawOutputId::{secant}}},")
    out.append("}};")
    out.append("inline constexpr const LawOutputInfo &info(LawOutputId id) { return kLawOutputs[static_cast<std::size_t>(id)]; }")
    out.append("")
    out.append("} // namespace pytec3d::registry")
    out.append("")
    src.append("} // namespace pytec3d::registry")
    src.append("")
    return "\n".join(out), "\n".join(src)


# ---- formulations.h --------------------------------------------------------------------------------------


def span(name, count):
    return f"{{{name}, {count}}}" if count else "{nullptr, 0}"


def emit_laws(out, types, registries):
    out.append("/**")
    out.append(" * @brief Outputs of the law @p law of the element type @p type at one quadrature point.")
    out.append(" *")
    out.append(" * @p input is the value of the law's input field at the quadrature point, @p inputs those of its extra inputs; @p curve_data the curve of the row selecting the law (null without curve), @p curves its named curves; @p source")
    out.append(" * gives the parameters (as for evaluate_expression); @p outputs receives one value per output of the law,")
    out.append(" * in the order of LawSpec::outputs.")
    out.append(" */")
    out.append("template <typename Source>")
    out.append("inline void evaluate_law(registry::ElementTypeId type,")
    out.append("                         registry::LawId law,")
    out.append("                         const ParameterValue &input,")
    out.append("                         [[maybe_unused]] const ParameterValue *inputs,")
    out.append("                         [[maybe_unused]] const CurveData *curve_data,")
    out.append("                         [[maybe_unused]] const CurveData *const *curves,")
    out.append("                         [[maybe_unused]] Source &source,")
    out.append("                         ParameterValue *outputs)")
    out.append("{")
    out.append("    using registry::ParameterId;")
    emit_scope(out, "    ")
    out.append("    switch (type)")
    out.append("    {")
    for type_name, element_type in types.items():
        if not element_type.laws:
            continue
        out.append(f"    case registry::ElementTypeId::{type_name}:")
        out.append("        switch (law)")
        out.append("        {")
        for law in element_type.laws:
            input_field = law["input"]
            out.append(f"        case registry::LawId::{law['name']}:")
            out.append("        {")
            emit_constants(out, element_type, "            ")
            if law["curve_key"]:
                out.append("            [[maybe_unused]] const CurveData &curve = *curve_data;")
            accessor = "input.vector()" if input_field["value"] == V else "input.scalar()"
            out.append(f"            const {CPP_TYPE[input_field['value']]} &{input_field['name']} = {accessor};")
            for k, (field, _) in enumerate(law["extra_inputs"]):
                accessor = f"inputs[{k}].vector()" if field["value"] == V else f"inputs[{k}].scalar()"
                out.append(f"            const {CPP_TYPE[field['value']]} &{field['name']} = {accessor};")
            for k, cname in enumerate(law["extra_curves"]):
                out.append(f"            [[maybe_unused]] const CurveData &{cname} = *curves[{k}];")
            for local in law["locals"]:
                out.append(f"            const auto {local['name']} = {local['code']};")
            for output in law["outputs"]:
                out.append(f"            outputs[{output['index']}] = expression_support::expression_value<ParameterType::{output['type']}>({output['code']});")
            out.append("            return;")
            out.append("        }")
        out.append("        default:")
        out.append("            break;")
        out.append("        }")
        out.append("        break;")
    out.append("    default:")
    out.append("        break;")
    out.append("    }")
    out.append("}")
    out.append("")


def render_formulations(registries):
    types = registries["types"]
    out = [
        "// Generated by solver/tools/generate_registries.py from element_types.json and nonlinear_laws.json of the element library. Do not edit.",
        "#pragma once",
        "",
        "#include <array>",
        "#include <cmath>",
        "",
        '#include "curve.h"',
        '#include "expression_support.h"',
        '#include "formulation_spec.h"',
        '#include "registries.h"',
        "",
        "namespace pytec3d::formulation",
        "{",
        "namespace generated",
        "{",
    ]
    domains = registries["domains"]
    for type_name, t in types.items():
        p = f"k{type_name}"
        out.append(f"// ---- {type_name} " + "-" * max(0, 100 - len(type_name)))
        out.append(f"inline constexpr FieldSpec {p}Fields[] = {{")
        for f in t.fields:
            components = list(f["components"]) + [0] * (3 - len(f["components"]))
            family = f"libMesh::{f['family']}" if f["family"] else "libMesh::INVALID_FE"
            order = f"OrderRule::{f['order']}"
            load = f"registry::FieldId::{f['nodal_load']}" if f["nodal_load"] else "registry::FieldId::COUNT"
            out.append(f"    {{registry::FieldId::{f['name']}, FieldKind::{FIELD_KINDS[f['kind']]}, ValueType::{f['value']}, "
                       f"{len(f['components'])}, {{{', '.join(map(str, components))}}}, {f['fe'] if f['fe'] is not None else -1}, "
                       f"{family}, {order}, registry::VariableId::{f['variable']}, "
                       f"{f['domains']}ull, {load}}}, // {domain_names(f['domains'], domains)}")
        out.append("};")
        if t.fes:
            out.append(f"inline constexpr FESpec {p}FEs[] = {{")
            for fe in t.fes:
                out.append(f"    {{libMesh::{fe['family']}, {'true' if fe['vector'] else 'false'}, OrderRule::{fe['order']}}},")
            out.append("};")
        if t.nablas:
            out.append(f"inline constexpr NablaSpec {p}Nablas[] = {{")
            for n in t.nablas:
                out.append(f"    {{{n['fe']}, Operator::{n['op']}, ValueType::{n['output']}}},")
            out.append("};")
        for index, operand in enumerate(t.operands):
            for form, pieces in operand["forms"].items():
                out.append(f"inline constexpr PieceSpec {p}Operand{index}{form}[] = {{ // {operand['text']}")
                for nabla, map_, constant, over_r in pieces:
                    values = ", ".join(repr(c) for c in (*constant, *[0.0] * (9 - len(constant))))
                    out.append(f"    {{{nabla}, PieceMap::{map_}, {{{{{values}}}}}, {'true' if over_r else 'false'}}},")
                out.append("};")
        if t.operands:
            out.append(f"inline constexpr OperandSpec {p}Operands[] = {{")
            for index, operand in enumerate(t.operands):
                forms = ", ".join(span(f"{p}Operand{index}{form}", len(operand["forms"].get(form, ())))
                                  for form in ("planar", "axisymmetric"))
                out.append(f"    {{{operand['fe']}, ValueType::{operand['output']}, {forms}}}, // {operand['text']}")
            out.append("};")
        if t.kernels:
            out.append(f"inline constexpr KernelSpec {p}Kernels[] = {{")
            for k in t.kernels:
                c = k["coefficient"]
                if c["kind"] == "Parameter":
                    index = registries["parameter_index"][c["name"]]
                elif c["kind"] == "LawOutput":
                    index = registries["output_index"][c["name"]]
                else:
                    index = 0
                trial = k["trial"] if k["trial"] is not None else -1
                test = k["test"] if k["test"] is not None else -1
                output = k["output"] or S
                scale = registries["parameter_index"][c["scale"]] if c["scale"] else -1
                out.append(f"    {{{trial}, {test}, {{CoefficientKind::{c['kind']}, {index}, ValueType::{c['type']}, {c['sign']}, {scale}}}, "
                           f"ValueType::{output}}}, // {c['scale'] + ' * ' if c['scale'] else ''}{c['name'] or '1'}")
            out.append("};")
        if t.terms:
            out.append(f"inline constexpr TermSpec {p}Terms[] = {{")
            for term in t.terms:
                out.append(f"    {{{term['kernel']}, {term['trial_field']}, {term['test_field']}, {term['trial_dt']}, "
                           f"Stage::{term['stage']}, {term['law']}, {term['replaced_by']}u, {term['domains']}ull}},")
            out.append("};")
        if t.evaluations:
            out.append(f"inline constexpr EvaluationSpec {p}Evaluations[] = {{")
            for e in t.evaluations:
                field = e["field"]["index"] if e["field"] else -1
                out.append(f"    {{EvaluationKind::{e['kind']}, {field}, {e['mass_kernel']}, {e['first_term']}, {e['n_terms']}}},")
            out.append("};")
        for law in t.laws:
            outputs = law["outputs"]
            out.append(f"inline constexpr registry::LawOutputId {p}{law['name']}Outputs[] = {{"
                       + ", ".join(f"registry::LawOutputId::{o['name']}" for o in outputs) + "};")
        if t.laws:
            out.append(f"inline constexpr LawSpec {p}Laws[] = {{")
            for law in t.laws:
                extra = [str(e) for _, e in law["extra_inputs"]] + ["-1"] * (MAX_LAW_INPUTS - len(law["extra_inputs"]))
                out.append(f"    {{registry::LawId::{law['name']}, {law['evaluation']}, "
                           f"{span(f'{p}{law['name']}Outputs', len(law['outputs']))}, {{{{{', '.join(extra)}}}}}}},")
            out.append("};")
        out.append("")

    out.append("} // namespace generated")
    out.append("")
    out.append("inline constexpr std::array<ElementTypeSpec, registry::kNumElementTypeId> kElementTypes = {{")
    for type_name, t in types.items():
        p = f"generated::k{type_name}"
        measure = registries["parameter_index"][t.measure] if t.measure else -1
        out.append(f"    {{registry::ElementTypeId::{type_name}, {t.dimension}, {t.time_order}, {measure}, "
                   f"{span(p + 'Fields', len(t.fields))}, {span(p + 'FEs', len(t.fes))}, {span(p + 'Nablas', len(t.nablas))}, "
                   f"{span(p + 'Operands', len(t.operands))}, "
                   f"{span(p + 'Kernels', len(t.kernels))}, {span(p + 'Terms', len(t.terms))}, "
                   f"{span(p + 'Evaluations', len(t.evaluations))}, {span(p + 'Laws', len(t.laws))}}},")
    out.append("}};")
    out.append("inline constexpr const ElementTypeSpec &spec(registry::ElementTypeId id) { return kElementTypes[static_cast<std::size_t>(id)]; }")
    out.append("")
    emit_laws(out, types, registries)
    out.append("} // namespace pytec3d::formulation")
    out.append("")
    return "\n".join(out)
