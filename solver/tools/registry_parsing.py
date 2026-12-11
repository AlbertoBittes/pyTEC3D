"""Reads the JSON registries: parameters, expressions, laws and element types, checked (see generate_registries.py)."""
import re
from collections import OrderedDict

from registry_checks import (
    BLOCK_PRODUCTS,
    COMPONENTS,
    CURVE_ARGS,
    DOF_FAMILIES,
    DOF_TARGETS,
    FE_OF_FAMILY,
    FIELD_KINDS,
    IDENTIFIER,
    LAW_SOURCES,
    MAX_CURVE_ARGS,
    MAX_DOMAINS,
    MAX_LAW_INPUTS,
    MAX_LAWS,
    OPERATORS,
    RESERVED_NAMES,
    SOURCE_PRODUCTS,
    TYPE_BY_SUFFIX,
    VALUE_PRODUCTS,
    S,
    T,
    V,
    check_enumerator,
    check_keys,
    domain_names,
    fail,
    load,
    read_domain_mask,
    read_string,
    split_key,
    unique,
)

# ---- parameters and expressions --------------------------------------------------------------------------


def read_declaration(declaration, fields, context):
    """'mat.mur[][]' -> {name, type, source[, array]}."""
    prefix, dot, rest = "".join(declaration.split()).partition(".")
    if not dot:
        fail(f"{context} must start with mat., rc., me. or mn.")
    if prefix in ("mat", "rc"):
        name, suffix = split_key(rest, context)
        if name == "law":
            fail(f"{context}: 'law' is the model data key that selects the nonlinear laws.")
        return {"name": name, "type": TYPE_BY_SUFFIX[suffix], "source": "Material" if prefix == "mat" else "Constant"}
    if prefix in ("me", "mn"):
        if not IDENTIFIER.match(rest):
            fail(f"{context}: write the name of the field only, the type is the one of fields.json.")
        if rest not in fields:
            fail(f"{context}: '{rest}' is not a field of fields.json.")
        vector = fields[rest] == "vector"
        return {"name": rest, "type": V if vector else S, "source": "Cell" if prefix == "me" else "Point", "array": rest}
    fail(f"{context}: unknown source '{prefix}' (expected mat, rc, me or mn).")


def cpp_literal(value, type_, context):
    """C++ text of a default value: a number, [3 numbers], [[3 numbers] x 3], or a C++ expression of the constants."""
    if isinstance(value, str):
        return value
    number = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    if type_ == S and number(value):
        return repr(float(value))
    if type_ == V and isinstance(value, list) and len(value) == 3 and all(map(number, value)):
        return "RealVectorValue(" + ", ".join(repr(float(v)) for v in value) + ")"
    if type_ == T and isinstance(value, list) and len(value) == 3 and all(
            isinstance(row, list) and len(row) == 3 and all(map(number, row)) for row in value):
        return "RealTensorValue(" + ", ".join(repr(float(v)) for row in value for v in row) + ")"
    fail(f"{context}: the default of a {type_.lower()} is a C++ expression or {'a number' if type_ == S else 'its components'}.")


def translate_parameters(text, known, where, check=None, point=False):
    """C++ text with the parameters it names read from `source`; `check(name, entry)` validates each use. `point`: the
    text may name r."""

    def translate(match):
        token = match.group(0)
        if token == "axisymmetric":
            return "source.axisymmetric()"
        if token not in known:
            return token
        entry = known[token]
        if entry["source"] == "Point":
            fail(f"{where}: '{token}' is point data and cannot be used in expressions.")
        if check:
            check(token, entry)
        return f"source.get_{entry['type'].lower()}(ParameterId::{token})"

    if point:
        text = re.sub(r"(?<![\w.])r(?!\w)", "source.r()", text)
    # Not a member (.det) and not part of a number (1e-7).
    return re.sub(r"(?<![\w.])[A-Za-z_]\w*", translate, text)


def cpp_expression(entry, index, entries, context):
    """C++ text of an expression. The parameters it names must come before it and exist where it does. Sets
    entry["point"]: the expression depends on the quadrature point (r, or another point expression)."""
    entry["point"] = re.search(r"(?<![\w.])r(?!\w)", entry["text"]) is not None
    where = f"{context}, expression '{entry['name']}'"
    position = {other["name"]: i for i, other in enumerate(entries)}

    def check(token, other):
        if position[token] >= index:
            fail(f"{where}: '{token}' is not defined before it.")
        if other["domains"] & entry["domains"] != entry["domains"]:
            fail(f"{where}: '{token}' does not exist in every domain of the expression.")
        entry["point"] = entry["point"] or other.get("point", False)

    return translate_parameters(entry["text"], {e["name"]: e for e in entries}, where, check, point=True)


# ---- laws ------------------------------------------------------------------------------------------------


def read_laws(resource_dir):
    """nonlinear_laws.json: name -> {source, inputs, variables, curve (name, x, y), replaces}. A law is generic: its
    inputs (fields and parameters), its variables (expressions of the inputs; default: the inputs), its curve of the
    variables' magnitudes, the coefficients it replaces by the secant and tangent of the curve along the first
    variable (written here, the same for every law)."""
    definitions = load(f"{resource_dir}/nonlinear_laws.json").get("nonlinear_laws")
    if not isinstance(definitions, dict):
        fail("nonlinear_laws.json must contain a 'nonlinear_laws' object.")
    laws = OrderedDict()
    for name, options in definitions.items():
        context = f"nonlinear_laws.json, law '{name}'"
        check_enumerator(name, context)
        check_keys(options, {"element_types", "source", "inputs", "variables", "curve", "coefficients"}, context)
        source = read_string(options, "source", context)
        if source not in LAW_SOURCES:
            fail(f"{context}: source must be one of {', '.join(LAW_SOURCES)} (the model data rows that select it).")
        inputs = options.get("inputs")
        if not isinstance(inputs, list) or not inputs or not all(isinstance(i, str) for i in inputs):
            fail(f"{context}: inputs is a list of names: fields (the first one: the field of the Jacobian) and "
                 "parameters of the element types.")
        variables = options.get("variables", inputs)
        if not isinstance(variables, list) or not variables or not all(isinstance(v, str) for v in variables):
            fail(f"{context}: variables is a list of C++ expressions of the inputs (vectors).")
        if "curve" not in options:
            fail(f"{context}: curve names the arrays of the model data entry, {{\"x\": ..., \"y\": ..., \"args\": [...]}}.")
        check_keys(options["curve"], {"x", "y", "args"}, f"{context}, curve")
        x, y = (read_string(options["curve"], key, f"{context}, curve") for key in ("x", "y"))
        args = options["curve"].get("args", [])
        if not isinstance(args, list) or len(args) > MAX_CURVE_ARGS or not all(isinstance(a, str) for a in args):
            fail(f"{context}, curve: args is a list of at most {MAX_CURVE_ARGS} names (the variables after x).")
        if len(args) + 1 != len(variables):
            fail(f"{context}: the curve takes one argument per variable: x, then args.")
        arrays = [x, y, *args, "d" + y]
        if len(arrays) != len(set(arrays)) or "type" in arrays:
            fail(f"{context}, curve: the names must all differ, and differ from 'type'.")
        curve = (name, x, y)
        CURVE_ARGS[curve] = list(args)
        coefficients = options.get("coefficients")
        if not isinstance(coefficients, list) or not coefficients:
            fail(f"{context}: coefficients lists the coefficients the law replaces (\"nu[][]\", \"nu_gauge\").")
        replaces = OrderedDict()
        for key in coefficients:
            parameter, suffix = split_key(key, f"{context}, coefficient '{key}'")
            kind = TYPE_BY_SUFFIX[suffix]
            replaces[parameter] = {"type": kind, "secant": "law_s * I" if kind == T else "law_s",
                                   "tangent": ("law_s * I + (law_x > 0.0 ? (law_dy - law_s) / (law_x * law_x) : 0.0)"
                                               " * outer_product(law_v0, law_v0)") if kind == T else None}
        laws[name] = {"name": name, "source": source, "input": inputs[0], "inputs": inputs, "variables": variables,
                      "curve": curve, "extra_curves": [], "replaces": replaces, "element_types": options.get("element_types")}
    if len(laws) > MAX_LAWS:
        fail(f"nonlinear_laws.json: at most {MAX_LAWS} laws.")
    return laws


# ---- element types ---------------------------------------------------------------------------------------


class ElementType:
    """One element type of element_types.json, checked and reduced to the tables of formulation_spec.h."""

    SECTIONS = {"inherits", "dimension", "domains", "time_order", "second_order", "constants",
                "parameters", "expressions",
                "dof_fields", "dof_kernels", "nodal_fields", "nodal_kernels", "element_fields", "element_kernels"}

    def __init__(self, name, definition, domains, fields_json, laws, law_index):
        self.name = name
        self.context = f"element type '{name}'"
        self.definition = definition
        self.domains = domains
        self.fields_json = fields_json
        self.all_domains = (1 << len(domains)) - 1
        check_keys(definition, self.SECTIONS, self.context)
        self.dimension = definition.get("dimension")
        if self.dimension not in (2, 3):
            fail(f"{self.context}: dimension must be 2 or 3.")
        supported = definition.get("domains")
        if supported is not None:
            read_domain_mask({"domain": supported}, domains, f"{self.context}, domains")
        self.time_order = definition.get("time_order", 1)
        if self.time_order not in (0, 1, 2):
            fail(f"{self.context}: time_order must be 0 (static), 1 or 2.")
        if definition.get("second_order", True) not in (True, False):
            fail(f"{self.context}: second_order is false (first order only) or absent.")

        self.read_parameters(definition)
        self.measure = None
        if "dl" in self.parameters:
            entry = self.parameters["dl"]
            if self.dimension != 2 or entry["type"] != S or entry["domains"] != self.all_domains:
                fail(f"{self.context}: 'dl' is a scalar of a 2D element type that exists in every domain.")
            self.measure = "dl"
        self.fields = []
        self.fes = []
        self.nablas = []
        self.operands = []
        self.kernels = []
        self.terms = []
        self.evaluations = []
        self.laws = []
        self.field_terms = {}  # (kind, name) -> its term definitions, for the inputs of the laws
        for kind in FIELD_KINDS:
            self.read_fields(kind, definition.get(f"{kind}_fields", {}))
        self.bind_laws(laws, law_index)
        self.read_dof_kernels(definition.get("dof_kernels", {}))
        for kind, evaluation in (("nodal", "L2Projection"), ("element", "Average")):
            self.read_field_kernels(kind, evaluation, definition.get(f"{kind}_kernels", {}))
        self.read_law_inputs()

    # -- parameters --

    def read_parameters(self, definition):
        context = self.context
        self.constants = []
        for key, value in definition.get("constants", {}).items():
            name, suffix = split_key(key, f"{context}, constant '{key}'")
            if isinstance(value, bool) or not isinstance(value, (int, float, str)):
                fail(f"{context}, constant '{key}' must be a number or a C++ expression.")
            self.constants.append({"name": name, "type": TYPE_BY_SUFFIX[suffix],
                                   "text": value if isinstance(value, str) else repr(value)})

        entries = []
        declarations = definition.get("parameters", {})
        check_keys(declarations, set(declarations), f"{context}, parameters")
        for declaration, options in declarations.items():
            where = f"{context}, parameter '{declaration}'"
            entry = read_declaration(declaration, self.fields_json, where)
            check_keys(options, {"domain", "default"}, where)
            entry["domains"] = read_domain_mask(options, self.domains, where)
            if "default" in options:
                if entry["source"] not in ("Material", "Constant"):
                    fail(f"{where}: only mat. and rc. parameters have a default.")
                entry["default"] = cpp_literal(options["default"], entry["type"], where)
            entries.append(entry)

        expressions = definition.get("expressions", {})
        check_keys(expressions, set(expressions), f"{context}, expressions")
        for key, value in expressions.items():
            name, suffix = split_key(key, f"{context}, expression '{key}'")
            options = value if isinstance(value, dict) else {"value": value}
            check_keys(options, {"value", "domain"}, f"{context}, expression '{key}'")
            if not isinstance(options.get("value"), str):
                fail(f"{context}, expression '{key}' must be a string or an object with a string 'value'.")
            entries.append({"name": name, "type": TYPE_BY_SUFFIX[suffix], "source": "Expression", "text": options["value"],
                            "domains": read_domain_mask(options, self.domains, f"{context}, expression '{key}'")})

        for item in self.constants + entries:
            if item["name"] in RESERVED_NAMES | {"r"}:  # r: the radius, in the expressions
                fail(f"{context}: '{item['name']}' is reserved.")
            check_enumerator(item["name"], context)
        unique([item["name"] for item in self.constants + entries], f"{context}: constants, parameters and expressions")
        for index, entry in enumerate(entries):
            if entry["source"] == "Expression":
                entry["code"] = cpp_expression(entry, index, entries, context)
        self.entries = entries
        self.parameters = {entry["name"]: entry for entry in entries}

    # -- fields and finite elements --

    def read_fields(self, kind, fields):
        check_keys(fields, set(fields), f"{self.context}, {kind}_fields")
        allowed = {"dof": {"finite_elements", "nodal_loads", "domain"}, "nodal": {"domain"}, "element": {"domain"}}[kind]
        for label, options in fields.items():
            context = f"{self.context}, {kind} field '{label}'"
            check_keys(options, allowed, context)
            name, single_component = label, False
            components = list(range(self.dimension))
            if label not in self.fields_json:  # <vector field>_<component>
                name, _, component = label.rpartition("_")
                if self.fields_json.get(name) != "vector" or component not in COMPONENTS:
                    fail(f"{context} is not a field of fields.json, nor a component of a vector one.")
                single_component, components = True, [COMPONENTS.index(component)]
            physical_vector = self.fields_json[name] == "vector"
            if not physical_vector:
                components = [0]
            multi = len(components) > 1

            field = {"name": name, "label": label, "kind": kind, "value": V if physical_vector else S, "components": components,
                     "single_component": single_component, "fe": None, "family": None,
                     "order": "Option", "variable": None, "nodal_load": None,
                     "domains": read_domain_mask(options, self.domains, context)}

            if kind in ("dof", "nodal"):
                family = options.get("finite_elements", "LAGRANGE")
                if family not in DOF_FAMILIES:
                    fail(f"{context}: finite_elements must be one of {', '.join(DOF_FAMILIES)}.")
                if family == "LAGRANGE" and multi:
                    family = "LAGRANGE_VEC"
                if family == "LAGRANGE_VEC" and not multi:
                    fail(f"{context}: LAGRANGE_VEC needs a vector field with all its components.")
                if family == "NEDELEC_ONE" and not multi:
                    fail(f"{context}: NEDELEC_ONE needs a vector field with all the components of the element "
                         "dimension (in-plane on a 2D element).")
                if kind == "nodal":
                    family = "L2_" + family
                field["family"] = family
                field["order"] = "First" if family == "NEDELEC_ONE" else "Option"
                field["fe"] = self.fe_index(FE_OF_FAMILY[family], field["order"])
            else:
                field["family"] = "MONOMIAL_VEC" if multi else "MONOMIAL"
                field["order"] = "Constant"
            # Every field is one libMesh variable: a vector field with all the components of the element dimension
            # (2D or 3D) a vector variable named like the field, a single component the scalar variable <field>_<c>.
            field["variable"] = f"{name}_{COMPONENTS[components[0]]}" if single_component else name

            loads = options.get("nodal_loads")
            if loads is not None:
                parameter = self.parameters.get(loads)
                if not parameter or parameter["source"] != "Point":
                    fail(f"{context}: nodal_loads '{loads}' is not a point-data (mn.) parameter of the element type.")
                if field["family"] == "NEDELEC_ONE":
                    if parameter["type"] != S:
                        fail(f"{context}: the nodal_loads of a NEDELEC_ONE field is a scalar point array: its value on the "
                             "midside point of an edge loads the edge DOF.")
                elif parameter["type"] != field["value"]:
                    fail(f"{context}: nodal_loads '{loads}' is a {parameter['type'].lower()}, the field a "
                         f"{field['value'].lower()}: a scalar field takes a scalar load, a vector field a vector one.")
                field["nodal_load"] = parameter["array"]

            field["index"] = len(self.fields)
            self.fields.append(field)
        unique([f["name"] for f in self.fields if f["kind"] == kind], f"{self.context}, {kind}_fields")

    def fe_index(self, family, order):
        for index, fe in enumerate(self.fes):
            if fe["family"] == family and fe["order"] == order:
                return index
        self.fes.append({"family": family, "vector": family != "LAGRANGE", "order": order})
        return len(self.fes) - 1

    def field(self, name, context, kind):
        for field in self.fields:
            if field["label"] == name and field["kind"] == kind:
                return field
        fail(f"{context}: '{name}' is not a {kind} field of the element type.")

    # -- operands and nablas --

    def parse_operand(self, text, context, allow_dt):
        """'grad(dt(V))' -> (dof field, operator, number of dt())."""
        rest = "".join(text.split())
        operator, dt = "Identity", 0
        while "(" in rest:
            open_at = rest.index("(")
            if not rest.endswith(")"):
                fail(f"{context}: unbalanced parentheses in '{text}'.")
            name, rest = rest[:open_at], rest[open_at + 1:-1]
            if name == "dt":
                if not allow_dt:
                    fail(f"{context}: dt() is only allowed on the trial of a field kernel (dof_kernels: C, M), in '{text}'.")
                dt += 1
                if dt > self.time_order:
                    fail(f"{context}: '{text}' has {dt} dt(), more than the time_order {self.time_order} of the element type.")
            elif name in OPERATORS:
                if operator != "Identity":
                    fail(f"{context}: only one of grad, curl, div in '{text}'.")
                operator = OPERATORS[name]
            else:
                fail(f"{context}: unknown operator '{name}' in '{text}'.")
        return self.field(rest, context, "dof"), operator, dt

    def nabla(self, fe, operator):
        """Index of the derivative `operator` of the shape functions of FE `fe` (created once)."""
        vector = self.fes[fe]["vector"]
        output = {"Identity": V if vector else S, "Grad": T if vector else V, "Curl": V, "Div": S}[operator]
        for index, nabla in enumerate(self.nablas):
            if (nabla["fe"], nabla["op"]) == (fe, operator):
                return index
        self.nablas.append({"fe": fe, "op": operator, "output": output})
        return len(self.nablas) - 1

    def operand(self, field, operator, context):
        """Index of the operand `operator`(field) (created once), and its type."""
        fe = field["fe"]
        key = (fe, operator, field["components"][0] if field["single_component"] else None)
        for index, operand in enumerate(self.operands):
            if operand["key"] == key:
                return index, operand["output"]
        output, forms = self.expand_operand(field, operator, context)
        self.operands.append({"key": key, "fe": fe, "output": output, "forms": forms,
                              "text": field["label"] if operator == "Identity" else f"{operator.lower()}({field['label']})"})
        return len(self.operands) - 1, output

    def expand_operand(self, field, operator, context):
        """(type, {"planar": pieces, "axisymmetric": pieces}) of `operator`(field): the pieces to sum, each a derivative
        of the shape functions mapped by a constant, divided by r or not: (nabla, map, constant, over r). The map:
        Scale (constant x value), Axis (scalar -> vector), Dot (vector -> scalar), Matrix (vector -> vector).
        "planar" holds for the Cartesian components of a 2D or 3D element. "axisymmetric" is (r, axis, phi): z = +phi, a
        left-handed frame, hence the curls change sign; its terms over r come from the derivatives of e_r and e_phi
        with respect to phi. No entry: the operator is not defined there."""
        fe = self.fes[field["fe"]]
        nedelec = fe["family"] == "NEDELEC_ONE"
        two_d = self.dimension == 2
        component = field["components"][0] if field["single_component"] else None

        def piece(op, map_="Scale", constant=(1.0,), over_r=False):
            return (self.nabla(field["fe"], op), map_, tuple(constant), over_r)

        def both(pieces):
            return {"planar": pieces, "axisymmetric": pieces} if two_d else {"planar": pieces}

        if component is not None:
            if operator == "Identity":
                return V, both([piece("Identity", "Axis", [float(c == component) for c in range(3)])])
            if operator == "Curl" and two_d and component == 2:
                # curl(u e_z) = (du/dy, -du/dx, 0); curl(u e_phi) = (-du/dz, du/dr + u / r) in (r, z).
                curl = [0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                return V, {"planar": [piece("Grad", "Matrix", curl)],
                           "axisymmetric": [piece("Grad", "Matrix", [-c for c in curl]),
                                            piece("Identity", "Axis", [0.0, 1.0, 0.0], True)]}
        elif not fe["vector"]:
            if operator == "Identity":
                return S, both([piece("Identity")])
            if operator == "Grad":
                return V, both([piece("Grad")])
        elif operator == "Identity":
            return V, both([piece("Identity")])
        elif operator == "Curl" and (not two_d or nedelec):
            # 2D: the out-of-plane component of the curl; axisymmetric dV_r/dz - dV_z/dr, along phi.
            return V, {"planar": [piece("Curl")], **({"axisymmetric": [piece("Curl", constant=(-1.0,))]} if two_d else {})}
        elif operator == "Div" and not nedelec:
            return S, {"planar": [piece("Div")],
                       **({"axisymmetric": [piece("Div"), piece("Identity", "Dot", [1.0, 0.0, 0.0], True)]} if two_d else {})}
        elif operator == "Grad" and not nedelec:
            return T, {"planar": [piece("Grad")]}
        fail(f"{context}: {operator.lower()}({field['label']}) is not defined on a {self.dimension}D element "
             "(scalar: grad; component z of a 2D element: curl; NEDELEC_ONE: curl; Lagrange vector: grad, div, 3D curl).")

    # -- laws --

    def bind_laws(self, laws, law_index):
        """The laws of nonlinear_laws.json that apply to the element type - it has a coefficient they replace, their
        first input is one of its fields with kernels, their other inputs its fields or parameters -, compiled on its
        parameters: the variables v_k, x = |v_0|, the curve y(x, |v_1|, ...) and its slope, the secant s = y / x."""
        self.law_outputs = OrderedDict()
        self.replacements = {}  # parameter -> [{law, law_id, secant, tangent}]
        self.law_by_name = {}
        constants = {c["name"] for c in self.constants}
        for name, law in laws.items():
            if law["element_types"] is not None and self.name not in law["element_types"]:
                continue
            present = [(parameter, r) for parameter, r in law["replaces"].items() if parameter in self.parameters]
            fields = [i for i in law["inputs"] if self.input_field(i)[0] is not None]
            if not present or law["inputs"][0] not in fields or any(
                    i not in fields and i not in self.parameters and i not in constants for i in law["inputs"]):
                continue
            if len(fields) - 1 > MAX_LAW_INPUTS:
                fail(f"{self.context}, law '{name}': at most {MAX_LAW_INPUTS} fields besides the first.")
            context = f"{self.context}, law '{name}'"
            parameters = self.parameters
            used = set(parameters) | constants | set(fields)
            if used & {"law_v0", "law_v1", "law_v2", "law_x", "law_y", "law_dy", "law_s"}:
                fail(f"{context}: the names law_* are the law's own.")
            vector = "libMesh::RealVectorValue"
            args = [f"law_a{k}" for k in range(1, len(law["variables"]))]
            locals_ = [{"name": f"law_v{k}", "code": f"{vector}({translate_parameters(v, parameters, context)})"}
                       for k, v in enumerate(law["variables"])]
            locals_ += [{"name": a, "code": f"law_v{k + 1}.norm()"} for k, a in enumerate(args)]
            at = ", ".join(["law_x", *args])
            at0 = ", ".join(["0.0", *args])
            locals_ += [{"name": "law_x", "code": "law_v0.norm()"},
                        {"name": "law_y", "code": f"curve.value({at})"},
                        {"name": "law_dy", "code": f"curve.slope({at})"},
                        {"name": "law_s", "code": f"law_x > 0.0 ? law_y / law_x : curve.slope({at0})"}]
            outputs = []
            for parameter, replaced in present:
                entry = parameters[parameter]
                if entry["source"] == "Point":
                    fail(f"{context}: '{parameter}' is point data, which cannot be nonlinear.")
                if entry["type"] != replaced["type"]:
                    fail(f"{context}: '{parameter}' is a {entry['type'].lower()} in the element type, a "
                         f"{replaced['type'].lower()} in the law.")
                names = {}
                for role in ("secant", "tangent"):
                    if replaced[role] is None:
                        continue
                    output = {"name": f"{name}_{parameter}_{role}", "type": replaced["type"], "law": name,
                              "parameter": parameter, "index": len(outputs), "code": replaced[role]}
                    outputs.append(output)
                    self.law_outputs[output["name"]] = output
                    names[role] = output["name"]
                self.replacements.setdefault(parameter, []).append(
                    {"law": name, "law_id": law_index[name], "secant": names["secant"], "tangent": names.get("tangent")})
            # The expressions of the replaced coefficients follow the law, with the secant (nu_br = nu * b_r: the
            # magnet's load nu(|B - mu0 M|) mu0 M); no tangent of their own (the tangent of the law is exact for
            # nu(B - mu0 M), the residual of the coefficient and its expressions together).
            secants = {parameter: f"law_p_{parameter}" for parameter, _ in present}
            locals_ += [{"name": secants[p], "code": r["secant"]} for p, r in present]
            for parameter, entry in parameters.items():
                if entry["source"] != "Expression" or parameter in secants or not set(
                        re.findall(r"(?<![\w.])[A-Za-z_]\w*", entry["text"])) & set(secants):
                    continue
                where = [parameters[p]["domains"] for p, _ in present]
                for other in set(re.findall(r"(?<![\w.])[A-Za-z_]\w*", entry["text"])) & set(parameters) - set(secants):
                    if any(parameters[other]["domains"] & d != d for d in where):
                        fail(f"{context}: expression '{parameter}' follows the law, so '{other}' must exist in every "
                             "domain of the coefficients the law replaces.")
                text = re.sub(r"(?<![\w.])[A-Za-z_]\w*", lambda m, known=secants: known.get(m.group(0), m.group(0)), entry["text"])
                secants[parameter] = f"law_p_{parameter}"
                locals_.append({"name": secants[parameter], "code": translate_parameters(text, parameters, context)})
                output = {"name": f"{name}_{parameter}_secant", "type": entry["type"], "law": name,
                          "parameter": parameter, "index": len(outputs), "code": secants[parameter]}
                outputs.append(output)
                self.law_outputs[output["name"]] = output
                self.replacements.setdefault(parameter, []).append(
                    {"law": name, "law_id": law_index[name], "secant": output["name"], "tangent": None})
            bound = {"name": name, "input_name": fields[0], "curve_key": law["curve"], "locals": locals_,
                     "outputs": outputs, "extra_input_names": fields[1:], "extra_curves": []}
            self.laws.append(bound)
            self.law_by_name[name] = bound

    def law_operand(self, name, domains=None):
        """The trials of the input of law `name` in `domains` (those of the kernel, None: all) whose coefficient is a sign
        alone: B = curl(A); E = -dt(A) - grad(V); H = T - grad(PHI). Empty when a coefficient of the input uses a
        parameter a law replaces. The kernels with the replaced coefficient on these trials sum to the replaced
        coefficient times the input: each of them uses the tangent of the law in J."""
        input_name = self.law_by_name[name]["input_name"]
        kind, label = self.input_field(input_name)
        if label is None:
            return set()
        terms = self.definition[f"{kind}_kernels"][label]
        if domains:
            terms = [t for t in terms if not t.get("domain") or set(t["domain"]) & set(domains)]
        terms = [t for t in terms if isinstance(t.get("trial"), str)]  # a term without trial is a given value
        operand = set()
        for t in terms:
            coeff = "".join((t.get("coeff") or "").split()).lstrip("+-")
            if coeff in self.replacements:
                return set()
            if not coeff:
                field, operator, dt = self.parse_operand(t["trial"], f"{self.context}, {kind}_kernels '{label}'", True)
                operand.add((field["label"], operator, dt))
        return operand

    def input_field(self, name):
        """(kind, label) of the field with kernels a law reads as `name`: the field or its component (Jt: Jt_z), of the
        elements, else of the nodes; (None, None) without it."""
        for kind in ("element", "nodal"):
            for field in self.fields:
                if field["kind"] == kind and field["name"] == name and field["label"] in self.definition.get(f"{kind}_kernels", {}):
                    return kind, field["label"]
        return None, None

    def read_law_inputs(self):
        """The inputs of a law are fields evaluated at the quadrature points with their own kernels, not averaged nor
        projected: the input, then the extra inputs (values only)."""
        for law in self.laws:
            context = f"{self.context}, law '{law['name']}'"
            evaluations = []
            for name in [law["input_name"], *law["extra_input_names"]]:
                key = self.input_field(name)
                if key[0] is None:
                    fail(f"{context}: input '{name}' is not a nodal or element field with kernels.")
                field = self.field(key[1], context, key[0])
                evaluation = {"kind": "Quadrature", "field": field, "first_term": len(self.terms), "mass_kernel": -1}
                terms = self.field_terms[key]
                for position, term in enumerate(terms):
                    options = {k: v for k, v in term.items() if k != "test"}
                    self.read_term(options, "value", field, f"{context}, input '{name}' term {position}")
                evaluation["n_terms"] = len(terms)
                evaluations.append((field, len(self.evaluations)))
                self.evaluations.append(evaluation)
            (law["input"], law["evaluation"]), law["extra_inputs"] = evaluations[0], evaluations[1:]

    # -- coefficients, kernels, terms --

    def coefficient(self, text, context):
        """[sign] [scalar factor *] [parameter]: the factor ("scale") goes to the integration weights."""
        text = "".join((text or "").split())
        sign = 1.0
        if text[:1] in ("+", "-"):
            sign = -1.0 if text[0] == "-" else 1.0
            text = text[1:]
        names = text.split("*") if text else []
        for name in names:
            if name not in self.parameters:
                fail(f"{context}: '{name}' is not a parameter or expression of the element type.")
            if self.parameters[name]["source"] == "Point":
                fail(f"{context}: '{name}' is point data; it can only be the nodal_loads of a dof field.")
        if len(names) > 2:
            fail(f"{context}: '{text}' is more than a scalar factor and a coefficient: write an expression.")
        scale = None
        if len(names) == 2 or names == [self.measure]:
            scale = names.pop(0)
            if self.parameters[scale]["type"] != S:
                fail(f"{context}: the factor '{scale}' is not a scalar.")
            if scale in self.replacements:
                fail(f"{context}: the factor '{scale}' is replaced by a law: it must be the coefficient.")
        if not names:
            return {"kind": "One", "name": None, "type": S, "sign": sign, "scale": scale}
        return {"kind": "Parameter", "name": names[0], "type": self.parameters[names[0]]["type"], "sign": sign, "scale": scale}

    def kernel(self, trial, coefficient, test, output):
        key = (trial, test, coefficient["kind"], coefficient["name"], coefficient["sign"], coefficient["scale"])
        for index, kernel in enumerate(self.kernels):
            if kernel["key"] == key:
                return index
        self.kernels.append({"key": key, "trial": trial, "test": test, "coefficient": coefficient, "output": output})
        return len(self.kernels) - 1

    def read_dof_kernels(self, groups):
        check_keys(groups, set(DOF_TARGETS), f"{self.context}, dof_kernels")
        for target, dt in DOF_TARGETS.items():
            if target in groups and dt > self.time_order:
                fail(f"{self.context}, dof_kernels '{target}': more time derivatives than the time_order {self.time_order}.")
        # The terms of the laws, derived from the kernels whose coefficient a law replaces: Jacobian blocks
        # (the tangent when the trial is the law's own input, the secant otherwise), residual blocks (secant) and
        # residual vectors (- the secant of an F kernel).
        derived = {"Tangent": [], "Residual": [], "RateResidual": [], "ResidualRhs": []}
        for target, terms in groups.items():
            context = f"{self.context}, dof_kernels '{target}'"
            if not isinstance(terms, list) or not terms:
                fail(f"{context} must be a non-empty array of kernels.")
            if any(not isinstance(t, dict) for t in terms):
                fail(f"{context}: each kernel is an object.")
            # A group is one evaluation per shape: blocks (with trial), vectors (without).
            for with_trial in (True, False):
                selected = [(i, t) for i, t in enumerate(terms) if ("trial" in t) == with_trial]
                if not selected:
                    continue
                evaluation = {"kind": "Block" if with_trial else "Rhs", "field": None, "first_term": len(self.terms),
                              "n_terms": len(selected), "mass_kernel": -1}
                for position, term in selected:
                    parsed = self.read_term(term, target, None, f"{context}, kernel {position}")
                    for r in parsed["replacements"]:
                        if with_trial:
                            operand = self.law_operand(r["law"], term.get("domain"))
                            trial = parsed["trial_key"]
                            # The time derivative of the law's own state input (T with H = T - grad(PHI), in C): the
                            # rate of the law's output q(u) = S(u) u, by the time scheme on q (as on the DOFs), not
                            # S(u) times the rate (Stage::RateResidual).
                            rate = trial[2] > 0 and (*trial[:2], 0) in operand and not any(o[2] for o in operand)
                            own = trial in operand or rate
                            derived["Tangent"].append((parsed, r["tangent"] if own and r["tangent"] else r["secant"],
                                                       parsed["sign"], r["law_id"]))
                            derived["RateResidual" if rate else "Residual"].append(
                                (parsed, r["secant"], parsed["sign"], r["law_id"]))
                        else:
                            derived["ResidualRhs"].append((parsed, r["secant"], -parsed["sign"], r["law_id"]))
                self.evaluations.append(evaluation)
        for key, kind, stage in (("Tangent", "Block", "Tangent"), ("Residual", "Block", "Residual"),
                                 ("RateResidual", "Block", "RateResidual"), ("ResidualRhs", "Rhs", "Residual")):
            if not derived[key]:
                continue
            evaluation = {"kind": kind, "field": None, "first_term": len(self.terms), "n_terms": len(derived[key]),
                          "mass_kernel": -1}
            for parsed, output, sign, law_id in derived[key]:
                self.law_variant(parsed, output, sign, stage, law_id)
            self.evaluations.append(evaluation)

    def read_field_kernels(self, kind, evaluation_kind, groups):
        check_keys(groups, set(groups), f"{self.context}, {kind}_kernels")
        for name, terms in groups.items():
            context = f"{self.context}, {kind}_kernels '{name}'"
            field = self.field(name, context, kind)
            if not isinstance(terms, list) or not terms or any(not isinstance(t, dict) for t in terms):
                fail(f"{context} must be a non-empty array of kernels.")
            self.field_terms[(kind, name)] = terms
            evaluation = {"kind": evaluation_kind, "field": field, "first_term": len(self.terms), "mass_kernel": -1}
            if evaluation_kind == "L2Projection":
                identity, _ = self.operand(field, "Identity", context)
                evaluation["mass_kernel"] = self.kernel(identity, self.coefficient(self.measure, context), identity, None)
            # A kernel whose coefficient a law replaces has a variant with the law's secant, used where the law is.
            for position, term in enumerate(terms):
                parsed = self.read_term(term, kind, field, f"{context}, kernel {position}")
                for r in parsed["replacements"]:
                    self.law_variant(parsed, r["secant"], parsed["sign"], "Linear", r["law_id"])
            evaluation["n_terms"] = len(self.terms) - evaluation["first_term"]
            self.evaluations.append(evaluation)
        for field in self.fields:
            if field["kind"] == kind and (kind, field["label"]) not in self.field_terms:
                fail(f"{self.context}: {kind} field '{field['name']}' has no {kind}_kernels.")

    def read_term(self, options, target, field, context):
        """A kernel placed in `target`: a dof_kernels key, "nodal", "element", or "value" (a law input).

        Appends its term and returns what its law variants need (law_variant)."""
        if "nonlinear" in options:
            fail(f"{context}: 'nonlinear' was removed: the laws of nonlinear_laws.json say which parameters they replace.")
        check_keys(options, {"trial", "coeff", "test", "domain"}, context)
        trial_text = read_string(options, "trial", context, required=False)
        test_text = read_string(options, "test", context, required=False)
        coefficient = self.coefficient(read_string(options, "coeff", context, required=False), context)
        ctype = coefficient["type"]

        trial = test = trial_key = None
        trial_field = test_field = None
        trial_dt = 0
        domains = read_domain_mask(options, self.domains, context) & (field["domains"] if field else self.all_domains)
        if trial_text is not None:
            trial_field, operator, trial_dt = self.parse_operand(trial_text, f"{context} trial", target not in DOF_TARGETS)
            trial_dt += DOF_TARGETS.get(target, 0)
            trial_key = (trial_field["label"], operator, trial_dt)
            trial, trial_type = self.operand(trial_field, operator, f"{context} trial")
            domains &= trial_field["domains"]

        output = None
        stage = "Linear"
        if target in DOF_TARGETS:
            if test_text is None:
                fail(f"{context}: a dof kernel has a test.")
            test_field, operator, _ = self.parse_operand(test_text, f"{context} test", False)
            test, test_type = self.operand(test_field, operator, f"{context} test")
            domains &= test_field["domains"]
            if trial is not None and (test_type, ctype, trial_type) not in BLOCK_PRODUCTS:
                fail(f"{context}: no product {test_type} test, {ctype} coefficient, {trial_type} trial.")
            if trial is None and (test_type, ctype) not in SOURCE_PRODUCTS:
                fail(f"{context}: no product {test_type} test, {ctype} coefficient.")
            if target != "F" and trial is None:
                fail(f"{context}: {target} kernels have a trial.")
            if target == "F" and trial is not None:
                fail(f"{context}: F kernels have no trial.")
        else:
            output = VALUE_PRODUCTS.get((ctype, trial_type)) if trial is not None else ctype
            if output is None:
                fail(f"{context}: no product {ctype} coefficient, {trial_type} trial.")
            if output != field["value"]:
                fail(f"{context}: the kernel gives a {output.lower()}, field '{field['name']}' is a {field['value'].lower()}.")
            if target == "nodal":
                test, test_type = self.operand(field, "Identity", context)
                # Weighted least squares: the measure is that of the mass matrix.
                if coefficient["scale"]:
                    fail(f"{context}: the parser weights the nodal fields itself: no factor '{coefficient['scale']}'.")
                coefficient["scale"] = self.measure
                if test_text is not None:
                    basis = self.field(test_text, f"{context} test", "nodal")
                    if basis["fe"] != field["fe"] or basis["components"] != field["components"]:
                        fail(f"{context}: the test '{test_text}' must have the finite elements of '{field['name']}'.")
                if trial is not None and (test_type, ctype, trial_type) not in BLOCK_PRODUCTS:
                    fail(f"{context}: no product {test_type} field, {ctype} coefficient, {trial_type} trial.")
                if trial is None and (test_type, ctype) not in SOURCE_PRODUCTS:
                    fail(f"{context}: no product {test_type} field, {ctype} coefficient.")
                output = None
            elif test_text is not None:
                fail(f"{context}: an element field kernel has no test.")
            if target != "nodal" and coefficient["scale"]:
                fail(f"{context}: a factor ('{coefficient['scale']}') is for the kernels with a test: write an expression.")

        if domains == 0:
            fail(f"{context}: the kernel applies in no domain (check the domains of its fields).")
        self.check_coefficient_domains(coefficient, domains, context)

        replacements = self.replacements.get(coefficient["name"], []) if coefficient["kind"] == "Parameter" else []
        if replacements and target == "value":
            fail(f"{context}: the input of a law cannot use '{coefficient['name']}', which a law replaces.")
        term = {
            "kernel": self.kernel(trial, coefficient, test, output),
            "trial_field": trial_field["index"] if trial_field else -1,
            "test_field": test_field["index"] if test_field else -1,
            "trial_dt": trial_dt, "stage": stage, "domains": domains,
            "law": -1, "replaced_by": sum(1 << r["law_id"] for r in replacements),
        }
        self.terms.append(term)
        return {"trial": trial, "test": test, "output": output, "sign": coefficient["sign"], "scale": coefficient["scale"], "term": term,
                "replacements": replacements, "trial_key": trial_key}

    def law_variant(self, parsed, output_name, sign, stage, law_id):
        """The term `parsed` with the law output `output_name` as coefficient, used where law `law_id` is."""
        output = self.law_outputs[output_name]
        coefficient = {"kind": "LawOutput", "name": output_name, "type": output["type"], "sign": sign, "scale": parsed["scale"]}
        self.terms.append(dict(parsed["term"], kernel=self.kernel(parsed["trial"], coefficient, parsed["test"], parsed["output"]),
                               stage=stage, law=law_id, replaced_by=0))

    def check_coefficient_domains(self, coefficient, domains, context):
        for name in filter(None, (coefficient["name"], coefficient["scale"])):
            missing = domains & ~self.parameters[name]["domains"]
            if missing:
                fail(f"{context}: '{name}' is not defined in {domain_names(missing, self.domains)}, where the kernel applies.")


def resolve_inheritance(definitions):
    """An element type with "inherits" starts from its parent: each of its sections replaces the parent's key by key."""
    resolved = OrderedDict()

    def resolve(name, chain):
        if name in resolved:
            return resolved[name]
        if name in chain:
            fail(f"element type '{name}': circular inherits.")
        definition = definitions.get(name)
        if not isinstance(definition, dict):
            fail(f"element type '{chain[-1]}' inherits from '{name}', which is not an element type.")
        parent_name = definition.get("inherits")
        if parent_name is None:
            result = OrderedDict(definition)
        else:
            if not isinstance(parent_name, str):
                fail(f"element type '{name}': inherits is the name of an element type.")
            result = OrderedDict((k, OrderedDict(v) if isinstance(v, dict) else v)
                                 for k, v in resolve(parent_name, chain + [name]).items())
            for key, value in definition.items():
                if key == "inherits":
                    continue
                if isinstance(value, dict) and isinstance(result.get(key), dict):
                    result[key].update(value)
                else:
                    result[key] = value
        result.pop("inherits", None)
        resolved[name] = result
        return result

    for name in definitions:
        resolve(name, [])
    return OrderedDict((name, resolved[name]) for name in definitions)


def read_registries(resource_dir):
    domains = load(f"{resource_dir}/domains.json").get("domains")
    if not isinstance(domains, list):
        fail("domains.json must contain a 'domains' array.")
    domains = unique(domains, "domains.json")
    if len(domains) > MAX_DOMAINS:
        fail(f"domains.json: at most {MAX_DOMAINS} domains.")

    fields = load(f"{resource_dir}/fields.json")
    for name, kind in fields.items():
        if kind not in ("scalar", "vector"):
            fail(f"fields.json: field '{name}' must be \"scalar\" or \"vector\".")

    root = load(f"{resource_dir}/element_types.json")
    definitions = root.get("element_types")
    if not isinstance(definitions, dict) or not definitions:
        fail("element_types.json must contain an 'element_types' object.")

    laws = read_laws(resource_dir)
    law_index = {name: i for i, name in enumerate(laws)}
    types = OrderedDict((name, ElementType(name, definition, domains, fields, laws, law_index))
                        for name, definition in resolve_inheritance(definitions).items())

    # A parameter name has one type and one source in every element type.
    by_name = OrderedDict()
    for type_name, element_type in types.items():
        for entry in element_type.entries:
            shared = {key: entry.get(key) for key in ("name", "type", "source", "array")}
            known = by_name.setdefault(entry["name"], shared)
            if known != shared:
                fail(f"element type '{type_name}': '{entry['name']}' is declared differently in another element type.")
    parameters = [p for p in by_name.values() if p["source"] != "Expression"]
    parameters += [p for p in by_name.values() if p["source"] == "Expression"]
    parameter_index = {p["name"]: i for i, p in enumerate(parameters)}

    material_properties = [p for p in parameters if p["source"] == "Material"]
    real_constants = [p for p in parameters if p["source"] == "Constant"]
    for index, entry in enumerate(material_properties):
        entry["property"] = index
    for index, entry in enumerate(real_constants):
        entry["property"] = index
    for element_type in types.values():
        mask_of = {entry["name"]: entry["domains"] for entry in element_type.entries}
        element_type.masks = [mask_of.get(p["name"], 0) for p in parameters]
        point = {entry["name"] for entry in element_type.entries if entry.get("point")}
        element_type.points = [p["name"] in point for p in parameters]

    # Curves: one per law that has one, given with the law in the "nonlinear_laws" section of the model data.
    all_curves = [c for law in laws.values() for c in ([law["curve"]] if law["curve"] else []) +
                  [c for _, c in law["extra_curves"]]]
    curves = OrderedDict((c, {"index": i}) for i, c in enumerate(all_curves))
    # Law outputs: global names, one meaning each.
    law_outputs = OrderedDict()
    for type_name, element_type in types.items():
        for law in element_type.laws:
            for output in law["outputs"]:
                shared = {"law": law["name"], "type": output["type"], "parameter": output["parameter"]}
                if law_outputs.setdefault(output["name"], shared) != shared:
                    fail(f"element type '{type_name}', law '{law['name']}': output '{output['name']}' belongs to another "
                         "law or has another type in another element type.")
    output_index = {name: i for i, name in enumerate(law_outputs)}

    # libMesh variables: every label the element types use, in the order of fields.json.
    variables = OrderedDict()
    nodal_loads = OrderedDict()
    for field_name, kind in fields.items():
        labels = [(field_name, field_name, 0, "Scalar")] if kind == "scalar" else \
            [(field_name, field_name, 0, "Vector")] + [(f"{field_name}_{c}", field_name, i, "Component") for i, c in enumerate(COMPONENTS)]
        for label, api_label, component, variable_kind in labels:
            variables.setdefault(label, {"label": label, "api": api_label, "field": field_name, "component": component,
                                         "kind": variable_kind})
    for type_name, element_type in types.items():
        for field in element_type.fields:
            if field["nodal_load"]:
                label = field["variable"]
                if nodal_loads.setdefault(label, field["nodal_load"]) != field["nodal_load"]:
                    fail(f"element type '{type_name}': '{label}' is loaded by another array in another element type.")

    names = [p["name"] for p in parameters] + list(law_outputs) + list(laws)
    unique(names, "parameter, law output and law names")
    for name in list(fields) + list(domains) + list(types) + list(variables):
        check_enumerator(name, f"registry name '{name}'")

    return {
        "domains": domains,
        "fields": fields,
        "types": types,
        "parameters": parameters,
        "parameter_index": parameter_index,
        "material_properties": material_properties,
        "real_constants": real_constants,
        "laws": laws,
        "law_index": law_index,
        "law_outputs": law_outputs,
        "output_index": output_index,
        "curves": curves,
        "variables": variables,
        "nodal_loads": nodal_loads,
    }
