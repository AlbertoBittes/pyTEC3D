"""The names and limits of the JSON registries, and the checks shared by their parsing (see generate_registries.py)."""
import json
import keyword
import re
import sys
from collections import OrderedDict

IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# Names an expression can use without a namespace.
STD_FUNCTIONS = ("abs", "sqrt", "cbrt", "pow", "exp", "log", "sin", "cos", "tan", "atan2", "hypot", "min", "max")
LIBMESH_NAMES = ("Real", "RealVectorValue", "RealTensorValue", "pi", "outer_product")
MAX_LAW_INPUTS = 2  # extra inputs of a law (LawSpec::inputs)
MAX_LAW_CURVES = 2  # extra curves of a law (LawInfo::curves)
MAX_CURVE_ARGS = 2  # arguments of a curve after x (CurveSource::args): y(x, p, q)
CURVE_ARGS = {}  # (law, x, y) -> the names of its arguments ("args" of the curve in nonlinear_laws.json)
RESERVED_NAMES = {"axisymmetric", "source", "input", "curve", "I", "std", "libMesh", *STD_FUNCTIONS, *LIBMESH_NAMES}
CPP_KEYWORDS = {
    "alignas", "alignof", "and", "asm", "auto", "bool", "break", "case", "catch", "char", "class", "const",
    "constexpr", "continue", "default", "delete", "do", "double", "else", "enum", "explicit", "export",
    "extern", "false", "float", "for", "friend", "goto", "if", "inline", "int", "long", "mutable", "namespace",
    "new", "noexcept", "not", "nullptr", "operator", "or", "private", "protected", "public", "register",
    "return", "short", "signed", "sizeof", "static", "struct", "switch", "template", "this", "throw", "true",
    "try", "typedef", "typename", "union", "unsigned", "using", "virtual", "void", "volatile", "while", "xor",
    "COUNT",
}
S, V, T = "Scalar", "Vector", "Tensor"
TYPE_BY_SUFFIX = {"": S, "[]": V, "[][]": T}
CPP_TYPE = {S: "Real", V: "RealVectorValue", T: "RealTensorValue"}
MAX_DOMAINS = 64  # A set of domains is a 64-bit mask.
COMPONENTS = ("x", "y", "z")
FIELD_KINDS = {"dof": "Dof", "nodal": "Nodal", "element": "Element"}
OPERATORS = {"grad": "Grad", "curl": "Curl", "div": "Div"}
# Where a dof kernel goes: the matrices, with the time derivatives of their trial, and the right-hand side.
DOF_TARGETS = {"K": 0, "C": 1, "M": 2, "F": 0}
# The model data rows a law is selected by: materials, real constants, element types (TYPE).
LAW_SOURCES = {"mat": "Material", "rc": "Constant", "me": "Cell"}
MAX_LAWS = 32  # A set of laws is a 32-bit mask.
DOF_FAMILIES = ("LAGRANGE", "LAGRANGE_VEC", "NEDELEC_ONE")
# Families with the same shape functions share one FE: the key is the FE family used.
FE_OF_FAMILY = {"LAGRANGE": "LAGRANGE", "L2_LAGRANGE": "LAGRANGE",
                "LAGRANGE_VEC": "LAGRANGE_VEC", "L2_LAGRANGE_VEC": "LAGRANGE_VEC", "NEDELEC_ONE": "NEDELEC_ONE"}

# Products of the kernels: (test, coefficient, trial) -> Real for a block; (test, coefficient) -> Real for a
# source; (coefficient, trial) -> value for a term without test.
BLOCK_PRODUCTS = {(S, S, S), (V, S, V), (V, T, V), (S, V, V), (V, V, S), (T, S, T)}
SOURCE_PRODUCTS = {(S, S), (V, V), (T, T)}
VALUE_PRODUCTS = {(S, S): S, (S, V): V, (S, T): T, (T, V): V, (V, S): V}


def fail(message):
    sys.exit(f"generate_registries.py: {message}")


def load(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle, object_pairs_hook=OrderedDict)


def check_keys(options, allowed, context):
    if not isinstance(options, dict):
        fail(f"{context} must be an object.")
    for key in options:
        if key not in allowed:
            fail(f"{context}: unknown key '{key}' (allowed: {', '.join(sorted(allowed))}).")


def check_enumerator(name, context):
    if not IDENTIFIER.match(name) or keyword.iskeyword(name) or name in CPP_KEYWORDS:
        fail(f"{context}: '{name}' cannot be used as a C++ enumerator.")


def unique(names, context):
    seen = set()
    for name in names:
        if name in seen:
            fail(f"{context}: duplicate entry '{name}'.")
        seen.add(name)
    return list(names)


def split_key(text, context):
    """'nu[][]' -> ('nu', '[][]')."""
    text = "".join(text.split())
    match = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)(\[\]\[\]|\[\])?$", text)
    if not match:
        fail(f"{context}: invalid name '{text}'.")
    return match.group(1), match.group(2) or ""


def read_string(options, key, context, required=True):
    if key not in options:
        if required:
            fail(f"{context} needs '{key}'.")
        return None
    if not isinstance(options[key], str):
        fail(f"{context}: '{key}' must be a string.")
    return options[key]


def read_domain_mask(options, domains, context):
    """Bit mask of the "domain" list of an entry; all the domains when there is none."""
    if "domain" not in options:
        return (1 << len(domains)) - 1
    names = options["domain"]
    if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
        fail(f"{context}: 'domain' must be a non-empty array of domain names.")
    mask = 0
    for name in names:
        if name not in domains:
            fail(f"{context}: unknown domain '{name}' (see domains.json).")
        mask |= 1 << domains.index(name)
    return mask


def domain_names(mask, domains):
    return ", ".join(name for index, name in enumerate(domains) if mask >> index & 1)
