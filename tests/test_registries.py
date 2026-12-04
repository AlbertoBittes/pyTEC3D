"""The parser of the element library (solver/tools): the library itself, and the messages about mistakes in it."""

import json
import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(ROOT, "solver", "tools")
DATA = os.path.join(ROOT, "element_library", "pytec3d_element_library", "data")


@pytest.fixture
def parsing(monkeypatch):
    monkeypatch.syspath_prepend(TOOLS)
    import registry_parsing

    return registry_parsing


def generate(resources, output):
    return subprocess.run([sys.executable, os.path.join(TOOLS, "generate_registries.py"), "--resources", str(resources),
                           "--output", str(output)], capture_output=True, text=True)


def test_declarations(parsing):
    fields = {"Js": "vector", "AMPS": "scalar"}
    assert parsing.read_declaration("mat.mur[][]", fields, "c")["type"] == parsing.T
    assert parsing.read_declaration("rc.area", fields, "c") == {"name": "area", "type": parsing.S, "source": "Constant"}
    assert parsing.read_declaration("me.Js", fields, "c")["source"] == "Cell"
    assert parsing.read_declaration("mn.AMPS", fields, "c")["source"] == "Point"
    for wrong, message in (("mur", "must start with"), ("xx.mur", "unknown source"), ("me.Nothing", "not a field"),
                           ("mat.law", "selects the nonlinear laws")):
        with pytest.raises(SystemExit, match=message):
            parsing.read_declaration(wrong, fields, "c")


def test_parameters_in_expressions(parsing):
    known = {"sigma": {"type": parsing.S, "source": "Material"}, "mu": {"type": parsing.T, "source": "Material"}}
    text = parsing.translate_parameters("sigma * mu.det() + 1e-7", known, "w")
    assert text == "source.get_scalar(ParameterId::sigma) * source.get_tensor(ParameterId::mu).det() + 1e-7"
    assert parsing.translate_parameters("2 * pi * r", known, "w", point=True) == "2 * pi * source.r()"


def test_inheritance(parsing):
    resolved = parsing.resolve_inheritance({"a": {"x": {"p": 1, "q": 2}, "y": 3},
                                            "b": {"inherits": "a", "x": {"q": 5}}})
    assert resolved["b"] == {"x": {"p": 1, "q": 5}, "y": 3} and resolved["a"]["x"] == {"p": 1, "q": 2}
    with pytest.raises(SystemExit, match="circular"):
        parsing.resolve_inheritance({"a": {"inherits": "b"}, "b": {"inherits": "a"}})
    with pytest.raises(SystemExit, match="not an element type"):
        parsing.resolve_inheritance({"a": {"inherits": "none"}})


def test_the_library_is_valid(tmp_path):
    done = generate(DATA, tmp_path)
    assert done.returncode == 0, done.stderr
    assert {f for f in os.listdir(tmp_path)} == {"registries.h", "registries.cpp", "formulations.h"}
    first = (tmp_path / "formulations.h").read_text()
    assert generate(DATA, tmp_path).returncode == 0 and (tmp_path / "formulations.h").read_text() == first


def first_kernel(library):
    return library["element_types"]["AVA3D_nodal"]["kernels"]["K"][0] if "kernels" in library["element_types"][
        "AVA3D_nodal"] else next(v["K"][0] for v in library["element_types"]["AVA3D_nodal"].values()
                                 if isinstance(v, dict) and "K" in v)


@pytest.mark.parametrize("key, value, message", [
    ("trial", "curl(NOTHING)", "NOTHING"), ("coeff", "nothing", "nothing"), ("domain", ["NOWHERE"], "NOWHERE"),
    ("colour", "red", "colour"),
])
def test_mistakes_are_named(tmp_path, key, value, message):
    resources = tmp_path / "data"
    shutil.copytree(DATA, resources)
    path = resources / "element_types.json"
    library = json.loads(path.read_text())
    first_kernel(library)[key] = value
    path.write_text(json.dumps(library))
    done = generate(resources, tmp_path / "out")
    assert done.returncode != 0 and message in done.stderr and "AVA3D_nodal" in done.stderr, done.stderr
