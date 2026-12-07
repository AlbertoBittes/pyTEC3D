"""The user manual's element library page (user_manual/element_library.rst), generated from the JSON element library
(src/pytec3d/element_library) by docs/conf.py at each build: the formulations, their fields, material properties,
loads, fluxes, outputs and laws, always those of the code."""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _names(items) -> str:
    return ", ".join(f"``{n}``" for n in items) or "-"


def write() -> None:
    from pytec3d import _library

    types = _library.Library.element_types()
    import json
    laws = json.loads((Path(_library.__file__).parent / "element_library" / "nonlinear_laws.json").read_text())
    laws = laws.get("nonlinear_laws", laws)
    out = ["Element library", "===============", "",
           "The formulations (element types) of pyTEC3D, from its JSON element library (``src/pytec3d/element_library``:",
           "domains, fields, element types, nonlinear laws). This page is generated from it at each build of the",
           "documentation. A formulation is chosen by its name (pytec3d.formulations):",
           "``LinearSystem(AV(dim=3), order=1)``, or by its element type: ``LinearSystem(\"Elem8\", order=1)``.", "",
           "Domains (a material's ``domain``): " + _names(_library.Library.domains()
                                                          if hasattr(_library.Library, "domains") else ()) + ".", ""]
    for name in sorted(types, key=lambda n: int(n[4:]) if n[4:].isdigit() else 999):
        e = types[name]
        title = f"{name}"
        out += [title, "-" * len(title), "", e.description + ".", ""]
        out += [".. list-table::", "   :widths: 25 75", ""]
        from pytec3d.errors import LibraryError
        from pytec3d.formulations import Formulation
        try:
            named = f"``{Formulation.of(e)}``"
        except LibraryError:
            named = "-"
        rows = [("Formulation", named),
                ("Geometry", f"{e.geometry}" + (", axisymmetric" if e.axisymmetric else "")),
                ("Domains", _names(sorted(e.supported_domains))),
                ("Fields (DOFs)", "; ".join(f"``{f.name}`` ({'one per material' if f.fec == 'scalar' else f.fec})"
                                           for f in e.dof_fields.values())),
                ("Material properties", "; ".join(
                    f"``{p.name}`` ({', '.join(sorted(p.domains))})" for p in e.parameters.values()
                    if p.source == "material") or "-"),
                ("Element loads", _names(p.name for p in e.parameters.values() if p.source != "material")),
                ("Point loads", "; ".join(f"``{p.name}``: {p.description}" for p in e.point_loads.values()) or "-"),
                ("Boundary fluxes", "; ".join(f"``{f.name}``: {f.description}" for f in e.boundary_fluxes.values())
                 or "-"),
                ("Output fields", _names(e.output_fields)),
                ("Time order", str(e.time_order))]
        for key, value in rows:
            out += [f"   * - {key}", f"     - {value}"]
        out.append("")
    if laws:
        out += ["Nonlinear laws", "--------------", "",
                "Given per material in the model data (``nonlinear_laws``: ``{\"type\": <law>, <its curves>}``):", ""]
        for name, law in laws.items():
            curves = [law["curve"]["x"], law["curve"]["y"]] + [c for v in law.get("curves", {}).values()
                                                               for c in (v["x"], v["y"])]
            where = law.get("element_types")
            out.append(f"* ``{name}``: input ``{law['input']}``, curve data {_names(curves)}"
                       + (f" ({_names(where)})" if where else ""))
        out.append("")
    (HERE / "user_manual" / "element_library.rst").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parent / "src"))
    write()
