"""The user manual's formulations page (user_manual/element_library.rst), generated from the Python formulations
(pytec3d.formulations) by docs/conf.py at each build: their fields, material properties, loads, fluxes, outputs and
laws, always those of the code."""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _names(items) -> str:
    return ", ".join(f"``{n}``" for n in items) or "-"


def write() -> None:
    from pytec3d.domains import Domain
    from pytec3d.formulations import LAWS, Formulation

    out = ["Formulations", "============", "",
           "The formulations of pyTEC3D (pytec3d.formulations), written in Python with the weak form builder",
           "(pytec3d.weakform: ``src/pytec3d/formulations/_av.py``, ``_tphi.py``, ``_reduced_phi.py``). This page is",
           "generated from them at each build of the documentation. A system takes one:",
           "``LinearSystem(AV(dim=3), order=1)``.", "",
           "Domains (a material's ``domain``, pytec3d.domains.Domain): " + _names(Domain) + ".", ""]
    for formulation in Formulation.shipped():
        e = formulation.element_type
        title = f"{formulation}"
        out += [title, "-" * len(title), "", e.description + ".", ""]
        out += [".. list-table::", "   :widths: 25 75", ""]
        rows = [("Geometry", f"{e.geometry}" + (", axisymmetric" if e.axisymmetric else "")),
                ("Domains", _names(d for d in Domain if d in e.supported_domains)),
                ("Fields (DOFs)", "; ".join(f"``{f.name}`` ({'one per material' if f.fec == 'scalar' else f.fec})"
                                           for f in e.dof_fields.values())),
                ("Material properties", "; ".join(
                    f"``{p.name}`` ({', '.join(d for d in Domain if d in p.domains & e.supported_domains)})"
                    for p in e.parameters.values() if p.source == "material") or "-"),
                ("Element loads", _names(p.name for p in e.parameters.values() if p.source != "material")),
                ("Point loads", "; ".join(f"``{p.name}``: {p.description}" for p in e.point_loads.values()) or "-"),
                ("Boundary fluxes", "; ".join(f"``{f.name}``: {f.description}" for f in e.boundary_fluxes.values())
                 or "-"),
                ("Output fields", _names(e.output_fields)),
                ("Nonlinear laws", _names(law.name for law in e.laws)),
                ("Time order", str(e.time_order))]
        for key, value in rows:
            out += [f"   * - {key}", f"     - {value}"]
        out.append("")
    out += ["Nonlinear laws", "--------------", "",
            "pytec3d.formulations.laws; given per material (``MagneticMaterial(mu_r=..., bh=BHCurve(h, b))``, or the",
            "model data's ``nonlinear_laws``: ``{\"type\": <law>, <its curves>}``). Each formulation lists the laws it",
            "accepts.", ""]
    for name, law in LAWS.items():
        curves = [c for cv in law.all_curves.values() for c in (cv.x, *cv.args, cv.y)]
        users = [str(f) for f in Formulation.shipped() if law in f.laws]
        out.append(f"* ``{name}``: {law.description}; input ``{law.input}``"
                   + (f" (and {_names(law.inputs)})" if law.inputs else "")
                   + f", replaces {_names(law.coefficients)}, curve data {_names(curves)}; "
                   + f"formulations {_names(users)}")
    out.append("")
    (HERE / "user_manual" / "element_library.rst").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parent / "src"))
    write()
