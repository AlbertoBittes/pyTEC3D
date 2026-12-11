"""The user manual's formulations page (user_manual/element_library.rst), generated from the Python formulations
(pytec3d.AV, AStar, TPhi, ReducedPhi) by docs/conf.py at each build: their fields, domains, material properties, loads,
fluxes and outputs, always those of the code. Without PyMFEM (a documentation builder without it) the page is kept."""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _names(items) -> str:
    return ", ".join(f"``{n}``" for n in items) or "-"


def _reads(formulation, name: str, seen: set) -> set:
    """The names a coefficient reads (the string constants of its code), through the coefficients it reads."""
    if name in seen or name not in formulation.coefficients:
        return set()
    seen.add(name)
    out = set()
    for const in formulation.coefficients[name].__code__.co_consts:
        if not isinstance(const, str) or not const.isidentifier():   # (einsum subscripts)
            continue
        if const == name or const not in formulation.coefficients:   # (a property; "rho": the coefficient reads it)
            out.add(const)
        else:
            out |= _reads(formulation, const, seen)
    return out


def _properties(formulation) -> dict[str, list[str]]:
    """The material properties read on each domain: those of the coefficients of the integrators and outputs there."""
    internal = set(formulation.constants) | {"x", "lz", "T"}
    by_domain: dict[str, set] = {}
    uses = [(i.coefficient, i.domains) for i in formulation.integrators]
    uses += [(t.coefficient, [d] if d is not None else None) for terms in formulation.outputs.values()
             for d, ts in terms.items() for t in ts if isinstance(t.coefficient, str)]
    uses += [(c, dof.domains) for dof in formulation.dof_fields.values() for c in (dof.density or ())]
    for name, domains in uses:
        if name is None:
            continue
        for d in domains or formulation.domains:
            by_domain.setdefault(d.name, set()).update(_reads(formulation, name, set()) - internal)
    coil = [d for d in formulation.domains if d.name == "STRANDED_COIL"]
    if coil and formulation.geometry == 2:
        by_domain.setdefault("STRANDED_COIL", set()).add("T")   # (the 2D coil direction: a property)
    props: dict[str, list[str]] = {}
    for d in formulation.domains:
        for p in sorted(by_domain.get(d.name, ())):
            props.setdefault(p, []).append(d.name)
    return props


def write() -> None:
    try:
        from pytec3d import AV, AStar, ReducedPhi, TPhi
    except ImportError:   # (no PyMFEM: the page as it is)
        return
    shipped = [("AV(dim=3)", AV(dim=3)), ("AV(dim=3, time_integrated=True)", AV(dim=3, time_integrated=True)),
               ("AStar()", AStar()), ("AV(dim=2)", AV(dim=2)),
               ("AV(dim=2, axisymmetric=True)", AV(dim=2, axisymmetric=True)),
               ("TPhi(dim=3)", TPhi(dim=3)), ("TPhi(dim=2)", TPhi(dim=2)),
               ("TPhi(dim=2, axisymmetric=True)", TPhi(dim=2, axisymmetric=True)), ("ReducedPhi()", ReducedPhi())]
    out = ["Formulations", "============", "",
           "The formulations of pyTEC3D (``src/pytec3d/formulation.py``): data - their fields, MFEM integrators,",
           "coefficients and outputs. This page is generated from them at each build of the documentation. A system",
           "takes one: ``LinearSystem(model, AV(dim=3, order=1))``. Every formulation takes ``order=``.", ""]
    for title, f in shipped:
        fields = []
        for field, dof in f.dof_fields.items():
            space = "one per material" if dof.scalar else dof.fec.__name__.replace("_FECollection", "")
            where = f", in {_names(d.name for d in dof.domains)}" if dof.domains else ""
            fields.append(f"``{field.value}`` ({space}{where})")
        optional = {p for opts in f.optional.values() for p in opts}
        rows = [("Geometry", f"{f.geometry}D" + (", axisymmetric (x = r, y the axis, z = -phi)" if f.axisymmetric
                                                 else "")),
                ("Domains", _names(d.name for d in f.domains)),
                ("Fields (DOFs)", "; ".join(fields)),
                ("Material properties", "; ".join(
                    f"``{p}`` ({', '.join(ds)})" + (" optional (0) in the conductors" if p in optional else "")
                    for p, ds in _properties(f).items()) or "-"),
                ("Body loads", _names(k.value for k in f.body_loads)),
                ("Vertex loads", _names(k.value for k in f.vertex_loads)),
                ("Boundary fluxes", _names(k.value for k in f.boundary_fluxes)),
                ("Output fields", _names(k.value for k in f.outputs)),
                ("Coefficients a law may replace",
                 _names(c for c in f.coefficients if c + "_t" in f.coefficients)),
                ("Time order", str(f.time_order))]
        out += [title, "-" * len(title), "", (type(f).__doc__ or "").strip().replace("\n    ", " "), "",
                ".. list-table::", "   :widths: 25 75", ""]
        for key, value in rows:
            out += [f"   * - {key}", f"     - {value}"]
        out.append("")
    (HERE / "user_manual" / "element_library.rst").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parent / "src"))
    write()
