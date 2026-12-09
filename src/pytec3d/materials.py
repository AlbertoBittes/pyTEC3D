"""Materials as typed objects: what a region is made of, validated when built, its orientation and its nonlinear law
part of it.

A material is one of the classes below, one per domain of the formulations::

    from pytec3d.materials import BHCurve, Coil, Conductor, Material, MagneticMaterial, Azimuthal
    from pytec3d.geometry import Y

    model.assign({
        AIR: Material(),
        IRON: MagneticMaterial(mu_r=1000.0, bh=BHCurve(h, b)),
        PASSIVE: Conductor(rho=2e-8),
        COIL: Coil(turns=2000, cross_section=0.04, resistance=20.0, direction=Azimuthal(axis=Y), symmetry=12),
    })

=======================  ==============================  ==============================================================
Class                    Domain                          What it is
=======================  ==============================  ==============================================================
``Material``             ``NON_CONDUCTING``              air, insulators: no current
``MagneticMaterial``     ``SOFT_MAGNETIC``               iron (``mu_r``, a B-H curve ``bh``)
``Magnet``               ``HARD_MAGNETIC``               a permanent magnet (``magnetization`` M, A/m)
``Winding``              ``STRANDED_CONDUCTOR``          a winding with an imposed current density (the load ``Js``)
``Conductor``            ``SOLID_CONDUCTOR``             a massive conductor (``rho``; a law ``law``: a power law)
``TerminalConductor``    ``CIRCUIT_COUPLED_CONDUCTOR``   2D: a massive conductor with a terminal (its voltage V)
``Coil``                 ``STRANDED_COIL``               a stranded coil fed through its terminals (its current ICOIL)
``CutLayer``             ``CUT_LAYER``                   T-phi: the layer of a cut (the current ICUT around a hole)
=======================  ==============================  ==============================================================

Every material has ``mu_r`` (a number, three numbers of a diagonal or a 3 x 3 tensor) and an ``orientation``: the frame
its vector and tensor properties are given in (and its elements' loads, Js): None (global), :class:`Rotation` (one
Cartesian frame) or :class:`Cylindrical` (the frame (r, theta, axis) of each point about an axis; evaluated at each
element's centre). The direction of a coil is a vector (in its orientation), :class:`Azimuthal` (around an axis) or
:class:`ComputedDirection` (an electrokinetic solve on the coil between two electrode faces, or around a cut: the
current direction of a coil of any shape, made discretely divergence free).

A material is stored in the model data as a dict (``to_data``; the model files keep it) and read back by
``Material.from_data`` - ``model.material(id)`` gives the typed object of a material of the model.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from typing import Any, ClassVar

import numpy as np

from .domains import Domain
from .errors import ModelError
from .geometry import Z, azimuthal, points3, radial, unit

# ---- orientations ----------------------------------------------------------------------------------------------------


class Orientation:
    """The frame of a material's vector and tensor properties: local-to-global rotations (columns: the local axes in
    global coordinates)."""

    #: The name of the kind in the model data.
    KIND: ClassVar[str] = ""

    @property
    def constant(self) -> np.ndarray | None:
        """The rotation if it is the same everywhere, else None."""
        return None

    def matrices(self, points: np.ndarray) -> np.ndarray:
        """The rotations at points, shape (n, 3, 3)."""
        raise NotImplementedError

    def to_data(self) -> dict[str, Any]:
        """Its entry in the model data."""
        raise NotImplementedError

    @staticmethod
    def from_data(data: Mapping[str, Any]) -> Orientation:
        """The orientation of a model data entry.

        Raises:
            ModelError: If the kind is unknown or the entry is invalid.
        """
        kinds = {c.KIND: c for c in (Rotation, Cylindrical)}
        kind = data.get("kind")
        if kind not in kinds:
            raise ModelError(f"orientation: unknown kind {kind!r} ({', '.join(kinds)})")
        args = {k: v for k, v in data.items() if k != "kind"}
        try:
            return kinds[kind](**args)
        except (TypeError, ValueError) as err:
            raise ModelError(f"orientation {kind}: {err}") from None

    # (the interface of the element frames, Coefficients._region_frames)
    def element_matrices(self, model: Any, rows: np.ndarray) -> np.ndarray:
        """The rotations of some local elements of a loaded model, at their centres."""
        return self.matrices(points3(model._spaces.element_centres()[rows]))


@dataclass(frozen=True)
class Rotation(Orientation):
    """One Cartesian frame: the local axes are the columns of ``matrix`` (orthonormal, right-handed)."""

    KIND: ClassVar[str] = "rotation"
    matrix: Any = field(default_factory=lambda: np.eye(3))

    def __post_init__(self) -> None:
        m = np.asarray(self.matrix, dtype=float).reshape(3, 3)
        if not np.allclose(m.T @ m, np.eye(3), atol=1e-9) or np.linalg.det(m) < 0.0:
            raise ValueError("the matrix of a rotation is orthonormal and right-handed")
        object.__setattr__(self, "matrix", m)

    @classmethod
    def about(cls, angle: float, axis: Sequence[float] = Z) -> Rotation:
        """The frame rotated by an angle (radians) about an axis."""
        from .geometry import rotation
        return cls(rotation(angle, np.asarray(axis, dtype=float)))

    @property
    def constant(self) -> np.ndarray:
        return self.matrix

    def matrices(self, points: np.ndarray) -> np.ndarray:
        return np.broadcast_to(self.matrix, (len(points), 3, 3)).copy()

    def to_data(self) -> dict[str, Any]:
        return {"kind": self.KIND, "matrix": self.matrix.tolist()}


@dataclass(frozen=True)
class Cylindrical(Orientation):
    """The frame (r, theta, axis) about an axis through ``origin``: e_r radial, e_theta = axis x e_r, e_axis. Evaluated
    at each element's centre (not on the axis)."""

    KIND: ClassVar[str] = "cylindrical"
    axis: Any = (0.0, 0.0, 1.0)
    origin: Any = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        object.__setattr__(self, "axis", tuple(unit(np.asarray(self.axis, dtype=float).reshape(3)).tolist()))
        object.__setattr__(self, "origin", tuple(np.asarray(self.origin, dtype=float).reshape(3).tolist()))

    def matrices(self, points: np.ndarray) -> np.ndarray:
        p = points3(points)
        r = radial(p, self.axis, self.origin)
        n = np.linalg.norm(r, axis=1)
        if np.any(n <= 1e-12):
            raise ModelError("a cylindrical orientation is undefined on its axis (an element centred on it)")
        e_r = r / n[:, None]
        e_t = azimuthal(p, self.axis, self.origin)
        e_a = np.broadcast_to(np.asarray(self.axis), p.shape)
        return np.stack([e_r, e_t, e_a], axis=2)

    def to_data(self) -> dict[str, Any]:
        return {"kind": self.KIND, "axis": list(self.axis), "origin": list(self.origin)}


# ---- coil directions -------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Azimuthal:
    """The direction of a coil wound around an axis (through ``origin``): theta of :class:`Cylindrical` - the
    current flows counterclockwise looking down the axis."""

    axis: Any = (0.0, 0.0, 1.0)
    origin: Any = (0.0, 0.0, 0.0)

    @property
    def orientation(self) -> Cylindrical:
        return Cylindrical(self.axis, self.origin)


@dataclass(frozen=True)
class ComputedDirection:
    """The direction of a coil computed when the model is loaded: the current density of a unit conductivity in the
    coil (an electrokinetic solve, H1 of order 1, insulated on its surface), normalised in each element:

    * ``entry``, ``exit``: two boundary attributes (electrode faces of the coil: the current enters through ``entry``,
      leaves through ``exit``) - an open coil;
    * ``cut``: a boundary attribute of interior faces spanning the coil's cross-section (generate_boundary): the
      current circulates around the coil, crossing the cut along the faces' normals - a closed coil (also a sector
      closed by periodicity).

    The direction is made discretely solenoidal (the edge formulations have no gauge) and replaces the coil's T at the
    quadrature points (global coordinates; its orientation, if any, is the frame of its other properties).
    """

    entry: int | None = None
    exit: int | None = None
    cut: int | None = None

    def __post_init__(self) -> None:
        electrodes = self.entry is not None and self.exit is not None
        if electrodes == (self.cut is not None) or (self.entry is None) != (self.exit is None):
            raise ValueError("a computed direction has electrodes (entry and exit) or a cut, not both")

    def to_data(self) -> dict[str, Any]:
        return {k: int(v) for k, v in (("entry", self.entry), ("exit", self.exit), ("cut", self.cut)) if v is not None}


# ---- nonlinear laws --------------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Law:
    """A nonlinear law and its curve tables (the keys of its curves: ``H``, ``B``; ``E``, ``J``; ...), as in the
    model data. ``type``: the law (pytec3d.formulations.laws: ``POWER_LAW``) or its name."""

    type: str
    tables: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.type, str):   # (a NonlinearLaw: its name)
            object.__setattr__(self, "type", self.type.name)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Law) and self.entries() == other.entries()

    def __hash__(self) -> int:
        return hash(repr(self.entries()))

    def entries(self) -> list[dict[str, Any]]:
        """Its entries in the model data (``nonlinear_laws``)."""
        return [{"type": self.type, **{k: np.asarray(v, dtype=float).tolist() if not isinstance(v, str) else v
                                       for k, v in self.tables.items()}}]


@dataclass(frozen=True, eq=False)
class BHCurve(Law):
    """A B-H curve (H, B increasing from 0, extended along the last segment): the law of the reluctivity in the A
    formulations (``bh_curve``) and of the permeability in the scalar-potential ones (``bh_curve_h``) - the
    formulation picks its own."""

    type: str = "bh_curve"

    def __init__(self, h: Any, b: Any) -> None:
        h, b = np.asarray(h, dtype=float).reshape(-1), np.asarray(b, dtype=float).reshape(-1)
        if h.shape != b.shape or len(h) < 2 or np.any(np.diff(h) <= 0.0) or np.any(np.diff(b) <= 0.0):
            raise ValueError("a B-H curve: H and B of the same length (>= 2), strictly increasing")
        object.__setattr__(self, "type", "bh_curve")
        object.__setattr__(self, "tables", {"H": h, "B": b})

    def entries(self) -> list[dict[str, Any]]:
        h, b = self.tables["H"].tolist(), self.tables["B"].tolist()
        return [{"type": "bh_curve", "H": h, "B": b}, {"type": "bh_curve_h", "H": h, "B": b}]

    @property
    def h(self) -> np.ndarray:
        return self.tables["H"]

    @property
    def b(self) -> np.ndarray:
        return self.tables["B"]


# ---- materials -------------------------------------------------------------------------------------------------------


def _property(value: Any, name: str, rank: int) -> Any:
    """A vector (rank 1) or tensor (rank 2) property as given: a number, 3 numbers (a tensor: its diagonal), 3 x 3."""
    a = np.asarray(value, dtype=float)
    if a.ndim == 0:
        if not np.isfinite(a):
            raise ValueError(f"{name} must be finite")
        return float(a)
    if rank == 2 and a.shape == (3,):
        return np.diag(a).tolist()
    if a.shape != ((3,) if rank == 1 else (3, 3)):
        raise ValueError(f"{name}: a number{', 3 numbers' if rank == 2 else ''} or a "
                         f"{'3-vector' if rank == 1 else '3 x 3 tensor'}, got shape {a.shape}")
    return a.tolist()


def _positive(value: Any, name: str) -> float:
    v = float(value)
    if not v > 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return v


@dataclass(frozen=True, kw_only=True)
class Material:
    """A non-conducting material (air, insulators): ``mu_r`` and an orientation (see the module documentation)."""

    DOMAIN: ClassVar[str] = Domain.NON_CONDUCTING
    #: The model data key of each field (the others: by their own name).
    KEYS: ClassVar[dict[str, str]] = {"mu_r": "mur"}

    mu_r: Any = 1.0
    orientation: Orientation | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "mu_r", _property(self.mu_r, "mu_r", 2))
        if self.orientation is not None and not isinstance(self.orientation, Orientation):
            raise ValueError("orientation: a pytec3d.materials orientation (Rotation, Cylindrical) or None")

    @property
    def domain(self) -> str:
        return self.DOMAIN

    def nonlinear_law(self) -> Law | None:
        """Its nonlinear law, if any (``bh`` of a magnetic material, ``law`` of a conductor)."""
        return getattr(self, "bh", None) or getattr(self, "law", None)

    def to_data(self) -> dict[str, Any]:
        """Its entry in the model data (``materials``)."""
        out: dict[str, Any] = {"domain": str(self.DOMAIN)}
        for f in fields(self):
            value = getattr(self, f.name)
            if f.name in ("bh", "law") or value is None:
                continue
            if f.name == "orientation":
                out["orientation"] = value.to_data()
            elif f.name == "direction":
                out.update(Coil._direction_data(value))
            else:
                out[self.KEYS.get(f.name, f.name)] = value.tolist() if isinstance(value, np.ndarray) else value
        return out

    @staticmethod
    def from_data(props: Mapping[str, Any], laws: Any = None) -> Material:
        """The typed material of a model data entry (and its laws: the entries of ``nonlinear_laws``).

        Raises:
            ModelError: If the entry is invalid.
        """
        from .model import Model
        domain = Model._domain({"1": dict(props)}, 1)
        cls = next(c for c in _CLASSES if domain == c.DOMAIN)
        keys = {cls.KEYS.get(f.name, f.name): f.name for f in fields(cls)}
        args: dict[str, Any] = {}
        for key, value in props.items():
            if key in ("domain", "T", "direction"):
                continue
            if key == "orientation":
                args["orientation"] = Orientation.from_data(value)
            elif key in keys:
                args[keys[key]] = np.asarray(value).tolist() if isinstance(value, (tuple, np.ndarray)) else value
            else:
                raise ModelError(f"{cls.__name__}: unknown property {key!r} ({', '.join(sorted(keys))})")
        if cls is Coil:
            args = Coil._direction_args(props, args)
        entries = [] if laws is None else list(laws) if isinstance(laws, (list, tuple)) else [laws]
        if entries:
            law = Law(entries[0]["type"], {k: v for k, v in entries[0].items() if k != "type"})
            if law.type in ("bh_curve", "bh_curve_h"):
                law = BHCurve(law.tables["H"], law.tables["B"])
            name = "bh" if cls is MagneticMaterial else "law"
            if name not in {f.name for f in fields(cls)}:
                raise ModelError(f"{cls.__name__}: no nonlinear law")
            args[name] = law
        try:
            return cls(**args)
        except (TypeError, ValueError) as err:
            raise ModelError(f"{cls.__name__}: {err}") from None


@dataclass(frozen=True, kw_only=True)
class MagneticMaterial(Material):
    """Iron: ``mu_r`` (its linear permeability) and a B-H curve ``bh`` (a nonlinear system uses it)."""

    DOMAIN: ClassVar[str] = Domain.SOFT_MAGNETIC
    bh: Law | None = None


@dataclass(frozen=True, kw_only=True)
class Magnet(Material):
    """A permanent magnet: its ``magnetization`` M (A/m, in its orientation) and its recoil ``mu_r``."""

    DOMAIN: ClassVar[str] = Domain.HARD_MAGNETIC
    KEYS: ClassVar[dict[str, str]] = {"mu_r": "mur", "magnetization": "M"}
    magnetization: Any = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, "magnetization", _property(self.magnetization, "magnetization", 1))


@dataclass(frozen=True, kw_only=True)
class Winding(Material):
    """A winding with an imposed current density: the element load ``Js`` (system.load), in its orientation."""

    DOMAIN: ClassVar[str] = Domain.STRANDED_CONDUCTOR


@dataclass(frozen=True, kw_only=True)
class Conductor(Material):
    """A massive conductor: its resistivity ``rho`` (Ohm m; a number, a diagonal or a tensor) and an optional law
    (``law``: a resistivity or conductivity law, pytec3d.formulations.laws, e.g. a power law)."""

    DOMAIN: ClassVar[str] = Domain.SOLID_CONDUCTOR
    rho: Any = None
    law: Law | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.rho is None:
            raise ValueError("a conductor needs its resistivity rho")
        object.__setattr__(self, "rho", _property(self.rho, "rho", 2))


@dataclass(frozen=True, kw_only=True)
class TerminalConductor(Conductor):
    """2D: a massive conductor with a terminal - the voltage V across its out-of-plane length, its unknown."""

    DOMAIN: ClassVar[str] = Domain.CIRCUIT_COUPLED_CONDUCTOR


@dataclass(frozen=True, kw_only=True)
class Coil(Material):
    """A stranded coil fed through its terminals: ``turns``, ``cross_section`` (m2, of the winding), ``resistance``
    (Ohm, of the whole coil), its current ``direction`` (a vector in its orientation, :class:`Azimuthal` or
    :class:`ComputedDirection`), ``symmetry`` (the whole coil / the modelled part) and the volume of the whole coil:
    ``volume`` (3D) or ``radius`` (2D axisymmetric: its mean radius)."""

    DOMAIN: ClassVar[str] = Domain.STRANDED_COIL
    turns: float = 0.0
    cross_section: float = 0.0
    resistance: float = 0.0
    direction: Any = (0.0, 0.0, 1.0)
    symmetry: float = 1.0
    volume: float | None = None
    radius: float | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        for name in ("turns", "cross_section", "resistance", "symmetry"):
            object.__setattr__(self, name, _positive(getattr(self, name), name))
        for name in ("volume", "radius"):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, _positive(getattr(self, name), name))
        d = self.direction
        if isinstance(d, (Azimuthal, ComputedDirection)):
            if isinstance(d, Azimuthal) and self.orientation is not None:
                raise ValueError("an Azimuthal direction sets the coil's orientation: give no other")
        else:
            object.__setattr__(self, "direction", tuple(unit(np.asarray(d, dtype=float).reshape(3)).tolist()))

    @staticmethod
    def _direction_data(direction: Any) -> dict[str, Any]:
        """The model data of a direction: T (in the frame) and the frame (orientation, or the computed one)."""
        if isinstance(direction, Azimuthal):
            return {"T": [0.0, 1.0, 0.0], "orientation": direction.orientation.to_data()}
        if isinstance(direction, ComputedDirection):
            return {"direction": direction.to_data()}
        return {"T": list(direction)}

    @staticmethod
    def _direction_args(props: Mapping[str, Any], args: dict[str, Any]) -> dict[str, Any]:
        """The direction (and orientation) arguments of a model data entry."""
        t = np.asarray(props.get("T", (0.0, 0.0, 1.0)), dtype=float)
        if "direction" in props:
            args["direction"] = ComputedDirection(**dict(props["direction"]))
        elif isinstance(args.get("orientation"), Cylindrical) and np.allclose(t, (0.0, 1.0, 0.0)):
            o = args.pop("orientation")
            args["direction"] = Azimuthal(o.axis, o.origin)
        else:
            args["direction"] = tuple(t.tolist())
        return args


@dataclass(frozen=True, kw_only=True)
class CutLayer(Material):
    """T-phi: the layer of elements of a cut (model.add_cut gives its side), carrying the current ICUT around a
    hole."""

    DOMAIN: ClassVar[str] = Domain.CUT_LAYER


_CLASSES: tuple[type[Material], ...] = (Material, MagneticMaterial, Magnet, Winding, Conductor, TerminalConductor, Coil,
                                        CutLayer)

__all__ = ["Azimuthal", "BHCurve", "Coil", "ComputedDirection", "Conductor", "CutLayer", "Cylindrical", "Law",
           "Magnet", "MagneticMaterial", "Material", "Orientation", "Rotation", "TerminalConductor", "Winding"]
