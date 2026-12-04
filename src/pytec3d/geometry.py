"""Geometry helpers for the predicates of selections and for functions of position: plain NumPy functions of points.

Points are arrays of shape (n, 2) or (n, 3) (2D points have z = 0). Axes are 3-vectors (normalised here); angles are in
radians. They replace the coordinate-system objects in selections::

    from pytec3d.geometry import Y, radius, angle

    far = model.vertices.where(lambda p: np.isclose(radius(p, axis=Y), 1.0, atol=1e-5))
    cut = model.vertices.where(lambda p: np.isclose(angle(p, axis=Y), 0.0, atol=1e-5))
"""

from __future__ import annotations

import numpy as np

#: The Cartesian axes.
X = np.array([1.0, 0.0, 0.0])
Y = np.array([0.0, 1.0, 0.0])
Z = np.array([0.0, 0.0, 1.0])


def points3(p: np.ndarray) -> np.ndarray:
    """Points as shape (n, 3) (2D points with z = 0)."""
    p = np.atleast_2d(np.asarray(p, dtype=float))
    if p.shape[1] == 3:
        return p
    out = np.zeros((len(p), 3))
    out[:, : p.shape[1]] = p
    return out


def unit(v: np.ndarray) -> np.ndarray:
    """A vector normalised."""
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n == 0.0:
        raise ValueError("a direction must not be zero")
    return v / n


def axial(p: np.ndarray, axis: np.ndarray = Z, origin: np.ndarray = (0.0, 0.0, 0.0)) -> np.ndarray:
    """The coordinate of points along an axis (through origin)."""
    return (points3(p) - np.asarray(origin, dtype=float)) @ unit(axis)


def radial(p: np.ndarray, axis: np.ndarray = Z, origin: np.ndarray = (0.0, 0.0, 0.0)) -> np.ndarray:
    """The radial vectors of points from an axis, shape (n, 3)."""
    a = unit(axis)
    d = points3(p) - np.asarray(origin, dtype=float)
    return d - np.outer(d @ a, a)


def radius(p: np.ndarray, axis: np.ndarray = Z, origin: np.ndarray = (0.0, 0.0, 0.0)) -> np.ndarray:
    """The distance of points to an axis (through origin)."""
    return np.linalg.norm(radial(p, axis, origin), axis=1)


def reference_direction(axis: np.ndarray) -> np.ndarray:
    """The direction of angle 0 about an axis: the first Cartesian axis not along it, made normal to it (about z or
    y: x; about x: y)."""
    a = unit(axis)
    for e in (X, Y, Z):
        r = e - (e @ a) * a
        if np.linalg.norm(r) > 1e-8:
            return unit(r)
    raise AssertionError("unreachable")


def angle(p: np.ndarray, axis: np.ndarray = Z, origin: np.ndarray = (0.0, 0.0, 0.0),
          reference: np.ndarray | None = None) -> np.ndarray:
    """The angle of points about an axis, in (-pi, pi], counterclockwise looking down the axis, from a reference
    direction (default :func:`reference_direction`). About y from x: positive towards -z."""
    a = unit(axis)
    e1 = reference_direction(a) if reference is None else unit(np.asarray(reference) - (np.asarray(reference) @ a) * a)
    e2 = np.cross(a, e1)
    r = radial(p, a, origin)
    return np.arctan2(r @ e2, r @ e1)


def distance(p: np.ndarray, centre: np.ndarray = (0.0, 0.0, 0.0)) -> np.ndarray:
    """The distance of points to a centre (the spherical radius)."""
    return np.linalg.norm(points3(p) - points3(centre)[0], axis=1)


def azimuthal(p: np.ndarray, axis: np.ndarray = Z, origin: np.ndarray = (0.0, 0.0, 0.0)) -> np.ndarray:
    """The unit azimuthal (toroidal) direction of points about an axis, shape (n, 3) (zero on the axis)."""
    a = unit(axis)
    t = np.cross(a, radial(p, a, origin))
    n = np.linalg.norm(t, axis=1, keepdims=True)
    return np.divide(t, n, out=np.zeros_like(t), where=n > 0)


def rotation(angle_: float, axis: np.ndarray = Z) -> np.ndarray:
    """The 3 x 3 matrix of a rotation by an angle about an axis (Rodrigues)."""
    a = unit(axis)
    k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + np.sin(angle_) * k + (1.0 - np.cos(angle_)) * (k @ k)


__all__ = ["X", "Y", "Z", "angle", "axial", "azimuthal", "distance", "points3", "radial", "radius",
           "reference_direction", "rotation", "unit"]
