"""Discretely solenoidal coil sources (pytec3d._solenoidal): every 3D stranded coil's T is made orthogonal to the
gradients of the H1 space of the model order - on a skewed mesh, on a sector cut by symmetry planes (the current
crosses them, untouched), at order 2; serial and parallel."""

import numpy as np
import pytest
from fem_models import cartesian_model

from pytec3d import geometry
from pytec3d._mfem import MPI, mfem
from pytec3d.formulations import AV
from pytec3d.materials import Azimuthal, Coil, Material
from pytec3d.periodic import Periodic
from pytec3d.system import LinearSystem

pytest.importorskip("numba")

TH = np.pi / 2


def _quarter(skew):
    def vertices(p):
        """The unit cube as a quarter annulus about z (r = 1 + x, phi = 90 degrees y), its inner vertices moved."""
        inner = (p[:, 0] > 1e-9) & (p[:, 0] < 1 - 1e-9) & (p[:, 1] > 1e-9) & (p[:, 1] < 1 - 1e-9)
        y = p[:, 1] + np.where(inner, skew * np.sin(7.0 * p[:, 0] + 3.0 * p[:, 2]), 0.0)
        r, phi = 1.0 + p[:, 0], TH * y
        return np.stack([r * np.cos(phi), r * np.sin(phi), p[:, 2]], axis=1)
    return vertices


def _system(order=1, skew=0.0, periodic=True):
    model = cartesian_model(3, None, n=4, vertices=_quarter(skew), domains=("NON_CONDUCTING", "STRANDED_COIL"))
    model.set_materials(np.where(geometry.radius(model.elements.positions) < 1.5, 2, 1))
    if periodic:
        cut = model.vertices.where(lambda p: np.isclose(geometry.angle(p), 0.0, atol=1e-9))
        model.make_periodic(Periodic.rotation(TH, axis=geometry.Z), on=cut)
    model.assign({1: Material(), 2: Coil(turns=10, cross_section=0.5, resistance=1.0, volume=1.0,
                                         direction=Azimuthal(axis=geometry.Z))})
    system = LinearSystem(AV(dim=3), order=order, log_file=False)
    system.load_model(model)
    return system


def _T(system):
    """T at the forms' points (coil_n = turns / S T) and the coil's points mask."""
    c = system.forms.coefficients
    q = c.quadrature
    value = c.value(system.model.element_type, "coil_n", [r for r in system.model._regions if r.material == 2])
    inside = system.model.materials[q.element] == 2
    return value.points / 20.0, inside, q


def _divergence(system, T, inside, q, order, boundary_free=True):
    """int T . grad v for a random conforming v of H1 (order), relative to int |grad v|: zero for a solenoidal T."""
    model = system.model
    fes = model._spaces.space("h1", order)
    rng = np.random.default_rng(3 + MPI.COMM_WORLD.rank)
    true = rng.random(fes.GetTrueVSize())
    if not boundary_free:   # (v = 0 on the boundary of the mesh: the symmetry planes the current crosses)
        ess = mfem.intArray()
        fes.GetBoundaryTrueDofs(ess)
        if ess.Size():
            true[np.asarray(ess.GetDataArray())] = 0.0
    v = model._spaces.gridfunction(fes)
    v.Distribute(mfem.Vector(true))
    qf = mfem.QuadratureFunction(q.space, 3)
    mfem.GradientGridFunctionCoefficient(v).Project(qf)
    grad = np.asarray(qf.GetDataArray()).reshape(-1, 3)
    w = q.weights()
    div = MPI.COMM_WORLD.allreduce(float((w[inside] * np.einsum("ni,ni->n", T[inside], grad[inside])).sum()))
    scale = MPI.COMM_WORLD.allreduce(float((w[inside] * np.linalg.norm(grad[inside], axis=1)).sum()))
    return abs(div) / scale


@pytest.mark.parametrize(("order", "skew"), [(1, 0.04), (2, 0.04)])
def test_an_azimuthal_coil_on_a_skewed_mesh_is_made_solenoidal(order, skew):
    """The element-centre azimuthal direction of a skewed mesh is not discretely solenoidal; the coil's T is (for the
    H1 functions of the model order), and stays close to e_phi."""
    system = _system(order, skew)
    T, inside, q = _T(system)
    raw = geometry.azimuthal(system.model._spaces.element_centres()[q.element])   # (the element frames' e_phi)
    assert _divergence(system, raw, inside, q, order) > 1e-6
    assert _divergence(system, T, inside, q, order) < 1e-10
    e = geometry.azimuthal(q.coordinates[inside])
    assert np.abs(np.einsum("ni,ni->n", T[inside], e) - 1.0).max(initial=0.0) < 0.2
    system.close()


def test_a_sector_cut_by_symmetry_planes_keeps_its_current():
    """No periodicity: the coil's current crosses the planes phi = 0 and 90 degrees (psi = 0 there), so the
    projection leaves the azimuthal direction of a symmetric mesh (one frame per element, at its centre) as it is: it
    was solenoidal already."""
    system = _system(periodic=False)
    T, inside, q = _T(system)
    e = geometry.azimuthal(system.model._spaces.element_centres()[q.element][inside])   # (the element frames)
    worst = MPI.COMM_WORLD.allreduce(float(np.abs(T[inside] - e).max(initial=0.0)), op=MPI.MAX)
    assert worst < 1e-8
    assert _divergence(system, T, inside, q, 1, boundary_free=False) < 1e-10
    system.close()
