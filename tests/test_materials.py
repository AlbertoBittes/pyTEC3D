"""Materials (pytec3d.materials): plain data; the current direction of a 3D stranded coil, solved by the system from
its shape - between two electrodes, or around a closed coil through a cut."""

import numpy as np
import pytest

from pytec3d import AV, Domain, LinearSystem, Material, Model, PeriodicBoundary, StrandedCoil
from pytec3d._mfem import MPI, mfem
from pytec3d.errors import ModelError

TH = np.pi / 2
COIL = 2


def test_materials_are_plain_data():
    iron = Material(Domain.SOFT_MAGNETIC, {"mur": 1000.0})
    iron.properties["rho"] = 1e-7
    assert iron.properties == {"mur": 1000.0, "rho": 1e-7} and iron.laws == []
    assert Material().domain == Domain.NON_CONDUCTING
    assert StrandedCoil(cut="cut").domain == Domain.STRANDED_COIL


def quarter(entry=None, exit=None, cut=None, periodic=False):
    """A quarter annulus about z (1 < r < 2, 0 < phi < 90 degrees), 4^3 hexahedra; the coil at r < 1.5: electrodes
    on phi = 0 ("in") and 90 degrees ("out"), or closed by periodicity with a cut at 45 degrees ("cut")."""
    mesh = mfem.Mesh.MakeCartesian3D(4, 4, 4, mfem.Element.HEXAHEDRON, 1.0, 1.0, 1.0)
    mesh.Transform(mfem.jit.vector(shape=(3,))(lambda p: np.array(
        [(1.0 + p[0]) * np.cos(TH * p[1]), (1.0 + p[0]) * np.sin(TH * p[1]), p[2]])))
    model = Model(mesh)
    angle = lambda p: np.arctan2(p[:, 1], p[:, 0])   # noqa: E731
    radius = lambda p: np.hypot(p[:, 0], p[:, 1])     # noqa: E731
    model.set_attribute(model.select(where=lambda p: radius(p) < 1.5), COIL)
    coil = model.select(attribute=COIL)
    model.set_attribute(coil.boundary() & model.select(where=lambda p: angle(p) < 1e-6, kind="boundary"), 7)
    model.set_attribute(coil.boundary() & model.select(where=lambda p: angle(p) > TH - 1e-6, kind="boundary"), 8)
    model.add_set("in", [7], boundary=True)
    model.add_set("out", [8], boundary=True)
    if periodic:
        model.make_periodic(PeriodicBoundary("rotation", (0.0, 0.0, 1.0), TH),
                            model.select(where=lambda p: np.abs(angle(p)) < 1e-6, kind="vertices"))
    if cut:   # (oriented towards +phi: outward from the coil's elements below 45 degrees)
        below = coil & model.select(where=lambda p: angle(p) < TH / 2)
        plane = model.select(where=lambda p: np.isclose(angle(p), TH / 2, atol=1e-6), kind="vertices")
        model.generate_boundary(30, coil.vertices() & plane, outward_from=below)
        model.add_set("cut", [30], boundary=True)
    model.materials = {1: Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)}),
                       COIL: StrandedCoil(properties={"mur": np.eye(3), "turns": 10, "cross_section": 0.5,
                                                       "resistance": 1.0, "symmetry": 1.0, "volume": 1.0},
                                          entry=entry, exit=exit, cut=cut)}
    return LinearSystem(model, AV(dim=3))


@pytest.mark.parametrize("keywords", [{"entry": "in", "exit": "out"}, {"cut": "cut", "periodic": True}])
def test_computed_coil_direction(keywords):
    """The electrokinetic solve gives the toroidal direction (at the element centres, on this mesh; MFEM's centres: a
    periodic mesh's elements at the seam have the master vertices)."""
    system = quarter(**keywords)
    coil = system.model.select(attribute=COIL)
    centre = mfem.Vector()
    x = np.zeros((len(coil), 3))
    for k, e in enumerate(coil.indices):
        system.model.mesh.GetElementCenter(int(e), centre)
        x[k] = centre.GetDataArray()
    azimuthal = np.stack([-x[:, 1], x[:, 0], np.zeros(len(x))], axis=1) / np.hypot(x[:, 0], x[:, 1])[:, None]
    t = system._direction[coil.mask]
    worst = MPI.COMM_WORLD.allreduce(float(np.abs(np.einsum("ni,ni->n", t, azimuthal) - 1.0).max(initial=0.0)),
                                     op=MPI.MAX)
    assert worst < 1e-8
    assert np.allclose(system._direction[~coil.mask], 0.0)


def test_coil_direction_errors():
    with pytest.raises(ModelError, match="no boundary attribute set"):
        quarter(entry="in", exit="nowhere")
    with pytest.raises(ModelError, match="an entry and an exit, or a cut"):
        quarter(entry="in")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
