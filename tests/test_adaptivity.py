"""Adaptive refinement (LinearSystem.adapt): the error estimate, the refinement, the system made again with its
loads and state; coarsening; a transient that goes on through the refinements."""

import numpy as np
import pytest

from pytec3d import AV, Domain, Field, LinearSystem, Material, Model, TPhi
from pytec3d._mfem import MPI, mfem, rebalance

MAGNET, BOX = 2, (1, 6)   # (BOX: the faces of MFEM's Cartesian box, a range)


def magnet_system():
    """A cube magnet (0.25 < x, y, z < 0.75, M = 1e6 A/m along z) in a unit box of air, PHI = 0 on the box: the
    static T-phi field (PHI alone); a non-conforming hexahedral mesh (local refinement)."""
    mesh = mfem.Mesh.MakeCartesian3D(4, 4, 4, mfem.Element.HEXAHEDRON, 1.0, 1.0, 1.0)
    mesh.EnsureNCMesh()
    model = Model(mesh)
    model.set_attribute(model.select(where=lambda p: np.all((p > 0.25) & (p < 0.75), axis=1)), MAGNET)
    model.materials = {1: Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)}),
                       MAGNET: Material(Domain.HARD_MAGNETIC, {"mur": np.eye(3), "M": np.array([0.0, 0.0, 1e6])})}
    model.add_set("box", list(range(BOX[0], BOX[1] + 1)), boundary=True)
    return LinearSystem(model, TPhi(dim=3))


def apply_loads(system):
    system.boundary_condition(Field.PHI, "box", 0.0)


def test_the_adaptive_loop_refines_and_lowers_the_error():
    system = magnet_system()
    errors, elements = [], []
    apply_loads(system)
    for _ in range(3):
        system.step(1.0, static=True)
        elements.append(system.model.comm.allreduce(system.model.mesh.GetNE()))
        errors.append(system.adapt(fraction=0.5))
    assert elements[0] < elements[1] < elements[2]
    assert errors[2] < errors[0]
    assert len(system.boundary_conditions) == 1   # (the loads kept)


def test_no_refinement_below_the_tolerance():
    system = magnet_system()
    apply_loads(system)
    system.step(1.0, static=True)
    before = system.model.mesh.GetNE()
    error = system.adapt(fraction=0.5, tolerance=10.0)
    assert 0.0 < error <= 10.0
    assert system.model.mesh.GetNE() == before
    assert system.boundary_conditions   # (the system and its solution kept)
    assert np.abs(np.asarray(system.solution[Field.PHI].GetDataArray())).max() > 0.0


def test_a_transient_goes_on_through_the_refinements():
    """A conducting cube (A-V, tau = mu0 sigma L^2 ~ 0.3 s) in a field switched on: refined and coarsened after every
    step, the time, loads and state carried, its mean B follows that of the fixed meshes."""
    def system(refinements):
        model = magnet_system().model
        model.materials[MAGNET] = Material(Domain.SOLID_CONDUCTOR, {"mur": np.eye(3), "rho": 1e-6 * np.eye(3)})
        for _ in range(refinements):
            model.refine()
        s = LinearSystem(model, AV(dim=3))
        s.boundary_condition(Field.A, "box", lambda x, t: np.array([-0.5 * x[1], 0.5 * x[0], 0.0]))
        return s

    fine, adaptive = system(1), system(0)
    sizes = []
    for k in range(1, 5):
        for s in (fine, adaptive):
            s.step(0.02 * k)
        b = [s.integrate(Field.B, on=s.model.select(attribute=MAGNET))[2] for s in (fine, adaptive)]
        assert k == 1 or b[1] == pytest.approx(b[0], rel=0.02)   # (the first step: on the coarse mesh)
        adaptive.adapt(0.5, coarsen=0.05)
        sizes.append(adaptive.model.mesh.GetNE())
        assert adaptive.time == pytest.approx(0.02 * k) and len(adaptive.boundary_conditions) == 1
    assert len(set(sizes)) > 1


def test_hanging_nodes_keep_every_dof():
    """Hanging nodes, on any number of ranks: A = (-y/2, x/2, 0) on the box is in the edge space, B = 1 T exactly; all
    the edges active, the named sets kept by the refinement."""
    mesh = mfem.Mesh.MakeCartesian3D(4, 4, 4, mfem.Element.HEXAHEDRON, 1.0, 1.0, 1.0)
    mesh.EnsureNCMesh()
    model = Model(mesh, {1: Material(Domain.NON_CONDUCTING, {"mur": np.eye(3)})})
    model.add_set("box", list(range(BOX[0], BOX[1] + 1)), boundary=True)
    model.refine(model.select(where=lambda p: np.all(np.abs(p - np.array([0.3, 0.3, 0.4])) < 0.45, axis=1)))
    assert "box" in model.sets(boundary=True)
    system = LinearSystem(model, AV(dim=3))
    assert not system.inactive[Field.A].size
    system.boundary_condition(Field.A, "box", lambda x, t: np.array([-0.5 * x[1], 0.5 * x[0], 0.0]))
    system.step(1.0, static=True)
    assert system.integrate(Field.B) == pytest.approx([0.0, 0.0, 1.0], abs=1e-6)


@pytest.mark.skipif(MPI.COMM_WORLD.size == 1, reason="needs several ranks")
@pytest.mark.parametrize("element", ["HEXAHEDRON", "TETRAHEDRON", "WEDGE"])
def test_rebalance_carries_the_fields_exactly(element):
    """Edge (order 1, 2), face and nodal fields of a constant, after a refinement on one rank and the rebalance."""
    comm = MPI.COMM_WORLD
    mesh = mfem.Mesh.MakeCartesian3D(3, 3, 3, getattr(mfem.Element, element), 1.0, 1.0, 1.0)
    mesh.EnsureNCMesh(True)
    mesh = mfem.ParMesh(comm, mesh)
    marked = mfem.intArray(list(range(0, mesh.GetNE(), 2)) if comm.rank == 0 else [])
    mesh.GeneralRefinement(marked, 1, 0)
    constant = mfem.VectorConstantCoefficient(mfem.Vector([0.3, -0.2, 0.7]))
    collections = [mfem.ND_FECollection(1, 3), mfem.ND_FECollection(2, 3), mfem.RT_FECollection(0, 3)]
    spaces = [mfem.ParFiniteElementSpace(mesh, fec) for fec in collections]
    fields = [mfem.ParGridFunction(fes) for fes in spaces]
    for gf in fields:
        gf.ProjectCoefficient(constant)
    before = mesh.GetNE()
    rebalance(mesh, fields)
    assert comm.allreduce(int(mesh.GetNE() != before)) > 0
    assert max(gf.ComputeL2Error(constant) for gf in fields) < 1e-12


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
