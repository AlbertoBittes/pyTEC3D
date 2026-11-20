"""The time schemes of the DOF system (pytec3d.fem.time_scheme): their coefficients."""

import pytest

from pytec3d.fem.time_scheme import TimeScheme


def test_static():
    assert TimeScheme.make(0.1, 1, False).static and TimeScheme.make(0.1, 0, True).static


@pytest.mark.parametrize("theta", [1.0, 0.5])
def test_theta(theta):
    dt = 0.2
    s = TimeScheme.make(dt, 1, True, theta=theta)
    # v = (u - u_n) / (theta dt) - (1 - theta) / theta v_n; no acceleration
    assert (s.c_v, s.hu_v, s.hv_v, s.ha_v) == pytest.approx((1 / (theta * dt), -1 / (theta * dt),
                                                             -(1 - theta) / theta, 0.0))
    assert (s.c_a, s.hu_a, s.hv_a, s.ha_a) == (0.0, 0.0, 0.0, 0.0)


def test_newmark():
    dt, beta, gamma = 0.1, 0.25, 0.5
    s = TimeScheme.make(dt, 2, True, beta=beta, gamma=gamma)
    # u, v, a of constant acceleration a0 from rest at u_n: u = u_n + a0 dt^2 / 2 is reproduced
    u_n, v_n, a0 = 1.0, 0.0, 3.0
    u = u_n + v_n * dt + a0 * dt ** 2 / 2
    a = s.c_a * u + s.hu_a * u_n + s.hv_a * v_n + s.ha_a * a0
    v = s.c_v * u + s.hu_v * u_n + s.hv_v * v_n + s.ha_v * a0
    assert a == pytest.approx(a0) and v == pytest.approx(v_n + a0 * dt)


def test_invalid():
    with pytest.raises(ValueError, match="positive time step"):
        TimeScheme.make(0.0, 1, True)
    with pytest.raises(ValueError, match="theta"):
        TimeScheme.make(0.1, 1, True, theta=0.0)
