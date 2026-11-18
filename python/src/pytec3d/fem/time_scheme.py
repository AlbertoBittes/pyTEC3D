"""Time schemes of the DOF system M a + C v + K u = F, solved at the end of each step.

The scheme writes v and a as linear functions of the unknown u and of the state at the start of the step
(u_n, v_n, a_n):

    v = c_v u + (hu_v u_n + hv_v v_n + ha_v a_n),   a = c_a u + (hu_a u_n + hv_a v_n + ha_a a_n)

so that a step is (K + c_v C + c_a M) u = F - C h_v - M h_a; v and a follow from u after the solve.

* First order (time_order 1), theta method: v = (u - u_n) / (theta dt) - (1 - theta) / theta v_n.
* Second order (time_order 2), Newmark (beta, gamma):
  a = (u - u_n - dt v_n) / (beta dt^2) - (1 / (2 beta) - 1) a_n,  v = v_n + dt ((1 - gamma) a_n + gamma a).
* A static step (no transient effects, or time_order 0): v = a = 0.

Same definitions as the C++ solver (``solver/include/time_step.h``).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TimeScheme:
    c_v: float = 0.0
    hu_v: float = 0.0
    hv_v: float = 0.0
    ha_v: float = 0.0
    c_a: float = 0.0
    hu_a: float = 0.0
    hv_a: float = 0.0
    ha_a: float = 0.0

    @property
    def static(self) -> bool:
        return self.c_v == 0.0 and self.c_a == 0.0

    @staticmethod
    def make(dt: float, time_order: int, transient_effects: bool, theta: float = 1.0, beta: float = 0.25,
             gamma: float = 0.5) -> "TimeScheme":
        if not transient_effects or time_order == 0:
            return TimeScheme()
        if dt <= 0.0:
            raise ValueError(f"a transient step needs a positive time step, got dt = {dt}")
        if time_order == 1:
            if not 0.0 < theta <= 1.0:
                raise ValueError(f"theta must be in (0, 1], got {theta}")
            return TimeScheme(c_v=1.0 / (theta * dt), hu_v=-1.0 / (theta * dt), hv_v=-(1.0 - theta) / theta)
        return TimeScheme(
            c_a=1.0 / (beta * dt * dt), hu_a=-1.0 / (beta * dt * dt), hv_a=-1.0 / (beta * dt),
            ha_a=-(1.0 / (2.0 * beta) - 1.0),
            c_v=gamma / (beta * dt), hu_v=-gamma / (beta * dt), hv_v=1.0 - gamma / beta,
            ha_v=dt * (1.0 - gamma / (2.0 * beta)))
