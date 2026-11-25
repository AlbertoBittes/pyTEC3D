"""Time schemes of the DOF system M a + C v + K u = F, solved at the end of each step.

The scheme writes v and a as linear functions of the unknown u and of the state at the start of the step
(u_n, v_n, a_n):

    v = c_v u + (hu_v u_n + hv_v v_n + ha_v a_n),   a = c_a u + (hu_a u_n + hv_a v_n + ha_a a_n)

so that a step is (K + c_v C + c_a M) u = F - C h_v - M h_a; v and a follow from u after the solve.

* First order (time_order 1), theta method: v = (u - u_n) / (theta dt) - (1 - theta) / theta v_n.
* Second order (time_order 2), Newmark (beta, gamma):
  a = (u - u_n - dt v_n) / (beta dt^2) - (1 / (2 beta) - 1) a_n,  v = v_n + dt ((1 - gamma) a_n + gamma a).
* A static step (no transient effects, or time_order 0): v = a = 0.

Same definitions as the retired C++ solver of pyTEC3D 0.5.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TimeScheme:
    """The coefficients of one step: v and a as linear functions of u and of the state at the start of the step.

    All coefficients are 0 for a static step. Build it with :meth:`make`.
    """

    #: Coefficient of u in v: the weight of C in the step's matrix.
    c_v: float = 0.0
    #: Coefficient of u_n in v.
    hu_v: float = 0.0
    #: Coefficient of v_n in v.
    hv_v: float = 0.0
    #: Coefficient of a_n in v.
    ha_v: float = 0.0
    #: Coefficient of u in a: the weight of M in the step's matrix.
    c_a: float = 0.0
    #: Coefficient of u_n in a.
    hu_a: float = 0.0
    #: Coefficient of v_n in a.
    hv_a: float = 0.0
    #: Coefficient of a_n in a.
    ha_a: float = 0.0

    @property
    def static(self) -> bool:
        """Whether the step is static: v = a = 0, the step's matrix is K alone."""
        return self.c_v == 0.0 and self.c_a == 0.0

    @classmethod
    def make(cls, dt: float, time_order: int, transient_effects: bool, theta: float = 1.0, beta: float = 0.25,
             gamma: float = 0.5) -> TimeScheme:
        """Create the time scheme of a step.

        Args:
            dt: Time step; ignored by a static step.
            time_order: Time order of the system: 0 (static), 1 (theta method) or 2 (Newmark).
            transient_effects: False for a static step, whatever the time order.
            theta: Theta of the first order scheme, in (0, 1]: 1 backward Euler, 0.5 Crank-Nicolson.
            beta: Newmark beta of the second order scheme (0.25: average acceleration).
            gamma: Newmark gamma of the second order scheme (0.5: no numerical damping).

        Returns:
            The scheme: all coefficients 0 for a static step.

        Raises:
            ValueError: If a transient step has a time step not positive, or a first order step a theta out of (0, 1].
        """
        if not transient_effects or time_order == 0:
            return cls()
        if dt <= 0.0:
            raise ValueError(f"a transient step needs a positive time step, got dt = {dt}")
        if time_order == 1:
            if not 0.0 < theta <= 1.0:
                raise ValueError(f"theta must be in (0, 1], got {theta}")
            return cls(c_v=1.0 / (theta * dt), hu_v=-1.0 / (theta * dt), hv_v=-(1.0 - theta) / theta)
        return cls(
            c_a=1.0 / (beta * dt * dt), hu_a=-1.0 / (beta * dt * dt), hv_a=-1.0 / (beta * dt),
            ha_a=-(1.0 / (2.0 * beta) - 1.0),
            c_v=gamma / (beta * dt), hu_v=-gamma / (beta * dt), hv_v=1.0 - gamma / beta,
            ha_v=dt * (1.0 - gamma / (2.0 * beta)))
