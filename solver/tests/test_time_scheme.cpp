#include "check.h"
#include "time_step.h"

namespace
{
    TimeStep step(double dt, double theta, double beta, double gamma)
    {
        TimeStep s;
        s.dt = dt;
        s.theta = theta;
        s.beta = beta;
        s.gamma = gamma;
        s.transient_effects = true;
        return s;
    }
} // namespace

TEST(scheme_theta_is_exact_for_a_line_and_for_a_parabola_at_one_half)
{
    const double dt = 0.1, t = 0.7;
    for (const double theta : {0.5, 0.8, 1.0})
    {
        const TimeScheme s = TimeScheme::make(step(dt, theta, 0.25, 0.5), 1);
        CHECK(s.transient());
        CHECK_NEAR(s.c_v * (3.0 * (t + dt)) + s.hu_v * (3.0 * t) + s.hv_v * 3.0, 3.0); // u = 3 t
        if (theta == 0.5)                                                             // u = t^2
            CHECK_NEAR(s.c_v * (t + dt) * (t + dt) + s.hu_v * t * t + s.hv_v * 2.0 * t, 2.0 * (t + dt));
    }
}

TEST(scheme_newmark_is_exact_for_a_parabola)
{
    const double dt = 0.1, t = 0.7, t1 = t + dt;
    const TimeScheme s = TimeScheme::make(step(dt, 1.0, 0.25, 0.5), 2);
    const double u = t1 * t1, u_n = t * t, v_n = 2.0 * t, a_n = 2.0;
    CHECK_NEAR(s.c_v * u + s.hu_v * u_n + s.hv_v * v_n + s.ha_v * a_n, 2.0 * t1);
    CHECK_NEAR(s.c_a * u + s.hu_a * u_n + s.hv_a * v_n + s.ha_a * a_n, 2.0);
}

TEST(scheme_static)
{
    TimeStep s = step(0.1, 1.0, 0.25, 0.5);
    s.transient_effects = false;
    for (const unsigned int order : {0u, 1u, 2u})
    {
        const TimeScheme scheme = TimeScheme::make(s, order);
        CHECK(!scheme.transient() && scheme.c_v == 0.0 && scheme.c_a == 0.0 && scheme.hu_v == 0.0);
    }
}
