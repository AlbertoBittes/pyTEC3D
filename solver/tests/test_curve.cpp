#include "check.h"
#include "curve.h"

using pytec3d::CurveData;
using pytec3d::Expression;

TEST(curve_points)
{
    const CurveData curve({0.0, 1.0, 3.0}, {0.0, 2.0, 3.0});
    CHECK_NEAR(curve.value(0.5), 1.0);
    CHECK_NEAR(curve.slope(0.5), 2.0);
    CHECK_NEAR(curve.value(2.0), 2.5);
    CHECK_NEAR(curve.slope(2.0), 0.5);
    for (const double x : {0.0, 1.0, 3.0}) // the points themselves
        CHECK_NEAR(curve.value(x), x == 0.0 ? 0.0 : x == 1.0 ? 2.0 : 3.0);
    CHECK_NEAR(curve.value(5.0), 4.0); // beyond the points: the last segment goes on
    CHECK_NEAR(curve.value(-1.0), -2.0);
    CHECK_NEAR(curve.x_max(), 3.0);
    CHECK(curve.n_args() == 0 && !curve.is_analytic());
    CHECK_THROWS(curve.value(1.0, 2.0)); // an argument too many
}

TEST(curve_table)
{
    // y = (1 + x) (2 + 3 p), bilinear: the table is exact.
    const auto f = [](double x, double p) { return (1.0 + x) * (2.0 + 3.0 * p); };
    const std::vector<double> xs{0.0, 1.0, 4.0}, ps{-1.0, 2.0};
    std::vector<double> values;
    for (const double x : xs)
        for (const double p : ps)
            values.push_back(f(x, p));
    const CurveData table = CurveData::table({xs, ps}, values);
    CHECK(table.n_args() == 1);
    for (const double x : {0.0, 0.3, 1.0, 2.5, 5.0})
        for (const double p : {-1.0, 0.4, 2.0, 3.0})
        {
            CHECK_NEAR(table.value(x, p), f(x, p));
            CHECK_NEAR(table.slope(x, p), 2.0 + 3.0 * p);
        }
    CHECK_THROWS(table.value(1.0)); // the argument is missing
}

TEST(curve_analytic)
{
    const CurveData curve = CurveData::analytic(Expression("a * x^3", {"x", "a"}), Expression("3 * a * x^2", {"x", "a"}));
    CHECK(curve.is_analytic() && curve.n_args() == 1);
    CHECK_NEAR(curve.value(2.0, 5.0), 40.0);
    CHECK_NEAR(curve.slope(2.0, 5.0), 60.0);
    CHECK(std::isinf(curve.x_max()));
}
