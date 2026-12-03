#include "check.h"
#include "expression.h"

using pytec3d::Expression;

namespace
{
    double at(const std::string &text, double x = 0.0)
    {
        return Expression(text, {"x"})(x);
    }
} // namespace

TEST(expression_precedence)
{
    CHECK_NEAR(at("1 + 2 * 3"), 7.0);
    CHECK_NEAR(at("(1 + 2) * 3"), 9.0);
    CHECK_NEAR(at("10 - 4 - 3"), 3.0);
    CHECK_NEAR(at("12 / 3 / 2"), 2.0);
    CHECK_NEAR(at("-x^2", 3.0), -9.0);
    CHECK_NEAR(at("2^3^2"), 512.0); // right associative
    CHECK_NEAR(at("2**-1"), 0.5);
    CHECK_NEAR(at("1e-3 * 2.5e2"), 0.25);
}

TEST(expression_functions_and_constants)
{
    CHECK_NEAR(at("sin(pi / 6)"), 0.5);
    CHECK_NEAR(at("log(e)"), 1.0);
    CHECK_NEAR(at("mu0 / (4 * pi * 1e-7)"), 1.0);
    CHECK_NEAR(at("max(1, x) + min(1, x)", 4.0), 5.0);
    CHECK_NEAR(at("pow(x, 3)", 2.0), 8.0);
    CHECK_NEAR(at("hypot(3, 4)"), 5.0);
    CHECK_NEAR(at("atan2(1, 1)"), std::atan2(1.0, 1.0));
    CHECK_NEAR(at("sign(x) * abs(x)", -2.0), -2.0);
}

TEST(expression_conditions)
{
    CHECK_NEAR(at("x < 1 ? 10 : 20", 0.5), 10.0);
    CHECK_NEAR(at("x < 1 ? 10 : 20", 1.0), 20.0);
    CHECK_NEAR(at("x > 0 && x < 2", 1.0), 1.0);
    CHECK_NEAR(at("x < 0 || x > 2", 1.0), 0.0);
    CHECK_NEAR(at("x == 1 ? 1 : x == 2 ? 4 : 9", 2.0), 4.0);
}

TEST(expression_variables)
{
    const Expression expression("a * b - c", {"a", "b", "c"});
    const double values[3] = {2.0, 3.0, 1.0};
    CHECK_NEAR(expression.evaluate(values), 5.0);
    CHECK(Expression().empty() && !expression.empty());
}

TEST(expression_errors)
{
    for (const char *text : {"", "1 +", "(1", "1)", "y", "sin()", "sin(1, 2)", "nothing(1)", "1 2", "x ? 1", "#"})
        CHECK_THROWS(Expression(text, {"x"}));
}
