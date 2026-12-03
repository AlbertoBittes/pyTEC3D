/**
 * @file check.h
 * @brief The unit tests: TEST(name) { CHECK(...); }, registered at start-up and run by main.cpp.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

namespace unit
{
    struct Test
    {
        const char *name;
        void (*run)();
    };
    inline std::vector<Test> &tests()
    {
        static std::vector<Test> all;
        return all;
    }
    inline int &failures()
    {
        static int count = 0;
        return count;
    }
    struct Register
    {
        Register(const char *name, void (*run)()) { tests().push_back({name, run}); }
    };
    inline void check(bool ok, const char *what, const char *file, int line)
    {
        if (ok)
            return;
        ++failures();
        std::fprintf(stderr, "%s:%d: failed: %s\n", file, line, what);
    }
    inline bool near(double a, double b, double tolerance = 1e-12)
    {
        return std::abs(a - b) <= tolerance * std::max({1.0, std::abs(a), std::abs(b)});
    }
} // namespace unit

#define TEST(name)                                          \
    static void test_##name();                              \
    static const unit::Register register_##name(#name, &test_##name); \
    static void test_##name()

#define CHECK(condition) unit::check((condition), #condition, __FILE__, __LINE__)

#define CHECK_NEAR(a, b) unit::check(unit::near((a), (b)), #a " == " #b, __FILE__, __LINE__)

#define CHECK_THROWS(expression)                                                        \
    do                                                                                  \
    {                                                                                   \
        bool thrown = false;                                                            \
        try                                                                             \
        {                                                                               \
            (void)(expression);                                                         \
        }                                                                               \
        catch (const std::exception &)                                                  \
        {                                                                               \
            thrown = true;                                                              \
        }                                                                               \
        unit::check(thrown, #expression " throws", __FILE__, __LINE__);                 \
    } while (false)
