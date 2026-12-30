#pragma once

// Minimal test harness, returns 0 on success, 1 on failure. A failure is told
// in words and, where brass is built in, as a line of JSON as well.

#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#if __has_include(<brass/verify/counterexample_line.hpp>)
#include <brass/verify/counterexample_line.hpp>
#define BROAUDIO_TEST_COUNTEREXAMPLE_LINES 1
#endif

static int g_testsPassed = 0;
static int g_testsFailed = 0;

#define TEST(name) static void test_##name(); \
    static struct Register_##name { \
        Register_##name() { testRegistry().push_back({#name, test_##name}); } \
    } register_##name; \
    static void test_##name()

struct TestEntry { const char* name; void (*fn)(); };
static std::vector<TestEntry>& testRegistry() {
    static std::vector<TestEntry> reg;
    return reg;
}

inline const char*& runningTest() {
    static const char* name = "";
    return name;
}

static int runAllTests() {
    for (auto& t : testRegistry()) {
        runningTest() = t.name;
        t.fn();
    }
    std::printf("\n%d passed, %d failed\n", g_testsPassed, g_testsFailed);
    return g_testsFailed > 0 ? 1 : 0;
}

#if defined(__GNUC__)
__attribute__((format(printf, 3, 4)))
#endif
inline void tellFailure(const char* file, int line, const char* format, ...) {
    char what[1024];
    va_list args;
    va_start(args, format);
    std::vsnprintf(what, sizeof(what), format, args);
    va_end(args);
    std::printf("  FAIL %s:%d: %s\n", file, line, what);
#ifdef BROAUDIO_TEST_COUNTEREXAMPLE_LINES
    brass::verify::print_counterexample_line({"check-failure", what, runningTest(), file, line});
#endif
}

#define ASSERT_TRUE(expr) do { \
    if (!(expr)) { \
        tellFailure(__FILE__, __LINE__, "%s", #expr); \
        g_testsFailed++; return; \
    } } while(0)

#define ASSERT_FALSE(expr) ASSERT_TRUE(!(expr))

#define ASSERT_EQ(a, b) do { \
    auto _a = (a); auto _b = (b); \
    if (_a != _b) { \
        tellFailure(__FILE__, __LINE__, "%s != %s", #a, #b); \
        g_testsFailed++; return; \
    } } while(0)

#define ASSERT_NEAR(a, b, tol) do { \
    double _a = static_cast<double>(a); double _b = static_cast<double>(b); \
    double _tol = static_cast<double>(tol); \
    if (!(std::fabs(_a - _b) <= _tol)) { \
        tellFailure(__FILE__, __LINE__, "%s=%f != %s=%f (tol=%f)", \
            #a, _a, #b, _b, _tol); \
        g_testsFailed++; return; \
    } } while(0)

#define ASSERT_GT(a, b) do { \
    auto _a = (a); auto _b = (b); \
    if (!(_a > _b)) { \
        tellFailure(__FILE__, __LINE__, "%s (%f) not > %s (%f)", \
            #a, (double)_a, #b, (double)_b); \
        g_testsFailed++; return; \
    } } while(0)

#define ASSERT_LT(a, b) do { \
    auto _a = (a); auto _b = (b); \
    if (!(_a < _b)) { \
        tellFailure(__FILE__, __LINE__, "%s (%f) not < %s (%f)", \
            #a, (double)_a, #b, (double)_b); \
        g_testsFailed++; return; \
    } } while(0)

#define PASS() do { g_testsPassed++; } while(0)
