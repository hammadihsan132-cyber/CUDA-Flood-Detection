// Tiny dependency-free unit-test framework (so the project needs no gtest).
#pragma once

#include <cmath>
#include <cstdio>
#include <exception>
#include <functional>
#include <string>
#include <vector>

namespace testing {

struct Case {
    std::string name;
    std::function<void()> fn;
};
inline std::vector<Case>& registry() {
    static std::vector<Case> r;
    return r;
}
struct Registrar {
    Registrar(const char* n, std::function<void()> f) { registry().push_back({n, std::move(f)}); }
};
struct Failure {
    std::string msg;
};

inline int runAll(const char* suite) {
    int failed = 0, passed = 0;
    std::printf("== %s: %zu test(s)\n", suite, registry().size());
    for (auto& c : registry()) {
        try {
            c.fn();
            ++passed;
            std::printf("[ PASS ] %s\n", c.name.c_str());
        } catch (const Failure& f) {
            ++failed;
            std::printf("[ FAIL ] %s\n         %s\n", c.name.c_str(), f.msg.c_str());
        } catch (const std::exception& e) {
            ++failed;
            std::printf("[ FAIL ] %s\n         unexpected exception: %s\n", c.name.c_str(), e.what());
        }
    }
    std::printf("== %s: %d passed, %d failed\n", suite, passed, failed);
    return failed == 0 ? 0 : 1;
}

}  // namespace testing

#define TEST(name)                                                         \
    static void test_##name();                                             \
    static testing::Registrar registrar_##name(#name, test_##name);        \
    static void test_##name()

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond))                                                                     \
            throw testing::Failure{std::string(__FILE__) + ":" + std::to_string(__LINE__) + \
                                   "  CHECK failed: " #cond};                            \
    } while (0)

#define CHECK_EQ(a, b)                                                                     \
    do {                                                                                   \
        const auto va__ = (a);                                                             \
        const auto vb__ = (b);                                                             \
        if (!(va__ == vb__))                                                               \
            throw testing::Failure{std::string(__FILE__) + ":" + std::to_string(__LINE__) +  \
                                   "  CHECK_EQ failed: " #a " == " #b "  (" +              \
                                   std::to_string(va__) + " vs " + std::to_string(vb__) + ")"}; \
    } while (0)

#define CHECK_THROWS(expr, ExType)                                                       \
    do {                                                                                 \
        bool thrown__ = false;                                                           \
        try {                                                                            \
            (void)(expr);                                                                \
        } catch (const ExType&) {                                                        \
            thrown__ = true;                                                             \
        }                                                                                \
        if (!thrown__)                                                                   \
            throw testing::Failure{std::string(__FILE__) + ":" + std::to_string(__LINE__) + \
                                   "  expected " #ExType " from: " #expr};               \
    } while (0)
