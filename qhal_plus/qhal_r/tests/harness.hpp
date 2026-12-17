// Minimal test harness shared by the per-module suites.
#pragma once
#include <cmath>
#include <cstdio>
#include <string>

namespace qtest {
inline int checks = 0;
inline int failures = 0;

inline void near(const char* what, double got, double want, double tol) {
    ++checks;
    if (!(std::abs(got - want) <= tol)) {
        ++failures;
        std::printf("FAIL %-44s got %.8g want %.8g\n", what, got, want);
    }
}
inline void truth(const char* what, bool ok) {
    ++checks;
    if (!ok) { ++failures; std::printf("FAIL %s\n", what); }
}
inline int report(const char* suite) {
    std::printf("%-16s %3d checks, %d failure%s\n", suite, checks, failures,
                failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
}  // namespace qtest
