// The C entry points must agree with the C++ ones, and the pulse metrics
// must reproduce the Python golden values.
#include <cmath>
#include <cstdio>
#include "qhal/research_c.h"

int main() {
    int fail = 0;
    auto near = [&](const char* w, double got, double want, double tol) {
        if (std::abs(got - want) > tol) {
            std::printf("FAIL %s got %.8g want %.8g\n", w, got, want);
            ++fail;
        }
    };
    near("C logical error 0L", qhal_research_v1_logical_error(4e-3, 2e-3, 0),
         0.010660, 5e-5);
    near("C logical error 1L", qhal_research_v1_logical_error(4e-3, 2e-3, 1),
         0.060680, 5e-5);

    double m[5];
    if (qhal_research_v1_pulse_metrics(3, 6.0, 0.8, 21.389, m) != 0) {
        std::printf("FAIL pulse metrics returned an error\n");
        ++fail;
    }
    near("C DRAG F_avg2", m[1], 0.996776, 2e-5);
    near("C DRAG leakage", m[2], 0.003895, 2e-5);
    if (qhal_research_v1_pulse_metrics(9, 6.0, 0.0, 0.0, m) == 0) {
        std::printf("FAIL bad family was accepted\n");
        ++fail;
    }

    double r[9];
    qhal_research_v1_t1_decay(250000.0, 150000.0, 250000.0, r);
    near("C T1 decay", r[4], std::exp(-1.0), 1e-9);

    std::printf("C API: %s\n", fail ? "FAILURES" : "all checks passed");
    return fail ? 1 : 0;
}
