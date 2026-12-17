// Per-gate pulse budget on a transmon
#include <cstdio>
#include "qhal/pulse_backend.hpp"
int main() {
    qhal::PulseConfig cfg;
    for (double th : {qhal::kPi / 2, qhal::kPi}) {
        const qhal::GateBudget b = qhal::measure_rotation(th, cfg);
        std::printf("theta=%.4f leakage=%.6f coherent=%.6f F=%.6f\n", th,
                    b.leakage, b.coherent, b.fidelity);
    }
}
