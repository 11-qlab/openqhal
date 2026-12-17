// QFT of |000> is a uniform superposition
#include <cstdio>
#include "qhal/backend.hpp"
int main() {
    qhal::Circuit c(3);
    for (int q = 0; q < 3; ++q) {
        c.h(q);
        for (int k = q + 1; k < 3; ++k) c.rz(k, qhal::kPi / (1 << (k - q)));
    }
    c.measure_all();
    qhal::StatevectorBackend sv;
    const qhal::Result r = sv.run(c, 8000, 3);
    for (int i = 0; i < 8; ++i)
        std::printf("%s: %.4f\n", qhal::Circuit::format_bits(i, 3).c_str(),
                    r.probability(qhal::Circuit::format_bits(i, 3)));
}
