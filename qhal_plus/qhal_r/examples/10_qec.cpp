// Repetition-code logical error
#include <cstdio>
#include "qhal/qec.hpp"
int main() {
    std::printf("p_leak  p_pauli   0L        1L\n");
    for (double L : {0.0, 4e-3, 8e-3})
        std::printf("%.0e   %.0e   %.6f  %.6f\n", L, 2e-3,
                    qhal::round_dm(L, 2e-3, 0), qhal::round_dm(L, 2e-3, 1));
}
