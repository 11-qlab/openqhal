// GHZ-4
#include <cstdio>
#include "qhal/backend.hpp"
int main() {
    qhal::Circuit c(4);
    c.h(0).cx(0, 1).cx(1, 2).cx(2, 3).measure_all();
    qhal::StatevectorBackend sv;
    const qhal::Result r = sv.run(c, 20000, 2);
    std::printf("P(0000)=%.4f P(1111)=%.4f\n", r.probability("0000"), r.probability("1111"));
}
