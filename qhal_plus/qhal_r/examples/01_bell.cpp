// Bell state on the ideal backend
#include <cstdio>
#include "qhal/backend.hpp"
int main() {
    qhal::Circuit c(2);
    c.h(0).cx(0, 1).measure_all();
    qhal::StatevectorBackend sv;
    const qhal::Result r = sv.run(c, 20000, 1);
    std::printf("P(00)=%.4f P(11)=%.4f\n", r.probability("00"), r.probability("11"));
}
