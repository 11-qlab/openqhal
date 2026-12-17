// Grover search on 2 qubits
#include <cstdio>
#include "qhal/backend.hpp"
int main() {
    qhal::Circuit c(2);
    c.h(0).h(1).cz(0, 1).h(0).h(1).z(0).z(1).cz(0, 1).h(0).h(1).measure_all();
    qhal::StatevectorBackend sv;
    std::printf("P(11)=%.4f\n", sv.run(c, 20000, 4).probability("11"));
}
