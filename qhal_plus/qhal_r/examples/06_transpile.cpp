// Transpile and route a CX onto a line
#include <cstdio>
#include "qhal/transpile.hpp"
int main() {
    qhal::Circuit c(3);
    c.h(0).cx(0, 2);
    qhal::TranspileOptions o;
    o.route = true;
    o.coupling = qhal::CouplingMap::line(3);
    const qhal::TranspileResult t = qhal::transpile(c, o);
    std::printf("%d -> %d gates, %d swaps\n", t.gates_before, t.gates_after,
                t.swaps_inserted);
    std::printf("overlap after undoing the layout: %.12f\n",
                qhal::unitary_overlap(qhal::circuit_unitary(c),
                                      qhal::circuit_unitary(t.circuit)));
}
