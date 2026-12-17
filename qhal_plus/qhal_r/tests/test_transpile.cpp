#include "qhal/transpile.hpp"
#include "harness.hpp"
using namespace qhal;
using namespace qtest;
int main() {
    TranspileOptions o;
    for (GateKind k : {GateKind::H, GateKind::X, GateKind::Y, GateKind::Z,
                       GateKind::S, GateKind::T}) {
        Circuit c(1); c.append(Gate{k,{0},{},-1});
        const TranspileResult t = transpile(c, o);
        near(gate_name(k), unitary_overlap(circuit_unitary(c), circuit_unitary(t.circuit)), 1.0, 1e-10);
    }
    { Circuit c(2); c.swap(0,1); const auto t=transpile(c,o);
      near("swap", unitary_overlap(circuit_unitary(c), circuit_unitary(t.circuit)), 1.0, 1e-10); }
    { Circuit c(3); c.ccx(0,1,2); const auto t=transpile(c,o);
      near("ccx", unitary_overlap(circuit_unitary(c), circuit_unitary(t.circuit)), 1.0, 1e-10); }
    return report("transpile");
}
