#include "qhal/sim.hpp"
#include "harness.hpp"
using namespace qhal;
using namespace qtest;
static State run(const Circuit& c){ State s=basis_state(c.num_qubits(),0);
  for(const auto& g:c.ops()) if(gate_is_unitary(g.kind)) apply_gate(s,g,c.num_qubits());
  return s; }
int main() {
    Circuit h(1); h.h(0);
    near("H|0> amp", std::abs(run(h)[0]), 1/std::sqrt(2.0), 1e-12);
    Circuit bell(2); bell.h(0).cx(0,1);
    const State b = run(bell);
    near("Bell 00", std::abs(b[0]), 1/std::sqrt(2.0), 1e-12);
    near("Bell 11", std::abs(b[3]), 1/std::sqrt(2.0), 1e-12);
    Circuit ghz(3); ghz.h(0).cx(0,1).cx(1,2);
    near("GHZ 111", std::abs(run(ghz)[7]), 1/std::sqrt(2.0), 1e-12);
    near("H^2 = I", std::abs((g1(GateKind::H)*g1(GateKind::H))(0,0) - cx{1,0}), 0.0, 1e-12);
    return report("sim");
}
