// QASM reader: parsing, expression evaluation, gate inlining, round-trip.
#include "harness.hpp"
#include "qhal/qasm.hpp"
#include "qhal/transpile.hpp"
using namespace qhal;
using namespace qtest;
int main() {
    // angle expressions as Qiskit emits them
    near("pi", eval_angle("pi"), kPi, 1e-15);
    near("pi/2", eval_angle("pi/2"), kPi / 2, 1e-15);
    near("3*pi/4", eval_angle("3*pi/4"), 3 * kPi / 4, 1e-15);
    near("-pi/4", eval_angle("-pi/4"), -kPi / 4, 1e-15);
    near("nested", eval_angle("-(pi/2 + 0.5)*2"), -(kPi / 2 + 0.5) * 2, 1e-15);

    const Circuit c = parse_qasm(
        "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n"
        "qreg q[3];\ncreg meas[3];\n"
        "h q[0];\ncp(pi/2) q[1],q[0];\nsx q[2];\n"
        "measure q[0] -> meas[0];\nmeasure q[1] -> meas[1];\nmeasure q[2] -> meas[2];\n");
    truth("qasm qubits", c.num_qubits() == 3);
    truth("qasm gates", c.size() == 6);

    // a user-defined gate must be inlined
    const Circuit m = parse_qasm(
        "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[3];\ncreg c[3];\n"
        "gate ccx2 a,b,t { h t; cx b,t; tdg t; cx a,t; t t; cx b,t; tdg t;\n"
        " cx a,t; t b; t t; h t; cx a,b; t a; tdg b; cx a,b; }\n"
        "ccx2 q[0],q[1],q[2];\n");
    truth("inlined ccx gate count", m.size() == 15);

    // the inlined gate must equal a native CCX
    Circuit native(3);
    native.ccx(0, 1, 2);
    near("inlined ccx equals native",
         unitary_overlap(circuit_unitary(native), circuit_unitary(m)), 1.0, 1e-10);

    bool threw = false;
    try { parse_qasm("OPENQASM 2.0;\nqreg q[1];\nnotagate q[0];\n"); }
    catch (const std::exception&) { threw = true; }
    truth("unknown gate rejected", threw);

    threw = false;
    try { parse_qasm("OPENQASM 2.0;\nqreg q[1];\nh q[5];\n"); }
    catch (const std::exception&) { threw = true; }
    truth("out-of-range qubit rejected", threw);

    // round-trip: export then re-import must preserve the unitary
    Circuit orig(2);
    orig.h(0).cx(0, 1).rz(1, 0.4).t(0);
    const Circuit back = parse_qasm(orig.to_qasm());
    near("qasm round-trip", unitary_overlap(circuit_unitary(orig),
                                            circuit_unitary(back)), 1.0, 1e-10);
    return report("qasm");
}
