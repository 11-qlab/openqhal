#include "qhal/two_qubit.hpp"
#include "harness.hpp"
using namespace qhal;
using namespace qtest;
int main() {
    const CzMetrics closed = cz_gate(50.0, 0.0, 0.0, kAlpha, false);
    near("CZ closed fidelity", closed.fidelity, 1.0, 1e-9);
    near("CZ closed leakage", closed.leakage, 0.0, 1e-9);
    const CzMetrics open = cz_gate(350.0, 250000.0, 150000.0);
    near("CZ 350ns fidelity", open.fidelity, 0.9986, 2e-3);
    truth("CZ ZZ model has no leakage", open.leakage < 1e-9);
    const CrMetrics weak = cr_drive_error(350.0, 0.05, 0.0, 0.01);
    const CrMetrics strong = cr_drive_error(350.0, 0.40, 0.0, 0.01);
    truth("CR produces leakage", weak.leakage > 0.0);
    truth("stronger CR leaks more", strong.leakage > weak.leakage);
    near("CR leakage at 0.05", weak.leakage, 3.2e-4, 5e-5);

    // The validated CX model: a closed gate must reach process fidelity 1
    // against CX up to local rotations, and decoherence must cost fidelity
    // monotonically.  Population survival is deliberately not reported for
    // this model: a perfect ZX rotation leaves it at 1/2.
    const CxMetrics cx_closed = cx_gate(50.0, 250000.0, 150000.0, kAlpha, false);
    near("CX closed process fidelity", cx_closed.process_fidelity, 1.0, 1e-9);
    near("CX closed coherent", cx_closed.coherent, 0.0, 1e-9);
    truth("CX model has no leakage of its own", std::abs(cx_closed.leakage) < 1e-9);
    const CxMetrics cx_short = cx_gate(50.0);
    const CxMetrics cx_long = cx_gate(350.0);
    truth("CX open is below closed", cx_long.process_fidelity < cx_closed.process_fidelity);
    truth("CX error grows with gate time",
          cx_long.process_fidelity < cx_short.process_fidelity);
    near("CX 100ns process fidelity", cx_gate(100.0).process_fidelity, 0.999134, 1e-6);
    return report("two_qubit");
}
