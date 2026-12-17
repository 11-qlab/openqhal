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
    return report("two_qubit");
}
