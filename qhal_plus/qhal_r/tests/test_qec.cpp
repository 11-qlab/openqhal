#include "qhal/qec.hpp"
#include "harness.hpp"
using namespace qhal;
using namespace qtest;
int main() {
    near("noiseless 0L", round_dm(0,0,0), 0.0, 1e-12);
    near("noiseless 1L", round_dm(0,0,1), 0.0, 1e-12);
    // values verified against QuTiP 5.4 (corpus_qec), not the Python suite
    near("A6 0L", round_dm(4e-3,2e-3,0), 0.010664830, 1e-8);
    near("A6 1L", round_dm(4e-3,2e-3,1), 0.060681869, 1e-8);
    truth("leakage asymmetry", round_dm(8e-3,2e-3,1) > 5.0*round_dm(8e-3,2e-3,0));
    return report("qec");
}
