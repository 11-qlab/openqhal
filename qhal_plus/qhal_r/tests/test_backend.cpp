#include "qhal/backend.hpp"
#include "harness.hpp"
using namespace qhal;
using namespace qtest;
int main() {
    Circuit bell(2); bell.h(0).cx(0,1).measure_all();
    StatevectorBackend sv;
    const Result r = sv.run(bell, 20000, 12345);
    near("P(00)", r.probability("00"), 0.5, 0.02);
    near("P(11)", r.probability("11"), 0.5, 0.02);
    truth("seeded reproducible", sv.run(bell,20000,12345).counts == r.counts);
    NoiseModel nm; nm.depol2 = 0.05;
    DensityMatrixBackend dm(nm);
    const double corr = dm.run(bell,20000,7).probability("00")
                      + dm.run(bell,20000,7).probability("11");
    truth("noise lowers correlation", corr < 0.99 && corr > 0.7);
    // A reset before the first measurement takes the statevector fast path.
    // That path handed the RESET op to apply_gate, which threw, so this case
    // had no coverage until now.  Both backends must return zero every time.
    Circuit rst(1, 1); rst.x(0).reset(0).measure(0, 0);
    near("statevector reset P(0)", sv.run(rst, 2000, 7).probability("0"), 1.0, 1e-9);
    near("density-matrix reset P(0)", dm.run(rst, 2000, 7).probability("0"), 1.0, 1e-9);
    // Resetting half a Bell pair must leave the other qubit mixed.  The
    // statevector fast path used to draw one trajectory and reuse it for
    // every shot, so all 4000 shots came back identical.
    Circuit half(2, 2); half.h(0).cx(0, 1).reset(0); half.measure_all();
    const Result hs = sv.run(half, 4000, 11);
    double top = 0.0;
    for (const auto& kv : hs.counts)
        top = std::max(top, static_cast<double>(kv.second));
    truth("bell reset leaves one qubit mixed", top / 4000.0 < 0.6);
    return report("backend");
}
