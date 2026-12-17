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
    return report("backend");
}
