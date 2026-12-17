// Bell state with depolarising and readout noise
#include <cstdio>
#include "qhal/backend.hpp"
int main() {
    qhal::Circuit c(2);
    c.h(0).cx(0, 1).measure_all();
    qhal::NoiseModel nm;
    nm.depol2 = 0.01; nm.readout_e0 = 0.01; nm.readout_e1 = 0.03;
    qhal::DensityMatrixBackend dm(nm);
    const qhal::Result r = dm.run(c, 20000, 1);
    std::printf("correlation=%.4f\n", r.probability("00") + r.probability("11"));
}
