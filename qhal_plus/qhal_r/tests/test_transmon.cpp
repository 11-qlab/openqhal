#include "qhal/transmon.hpp"
#include "harness.hpp"
using namespace qhal;
using namespace qtest;
int main() {
    const Mat S = liouvillian(250000.0, 150000.0, 0.0);
    Mat r(3,3); r(1,1)=cx{1,0};
    near("T1 decay at T1", std::real(idle(r, 250000.0, S)(1,1)), std::exp(-1.0), 1e-10);
    Mat coh(3,3); coh(0,1)=coh(1,0)=cx{0.5,0};
    near("T2 coherence at T2", std::abs(idle(coh, 150000.0, S)(0,1)), 0.5*std::exp(-1.0), 1e-9);
    const Mat U = propagator(std::vector<double>(2094, 0.15),
                             std::vector<double>(2094, 0.0), 0.0);
    near("weak pi pulse P1", std::norm(U(1,0)), 0.9960, 2e-3);
    return report("transmon");
}
