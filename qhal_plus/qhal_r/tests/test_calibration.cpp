#include "qhal/calibration.hpp"
#include "harness.hpp"
using namespace qhal;
using namespace qtest;
int main() {
    Truth tr;
    std::mt19937_64 rng(4242);
    std::vector<double> t;
    for (double v=0; v<=84.0; v+=2.0) t.push_back(v);
    near("Rabi recovery", fit_rabi(t, exp_rabi(0.15,t,tr,2000,rng)).freq, 0.15, 0.006);
    std::vector<double> t1;
    for (int k=0;k<15;++k) t1.push_back(600000.0*k/14.0);
    near("T1 recovery", fit_decay(t1, exp_t1(t1,tr,2000,rng)).tau, 250000.0, 25000.0);
    const Mat M = assignment_matrix(tr.e0, tr.e1, tr.leak_to_one);
    Mat r0(3,3); r0(0,0)=cx{1,0};
    near("readout from |0>", p_readout_one(r0,M), tr.e0, 1e-12);
    return report("calibration");
}
