#include "qhal/pulse.hpp"
#include "harness.hpp"
using namespace qhal;
using namespace qtest;
int main() {
    const Pulse p = make_pulse("drag", 6.0, 0.8);
    const Metrics m = metrics(propagator(p.oi, p.oq, 21.389*2*kPi/1000.0));
    near("DRAG P1", m.P1, 0.995156, 2e-5);
    near("DRAG F_avg2", m.F_avg2, 0.996776, 2e-5);
    near("DRAG leakage", m.leakage, 0.003895, 2e-5);
    truth("p_coh >= 0", m.p_coh >= 0.0);
    truth("F_cond <= 1", m.F_cond <= 1.0 + 1e-12);
    const Pulse g = make_pulse("gaussian", 6.0);
    near("gaussian F_avg2", metrics(propagator(g.oi, g.oq, 21.389*2*kPi/1000.0)).F_avg2,
         0.866214, 2e-5);
    return report("pulse");
}
