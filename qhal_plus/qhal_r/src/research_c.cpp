#include "qhal/research_c.h"

#include "qhal/pulse.hpp"
#include "qhal/qec.hpp"
#include "qhal/transmon.hpp"

using namespace qhal;

extern "C" {

double qhal_research_v1_logical_error(double p_leak, double p_pauli,
                                      int logical_one) {
    return round_dm(p_leak, p_pauli, logical_one ? 1 : 0);
}

int qhal_research_v1_pulse_metrics(int family, double T_ns, double beta,
                                   double detuning_MHz, double out[5]) {
    if (!out || T_ns <= 0.0) return 1;
    const char* names[4] = {"gaussian", "sech", "hann", "drag"};
    if (family < 0 || family > 3) return 2;
    const Pulse p = make_pulse(names[family], T_ns, beta);
    const Mat U = propagator(p.oi, p.oq, detuning_MHz * 2 * kPi / 1000.0);
    const Metrics m = metrics(U);
    out[0] = m.F_pro2;
    out[1] = m.F_avg2;
    out[2] = m.leakage;
    out[3] = m.p_coh;
    out[4] = m.P1;
    return 0;
}

int qhal_research_v1_t1_decay(double T1_ns, double T2_ns, double tau_ns,
                              double out_3x3[9]) {
    if (!out_3x3 || T1_ns <= 0.0) return 1;
    const Mat S = liouvillian(T1_ns, T2_ns, 0.0);
    Mat rho(3, 3);
    rho(1, 1) = cx{1.0, 0.0};
    const Mat r = idle(rho, tau_ns, S);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) out_3x3[i * 3 + j] = std::real(r(i, j));
    return 0;
}

}  // extern "C"
