// Rabi / T1 / T2 / readout calibration, pulse-level, with finite shots.
#pragma once

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "qhal/matrix.hpp"
#include "qhal/pulse.hpp"
#include "qhal/transmon.hpp"

namespace qhal {

struct Truth {
    double T1 = 250000.0;    // ns
    double T2 = 150000.0;    // ns
    double delta = 0.05 * 2 * kPi / 1000.0;  // rad/ns
    double e0 = 0.010, e1 = 0.030, leak_to_one = 1.0;
};

inline Mat assignment_matrix(double e0, double e1, double leak_to_one) {
    Mat M(3, 2);
    M(0, 0) = cx{1 - e0, 0}; M(0, 1) = cx{e0, 0};
    M(1, 0) = cx{e1, 0};     M(1, 1) = cx{1 - e1, 0};
    M(2, 0) = cx{1 - leak_to_one, 0}; M(2, 1) = cx{leak_to_one, 0};
    return M;
}

inline double p_readout_one(const Mat& rho, const Mat& M) {
    double p[3] = {std::max(std::real(rho(0, 0)), 0.0),
                   std::max(std::real(rho(1, 1)), 0.0),
                   std::max(std::real(rho(2, 2)), 0.0)};
    const double s = p[0] + p[1] + p[2];
    if (s <= 0) return 0.0;
    double out = 0.0;
    for (int i = 0; i < 3; ++i) out += (p[i] / s) * std::real(M(i, 1));
    return out;
}

inline double sample_binom(double p, int shots, std::mt19937_64& rng) {
    p = std::min(std::max(p, 0.0), 1.0);
    std::binomial_distribution<int> d(shots, p);
    return static_cast<double>(d(rng)) / shots;
}

inline Pulse square_pulse(double amp, double duration, double dt = kDt) {
    const std::size_t n = std::max<std::size_t>(
        1, static_cast<std::size_t>(std::llround(duration / dt)));
    Pulse p;
    p.dt = dt;
    p.oi.assign(n, amp);
    p.oq.assign(n, 0.0);
    return p;
}

inline std::vector<double> exp_rabi(double amp, const std::vector<double>& durs,
                                    const Truth& tr, int shots,
                                    std::mt19937_64& rng) {
    const Mat M = assignment_matrix(tr.e0, tr.e1, tr.leak_to_one);
    std::vector<double> out;
    for (double d : durs) {
        Mat rho(3, 3);
        rho(0, 0) = cx{1.0, 0.0};
        const Pulse p = square_pulse(amp, d);
        rho = evolve_dm(rho, p.oi, p.oq, tr.T1, tr.T2, tr.delta);
        out.push_back(sample_binom(p_readout_one(rho, M), shots, rng));
    }
    return out;
}

inline std::vector<double> exp_t1(const std::vector<double>& delays,
                                  const Truth& tr, int shots,
                                  std::mt19937_64& rng, double pi_amp = 0.15,
                                  double pi_time = 20.944) {
    const Mat M = assignment_matrix(tr.e0, tr.e1, tr.leak_to_one);
    const Mat S = liouvillian(tr.T1, tr.T2, tr.delta);
    const Pulse pi = square_pulse(pi_amp, pi_time);
    Mat base(3, 3);
    base(0, 0) = cx{1.0, 0.0};
    base = evolve_dm(base, pi.oi, pi.oq, tr.T1, tr.T2, tr.delta);
    std::vector<double> out;
    for (double d : delays) {
        const Mat rho = idle(base, d, S);
        out.push_back(sample_binom(p_readout_one(rho, M), shots, rng));
    }
    return out;
}

// kind: "ramsey" or "echo".  sigma_qs adds quasi-static detuning noise that
// the echo refocuses and the Ramsey does not.
inline std::vector<double> exp_coherence(const std::vector<double>& taus,
                                         const Truth& tr,
                                         const std::string& kind,
                                         double sigma_qs, int draws, int shots,
                                         std::mt19937_64& rng,
                                         double pi_amp = 0.15,
                                         double pihalf = 10.472,
                                         double dt = 0.02,
                                         double final_phase = kPi) {
    const Mat M = assignment_matrix(tr.e0, tr.e1, tr.leak_to_one);
    const Pulse half = square_pulse(pi_amp, pihalf, dt);
    const Pulse pi = square_pulse(pi_amp, 2 * pihalf, dt);
    const bool echo = (kind == "echo");
    std::normal_distribution<double> g(0.0, 1.0);
    std::vector<double> out;
    for (double tau : taus) {
        double tot = 0.0;
        for (int d = 0; d < draws; ++d) {
            const double dq = sigma_qs > 0 ? sigma_qs * g(rng) : 0.0;
            const double dd = dq + tr.delta;
            const Mat S = liouvillian(tr.T1, tr.T2, dd);
            const Mat U = propagator(half.oi, half.oq, dd, dt);
            Mat rho(3, 3);
            rho(0, 0) = cx{1.0, 0.0};
            rho = U * rho * dag(U);
            if (echo) {
                rho = idle(rho, tau / 2, S);
                const Mat Up = propagator(pi.oi, pi.oq, dd, dt);
                rho = Up * rho * dag(Up);
                rho = idle(rho, tau / 2, S);
                std::vector<double> oi2(half.oi.size()), oq2(half.oq.size());
                for (std::size_t k = 0; k < half.oi.size(); ++k) {
                    oi2[k] = half.oi[k] * std::cos(final_phase)
                           - half.oq[k] * std::sin(final_phase);
                    oq2[k] = half.oi[k] * std::sin(final_phase)
                           + half.oq[k] * std::cos(final_phase);
                }
                const Mat U2 = propagator(oi2, oq2, dd, dt);
                rho = U2 * rho * dag(U2);
            } else {
                rho = idle(rho, tau, S);
                rho = U * rho * dag(U);
            }
            tot += p_readout_one(rho, M);
        }
        out.push_back(sample_binom(tot / draws, shots, rng));
    }
    return out;
}

// ---------------------------------------------------------------------
// estimators
// ---------------------------------------------------------------------

struct FitResult {
    double freq = 0.0;      // rad/ns for Rabi, cycles/ns for Ramsey
    double tau = 0.0;       // T1 / T2 / envelope width, ns
    double amp = 0.0;
};

// For each candidate frequency solve the linear part exactly.
inline FitResult grid_osc(const std::vector<double>& t,
                          const std::vector<double>& p,
                          const std::vector<double>& oms, double env_T = 0.0) {
    FitResult best;
    double bestres = 1e300;
    for (double om : oms) {
        std::vector<std::vector<double>> A(t.size(), std::vector<double>(3));
        std::vector<double> b(t.size());
        for (std::size_t k = 0; k < t.size(); ++k) {
            const double env = env_T > 0 ? std::exp(-(t[k] / env_T) * (t[k] / env_T)) : 1.0;
            A[k][0] = env * std::cos(om * t[k]);
            A[k][1] = env * std::sin(om * t[k]);
            A[k][2] = 1.0;
            b[k] = p[k];
        }
        const std::vector<double> c = lstsq(A, b);
        double res = 0.0;
        for (std::size_t k = 0; k < t.size(); ++k) {
            const double m = A[k][0] * c[0] + A[k][1] * c[1] + c[2];
            res += (m - p[k]) * (m - p[k]);
        }
        if (res < bestres) {
            bestres = res;
            best.freq = om;
            best.amp = std::hypot(c[0], c[1]);
            best.tau = env_T;
        }
    }
    return best;
}

inline double median_dt(const std::vector<double>& t) {
    std::vector<double> d;
    for (std::size_t k = 1; k < t.size(); ++k) d.push_back(t[k] - t[k - 1]);
    std::sort(d.begin(), d.end());
    return d[d.size() / 2];
}

inline FitResult fit_rabi(const std::vector<double>& t,
                          const std::vector<double>& p) {
    const double om_max = 0.9 * kPi / median_dt(t);
    std::vector<double> oms;
    for (int k = 0; k < 1200; ++k)
        oms.push_back(1e-3 + (om_max - 1e-3) * k / 1199.0);
    return grid_osc(t, p, oms);
}

inline FitResult fit_decay(const std::vector<double>& t,
                           const std::vector<double>& p) {
    // grid over the time constant, linear solve for amplitude and offset
    FitResult best;
    double bestres = 1e300;
    const double tmax = t.back();
    for (int k = 0; k < 800; ++k) {
        const double T = tmax * 0.02 * std::pow(500.0, k / 799.0);
        std::vector<std::vector<double>> A(t.size(), std::vector<double>(2));
        std::vector<double> b(t.size());
        for (std::size_t m = 0; m < t.size(); ++m) {
            A[m][0] = std::exp(-t[m] / T);
            A[m][1] = 1.0;
            b[m] = p[m];
        }
        const std::vector<double> c = lstsq(A, b);
        double res = 0.0;
        for (std::size_t m = 0; m < t.size(); ++m) {
            const double mm = A[m][0] * c[0] + c[1];
            res += (mm - p[m]) * (mm - p[m]);
        }
        if (res < bestres) { bestres = res; best.tau = T; best.amp = c[0]; }
    }
    return best;
}

inline FitResult fit_ramsey(const std::vector<double>& t,
                            const std::vector<double>& p) {
    const double om_max = 0.9 * kPi / median_dt(t);
    std::vector<double> oms;
    for (int k = 0; k < 700; ++k)
        oms.push_back(1e-5 + (om_max - 1e-5) * k / 699.0);
    FitResult best;
    double bestres = 1e300;
    for (int j = 0; j < 200; ++j) {
        const double T = 200.0 * std::pow(1e4, j / 199.0);  // 200 ns .. 2 ms
        const FitResult r = grid_osc(t, p, oms, T);
        // grid_osc does not report the residual, so recompute it
        double res = 0.0;
        std::vector<std::vector<double>> A(t.size(), std::vector<double>(3));
        std::vector<double> b(t.size());
        for (std::size_t k = 0; k < t.size(); ++k) {
            const double env = std::exp(-(t[k] / T) * (t[k] / T));
            A[k][0] = env * std::cos(r.freq * t[k]);
            A[k][1] = env * std::sin(r.freq * t[k]);
            A[k][2] = 1.0;
            b[k] = p[k];
        }
        const std::vector<double> c = lstsq(A, b);
        for (std::size_t k = 0; k < t.size(); ++k) {
            const double m = A[k][0] * c[0] + A[k][1] * c[1] + c[2];
            res += (m - p[k]) * (m - p[k]);
        }
        if (res < bestres) {
            bestres = res;
            best.freq = r.freq;
            best.tau = T;
            best.amp = std::hypot(c[0], c[1]);
        }
    }
    return best;
}

}  // namespace qhal
