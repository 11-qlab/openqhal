// Pulse families and the leakage / coherent-error split.
#pragma once

#include <cmath>
#include <string>
#include <vector>

#include "qhal/transmon.hpp"

namespace qhal {

struct Pulse {
    std::vector<double> oi, oq;
    double dt = kDt;
    std::size_t size() const { return oi.size(); }
};

struct FourierCoeffs {
    std::vector<double> a, b, q;
    double beta = 0.0;
};

inline double pi_amplitude(double T, double sigma) {
    const double erfarg = T / (2.0 * sigma * std::sqrt(2.0));
    // erf via the complementary error function of the standard library
    return kPi / (sigma * std::sqrt(2.0 * kPi) * std::erf(erfarg));
}

inline Pulse make_pulse(const std::string& kind, double T, double beta = 0.0,
                        const FourierCoeffs* coeffs = nullptr, int K = 2,
                        double dt = kDt) {
    const std::size_t n = static_cast<std::size_t>(std::llround(T / dt));
    Pulse p;
    p.dt = dt;
    p.oi.assign(n, 0.0);
    p.oq.assign(n, 0.0);
    const double sigma = T / 6.0;

    auto gauss = [&](double t) {
        return std::exp(-((t - 0.5 * T) * (t - 0.5 * T)) / (2.0 * sigma * sigma));
    };
    auto dgauss = [&](double t) {
        const double d = t - 0.5 * T;
        return -d / (sigma * sigma) * std::exp(-(d * d) / (2.0 * sigma * sigma));
    };

    if (kind == "gaussian" || kind == "drag") {
        const double A = pi_amplitude(T, sigma);
        for (std::size_t k = 0; k < n; ++k) {
            const double t = (static_cast<double>(k) + 0.5) * dt;
            p.oi[k] = A * gauss(t);
            if (kind == "drag") p.oq[k] = (beta / kAlpha) * A * dgauss(t);
        }
    } else if (kind == "sech") {
        const double A = kPi / (0.4904 * T);
        for (std::size_t k = 0; k < n; ++k) {
            const double t = (static_cast<double>(k) + 0.5) * dt;
            p.oi[k] = A / std::cosh(6.0 / T * (t - 0.5 * T));
        }
    } else if (kind == "hann") {
        const double A = 2.0 * kPi / T;
        for (std::size_t k = 0; k < n; ++k) {
            const double t = (static_cast<double>(k) + 0.5) * dt;
            p.oi[k] = A * 0.5 * (1.0 - std::cos(2.0 * kPi * t / T));
        }
    } else if (kind == "fourier") {
        if (!coeffs) throw std::runtime_error("fourier needs coefficients");
        const double A = pi_amplitude(T, sigma);
        std::vector<double> raw(n, 0.0);
        for (std::size_t k = 0; k < n; ++k) {
            const double t = (static_cast<double>(k) + 0.5) * dt;
            double mod = 1.0;
            for (int m = 1; m <= K; ++m) {
                mod += coeffs->a[m - 1] * std::cos(2.0 * kPi * m * t / T);
                mod += coeffs->b[m - 1] * std::sin(2.0 * kPi * m * t / T);
            }
            raw[k] = A * gauss(t) * mod;
        }
        double area = 0.0;                     // trapezoid, as np.trapezoid
        for (std::size_t k = 0; k + 1 < n; ++k)
            area += 0.5 * (raw[k] + raw[k + 1]) * dt;
        for (std::size_t k = 0; k < n; ++k) p.oi[k] = raw[k] * (kPi / area);
        // DRAG derivative term plus the Fourier quadrature
        for (std::size_t k = 0; k < n; ++k) {
            const std::size_t km = (k == 0) ? 0 : k - 1;
            const std::size_t kp = (k + 1 < n) ? k + 1 : k;
            const double doi = (p.oi[kp] - p.oi[km]) / ((kp - km) * dt);
            const double t = (static_cast<double>(k) + 0.5) * dt;
            double q = (coeffs->beta / kAlpha) * doi;
            for (int m = 1; m <= K; ++m)
                q += coeffs->q[m - 1] * A * std::cos(2.0 * kPi * m * t / T);
            p.oq[k] = q;
        }
        return p;
    } else {
        throw std::runtime_error("unknown pulse family: " + kind);
    }

    double area = 0.0;                         // trapezoid, as np.trapezoid
    for (std::size_t k = 0; k + 1 < n; ++k)
        area += 0.5 * (p.oi[k] + p.oi[k + 1]) * dt;
    if (area > 0.0)
        for (auto& v : p.oi) v *= kPi / area;
    return p;
}

struct Metrics {
    double F_pro2 = 0.0;   // |Tr(X^dag U2)|^2 / 4
    double F_avg2 = 0.0;   // (2 F_pro2 + 1)/3
    double leakage = 0.0;  // population outside the computational subspace
    double P1 = 0.0;       // |U_10|^2, the repo's state-transfer metric
    double F_cond = 0.0;   // leakage-free coherent fidelity
    double p_coh = 0.0;    // 1 - F_cond, equivalent depolarising rate
};

// target defaults to X (a pi pulse).  Pass a different 2x2 target to score
// a rotation by another angle.
inline Metrics metrics(const Mat& U, const Mat& target = Mat()) {
    cx tr{0.0, 0.0};
    if (target.r == 2) {
        // Tr(V^dag U2) = sum_ij conj(V_ij) U2_ij  (element-wise)
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j) tr += std::conj(target(i, j)) * U(i, j);
    } else {
        tr = U(0, 1) + U(1, 0);
    }
    const double tr2 = std::norm(tr);
    double norm = 0.0;
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) norm += std::norm(U(i, j));

    Metrics m;
    m.F_pro2 = tr2 / 4.0;
    m.F_avg2 = (2.0 * m.F_pro2 + 1.0) / 3.0;
    m.leakage = 1.0 - norm / 2.0;
    m.P1 = std::norm(U(1, 0));
    m.F_cond = tr2 / std::max(2.0 * norm, 1e-15);
    m.p_coh = std::min(std::max(1.0 - m.F_cond, 0.0), 1.0);
    return m;
}

}  // namespace qhal
