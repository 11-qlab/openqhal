// Three-level transmon: operators, Hamiltonian, Lindblad, propagation.
//
// Conventions (rad/ns, ns), identical to the Python suite:
//   H(t) = (alpha/2) n(n-1) + delta n
//          + (Omega_I/2)(a + a^dag) + i (Omega_Q/2)(a - a^dag)
//   a    = |0><1| + sqrt(2)|1><2|
//   L1   = sqrt(1/T1) a
//   Lphi = sqrt(gamma_phi/2)(2n - I),  gamma_phi = 1/T2 - 1/(2 T1)
#pragma once

#include <cmath>
#include <vector>

#include "qhal/matrix.hpp"

namespace qhal {

inline constexpr double kAlpha = -0.33 * 2.0 * kPi;  // rad/ns
inline constexpr double kDt = 0.01;                  // ns

inline Mat lowering(int n = 3) {
    Mat a(n, n);
    for (int i = 0; i < n - 1; ++i) a(i, i + 1) = cx{std::sqrt(i + 1.0), 0.0};
    return a;
}

inline Mat number_op(int n = 3) {
    Mat a = lowering(n);
    return dag(a) * a;
}

struct Ops3 {
    Mat a, ad, n, h0, x, y, i3;
    Ops3() {
        a = lowering(3);
        ad = dag(a);
        n = ad * a;
        i3 = Mat::eye(3);
        h0 = (n * (n - i3)) * (0.5 * kAlpha);
        x = a + ad;
        y = (a - ad) * cx{0.0, 1.0};
    }
};

inline const Ops3& ops3() {
    static const Ops3 o;
    return o;
}

inline Mat hamiltonian(double oi, double oq, double delta) {
    const Ops3& o = ops3();
    return o.h0 + o.n * delta + o.x * (0.5 * oi) + o.y * (0.5 * oq);
}

inline std::vector<Mat> collapse_ops(double T1, double T2) {
    const Ops3& o = ops3();
    std::vector<Mat> L;
    if (T1 > 0.0) L.push_back(o.a * std::sqrt(1.0 / T1));
    if (T2 > 0.0) {
        const double gphi = (T1 > 0.0) ? std::max(1.0 / T2 - 0.5 / T1, 0.0)
                                       : 1.0 / T2;
        if (gphi > 0.0) {
            Mat sz = o.n * 2.0 - o.i3;
            L.push_back(sz * std::sqrt(0.5 * gphi));
        }
    }
    return L;
}

inline Mat lindblad_rhs(const Mat& rho, const Mat& H,
                        const std::vector<Mat>& L,
                        const std::vector<Mat>& LdL) {
    Mat d = comm(H, rho) * cx{0.0, -1.0};
    for (std::size_t k = 0; k < L.size(); ++k) {
        d = d + L[k] * rho * dag(L[k])
              - (LdL[k] * rho + rho * LdL[k]) * 0.5;
    }
    return d;
}

// Unitary propagator of a short drive segment (decoherence during a ~10 ns
// pulse at T1 = 250 us is 4e-5, so the pulse is treated as closed).
inline Mat propagator(const std::vector<double>& oi,
                      const std::vector<double>& oq,
                      double delta = 0.0, double dt = kDt) {
    Mat U = Mat::eye(3);
    const std::size_t n = oi.size();
    for (std::size_t k = 0; k < n; ++k) {
        // same quadrature as the Python suite: start, midpoint, end
        const Mat H1 = hamiltonian(oi[k], oq[k], delta);
        double mi = oi[k], mq = oq[k], ei = oi[k], eq = oq[k];
        if (k + 1 < n) {
            mi = 0.5 * (oi[k] + oi[k + 1]);
            mq = 0.5 * (oq[k] + oq[k + 1]);
            ei = oi[k + 1];
            eq = oq[k + 1];
        }
        const Mat H2 = hamiltonian(mi, mq, delta);
        const Mat H4 = hamiltonian(ei, eq, delta);
        const Mat k1 = H1 * U * cx{0.0, -1.0};
        const Mat k2 = H2 * (U + k1 * (0.5 * dt)) * cx{0.0, -1.0};
        const Mat k3 = H2 * (U + k2 * (0.5 * dt)) * cx{0.0, -1.0};
        const Mat k4 = H4 * (U + k3 * dt) * cx{0.0, -1.0};
        U = U + (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (dt / 6.0);
    }
    return U;
}

// 9x9 superoperator for the undriven evolution, column-stacked vec(rho).
inline Mat liouvillian(double T1, double T2, double delta = 0.0) {
    const std::vector<Mat> L = collapse_ops(T1, T2);
    std::vector<Mat> LdL;
    for (const auto& l : L) LdL.push_back(dag(l) * l);
    const Mat H = hamiltonian(0.0, 0.0, delta);
    Mat S(9, 9);
    for (int k = 0; k < 9; ++k) {
        Mat E(3, 3);
        E(k / 3, k % 3) = cx{1.0, 0.0};
        const Mat r = lindblad_rhs(E, H, L, LdL);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) S(i * 3 + j, k) = r(i, j);
    }
    return S;
}

// Exact free evolution for an arbitrary wait, via the matrix exponential.
inline Mat idle(const Mat& rho, double tau, const Mat& S) {
    if (tau <= 0.0) return rho;
    Mat v(9, 1);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) v(i * 3 + j, 0) = rho(i, j);
    const Mat e = expm(S * tau) * v;
    Mat out(3, 3);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) out(i, j) = e(i * 3 + j, 0);
    return hermitize(out);
}

// RK4 with Lindblad during a driven segment.
inline Mat evolve_dm(Mat rho, const std::vector<double>& oi,
                     const std::vector<double>& oq, double T1, double T2,
                     double delta = 0.0, double dt = kDt) {
    const std::vector<Mat> L = collapse_ops(T1, T2);
    std::vector<Mat> LdL;
    for (const auto& l : L) LdL.push_back(dag(l) * l);
    for (std::size_t k = 0; k < oi.size(); ++k) {
        const Mat H = hamiltonian(oi[k], oq[k], delta);
        const Mat k1 = lindblad_rhs(rho, H, L, LdL);
        const Mat k2 = lindblad_rhs(rho + k1 * (0.5 * dt), H, L, LdL);
        const Mat k3 = lindblad_rhs(rho + k2 * (0.5 * dt), H, L, LdL);
        const Mat k4 = lindblad_rhs(rho + k3 * dt, H, L, LdL);
        rho = rho + (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (dt / 6.0);
    }
    return hermitize(rho);
}

}  // namespace qhal
