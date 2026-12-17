// Two-qutrit CZ model: a real gate instead of a hardcoded error budget.
//
// H_eff = H_static(q0) + H_static(q1) + (pi / (4 T_gate)) Z0 Z1
// with Z_eff = diag(1, -1, 0), so the computational states pick up the phases
// 0, 0, 0, pi (a CZ) and |2> is untouched by the ZZ term.
//
// The Hamiltonian is constant over the gate window, so the open-system
// evolution is a single matrix exponential of the 81x81 Liouvillian rather
// than a time-stepped integrator.  The channel is diagonal in the energy
// basis, so the process fidelity follows from the four computational inputs
// exactly.
#pragma once

#include <vector>

#include "qhal/matrix.hpp"
#include "qhal/transmon.hpp"

namespace qhal {

struct CzMetrics {
    double fidelity = 1.0;   // mean population left in the correct basis state
    double leakage = 0.0;    // population pushed out of the computational space
    double coherent = 0.0;   // the rest of the error
};

inline Mat cz_hamiltonian(double T_gate_ns, double alpha0 = kAlpha,
                          double alpha1 = kAlpha) {
    const Mat n3 = number_op(3);
    const Mat i3 = Mat::eye(3);
    const Mat a = n3 * (n3 - i3);
    Mat H = kron(a * (0.5 * alpha0), i3) + kron(i3, a * (0.5 * alpha1));
    // Z_eff = diag(1, -1, 0): |2> carries no ZZ phase
    Mat z(3, 3);
    z(0, 0) = cx{1, 0};
    z(1, 1) = cx{-1, 0};
    const double zz = kPi / (4.0 * T_gate_ns);
    H = H + kron(z, z) * zz;
    return H;
}

// 81x81 Liouvillian for d rho/dt = -i[H,rho] + sum L rho L^dag - 1/2{L^dag L,rho}
inline Mat liouvillian_2q(const Mat& H, const std::vector<Mat>& L) {
    std::vector<Mat> LdL;
    for (const auto& l : L) LdL.push_back(dag(l) * l);
    Mat S(81, 81);
    for (int k = 0; k < 81; ++k) {
        Mat E(9, 9);
        E(k / 9, k % 9) = cx{1.0, 0.0};
        Mat d = comm(H, E) * cx{0.0, -1.0};
        for (std::size_t j = 0; j < L.size(); ++j)
            d = d + L[j] * E * dag(L[j]) - (LdL[j] * E + E * LdL[j]) * 0.5;
        for (int i = 0; i < 9; ++i)
            for (int j = 0; j < 9; ++j) S(i * 9 + j, k) = d(i, j);
    }
    return S;
}

inline std::vector<Mat> cz_collapse(double T1a, double T2a, double T1b,
                                    double T2b) {
    const Mat i3 = Mat::eye(3);
    std::vector<Mat> out;
    for (const auto& l : collapse_ops(T1a, T2a)) out.push_back(kron(l, i3));
    for (const auto& l : collapse_ops(T1b, T2b)) out.push_back(kron(i3, l));
    return out;
}

// index of a two-qutrit computational state |ab>, a,b in {0,1}
inline int cz_index(int a, int b) { return a * 3 + b; }

// Cross-resonance drive on the control qubit during the gate window:
//   H += delta*n0 + J(a0^dag a1 + a0 a1^dag) + (Omega/2)(a0 + a0^dag)
// The drive is what couples population into |2>, so this is the only place
// the two-qubit layer can produce leakage.
struct CrMetrics {
    double p_correct = 1.0;  // probability of ending in the intended state
    double leakage = 0.0;
    double coherent = 0.0;
};

inline CrMetrics cr_drive_error(double T_gate_ns, double Omega, double delta,
                                double J, double T1 = 250000.0,
                                double T2 = 150000.0, double alpha = kAlpha) {
    const Mat i3 = Mat::eye(3);
    const Mat a = lowering(3);
    const Mat ad = dag(a);
    const Mat n3 = ad * a;

    Mat H = cz_hamiltonian(T_gate_ns, alpha, alpha);
    H = H + kron(n3, i3) * delta;
    H = H + (kron(ad, a) + kron(a, ad)) * J;
    H = H + kron(a + ad, i3) * (0.5 * Omega);

    const std::vector<Mat> L = cz_collapse(T1, T2, T1, T2);
    const Mat S = liouvillian_2q(H, L);
    const Mat E = expm(S * T_gate_ns);

    double corr = 0.0, leak = 0.0;
    for (int a0 = 0; a0 < 2; ++a0)
        for (int b0 = 0; b0 < 2; ++b0) {
            const int k = cz_index(a0, b0);
            Mat rho0(9, 9);
            rho0(k, k) = cx{1.0, 0.0};
            Mat v(81, 1);
            for (int i = 0; i < 9; ++i)
                for (int j = 0; j < 9; ++j) v(i * 9 + j, 0) = rho0(i, j);
            const Mat out = E * v;
            double inside = 0.0;
            for (int i = 0; i < 9; ++i) {
                const double p = std::real(out(i * 9 + i, 0));
                if (i / 3 < 2 && i % 3 < 2) inside += p;
                if (i == k) corr += p;
            }
            leak += 1.0 - inside;
        }
    CrMetrics m;
    m.p_correct = corr / 4.0;
    m.leakage = leak / 4.0;
    m.coherent = std::max(0.0, 1.0 - m.p_correct - m.leakage);
    return m;
}

inline CzMetrics cz_gate(double T_gate_ns, double T1 = 250000.0,
                         double T2 = 150000.0, double alpha = kAlpha,
                         bool decoherence = true) {
    const Mat H = cz_hamiltonian(T_gate_ns, alpha, alpha);
    const std::vector<Mat> L = decoherence
        ? cz_collapse(T1, T2, T1, T2) : std::vector<Mat>{};
    const Mat S = liouvillian_2q(H, L);
    const Mat E = expm(S * T_gate_ns);

    double fid = 0.0, leak = 0.0;
    for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b) {
            const int k = cz_index(a, b);
            Mat rho0(9, 9);
            rho0(k, k) = cx{1.0, 0.0};
            Mat v(81, 1);
            for (int i = 0; i < 9; ++i)
                for (int j = 0; j < 9; ++j) v(i * 9 + j, 0) = rho0(i, j);
            const Mat out = E * v;
            double stay = 0.0, inside = 0.0;
            for (int i = 0; i < 9; ++i) {
                const double p = std::real(out(i * 9 + i, 0));
                const int di = i / 3, dj = i % 3;
                if (di < 2 && dj < 2) inside += p;
                if (i == k) stay += p;
            }
            fid += stay;
            leak += 1.0 - inside;
        }
    CzMetrics m;
    m.fidelity = fid / 4.0;
    m.leakage = leak / 4.0;
    m.coherent = std::max(0.0, 1.0 - m.fidelity - m.leakage);
    return m;
}

}  // namespace qhal
