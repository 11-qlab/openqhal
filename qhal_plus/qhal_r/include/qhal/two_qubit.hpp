// Two-qutrit CZ model: a real gate instead of a hardcoded error budget.
//
// H_eff = H_static(q0) + H_static(q1) + (pi / (4 T_gate)) Z0 Z1
// with Z_eff = diag(1, -1, 0), so the computational states pick up the phases
// 0, 0, 0, pi (a CZ) and |2> is untouched by the ZZ term.
//
// The Hamiltonian is constant over the gate window, so the open-system
// evolution is a single matrix exponential of the 81x81 Liouvillian rather
// than a time-stepped integrator.  The channel is diagonal in the energy
// basis, but diagonal is not the same as population-only: dephasing lives in
// the off-diagonal entries, so a process fidelity needs all 16 computational
// operator inputs, not the four populations.  cz_process_fidelity does that.
#pragma once

#include <vector>

#include "qhal/matrix.hpp"
#include "qhal/transmon.hpp"

namespace qhal {

struct CzMetrics {
    double fidelity = 1.0;   // mean population left in the correct basis state
    double leakage = 0.0;    // population pushed out of the computational space
    double coherent = 0.0;   // process infidelity not explained by leakage
};

inline Mat cz_hamiltonian(double T_gate_ns, double alpha0 = kAlpha,
                          double alpha1 = kAlpha, double zeta = 1.0) {
    const Mat n3 = number_op(3);
    const Mat i3 = Mat::eye(3);
    const Mat a = n3 * (n3 - i3);
    Mat H = kron(a * (0.5 * alpha0), i3) + kron(i3, a * (0.5 * alpha1));
    // Z_eff = diag(1, -1, 0): |2> carries no ZZ phase
    Mat z(3, 3);
    z(0, 0) = cx{1, 0};
    z(1, 1) = cx{-1, 0};
    // zeta scales the ZZ coupling on its own, so a sweep over zeta is a
    // controlled intervention on the mechanism rather than on everything at once
    const double zz = zeta * kPi / (4.0 * T_gate_ns);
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

// The 81x81 channel for the driven CZ window, as a single exponential or as
// `substeps` equal pieces multiplied together.  The two must agree; if they do
// not, a feature found on the channel is not solver-stable.
inline Mat cr_channel(double T_gate_ns, double Omega, double delta, double J,
                      double T1 = 250000.0, double T2 = 150000.0,
                      double alpha = kAlpha, double zeta = 1.0, int substeps = 1) {
    const Mat i3 = Mat::eye(3);
    const Mat a = lowering(3);
    const Mat ad = dag(a);
    const Mat n3 = ad * a;
    Mat H = cz_hamiltonian(T_gate_ns, alpha, alpha, zeta);
    H = H + kron(n3, i3) * delta;
    H = H + (kron(ad, a) + kron(a, ad)) * J;
    H = H + kron(a + ad, i3) * (0.5 * Omega);
    const std::vector<Mat> L = cz_collapse(T1, T2, T1, T2);
    const Mat S = liouvillian_2q(H, L);
    const int n = std::max(1, substeps);
    const Mat base = expm(S * (T_gate_ns / static_cast<double>(n)));
    Mat E = base;
    for (int k = 1; k < n; ++k) E = base * E;   // base^n = exp(S T)
    return E;
}

inline CrMetrics cr_drive_error(double T_gate_ns, double Omega, double delta,
                                double J, double T1 = 250000.0,
                                double T2 = 150000.0, double alpha = kAlpha,
                                double zeta = 1.0, int substeps = 1) {
    const Mat E = cr_channel(T_gate_ns, Omega, delta, J, T1, T2, alpha, zeta, substeps);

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

// The four computational states in the 3x3 index space: |00>, |01>, |10>, |11>.
// cz_index(a, b) = 3a + b, so |11> is 4 and |10> is 3, not 2 and 3.
inline const int* cz_comp_states() {
    static const int s[4] = {0, 1, 3, 4};
    return s;
}

// Target unitaries on the computational subspace, in the order of
// cz_comp_states(): |00>, |01>, |10>, |11>, qubit 0 first.
inline void cz_target(cx u[4][4]) {
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) u[i][j] = cx{i == j ? 1.0 : 0.0, 0.0};
    u[3][3] = cx{-1.0, 0.0};
}

inline void cx_target(cx u[4][4]) {
    // control = qubit 0, so |10> and |11> swap
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) u[i][j] = cx{i == j ? 1.0 : 0.0, 0.0};
    u[2][2] = cx{0.0, 0.0};
    u[3][3] = cx{0.0, 0.0};
    u[3][2] = cx{1.0, 0.0};
    u[2][3] = cx{1.0, 0.0};
}

// Which single-qubit corrections the target is allowed to absorb.  A ZZ model
// leaves CZ * Z x Z, so ZOnly is enough; a ZX model leaves CX times arbitrary
// local rotations, which needs Any.
enum class LocalGroup { ZOnly, Any };

// Rz(a) Ry(b) Rz(c).
inline Mat u3(double a, double b, double c) {
    const double cb = std::cos(b / 2.0), sb = std::sin(b / 2.0);
    Mat r(2, 2);
    r(0, 0) = std::polar(1.0, -(a + c) / 2.0) * cb;
    r(0, 1) = std::polar(1.0, (c - a) / 2.0) * (-sb);
    r(1, 0) = std::polar(1.0, (a - c) / 2.0) * sb;
    r(1, 1) = std::polar(1.0, (a + c) / 2.0) * cb;
    return r;
}

// Entanglement fidelity of the 2-qubit channel E against a 4x4 target,
//   F_e = (1/d^2) sum_ij <i| U^dag E(|i><j|) U |j>,  d = 4,
// over all 16 computational operator inputs, maximised over single-qubit
// corrections on either side.
//
// The old `coherent` was 1 - p_correct - leakage, which counts only the
// population that left its own basis state.  A purely dephasing channel leaves
// every population exactly where it was, so that number is 0 for an error that
// destroys every coherence.  On the CZ model it under-reported by a factor of
// about 2.2 (T=100 ns: 0.0004 reported, 0.00087 measured).
inline double process_fidelity(const Mat& E, const cx U[4][4], LocalGroup group) {
    const int* st = cz_comp_states();
    // the channel applied to each of the 16 computational operator inputs
    Mat rho[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            Mat v(81, 1);
            v(st[i] * 9 + st[j], 0) = cx{1.0, 0.0};
            const Mat out = E * v;
            Mat r(9, 9);
            for (int a = 0; a < 9; ++a)
                for (int b = 0; b < 9; ++b) r(a, b) = out(a * 9 + b, 0);
            rho[i][j] = r;
        }
    auto fidelity = [&](const Mat& V) {
        Mat W(4, 4);
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b) {
                cx s{0.0, 0.0};
                for (int k = 0; k < 4; ++k) s += V(a, k) * U[k][b];
                W(a, b) = s;
            }
        cx acc{0.0, 0.0};
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) {
                cx t{0.0, 0.0};
                for (int k = 0; k < 4; ++k)
                    for (int l = 0; l < 4; ++l)
                        t += std::conj(W(k, i)) * rho[i][j](st[k], st[l]) * W(l, j);
                acc += t;
            }
        return std::real(acc) / 16.0;
    };

    double best = -2.0;
    if (group == LocalGroup::ZOnly) {
        auto vz = [](double p0, double p1) {
            Mat V(4, 4);
            double ph[4];
            for (int i = 0; i < 4; ++i)
                ph[i] = (i / 2 ? p0 : 0.0) + (i % 2 ? p1 : 0.0);
            for (int i = 0; i < 4; ++i) V(i, i) = std::polar(1.0, ph[i]);
            return V;
        };
        double b0 = 0.0, b1 = 0.0;
        const int n = 360;
        for (int k0 = 0; k0 < n; ++k0)
            for (int k1 = 0; k1 < n; ++k1) {
                const double f = fidelity(vz(2.0 * kPi * k0 / n, 2.0 * kPi * k1 / n));
                if (f > best) { best = f; b0 = 2.0 * kPi * k0 / n; b1 = 2.0 * kPi * k1 / n; }
            }
        const double step = 2.0 * kPi / n;
        for (int k0 = -20; k0 <= 20; ++k0)
            for (int k1 = -20; k1 <= 20; ++k1) {
                const double p0 = b0 + step * k0 / 20.0;
                const double p1 = b1 + step * k1 / 20.0;
                const double f = fidelity(vz(p0, p1));
                if (f > best) { best = f; b0 = p0; b1 = p1; }
            }
    } else {
        // coordinate descent over two Euler triples; the surface is smooth and
        // the optimum is reached from identity plus two offset starts
        const double starts[3][6] = {{0, 0, 0, 0, 0, 0},
                                     {0, kPi / 2, 0, 0, kPi / 2, 0},
                                     {kPi / 2, kPi / 2, 0, kPi / 2, kPi / 2, 0}};
        for (const auto& s : starts) {
            double th[6];
            for (int i = 0; i < 6; ++i) th[i] = s[i];
            auto build = [&]() {
                return kron(u3(th[0], th[1], th[2]), u3(th[3], th[4], th[5]));
            };
            double cur = fidelity(build());
            for (int pass = 0; pass < 4; ++pass) {
                for (int p = 0; p < 6; ++p) {
                    const double keep = th[p];
                    double bestp = keep, bestf = cur;
                    for (int k = 0; k < 24; ++k) {
                        th[p] = keep + 2.0 * kPi * k / 24.0;
                        const double f = fidelity(build());
                        if (f > bestf) { bestf = f; bestp = th[p]; }
                    }
                    th[p] = bestp;
                    cur = bestf;
                }
            }
            if (cur > best) best = cur;
        }
    }
    return std::max(0.0, std::min(1.0, best));
}

inline double cz_process_fidelity(const Mat& E) {
    cx U[4][4];
    cz_target(U);
    return process_fidelity(E, U, LocalGroup::ZOnly);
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
    m.coherent = std::max(0.0, 1.0 - cz_process_fidelity(E) - m.leakage);
    return m;
}

// ---------------------------------------------------------------------------
// Cross-resonance CX model
// ---------------------------------------------------------------------------
//
// H_eff = H_static(q0) + H_static(q1) + (pi / (4 T_gate)) Z0 X1
// with Z_eff = diag(1, -1, 0) and X_eff = |0><1| + |1><0| on the qutrit.
//
// exp(-i (pi/4) Z X) = CX times single-qubit rotations, which is why the
// process fidelity below maximises over LocalGroup::Any and not just Z.  |2>
// is untouched by the ZX term, so this model, like the CZ one, has no leakage
// of its own: its error comes from T1/T2.  That is the difference from
// cr_drive_error, which models a drive during the CZ window and is not a CX.
inline Mat cx_hamiltonian(double T_gate_ns, double alpha0 = kAlpha,
                          double alpha1 = kAlpha) {
    const Mat n3 = number_op(3);
    const Mat i3 = Mat::eye(3);
    const Mat a = n3 * (n3 - i3);
    Mat H = kron(a * (0.5 * alpha0), i3) + kron(i3, a * (0.5 * alpha1));
    Mat z(3, 3);
    z(0, 0) = cx{1, 0};
    z(1, 1) = cx{-1, 0};
    Mat x(3, 3);
    x(0, 1) = cx{1, 0};
    x(1, 0) = cx{1, 0};
    H = H + kron(z, x) * (kPi / (4.0 * T_gate_ns));
    return H;
}

// There is no p_correct here on purpose.  The ZX rotation is CX only up to
// single-qubit rotations, so population survival measured in the computational
// basis is 1/2 for a perfect gate and means nothing.  That is precisely why
// cr_drive_error's `coherent`, which is a population deficit, could not be read
// as a CX process error.
struct CxMetrics {
    double process_fidelity = 1.0;  // entanglement fidelity vs CX, up to local rotations
    double leakage = 0.0;           // population pushed out of the computational space
    double coherent = 0.0;          // 1 - process_fidelity - leakage
};

inline CxMetrics cx_gate(double T_gate_ns, double T1 = 250000.0,
                         double T2 = 150000.0, double alpha = kAlpha,
                         bool decoherence = true) {
    const Mat H = cx_hamiltonian(T_gate_ns, alpha, alpha);
    const std::vector<Mat> L =
        decoherence ? cz_collapse(T1, T2, T1, T2) : std::vector<Mat>{};
    const Mat E = expm(liouvillian_2q(H, L) * T_gate_ns);

    double leak = 0.0;
    for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b) {
            const int k = cz_index(a, b);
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
            }
            leak += 1.0 - inside;
        }

    cx U[4][4];
    cx_target(U);
    CxMetrics m;
    m.leakage = leak / 4.0;
    m.process_fidelity = process_fidelity(E, U, LocalGroup::Any);
    m.coherent = std::max(0.0, 1.0 - m.process_fidelity - m.leakage);
    return m;
}

}  // namespace qhal

