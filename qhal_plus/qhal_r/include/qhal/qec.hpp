// Five-qutrit repetition code with the corrected syndrome circuit.
//
// Single-qubit operators are applied through structured contractions
// (O(3^6) each) rather than dense 243x243 products, which is what keeps a
// syndrome round at roughly the cost of the NumPy version.
#pragma once

#include <array>
#include <cmath>
#include <vector>

#include "qhal/matrix.hpp"

namespace qhal {

inline constexpr int kN = 5, kL = 3, kDim = 243;

inline int idx5(int a, int b, int c, int d, int e) {
    return ((a * 3 + b) * 3 + c) * 9 + d * 3 + e;
}

inline void digits5(int i, std::array<int, 5>& out) {
    for (int k = 4; k >= 0; --k) { out[k] = i % 3; i /= 3; }
}

inline int from_digits(const std::array<int, 5>& d) {
    int v = 0;
    for (int k = 0; k < 5; ++k) v = v * 3 + d[k];
    return v;
}

// (op (x) I) rho  (left=true)  or  rho (op (x) I)  (left=false) on qubit q.
inline Mat apply_1q(const Mat& rho, const Mat& op, int q, bool left) {
    Mat out(kDim, kDim);
    std::array<int, 5> d{};
    for (int i = 0; i < kDim; ++i) {
        digits5(i, d);
        std::array<int, 5> src = d;
        const int a = d[q];              // output digit is fixed by the row
        for (int b = 0; b < 3; ++b) {
            src[q] = b;
            const int si = from_digits(src);
            if (left) {
                const cx o = op(a, b);   // (op (x) I) rho
                if (o == cx{0.0, 0.0}) continue;
                for (int j = 0; j < kDim; ++j) out(i, j) += o * rho(si, j);
            } else {
                const cx o = op(b, a);   // rho (op (x) I), M_{k,i} = op(d_k, d_i)
                if (o == cx{0.0, 0.0}) continue;
                for (int j = 0; j < kDim; ++j) out(j, i) += rho(j, si) * o;
            }
        }
    }
    return out;
}

inline Mat embed_1q(const Mat& op, int q) {
    Mat out = Mat::eye(kDim);
    std::array<int, 5> d{};
    for (int i = 0; i < kDim; ++i) {
        digits5(i, d);
        for (int j = 0; j < kDim; ++j) {
            std::array<int, 5> e{};
            digits5(j, e);
            bool same = true;
            for (int k = 0; k < 5; ++k)
                if (k != q && d[k] != e[k]) { same = false; break; }
            if (same) out(i, j) = op(d[q], e[q]);
        }
    }
    return out;
}

inline Mat cnot9(double eta = 0.0) {
    const double a = std::sqrt(1.0 - eta), b = std::sqrt(eta);
    Mat U(9, 9);
    U(0, 0) = U(1, 1) = U(2, 2) = cx{1.0, 0.0};
    U(4, 3) = U(3, 4) = U(5, 5) = cx{1.0, 0.0};
    U(6, 6) = cx{a, 0.0}; U(7, 6) = cx{b, 0.0};
    U(7, 7) = cx{a, 0.0}; U(6, 7) = cx{-b, 0.0};
    U(8, 8) = cx{1.0, 0.0};
    return U;
}

inline Mat embed_2q(const Mat& U9, int qc, int qt) {
    Mat U(kDim, kDim);
    std::array<int, 5> d{};
    for (int in = 0; in < kDim; ++in) {
        digits5(in, d);
        const int tq = d[qc] * 3 + d[qt];
        for (int o = 0; o < 9; ++o) {
            const cx v = U9(o, tq);
            if (v == cx{0.0, 0.0}) continue;
            std::array<int, 5> e = d;
            e[qc] = o / 3;
            e[qt] = o % 3;
            U(from_digits(e), in) = v;
        }
    }
    return U;
}

struct QecState {
    Mat leak3, leak3dl;            // 3x3 L and L^dag L (apply_1q takes 3x3)
    Mat leak[5], leak_dl[5];       // embedded copies, kept for reference
    Mat x[5], y[5], z[5];          // Pauli channels, embedded (unused: structured)
    Mat x3, y3, z3;                // 3x3 Paulis for structured application
    Mat pairs[4];
    Mat k0[2], k1[2];              // readout Kraus on ancilla 3 and 4

    QecState() {
        Mat l(3, 3); l(2, 1) = cx{1.0, 0.0};
        const Mat ld = dag(l) * l;
        leak3 = l; leak3dl = ld;
        for (int q = 0; q < 5; ++q) {
            leak[q] = embed_1q(l, q);
            leak_dl[q] = embed_1q(ld, q);
        }
        Mat x2(2, 2); x2(0, 1) = x2(1, 0) = cx{1.0, 0.0};
        Mat z2(2, 2); z2(0, 0) = cx{1.0, 0.0}; z2(1, 1) = cx{-1.0, 0.0};
        Mat y2 = x2 * z2 * cx{0.0, 1.0};
        auto lift = [](const Mat& m) {
            Mat o(3, 3);
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 2; ++j) o(i, j) = m(i, j);
            o(2, 2) = cx{1.0, 0.0};
            return o;
        };
        x3 = lift(x2); y3 = lift(y2); z3 = lift(z2);

        const int pl[4][2] = {{0, 3}, {1, 3}, {1, 4}, {2, 4}};
        for (int k = 0; k < 4; ++k)
            pairs[k] = embed_2q(cnot9(0.0), pl[k][0], pl[k][1]);

        const double s2 = 1.0 / std::sqrt(2.0);
        Mat m0(3, 3), m1(3, 3);
        m0(0, 0) = cx{1.0, 0.0}; m0(2, 2) = cx{s2, 0.0};
        m1(1, 1) = cx{1.0, 0.0}; m1(2, 2) = cx{s2, 0.0};
        k0[0] = embed_1q(m0, 3); k1[0] = embed_1q(m1, 3);
        k0[1] = embed_1q(m0, 4); k1[1] = embed_1q(m1, 4);
    }
};

inline const QecState& qec_state() {
    static const QecState s;
    return s;
}

inline Mat leak_rhs(const Mat& r, double g) {
    const QecState& s = qec_state();
    Mat d(kDim, kDim);
    for (int q = 0; q < 5; ++q) {
        const Mat lr = apply_1q(r, s.leak3, q, true);
        const Mat lrl = apply_1q(lr, dag(s.leak3), q, false);
        const Mat c1 = apply_1q(r, s.leak3dl, q, true);
        const Mat c2 = apply_1q(r, s.leak3dl, q, false);
        d = d + (lrl - (c1 + c2) * 0.5) * g;
    }
    return d;
}

inline Mat evolve_leakage(const Mat& rho, double p_leak, double T_gate,
                          int steps = 4) {
    if (p_leak <= 0.0) return rho;
    const double g = p_leak / T_gate;
    const double dt = T_gate / steps;
    Mat cur = rho;
    for (int it = 0; it < steps; ++it) {
        const Mat k1 = leak_rhs(cur, g);
        const Mat k2 = leak_rhs(cur + k1 * (0.5 * dt), g);
        const Mat k3 = leak_rhs(cur + k2 * (0.5 * dt), g);
        const Mat k4 = leak_rhs(cur + k3 * dt, g);
        cur = cur + (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (dt / 6.0);
    }
    return hermitize(cur);
}

inline Mat apply_pauli(const Mat& rho, int q, double p) {
    if (p <= 0.0) return rho;
    const QecState& s = qec_state();
    auto conj = [&](const Mat& op) {
        return apply_1q(apply_1q(rho, op, q, true), dag(op), q, false);
    };
    return rho * (1.0 - p)
         + (conj(s.x3) + conj(s.y3) + conj(s.z3)) * (p / 3.0);
}

inline int decode_syndrome(int a0, int a1);

// Round with an arbitrary data codeword and an arbitrary target projector.
// data_vec and proj_vec are 27-dimensional vectors on the data register;
// the ancillas start in |00> and the projector acts as the identity there.
inline double round_dm_general(double p_leak, double p_pauli,
                               const std::vector<cx>& data_vec,
                               const std::vector<cx>& proj_vec,
                               double T_gate = 6.0) {
    const QecState& s = qec_state();
    Mat rho(kDim, kDim);
    for (int i = 0; i < 27; ++i) {
        if (data_vec[i] == cx{0.0, 0.0}) continue;
        for (int j = 0; j < 27; ++j) {
            if (data_vec[j] == cx{0.0, 0.0}) continue;
            rho(i * 9, j * 9) = data_vec[i] * std::conj(data_vec[j]);
        }
    }
    for (int k = 0; k < 4; ++k) {
        rho = evolve_leakage(rho, p_leak, T_gate);
        rho = s.pairs[k] * rho * dag(s.pairs[k]);
        for (int q = 0; q < 3; ++q) rho = apply_pauli(rho, q, p_pauli);
    }
    // P = |proj><proj| (x) I_9
    auto p_ok = [&](const Mat& r) {
        cx acc{0.0, 0.0};
        for (int a = 0; a < 27; ++a) {
            if (proj_vec[a] == cx{0.0, 0.0}) continue;
            for (int b = 0; b < 27; ++b) {
                if (proj_vec[b] == cx{0.0, 0.0}) continue;
                cx blk{0.0, 0.0};
                for (int k = 0; k < 9; ++k) blk += r(b * 9 + k, a * 9 + k);
                acc += std::conj(proj_vec[a]) * proj_vec[b] * blk;
            }
        }
        return std::real(acc);
    };
    double total = 0.0;
    for (int a0 = 0; a0 < 2; ++a0) {
        for (int a1 = 0; a1 < 2; ++a1) {
            const Mat& Ma0 = (a0 == 0) ? s.k0[0] : s.k1[0];
            const Mat& Ma1 = (a1 == 0) ? s.k0[1] : s.k1[1];
            const Mat Ma = Ma0 * Ma1;
            Mat rp = Ma * rho * dag(Ma);
            const double p = std::real(trace(rp));
            if (p < 1e-12) continue;
            rp = rp * (1.0 / p);
            const int c = decode_syndrome(a0, a1);
            if (c >= 0)
                rp = apply_1q(apply_1q(rp, s.x3, c, true), dag(s.x3), c, false);
            total += p * (1.0 - p_ok(rp));
        }
    }
    return total;
}

inline int decode_syndrome(int a0, int a1) {
    if (a0 == 1 && a1 == 0) return 0;
    if (a0 == 0 && a1 == 1) return 2;
    if (a0 == 1 && a1 == 1) return 1;
    return -1;
}

// One syndrome round. logical_one selects |000> or |111>.
inline double round_dm(double p_leak, double p_pauli, int logical_one = 0,
                       double T_gate = 6.0) {
    const QecState& s = qec_state();
    Mat rho(kDim, kDim);
    const int base = logical_one ? idx5(1, 1, 1, 0, 0) : 0;
    rho(base, base) = cx{1.0, 0.0};

    for (int k = 0; k < 4; ++k) {
        rho = evolve_leakage(rho, p_leak, T_gate);
        rho = s.pairs[k] * rho * dag(s.pairs[k]);
        for (int q = 0; q < 3; ++q) rho = apply_pauli(rho, q, p_pauli);
    }

    double total = 0.0;
    for (int a0 = 0; a0 < 2; ++a0) {
        for (int a1 = 0; a1 < 2; ++a1) {
            const Mat& Ma0 = (a0 == 0) ? s.k0[0] : s.k1[0];
            const Mat& Ma1 = (a1 == 0) ? s.k0[1] : s.k1[1];
            const Mat Ma = Ma0 * Ma1;
            Mat rp = Ma * rho * dag(Ma);
            const double p = std::real(trace(rp));
            if (p < 1e-12) continue;
            rp = rp * (1.0 / p);
            const int c = decode_syndrome(a0, a1);
            if (c >= 0) {
                const Mat& X = (c == 0) ? s.x3 : (c == 1 ? s.y3 : s.z3);
                (void)X;
                // structured X correction on the data qubit
                rp = apply_1q(apply_1q(rp, s.x3, c, true), dag(s.x3), c, false);
            }
            double ok = 0.0;
            for (int k = 0; k < 9; ++k) ok += std::real(rp(base + k, base + k));
            total += p * (1.0 - ok);
        }
    }
    return total;
}

}  // namespace qhal
