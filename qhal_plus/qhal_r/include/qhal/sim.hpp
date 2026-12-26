// Exact simulators: statevector and density matrix, with measurement and noise.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "qhal/circuit.hpp"
#include "qhal/matrix.hpp"

namespace qhal {

// ---------------------------------------------------------------------
// 2x2 gate matrices
// ---------------------------------------------------------------------
inline Mat g1(GateKind k, double th = 0.0) {
    const cx I{0.0, 1.0};
    Mat m(2, 2);
    switch (k) {
        case GateKind::H:
            m(0, 0) = m(0, 1) = m(1, 0) = cx{1 / std::sqrt(2.0), 0};
            m(1, 1) = cx{-1 / std::sqrt(2.0), 0};
            break;
        case GateKind::X: m(0, 1) = m(1, 0) = cx{1, 0}; break;
        case GateKind::Y: m(0, 1) = cx{0, -1}; m(1, 0) = I; break;
        case GateKind::Z: m(0, 0) = cx{1, 0}; m(1, 1) = cx{-1, 0}; break;
        case GateKind::S: m(0, 0) = cx{1, 0}; m(1, 1) = I; break;
        case GateKind::Sdg: m(0, 0) = cx{1, 0}; m(1, 1) = cx{0, -1}; break;
        case GateKind::T:
            m(0, 0) = cx{1, 0};
            m(1, 1) = std::polar(1.0, kPi / 4);
            break;
        case GateKind::Tdg:
            m(0, 0) = cx{1, 0};
            m(1, 1) = std::polar(1.0, -kPi / 4);
            break;
        case GateKind::RX: {
            const double c = std::cos(th / 2), s = std::sin(th / 2);
            m(0, 0) = m(1, 1) = cx{c, 0};
            m(0, 1) = cx{0, -s};
            m(1, 0) = cx{0, -s};
            break;
        }
        case GateKind::RY: {
            const double c = std::cos(th / 2), s = std::sin(th / 2);
            m(0, 0) = m(1, 1) = cx{c, 0};
            m(0, 1) = cx{-s, 0};
            m(1, 0) = cx{s, 0};
            break;
        }
        case GateKind::RZ:
            m(0, 0) = std::polar(1.0, -th / 2);
            m(1, 1) = std::polar(1.0, th / 2);
            break;
        default:
            throw std::runtime_error("not a single-qubit gate");
    }
    return m;
}

// ---------------------------------------------------------------------
// statevector primitives
// ---------------------------------------------------------------------
using State = std::vector<cx>;

inline State basis_state(int n, int index) {
    State s(std::size_t{1} << n, cx{0.0, 0.0});
    s[index] = cx{1.0, 0.0};
    return s;
}

inline void apply_1q(State& psi, const Mat& m, int q, int n) {
    const std::size_t dim = std::size_t{1} << n;
    const std::size_t bit = std::size_t{1} << (n - 1 - q);
    for (std::size_t i = 0; i < dim; ++i) {
        if (i & bit) continue;                 // handle the pair once
        const std::size_t j = i | bit;
        const cx a = psi[i], b = psi[j];
        psi[i] = m(0, 0) * a + m(0, 1) * b;
        psi[j] = m(1, 0) * a + m(1, 1) * b;
    }
}

inline void apply_controlled(State& psi, const Mat& m, int c, int t, int n) {
    const std::size_t dim = std::size_t{1} << n;
    const std::size_t cb = std::size_t{1} << (n - 1 - c);
    const std::size_t tb = std::size_t{1} << (n - 1 - t);
    for (std::size_t i = 0; i < dim; ++i) {
        if (!(i & cb) || (i & tb)) continue;
        const std::size_t j = i | tb;
        const cx a = psi[i], b = psi[j];
        psi[i] = m(0, 0) * a + m(0, 1) * b;
        psi[j] = m(1, 0) * a + m(1, 1) * b;
    }
}

inline void apply_swap(State& psi, int a, int b, int n) {
    const std::size_t dim = std::size_t{1} << n;
    const std::size_t ba = std::size_t{1} << (n - 1 - a);
    const std::size_t bb = std::size_t{1} << (n - 1 - b);
    for (std::size_t i = 0; i < dim; ++i) {
        if (!(i & ba) || (i & bb)) continue;
        const std::size_t j = (i | bb) & ~ba;
        std::swap(psi[i], psi[j]);
    }
}

inline void apply_ccx(State& psi, int a, int b, int t, int n) {
    const std::size_t dim = std::size_t{1} << n;
    const std::size_t ba = std::size_t{1} << (n - 1 - a);
    const std::size_t bb = std::size_t{1} << (n - 1 - b);
    const std::size_t bt = std::size_t{1} << (n - 1 - t);
    for (std::size_t i = 0; i < dim; ++i) {
        if (!(i & ba) || !(i & bb) || (i & bt)) continue;
        std::swap(psi[i], psi[i | bt]);
    }
}

inline void apply_gate(State& psi, const Gate& g, int n) {
    switch (g.kind) {
        case GateKind::CX: apply_controlled(psi, g1(GateKind::X), g.qubits[0], g.qubits[1], n); break;
        case GateKind::CZ: apply_controlled(psi, g1(GateKind::Z), g.qubits[0], g.qubits[1], n); break;
        case GateKind::CP: {
            Mat ph(2, 2);
            ph(0, 0) = cx{1.0, 0.0};
            ph(1, 1) = std::polar(1.0, g.params[0]);
            apply_controlled(psi, ph, g.qubits[0], g.qubits[1], n);
            break;
        }
        case GateKind::SWAP: apply_swap(psi, g.qubits[0], g.qubits[1], n); break;
        case GateKind::CCX: apply_ccx(psi, g.qubits[0], g.qubits[1], g.qubits[2], n); break;
        case GateKind::BARRIER: break;
        default:
            apply_1q(psi, g1(g.kind, g.params.empty() ? 0.0 : g.params[0]),
                     g.qubits[0], n);
    }
}

// Probability of measuring 1 on qubit q (n = number of qubits).
inline double prob_one(const State& psi, int q, int n) {
    const std::size_t bit = std::size_t{1} << (n - 1 - q);
    double p = 0.0;
    for (std::size_t i = 0; i < psi.size(); ++i)
        if (i & bit) p += std::norm(psi[i]);
    return p;
}

// Sample and collapse. Returns the outcome.
inline int measure_qubit(State& psi, int q, int n, std::mt19937_64& rng) {
    const double p1 = prob_one(psi, q, n);
    std::bernoulli_distribution coin(p1);
    const int out = coin(rng) ? 1 : 0;
    const std::size_t bit = std::size_t{1} << (n - 1 - q);
    double keep = 0.0;
    for (std::size_t i = 0; i < psi.size(); ++i)
        if ((i & bit) ? (out == 1) : (out == 0)) keep += std::norm(psi[i]);
    if (keep <= 0) throw std::runtime_error("measurement on a zero-probability branch");
    const double norm = 1.0 / std::sqrt(keep);
    for (std::size_t i = 0; i < psi.size(); ++i) {
        const bool one = (i & bit) != 0;
        if ((one && out == 0) || (!one && out == 1)) psi[i] = cx{0.0, 0.0};
        else psi[i] *= norm;
    }
    return out;
}

inline void reset_qubit(State& psi, int q, int n, std::mt19937_64& rng) {
    if (measure_qubit(psi, q, n, rng) == 1) apply_1q(psi, g1(GateKind::X), q, n);
}

// ---------------------------------------------------------------------
// density-matrix primitives (n <= 8)
// ---------------------------------------------------------------------
struct Dm {
    int n = 0;
    Mat rho;

    explicit Dm(int nq) : n(nq), rho(std::size_t{1} << nq, std::size_t{1} << nq) {}
};

// Project a density matrix onto a measurement outcome and renormalise.
// Used by the per-shot path, which is the only correct way to simulate a
// mid-circuit measurement: the state really does collapse.
inline void dm_project(Dm& s, int q, int outcome) {
    const std::size_t dim = s.rho.r;
    const std::size_t bit = std::size_t{1} << (s.n - 1 - q);
    double keep = 0.0;
    for (std::size_t i = 0; i < dim; ++i) {
        const bool one = (i & bit) != 0;
        if ((outcome == 1) != one) {
            for (std::size_t j = 0; j < dim; ++j) {
                s.rho(i, j) = cx{0.0, 0.0};
                s.rho(j, i) = cx{0.0, 0.0};
            }
        } else {
            keep += std::real(s.rho(i, i));
        }
    }
    if (keep <= 0.0) return;
    const double f = 1.0 / keep;
    for (std::size_t i = 0; i < dim; ++i)
        for (std::size_t j = 0; j < dim; ++j) s.rho(i, j) *= f;
}

// Unconditional reset of one qubit: rho -> |0><0| (x) Tr_q(rho).
//
// This is NOT dm_project(q, 0).  Projection keeps the outcome-0 branch and
// renormalises it, so it leaves the other qubits conditioned on the
// measurement, and it returns the matrix untouched when all the population
// sits in |1>.  Reset has to move the |1> population into |0> instead.
inline void dm_reset(Dm& s, int q) {
    const std::size_t dim = s.rho.r;
    const std::size_t bit = std::size_t{1} << (s.n - 1 - q);
    for (std::size_t i = 0; i < dim; ++i) {
        if (i & bit) continue;
        const std::size_t j = i | bit;
        s.rho(i, i) += std::real(s.rho(j, j));
        s.rho(j, j) = cx{0.0, 0.0};
    }
    for (std::size_t i = 0; i < dim; ++i) {
        if (!(i & bit)) continue;
        for (std::size_t j = 0; j < dim; ++j) {
            s.rho(i, j) = cx{0.0, 0.0};
            s.rho(j, i) = cx{0.0, 0.0};
        }
    }
}

inline void dm_apply_1q(Dm& s, const Mat& m, int q, bool left) {
    const std::size_t dim = s.rho.r;
    const std::size_t bit = std::size_t{1} << (s.n - 1 - q);
    Mat out(dim, dim);
    for (std::size_t i = 0; i < dim; ++i) {
        const int a = (i & bit) ? 1 : 0;
        for (int b = 0; b < 2; ++b) {
            const cx o = left ? m(a, b) : m(b, a);
            if (o == cx{0.0, 0.0}) continue;
            const std::size_t j = (i & ~bit) | (b ? bit : 0);
            if (left)
                for (std::size_t k = 0; k < dim; ++k) out(i, k) += o * s.rho(j, k);
            else
                for (std::size_t k = 0; k < dim; ++k) out(k, i) += s.rho(k, j) * o;
        }
    }
    s.rho = out;
}

inline void dm_conjugate(Dm& s, const Mat& m, int q) {
    dm_apply_1q(s, m, q, true);
    dm_apply_1q(s, dag(m), q, false);
}

// Apply an arbitrary k-qubit unitary to a density matrix: rho -> U rho U^dag.
//
// The two-qubit gates below used to be applied as a sum of projector branches,
// which is a *dephasing channel*, not a unitary: it drops the coherence
// between the control-0 and control-1 subspaces.  Measurement distributions in
// the computational basis are unchanged by that, so every distribution-based
// test passed while the state itself was wrong.  Anything sensitive to
// coherence - tomography, RB, a Bell state's off-diagonals - sees it at once.
inline void dm_apply_unitary(Dm& s, const Mat& u, const std::vector<int>& qs) {
    const int k = static_cast<int>(qs.size());
    const std::size_t dim = s.rho.r;
    const std::size_t sub = std::size_t{1} << k;
    std::vector<std::size_t> bits(static_cast<std::size_t>(k));
    for (int b = 0; b < k; ++b)
        bits[static_cast<std::size_t>(b)] = std::size_t{1} << (s.n - 1 - qs[static_cast<std::size_t>(b)]);

    Mat full(dim, dim);
    for (std::size_t i = 0; i < dim; ++i) {
        std::size_t si = 0;
        for (int b = 0; b < k; ++b)
            si = (si << 1) | ((i & bits[static_cast<std::size_t>(b)]) ? 1u : 0u);
        for (std::size_t sj = 0; sj < sub; ++sj) {
            const cx v = u(si, sj);
            if (v == cx{0.0, 0.0}) continue;
            std::size_t j = i;
            for (int b = 0; b < k; ++b) {
                const bool on = ((sj >> (k - 1 - b)) & 1) != 0;
                j = on ? (j | bits[static_cast<std::size_t>(b)])
                       : (j & ~bits[static_cast<std::size_t>(b)]);
            }
            full(i, j) += v;
        }
    }
    Mat udag(dim, dim);
    for (std::size_t i = 0; i < dim; ++i)
        for (std::size_t j = 0; j < dim; ++j) udag(i, j) = std::conj(full(j, i));
    s.rho = full * s.rho * udag;
}

// The 4x4 matrix of a two-qubit gate.
inline Mat g2(GateKind k, double th = 0.0) {
    Mat m(4, 4);
    switch (k) {
        case GateKind::CX:
            m(0,0)=cx{1,0}; m(1,1)=cx{1,0}; m(2,3)=cx{1,0}; m(3,2)=cx{1,0};
            break;
        case GateKind::CZ:
            m(0,0)=cx{1,0}; m(1,1)=cx{1,0}; m(2,2)=cx{1,0}; m(3,3)=cx{-1,0};
            break;
        case GateKind::CP:
            m(0,0)=cx{1,0}; m(1,1)=cx{1,0}; m(2,2)=cx{1,0};
            m(3,3)=std::polar(1.0, th);
            break;
        default:   // SWAP
            m(0,0)=cx{1,0}; m(1,2)=cx{1,0}; m(2,1)=cx{1,0}; m(3,3)=cx{1,0};
            break;
    }
    return m;
}

inline void dm_apply_gate(Dm& s, const Gate& g) {
    if (g.kind == GateKind::CX || g.kind == GateKind::CZ ||
        g.kind == GateKind::CP || g.kind == GateKind::SWAP) {
        const double th = g.params.empty() ? 0.0 : g.params[0];
        dm_apply_unitary(s, g2(g.kind, th), g.qubits);
        return;
    }
    if (g.kind == GateKind::CCX) {
        // 15-gate decomposition; every gate below is handled above
        const int a = g.qubits[0], b = g.qubits[1], t = g.qubits[2];
        auto one = [&](GateKind k, int q) {
            Gate gg{k, {q}, {}, -1};
            dm_apply_gate(s, gg);
        };
        auto two = [&](GateKind k, int x, int y) {
            Gate gg{k, {x, y}, {}, -1};
            dm_apply_gate(s, gg);
        };
        one(GateKind::H, t);
        two(GateKind::CX, b, t);
        one(GateKind::Tdg, t);
        two(GateKind::CX, a, t);
        one(GateKind::T, t);
        two(GateKind::CX, b, t);
        one(GateKind::Tdg, t);
        two(GateKind::CX, a, t);
        one(GateKind::T, b);
        one(GateKind::T, t);
        one(GateKind::H, t);
        two(GateKind::CX, a, b);
        one(GateKind::T, a);
        one(GateKind::Tdg, b);
        two(GateKind::CX, a, b);
        return;
    }
    dm_conjugate(s, g1(g.kind, g.params.empty() ? 0.0 : g.params[0]), g.qubits[0]);
}

inline void dm_depolarize(Dm& s, int q, double p) {
    if (p <= 0) return;
    Dm acc(s.n);
    auto add = [&](const Dm& t, double w) {
        for (std::size_t i = 0; i < acc.rho.d.size(); ++i) acc.rho.d[i] += t.rho.d[i] * w;
    };
    add(s, 1.0 - p);
    for (GateKind k : {GateKind::X, GateKind::Y, GateKind::Z}) {
        Dm t = s;
        dm_conjugate(t, g1(k), q);
        add(t, p / 3.0);
    }
    s = acc;
}

inline void dm_amplitude_damping(Dm& s, int q, double gamma) {
    if (gamma <= 0) return;
    Mat k0(2, 2), k1(2, 2);
    k0(0, 0) = cx{1, 0};
    k0(1, 1) = cx{std::sqrt(1 - gamma), 0};
    k1(0, 1) = cx{std::sqrt(gamma), 0};
    Dm acc(s.n);
    auto add = [&](const Dm& t) {
        for (std::size_t i = 0; i < acc.rho.d.size(); ++i) acc.rho.d[i] += t.rho.d[i];
    };
    Dm t0 = s; dm_conjugate(t0, k0, q); add(t0);
    Dm t1 = s; dm_conjugate(t1, k1, q); add(t1);
    s = acc;
}

inline void dm_dephase(Dm& s, int q, double lam) {
    if (lam <= 0) return;
    Dm acc(s.n);
    Mat k0(2, 2), k1(2, 2);
    k0(0, 0) = cx{1, 0};
    k0(1, 1) = cx{std::sqrt(1 - lam), 0};
    k1(1, 1) = cx{std::sqrt(lam), 0};
    Dm t0 = s; dm_conjugate(t0, k0, q);
    Dm t1 = s; dm_conjugate(t1, k1, q);
    for (std::size_t i = 0; i < acc.rho.d.size(); ++i)
        acc.rho.d[i] = t0.rho.d[i] + t1.rho.d[i];
    s = acc;
}

}  // namespace qhal
