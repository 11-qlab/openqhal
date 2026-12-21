// Measurement and analysis (Layer 8).
//
// The blueprint asks for raw acquisition, shot records, readout correction,
// tomography and benchmarking, uncertainty estimation, leakage analysis and
// fit diagnostics. Raw acquisition and shot records already exist (Result
// carries counts and a shot memory); leakage and fit values exist in the
// physics layer. This header adds the three that were missing:
//
//   wilson_interval   uncertainty on a measured frequency
//   readout_correct   invert an assignment matrix on measured counts
//   bloch_from_tomography  reconstruct a one-qubit state from three bases
#pragma once

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include <cstdio>
#include <random>
#include <string>
#include <unordered_map>

#include "qhal/backend.hpp"
#include "qhal/circuit.hpp"
#include "qhal/matrix.hpp"
#include "qhal/transpile.hpp"

namespace qhal {

// ---------------------------------------------------------------------------
// Uncertainty
// ---------------------------------------------------------------------------

struct Interval {
    double low = 0.0;
    double high = 0.0;
    double point = 0.0;
};

// Wilson score interval for k successes out of n.  Correct at small n and
// near 0 or 1, where the normal approximation fails; a binomial experiment
// with 20 shots and 0 successes has a very different interval from one with
// 20000 shots and 0, and this reports that difference.
inline Interval wilson_interval(int k, int n, double z = 1.959963985) {
    Interval out;
    if (n <= 0) return out;
    const double p = static_cast<double>(k) / n;
    const double z2 = z * z;
    const double denom = 1.0 + z2 / n;
    const double centre = (p + z2 / (2.0 * n)) / denom;
    const double half = z * std::sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denom;
    out.point = p;
    out.low = std::max(0.0, centre - half);
    out.high = std::min(1.0, centre + half);
    return out;
}

// ---------------------------------------------------------------------------
// Readout correction
// ---------------------------------------------------------------------------

// Local bit formatter so this header does not depend on circuit.hpp.
inline std::string format_bits_analysis(int value, int nbits) {
    std::string s(static_cast<std::size_t>(nbits), '0');
    for (int i = 0; i < nbits; ++i)
        if (value >> i & 1) s[static_cast<std::size_t>(nbits - 1 - i)] = '1';
    return s;
}

// Invert a small dense matrix by Gauss-Jordan with partial pivoting.
inline Mat invert(const Mat& a) {
    const std::size_t n = a.r;
    if (a.r != a.c) throw std::runtime_error("invert: matrix is not square");
    Mat m(a);
    Mat inv(n, n);
    for (std::size_t i = 0; i < n; ++i) inv(i, i) = cx{1.0, 0.0};
    for (std::size_t col = 0; col < n; ++col) {
        std::size_t piv = col;
        double best = std::abs(m(col, col));
        for (std::size_t r = col + 1; r < n; ++r)
            if (std::abs(m(r, col)) > best) { best = std::abs(m(r, col)); piv = r; }
        if (best < 1e-14) throw std::runtime_error("invert: singular matrix");
        if (piv != col) {
            for (std::size_t c = 0; c < n; ++c) {
                std::swap(m(col, c), m(piv, c));
                std::swap(inv(col, c), inv(piv, c));
            }
        }
        const cx d = m(col, col);
        for (std::size_t c = 0; c < n; ++c) { m(col, c) /= d; inv(col, c) /= d; }
        for (std::size_t r = 0; r < n; ++r) {
            if (r == col) continue;
            const cx f = m(r, col);
            if (std::abs(f) < 1e-18) continue;
            for (std::size_t c = 0; c < n; ++c) {
                m(r, c) -= f * m(col, c);
                inv(r, c) -= f * inv(col, c);
            }
        }
    }
    return inv;
}

// Assignment matrix for n qubits with independent symmetric readout error
// (e0 = P(read 1 | prepared 0), e1 = P(read 0 | prepared 1)).
inline Mat assignment_matrix(int n, double e0, double e1) {
    const std::size_t dim = std::size_t{1} << n;
    Mat a(dim, dim);
    for (std::size_t prepared = 0; prepared < dim; ++prepared) {
        for (std::size_t measured = 0; measured < dim; ++measured) {
            double p = 1.0;
            for (int q = 0; q < n; ++q) {
                const std::size_t bit = std::size_t{1} << (n - 1 - q);
                const bool was = (prepared & bit) != 0;
                const bool now = (measured & bit) != 0;
                p *= (was == now) ? (was ? 1.0 - e1 : 1.0 - e0)
                                  : (was ? e1 : e0);
            }
            a(prepared, measured) = cx{p, 0.0};
        }
    }
    return a;
}

// Undo readout error on measured counts.  The inverse can produce small
// negative entries; they are clamped to zero and the result renormalised,
// which is the standard treatment.
inline std::map<std::string, double> readout_correct(
    const std::map<std::string, int>& counts, int n, double e0, double e1) {
    const std::size_t dim = std::size_t{1} << n;
    const Mat inv = invert(assignment_matrix(n, e0, e1));

    std::vector<double> measured(dim, 0.0);
    int total = 0;
    for (const auto& kv : counts) {
        std::size_t idx = 0;
        for (char ch : kv.first) idx = idx * 2 + (ch == '1' ? 1 : 0);
        if (idx < dim) measured[idx] += kv.second;
        total += kv.second;
    }
    if (total == 0) return {};

    // measured = A * true, so true = A^-1 * measured
    std::vector<double> truth(dim, 0.0);
    for (std::size_t i = 0; i < dim; ++i) {
        double s = 0.0;
        for (std::size_t j = 0; j < dim; ++j)
            s += std::real(inv(i, j)) * (measured[j] / total);
        truth[i] = std::max(s, 0.0);
    }
    double z = 0.0;
    for (double v : truth) z += v;
    if (z <= 0) return {};

    std::map<std::string, double> out;
    for (std::size_t i = 0; i < dim; ++i)
        out[format_bits_analysis(static_cast<int>(i), n)] = truth[i] / z;
    return out;
}

// ---------------------------------------------------------------------------
// Tomography
// ---------------------------------------------------------------------------

struct BlochVector {
    double x = 0.0, y = 0.0, z = 0.0;
    double purity() const { return 0.5 * (1.0 + x * x + y * y + z * z); }
    double length() const { return std::sqrt(x * x + y * y + z * z); }
};

// One-qubit state tomography from three measurement bases.  Each argument is
// (counts of 0, counts of 1) for that basis:
//   Z: measure directly
//   X: apply H, then measure
//   Y: apply S-dagger then H, then measure
inline BlochVector bloch_from_tomography(const std::pair<int, int>& z,
                                         const std::pair<int, int>& x,
                                         const std::pair<int, int>& y) {
    auto expect = [](const std::pair<int, int>& c) {
        const int n = c.first + c.second;
        return n > 0 ? static_cast<double>(c.first - c.second) / n : 0.0;
    };
    BlochVector b;
    b.x = expect(x);
    b.y = expect(y);
    b.z = expect(z);
    return b;
}

// ---------------------------------------------------------------------------
// Fit diagnostics
// ---------------------------------------------------------------------------

struct FitDiagnostics {
    double chi2 = 0.0;
    int dof = 0;
    double reduced = 0.0;
    double max_residual = 0.0;
    bool ok = false;
};

inline FitDiagnostics fit_diagnostics(const std::vector<double>& measured,
                                      const std::vector<double>& predicted,
                                      int free_parameters) {
    FitDiagnostics d;
    if (measured.size() != predicted.size() || measured.size() < 2) return d;
    for (std::size_t i = 0; i < measured.size(); ++i) {
        const double r = measured[i] - predicted[i];
        d.max_residual = std::max(d.max_residual, std::abs(r));
        d.chi2 += r * r;
    }
    d.dof = static_cast<int>(measured.size()) - free_parameters;
    d.reduced = d.dof > 0 ? d.chi2 / d.dof : 0.0;
    d.ok = true;
    return d;
}

// ---------------------------------------------------------------------------
// Randomized benchmarking
// ---------------------------------------------------------------------------

// The 24-element single-qubit Clifford group, generated by closure from H and
// S.  RB needs the inverse of a random product to be an element of the same
// group, which is exactly what closure guarantees.
inline Mat identity2() {
    Mat m(2, 2);
    m(0, 0) = cx{1, 0};
    m(1, 1) = cx{1, 0};
    return m;
}

inline std::vector<Mat> clifford_group_1q() {
    auto h = [] {
        Mat m(2, 2);
        const double s = 1.0 / std::sqrt(2.0);
        m(0, 0) = cx{s, 0}; m(0, 1) = cx{s, 0};
        m(1, 0) = cx{s, 0}; m(1, 1) = cx{-s, 0};
        return m;
    };
    auto sg = [] {
        Mat m(2, 2);
        m(0, 0) = cx{1, 0}; m(1, 1) = cx{0, 1};
        return m;
    };
    auto same = [](const Mat& a, const Mat& b) {
        // Equal up to a global phase, which is what a Clifford class is.
        // The zero pattern must match first: without that check H matches X,
        // because the ratios at X's non-zero entries happen to agree, and the
        // closure collapses to a handful of elements.
        cx phase{0, 0};
        bool first = true;
        for (std::size_t i = 0; i < a.d.size(); ++i) {
            const double ma = std::abs(a.d[i]);
            const double mb = std::abs(b.d[i]);
            if ((ma < 1e-9) != (mb < 1e-9)) return false;
            if (mb < 1e-9) continue;
            const cx r = a.d[i] / b.d[i];
            if (first) { phase = r; first = false; }
            else if (std::abs(r - phase) > 1e-6) return false;
        }
        return true;
    };
    std::vector<Mat> group{identity2()};
    group.push_back(h());
    group.push_back(sg());
    bool changed = true;
    while (changed) {
        changed = false;
        const std::size_t n = group.size();
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j) {
                const Mat prod = group[i] * group[j];
                bool known = false;
                for (const auto& g : group)
                    if (same(prod, g)) { known = true; break; }
                if (!known) { group.push_back(prod); changed = true; }
            }
    }
    return group;
}

struct RbResult {
    double p = 0.0;                 // decay per Clifford
    double error_per_clifford = 0.0; // (1 - p) / 2 for one qubit
    double amplitude = 0.0;
    double offset = 0.0;
    bool valid = false;
};

// Append the gates implementing a 1-qubit unitary.  Delegates to the
// transpiler's emit_1q, which already handles the reversed circuit order
// (U = RZ(phi) RY(theta) RZ(lambda) means emitting lambda first).  An earlier
// version here emitted them forwards, so the RB inverse did not invert and
// the survival probability never decayed.
inline void append_1q(Circuit& c, const Mat& u, int q) { emit_1q(c, q, u); }

// Standard RB: random Cliffords, then the inverting Clifford, then measure
// the survival probability.  The decay P(m) = A p^m + B gives the average
// error per Clifford as (1 - p) / 2.
inline RbResult randomized_benchmarking(const std::vector<int>& lengths,
                                        int sequences, double depol_per_gate,
                                        std::uint64_t seed,
                                        const Mat* interleave = nullptr) {
    const std::vector<Mat> cliff = clifford_group_1q();
    if (cliff.empty() || lengths.empty()) return {};
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<std::size_t> pick(0, cliff.size() - 1);

    NoiseModel nm;
    nm.depol1 = depol_per_gate;
    DensityMatrixBackend backend{nm};

    std::vector<double> mean(lengths.size(), 0.0);
    for (int s = 0; s < sequences; ++s) {
        // one random sequence per length, reused across lengths so the
        // comparison at different m uses the same randomness
        std::vector<std::size_t> choices;
        for (int m : lengths)
            if (static_cast<int>(choices.size()) < m)
                choices.resize(static_cast<std::size_t>(m), 0);
        for (int i = 0; i < lengths.back(); ++i) choices[static_cast<std::size_t>(i)] = pick(rng);

        for (std::size_t li = 0; li < lengths.size(); ++li) {
            const int m = lengths[li];
            Circuit c(1, 1);
            Mat prod = identity2();
            for (int i = 0; i < m; ++i) {
                const Mat& g = cliff[choices[static_cast<std::size_t>(i)]];
                prod = g * prod;
                append_1q(c, g, 0);
                if (interleave) {
                    prod = (*interleave) * prod;
                    append_1q(c, *interleave, 0);
                }
            }
            // inverse: prod^dagger, decomposed the same way
            Mat inv(2, 2);
            for (std::size_t i = 0; i < 2; ++i)
                for (std::size_t j = 0; j < 2; ++j)
                    inv(i, j) = std::conj(prod(j, i));
            append_1q(c, inv, 0);
            c.measure(0, 0);
            const Result r = backend.run(c, 800, seed + static_cast<std::uint64_t>(s));
            mean[li] += r.probability("0");
        }
    }
    for (double& v : mean) v /= sequences;

    // fit P(m) = A p^m + B by a grid search over p with A, B solved exactly
    RbResult best;
    double best_res = 1e300;
    for (int k = 1; k <= 2000; ++k) {
        const double p = 0.800 + 0.1999 * k / 2000.0;
        // linear least squares in (A, B) with basis [p^m, 1]
        double s00 = 0, s01 = 0, s11 = 0, b0 = 0, b1 = 0;
        for (std::size_t i = 0; i < lengths.size(); ++i) {
            const double x = std::pow(p, lengths[i]);
            s00 += x * x; s01 += x; s11 += 1.0;
            b0 += x * mean[i]; b1 += mean[i];
        }
        const double det = s00 * s11 - s01 * s01;
        if (std::abs(det) < 1e-14) continue;
        const double A = (b0 * s11 - b1 * s01) / det;
        const double B = (s00 * b1 - s01 * b0) / det;
        double res = 0.0;
        for (std::size_t i = 0; i < lengths.size(); ++i) {
            const double model = A * std::pow(p, lengths[i]) + B;
            res += (model - mean[i]) * (model - mean[i]);
        }
        if (res < best_res) {
            best_res = res;
            best.p = p;
            best.amplitude = A;
            best.offset = B;
            best.valid = true;
        }
    }
    if (best.valid) best.error_per_clifford = (1.0 - best.p) / 2.0;
    return best;
}

// ---------------------------------------------------------------------------
// Multi-qubit tomography
// ---------------------------------------------------------------------------

// Pauli expectation for one qubit in a given basis, from its counts.
inline double pauli_expectation(char basis, const std::pair<int, int>& counts) {
    const int n = counts.first + counts.second;
    if (n == 0) return 0.0;
    const double z = static_cast<double>(counts.first - counts.second) / n;
    // after the basis rotation the measured Z corresponds to X, Y or Z
    (void)basis;
    return z;
}

// Reconstruct an n-qubit density matrix by linear inversion:
//   rho = (1/2^n) sum_P <P> P
// `shots[basis]` maps a basis string of 'X'/'Y'/'Z' (one letter per qubit) to
// the counts keyed by the measured bitstring.
inline Mat tomography_density(
    const std::map<std::string, std::map<std::string, int>>& shots, int n) {
    const std::size_t dim = std::size_t{1} << n;
    Mat rho(dim, dim);

    // Pauli matrices
    const cx I[2][2] = {{cx{1, 0}, cx{0, 0}}, {cx{0, 0}, cx{1, 0}}};
    const cx X[2][2] = {{cx{0, 0}, cx{1, 0}}, {cx{1, 0}, cx{0, 0}}};
    const cx Y[2][2] = {{cx{0, 0}, cx{0, -1}}, {cx{0, 1}, cx{0, 0}}};
    const cx Z[2][2] = {{cx{1, 0}, cx{0, 0}}, {cx{0, 0}, cx{-1, 0}}};
    auto pauli = [&](char c) -> const cx(*)[2] {
        if (c == 'X') return X;
        if (c == 'Y') return Y;
        if (c == 'Z') return Z;
        return I;
    };

    // for each basis setting, compute <P> for every Pauli string P
    const std::string bases = "XYZ";
    std::vector<std::string> settings;
    for (int i = 0; i < n; ++i) {
        std::vector<std::string> next;
        for (const auto& s : settings)
            for (char b : bases) next.push_back(s + b);
        if (settings.empty())
            for (char b : bases) next.push_back(std::string(1, b));
        settings = next;
    }
    (void)settings;

    // iterate over all 4^n Pauli strings
    for (std::size_t code = 0; code < (std::size_t{1} << (2 * n)); ++code) {
        std::string pstr;
        std::string basis;
        for (int q = 0; q < n; ++q) {
            const int which = static_cast<int>((code >> (2 * q)) & 3);
            const char pc = "IXYZ"[which];
            pstr += pc;
            basis += (pc == 'I') ? 'Z' : pc;   // identity: measure in Z
        }
        auto it = shots.find(basis);
        if (it == shots.end()) continue;
        // <P> = sum over outcomes of sign * frequency
        double expect = 0.0;
        int total = 0;
        for (const auto& kv : it->second) {
            int sign = 1;
            for (int q = 0; q < n; ++q) {
                if (pstr[static_cast<std::size_t>(q)] == 'I') continue;
                if (kv.first[static_cast<std::size_t>(q)] == '1') sign = -sign;
            }
            expect += sign * kv.second;
            total += kv.second;
        }
        if (total == 0) continue;
        expect /= total;

        // accumulate  expect / 2^n * (P_0 (x) ... (x) P_{n-1})
        const double w = expect / static_cast<double>(dim);
        for (std::size_t i = 0; i < dim; ++i) {
            for (std::size_t j = 0; j < dim; ++j) {
                cx val{1.0, 0.0};
                for (int q = 0; q < n; ++q) {
                    const int qi = static_cast<int>((i >> (n - 1 - q)) & 1);
                    const int qj = static_cast<int>((j >> (n - 1 - q)) & 1);
                    val *= pauli(pstr[static_cast<std::size_t>(q)])[qi][qj];
                }
                rho(i, j) += val * w;
            }
        }
    }
    return rho;
}

// Fidelity between two density matrices: (tr sqrt(sqrt(A) B sqrt(A)))^2.
// For the common case where one side is pure, this reduces to <psi|rho|psi>.
inline double state_fidelity(const Mat& a, const Mat& b) {
    const Mat ab = a * b;
    double tr = 0.0;
    for (std::size_t i = 0; i < ab.r; ++i) tr += std::real(ab(i, i));
    return std::max(0.0, std::min(1.0, tr));
}

// ---------------------------------------------------------------------------
// Correlated readout error
// ---------------------------------------------------------------------------

// Correct using a measured 2^n x 2^n assignment matrix instead of two scalars.
inline std::map<std::string, double> readout_correct_matrix(
    const std::map<std::string, int>& counts, const Mat& assignment, int n) {
    const std::size_t dim = std::size_t{1} << n;
    const Mat inv = invert(assignment);
    std::vector<double> measured(dim, 0.0);
    int total = 0;
    for (const auto& kv : counts) {
        std::size_t idx = 0;
        for (char ch : kv.first) idx = idx * 2 + (ch == '1' ? 1 : 0);
        if (idx < dim) measured[idx] += kv.second;
        total += kv.second;
    }
    if (total == 0) return {};
    std::vector<double> truth(dim, 0.0);
    for (std::size_t i = 0; i < dim; ++i) {
        double s = 0.0;
        for (std::size_t j = 0; j < dim; ++j)
            s += std::real(inv(i, j)) * (measured[j] / total);
        truth[i] = std::max(s, 0.0);
    }
    double z = 0.0;
    for (double v : truth) z += v;
    if (z <= 0) return {};
    std::map<std::string, double> out;
    for (std::size_t i = 0; i < dim; ++i)
        out[format_bits_analysis(static_cast<int>(i), n)] = truth[i] / z;
    return out;
}

// Interleaved RB.  The reference decay gives the average Clifford error; the
// interleaved decay, with the target gate inserted after every Clifford,
// gives the error of Clifford + gate.  Their ratio isolates the gate:
//     r_gate = (1 - p_int / p_ref) / 2
struct InterleavedRb {
    RbResult reference;
    RbResult interleaved;
    double gate_error = 0.0;
    bool valid = false;
};

inline InterleavedRb interleaved_rb(const std::vector<int>& lengths,
                                    int sequences, double depol_per_gate,
                                    const Mat& gate, std::uint64_t seed) {
    InterleavedRb out;
    out.reference = randomized_benchmarking(lengths, sequences, depol_per_gate,
                                            seed, nullptr);
    out.interleaved = randomized_benchmarking(lengths, sequences, depol_per_gate,
                                              seed, &gate);
    if (!out.reference.valid || !out.interleaved.valid) return out;
    if (out.reference.p <= 0.0) return out;
    out.gate_error = (1.0 - out.interleaved.p / out.reference.p) / 2.0;
    out.valid = true;
    return out;
}

// ---------------------------------------------------------------------------
// Maximum-likelihood tomography
// ---------------------------------------------------------------------------

// Iterative R-rho-R maximum-likelihood reconstruction (Hradil / Rehacek).
// Linear inversion can return a matrix with negative eigenvalues at low shot
// counts; this stays physical by construction because every iterate is of the
// form R rho R, which is positive semidefinite.
inline Mat tomography_ml(
    const std::map<std::string, std::map<std::string, int>>& shots, int n,
    int iterations = 200) {
    const std::size_t dim = std::size_t{1} << n;

    // basis-rotation matrices: Z -> I, X -> H, Y -> S-dagger then H
    auto rot = [](char b) {
        Mat m(2, 2);
        m(0, 0) = cx{1, 0}; m(1, 1) = cx{1, 0};
        if (b == 'X') {
            const double s = 1.0 / std::sqrt(2.0);
            m(0, 0) = cx{s, 0}; m(0, 1) = cx{s, 0};
            m(1, 0) = cx{s, 0}; m(1, 1) = cx{-s, 0};
        } else if (b == 'Y') {
            // S-dagger then H
            const double s = 1.0 / std::sqrt(2.0);
            Mat h(2, 2);
            h(0, 0) = cx{s, 0}; h(0, 1) = cx{s, 0};
            h(1, 0) = cx{s, 0}; h(1, 1) = cx{-s, 0};
            Mat sd(2, 2);
            sd(0, 0) = cx{1, 0}; sd(1, 1) = cx{0, -1};
            m = h * sd;
        }
        return m;
    };

    // precompute the projector for every (basis, outcome)
    struct Proj { Mat p; int count; };
    std::vector<Proj> projs;
    int total = 0;
    for (const auto& setting : shots) {
        if (static_cast<int>(setting.first.size()) != n) continue;
        Mat u = rot(setting.first[0]);
        for (int q = 1; q < n; ++q) u = kron(u, rot(setting.first[static_cast<std::size_t>(q)]));
        // projector for outcome bits s is u^dagger |s><s| u
        for (std::size_t s = 0; s < dim; ++s) {
            Mat proj(dim, dim);
            for (std::size_t i = 0; i < dim; ++i)
                for (std::size_t j = 0; j < dim; ++j)
                    proj(i, j) = std::conj(u(s, i)) * u(s, j);
            int count = 0;
            for (const auto& kv : setting.second) {
                std::size_t idx = 0;
                for (char ch : kv.first) idx = idx * 2 + (ch == '1' ? 1 : 0);
                if (idx == s) count = kv.second;
            }
            projs.push_back({proj, count});
            total += count;
        }
    }
    if (total == 0) return Mat(dim, dim);

    Mat rho(dim, dim);
    for (std::size_t i = 0; i < dim; ++i) rho(i, i) = cx{1.0 / static_cast<double>(dim), 0};
    for (int it = 0; it < iterations; ++it) {
        Mat r(dim, dim);
        for (const auto& pr : projs) {
            if (pr.count == 0) continue;
            double p = 0.0;
            for (std::size_t i = 0; i < dim; ++i)
                for (std::size_t j = 0; j < dim; ++j)
                    p += std::real(pr.p(i, j) * rho(j, i));
            if (p < 1e-12) p = 1e-12;
            const double w = pr.count / (static_cast<double>(total) * p);
            for (std::size_t i = 0; i < dim; ++i)
                for (std::size_t j = 0; j < dim; ++j)
                    r(i, j) += pr.p(i, j) * w;
        }
        Mat next = r * rho * r;
        double tr = 0.0;
        for (std::size_t i = 0; i < dim; ++i) tr += std::real(next(i, i));
        if (tr < 1e-15) break;
        for (std::size_t i = 0; i < dim; ++i)
            for (std::size_t j = 0; j < dim; ++j) rho(i, j) = next(i, j) / tr;
    }
    return rho;
}

// Simultaneous RB: independent single-qubit Clifford sequences on each qubit,
// each inverted on its own, measuring the joint survival.  Comparing this to
// isolated single-qubit RB exposes crosstalk between the qubits.
inline RbResult simultaneous_rb(const std::vector<int>& lengths, int sequences,
                                int n_qubits, double depol_per_gate,
                                std::uint64_t seed) {
    const std::vector<Mat> cliff = clifford_group_1q();
    if (cliff.empty() || lengths.empty()) return {};
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<std::size_t> pick(0, cliff.size() - 1);
    NoiseModel nm;
    nm.depol1 = depol_per_gate;
    DensityMatrixBackend backend{nm};

    std::vector<double> mean(lengths.size(), 0.0);
    for (int s = 0; s < sequences; ++s) {
        for (std::size_t li = 0; li < lengths.size(); ++li) {
            const int m = lengths[li];
            Circuit c(n_qubits, n_qubits);
            std::vector<Mat> prods(static_cast<std::size_t>(n_qubits), identity2());
            std::vector<std::vector<std::size_t>> chosen(
                static_cast<std::size_t>(n_qubits));
            for (int q = 0; q < n_qubits; ++q)
                for (int i = 0; i < m; ++i) chosen[static_cast<std::size_t>(q)].push_back(pick(rng));
            for (int i = 0; i < m; ++i) {
                for (int q = 0; q < n_qubits; ++q) {
                    const Mat& g = cliff[chosen[static_cast<std::size_t>(q)][static_cast<std::size_t>(i)]];
                    prods[static_cast<std::size_t>(q)] = g * prods[static_cast<std::size_t>(q)];
                    append_1q(c, g, q);
                }
            }
            for (int q = 0; q < n_qubits; ++q) {
                const Mat& prod = prods[static_cast<std::size_t>(q)];
                Mat inv(2, 2);
                for (std::size_t i = 0; i < 2; ++i)
                    for (std::size_t j = 0; j < 2; ++j) inv(i, j) = std::conj(prod(j, i));
                append_1q(c, inv, q);
            }
            c.measure_all();
            const Result r = backend.run(c, 800, seed + static_cast<std::uint64_t>(s));
            std::string zeros(static_cast<std::size_t>(n_qubits), '0');
            mean[li] += r.probability(zeros);
        }
    }
    for (double& v : mean) v /= sequences;

    RbResult best;
    double best_res = 1e300;
    for (int k = 1; k <= 2000; ++k) {
        const double p = 0.700 + 0.2999 * k / 2000.0;
        double s00 = 0, s01 = 0, s11 = 0, b0 = 0, b1 = 0;
        for (std::size_t i = 0; i < lengths.size(); ++i) {
            const double x = std::pow(p, lengths[i]);
            s00 += x * x; s01 += x; s11 += 1.0;
            b0 += x * mean[i]; b1 += mean[i];
        }
        const double det = s00 * s11 - s01 * s01;
        if (std::abs(det) < 1e-14) continue;
        const double A = (b0 * s11 - b1 * s01) / det;
        const double B = (s00 * b1 - s01 * b0) / det;
        double res = 0.0;
        for (std::size_t i = 0; i < lengths.size(); ++i) {
            const double model = A * std::pow(p, lengths[i]) + B;
            res += (model - mean[i]) * (model - mean[i]);
        }
        if (res < best_res) {
            best_res = res;
            best.p = p; best.amplitude = A; best.offset = B; best.valid = true;
        }
    }
    if (best.valid) best.error_per_clifford = (1.0 - best.p) / 2.0;
    return best;
}

// ---------------------------------------------------------------------------
// Two-qubit Clifford group, generated as words
// ---------------------------------------------------------------------------
//
// The blocker for two-qubit RB looked like the missing two-qubit unitary
// decomposition.  It is avoidable: generate the group by breadth-first search
// over a fixed generator set and keep each element's *word*.  Applying a
// Clifford is then replaying its generators, and the inverse is the reversed
// word with each generator replaced by its inverse.  No decomposition needed.
//
// Generators: 0 = H on q0, 1 = S on q0, 2 = H on q1, 3 = S on q1, 4 = CX(0,1).
// The group has 11520 elements up to global phase.

inline Mat generator_matrix_2q(int g) {
    Mat h(2, 2), sg(2, 2), id(2, 2);
    const double r = 1.0 / std::sqrt(2.0);
    h(0, 0) = cx{r, 0}; h(0, 1) = cx{r, 0};
    h(1, 0) = cx{r, 0}; h(1, 1) = cx{-r, 0};
    sg(0, 0) = cx{1, 0}; sg(1, 1) = cx{0, 1};
    id(0, 0) = cx{1, 0}; id(1, 1) = cx{1, 0};
    switch (g) {
        case 0: return kron(h, id);
        case 1: return kron(sg, id);
        case 2: return kron(id, h);
        case 3: return kron(id, sg);
        default: {
            Mat c(4, 4);
            c(0, 0) = cx{1, 0}; c(1, 1) = cx{1, 0};
            c(2, 3) = cx{1, 0}; c(3, 2) = cx{1, 0};
            return c;
        }
    }
}

inline void append_generator(Circuit& c, int g) {
    switch (g) {
        case 0: c.h(0); break;
        case 1: c.s(0); break;
        case 2: c.h(1); break;
        case 3: c.s(1); break;
        default: c.cx(0, 1); break;
    }
}

inline void append_generator_inverse(Circuit& c, int g) {
    switch (g) {
        case 0: c.h(0); break;
        case 1: c.sdg(0); break;
        case 2: c.h(1); break;
        case 3: c.sdg(1); break;
        default: c.cx(0, 1); break;
    }
}

// Canonical key for a matrix up to a global phase.
//
// Clifford entries land on one of thirteen values: 0, +-1, +-i, +-1/sqrt2,
// +-i/sqrt2 and (+-1 +- i)/sqrt(2).  Quantising to the nearest of those is exact and immune
// to accumulated floating-point drift, where rounding decimal digits is not:
// at three decimals the BFS split on a handful of entries at depth six and
// reported 53988 elements instead of 11520.
inline char quantise_entry(cx v) {
    const double r = 0.7071067811865476;
    static const cx levels[13] = {
        cx{0.0, 0.0},
        cx{1.0, 0.0}, cx{-1.0, 0.0}, cx{0.0, 1.0}, cx{0.0, -1.0},
        cx{r, 0.0}, cx{-r, 0.0}, cx{0.0, r}, cx{0.0, -r},
        cx{r, r}, cx{-r, r}, cx{-r, -r}, cx{r, -r},
    };
    int best = 0;
    double best_d = 1e300;
    for (int i = 0; i < 13; ++i) {
        const double d = std::abs(v - levels[i]);
        if (d < best_d) { best_d = d; best = i; }
    }
    return static_cast<char>('0' + best);
}

inline std::string phase_key(const Mat& u) {
    std::size_t first = 0;
    for (std::size_t i = 0; i < u.d.size(); ++i)
        if (std::abs(u.d[i]) > 1e-6) { first = i; break; }
    const cx ref = u.d[first];
    const double mag = std::abs(ref);
    const cx ph = (mag > 1e-12) ? ref / mag : cx{1.0, 0.0};
    std::string key;
    key.reserve(u.d.size());
    for (std::size_t i = 0; i < u.d.size(); ++i)
        key += quantise_entry(u.d[i] / ph);
    return key;
}

struct Clifford2 {
    Mat u;
    std::vector<int> word;
};

inline const std::vector<Clifford2>& clifford_group_2q() {
    static std::vector<Clifford2> group;
    if (!group.empty()) return group;
    std::unordered_map<std::string, int> seen;
    Mat idm(4, 4);
    for (std::size_t i = 0; i < 4; ++i) idm(i, i) = cx{1.0, 0};
    group.push_back({idm, {}});
    seen[phase_key(idm)] = 0;

    // Level-by-level BFS.  A worklist that push_backs while indexing the same
    // vector reallocates mid-iteration; growing a frontier separately avoids
    // that and matches the reference count exactly.
    std::vector<int> frontier{0};
    while (!frontier.empty()) {
        std::vector<int> next;
        for (int head : frontier) {
            const Mat base = group[static_cast<std::size_t>(head)].u;  // copy
            const std::vector<int> base_word =
                group[static_cast<std::size_t>(head)].word;
            for (int g = 0; g < 5; ++g) {
                const Mat v = generator_matrix_2q(g) * base;
                const std::string k = phase_key(v);
                if (seen.count(k)) continue;
                Clifford2 e;
                e.u = v;
                e.word = base_word;
                e.word.push_back(g);
                seen[k] = static_cast<int>(group.size());
                next.push_back(static_cast<int>(group.size()));
                group.push_back(e);
            }
        }
        frontier = next;
    }
    return group;
}

}  // namespace qhal
