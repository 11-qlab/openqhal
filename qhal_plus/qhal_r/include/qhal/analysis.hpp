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

// Transpose (no conjugation).
inline Mat transpose(const Mat& a) {
    Mat m(a.c, a.r);
    for (std::size_t i = 0; i < a.r; ++i)
        for (std::size_t j = 0; j < a.c; ++j) m(j, i) = a(i, j);
    return m;
}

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
    // A[i][j] = P(measured = j | prepared = i), so with column vectors
    // p_measured = A^T p_true and the correction is (A^T)^-1, not A^-1.
    // Using A^-1 is exact only when A is symmetric, i.e. when e0 == e1, which
    // is why a symmetric Bell test never caught this.
    const Mat at = transpose(assignment_matrix(n, e0, e1));
    const Mat inv = invert(at);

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

// Fit the RB decay P(m) = A p^m + 1/d by a grid search over p.
//
// The offset is fixed at 1/d, the survival probability of the maximally mixed
// state, instead of being fitted.  Fitting A, B and p together is not
// identifiable: when the error per Clifford is small the curve is almost
// linear in m, so a large A with a large negative B reproduces the data for
// any p, the residual goes flat in p, and the fit walks to the edge of the
// grid.  That is what it did: 0.001 and 0.004 depolarising per gate both came
// back as p = 0.9999 (the top of the grid) with amplitudes of 3.8 and 21.  The
// measured curves start at A + B = 1 and flatten at 1/d, so fixing the
// asymptote costs nothing and makes p identifiable.
//
// error_per_clifford is the standard (1 - p)(d - 1)/d.
inline RbResult fit_rb_decay(const std::vector<int>& lengths,
                             const std::vector<double>& mean, double dim,
                             double p_lo, double p_hi, int steps) {
    RbResult best;
    if (lengths.empty() || mean.size() != lengths.size()) return best;
    double best_res = 1e300;
    const double base = 1.0 / dim;
    const double amp_max = 1.0 - base;
    for (int k = 0; k <= steps; ++k) {
        const double p = p_lo + (p_hi - p_lo) * static_cast<double>(k) / steps;
        // amplitude in closed form for this p: minimise sum (A x + base - y)^2
        double sxx = 0.0, sxy = 0.0;
        for (std::size_t i = 0; i < lengths.size(); ++i) {
            const double x = std::pow(p, lengths[i]);
            sxx += x * x;
            sxy += x * (mean[i] - base);
        }
        if (sxx < 1e-300) continue;
        const double A = std::clamp(sxy / sxx, 0.0, amp_max);
        double res = 0.0;
        for (std::size_t i = 0; i < lengths.size(); ++i) {
            const double model = A * std::pow(p, lengths[i]) + base;
            res += (model - mean[i]) * (model - mean[i]);
        }
        if (res < best_res) {
            best_res = res;
            best.p = p;
            best.amplitude = A;
            best.offset = base;
            best.valid = true;
        }
    }
    if (best.valid) best.error_per_clifford = (1.0 - best.p) * (dim - 1.0) / dim;
    return best;
}

// Fit the crosstalk shift directly, with both isolated decays known.
//
// Fitting a single shared decay is only correct for identical qubits.  With
// p1 != p2 it reports crosstalk that is not there: at p1 = 0.999, p2 = 0.990
// and zero injection it returned 0.0021.  Here both p1 and p2 come from the
// isolated fits, and only the shift c is free:
//
//     joint(m) = (1/2 + 1/2 (p1 - 2c)^m) (1/2 + 1/2 (p2 - 2c)^m)
//
// because the per-Clifford error is r = (1 - p)/2, so an extra c per Clifford
// lowers p by 2c.
inline double fit_crosstalk_shift(const std::vector<int>& lengths,
                                  const std::vector<double>& joint,
                                  double p1, double p2,
                                  double c_lo = -0.02, double c_hi = 0.02,
                                  int steps = 40000) {
    if (lengths.empty() || joint.size() != lengths.size()) return 0.0;
    double best_c = 0.0;
    double best_res = 1e300;
    for (int k = 0; k <= steps; ++k) {
        const double c = c_lo + (c_hi - c_lo) * static_cast<double>(k) / steps;
        const double q1 = p1 - 2.0 * c;
        const double q2 = p2 - 2.0 * c;
        if (q1 <= 0.0 || q2 <= 0.0 || q1 >= 1.0 || q2 >= 1.0) continue;
        double res = 0.0;
        for (std::size_t i = 0; i < lengths.size(); ++i) {
            const double m1 = 0.5 + 0.5 * std::pow(q1, lengths[i]);
            const double m2 = 0.5 + 0.5 * std::pow(q2, lengths[i]);
            const double d = m1 * m2 - joint[i];
            res += d * d;
        }
        if (res < best_res) { best_res = res; best_c = c; }
    }
    return best_c;
}

// Fit the joint simultaneous-RB curve to its correct functional form.
//
// Two independently decaying qubits give a joint survival of
// (1/2 + 1/2 p^m)^n, which is a sum of n exponentials, not one.  Fitting a
// single exponential to it (fit_rb_decay) is a model mismatch whose size grows
// with the amount of error, so the old estimator reported 1.83x the injected
// crosstalk at 2e-2 while reading exactly zero when there was none - a null
// test that passes and a measurement that does not.
inline double fit_joint_decay(const std::vector<int>& lengths,
                              const std::vector<double>& joint, int n_qubits,
                              double p_lo = 0.5, double p_hi = 0.99999,
                              int steps = 20000) {
    if (lengths.empty() || joint.size() != lengths.size() || n_qubits < 1)
        return 0.0;
    double best_p = 0.0;
    double best_res = 1e300;
    for (int k = 0; k <= steps; ++k) {
        const double p = p_lo + (p_hi - p_lo) * static_cast<double>(k) / steps;
        double res = 0.0;
        for (std::size_t i = 0; i < lengths.size(); ++i) {
            const double per = 0.5 + 0.5 * std::pow(p, lengths[i]);
            double model = 1.0;
            for (int q = 0; q < n_qubits; ++q) model *= per;
            const double d = model - joint[i];
            res += d * d;
        }
        if (res < best_res) { best_res = res; best_p = p; }
    }
    return best_p;
}

// Crosstalk from simultaneous RB, against a null model.
//
// Two independently decaying qubits give a joint survival that is the product
// of the two single-qubit survivals, so the joint curve always falls faster
// than either one alone even when there is no crosstalk at all.  Comparing the
// two fitted p values directly therefore reports crosstalk where none exists:
// at zero crosstalk the joint p came back 0.9985 against an isolated 0.9989.
//
// The null model is the product curve measured from the same Clifford
// sequences, and shared_decay_shift is the excess error of the joint curve.
// Zero crosstalk gives zero, to within the sampling noise of null_residual.
struct CrosstalkEstimate {
    // What this actually measures: the shift c in the model
    //   joint(m) = (1/2 + 1/2 (p1 - 2c)^m) (1/2 + 1/2 (p2 - 2c)^m)
    // It is NOT a universal physical crosstalk rate.  Coherent interactions,
    // correlated errors and correlated SPAM produce joint curves this model
    // cannot represent; `model_rms` and `inconclusive` exist so that a bad fit
    // is visible instead of being reported as a coupling strength.
    double shared_decay_shift = 0.0;
    double joint_p = 0.0;       // implied per-qubit decay of the joint curve
    double null_p = 0.0;        // fitted decay of the product of the isolated curves
    double null_residual = 0.0; // rms of (joint - product) before any fitting
    double model_rms = 0.0;     // rms of (shared-shift model - joint)
    bool inconclusive = false;  // model_rms exceeded the tolerance
    bool valid = false;
};

// The arithmetic behind CrosstalkEstimate, kept separate from the simulation so
// that it can be tested on synthetic curves with a known amount of crosstalk.
inline CrosstalkEstimate crosstalk_from_curves(
    const std::vector<int>& lengths, const std::vector<double>& joint,
    const std::vector<std::vector<double>>& iso, double dim,
    double model_tolerance = 1e-4) {
    CrosstalkEstimate out;
    if (lengths.empty() || joint.size() != lengths.size() || iso.empty())
        return out;
    for (const auto& curve : iso)
        if (curve.size() != lengths.size()) return out;

    std::vector<double> null_curve(lengths.size(), 1.0);
    for (std::size_t li = 0; li < lengths.size(); ++li)
        for (const auto& curve : iso) null_curve[li] *= curve[li];
    double sumsq = 0.0;
    for (std::size_t li = 0; li < lengths.size(); ++li) {
        const double d = joint[li] - null_curve[li];
        sumsq += d * d;
    }

    int n_qubits = 1;
    while (n_qubits < 16 && (std::size_t{1} << n_qubits) <
           static_cast<std::size_t>(dim + 0.5)) ++n_qubits;

    // the isolated curves are single-qubit, so their base is 1/2.  Fit each
    // one: assuming they are equal is what produced false crosstalk above.
    const RbResult i1 = fit_rb_decay(lengths, iso[0], 2.0, 0.5, 0.99999, 20000);
    const double p1 = i1.p;
    double p2 = p1;
    if (iso.size() > 1)
        p2 = fit_rb_decay(lengths, iso[1], 2.0, 0.5, 0.99999, 20000).p;
    const RbResult n = fit_rb_decay(lengths, null_curve, dim, 0.5, 0.99999, 20000);

    // the shift is the crosstalk; the joint decay is what the shift implies
    out.shared_decay_shift = fit_crosstalk_shift(lengths, joint, p1, p2);
    out.joint_p = 0.5 * (p1 + p2) - 2.0 * out.shared_decay_shift;
    out.null_p = n.p;
    (void)n_qubits;

    // How well the shared-shift model describes the data at all.  A curve
    // built from a correlated interaction, a different asymptotic base or an
    // extra decay component cannot be represented by it, and the fitted shift
    // then means nothing.
    {
        const double q1 = p1 - 2.0 * out.shared_decay_shift;
        const double q2 = p2 - 2.0 * out.shared_decay_shift;
        double ss = 0.0;
        for (std::size_t i = 0; i < lengths.size(); ++i) {
            const double m1 = 0.5 + 0.5 * std::pow(q1, lengths[i]);
            const double m2 = 0.5 + 0.5 * std::pow(q2, lengths[i]);
            const double d = m1 * m2 - joint[i];
            ss += d * d;
        }
        out.model_rms = std::sqrt(ss / static_cast<double>(lengths.size()));
        out.inconclusive = out.model_rms > model_tolerance;
    }
    out.null_residual = std::sqrt(sumsq / lengths.size());
    // `j` used to be the joint single-exponential fit.  The shift fit replaced
    // it, so validity now comes from the isolated fit and the null fit.
    out.valid = i1.valid && n.valid;
    return out;
}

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

    return fit_rb_decay(lengths, mean, 2.0, 0.5, 0.99999, 20000);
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

// Overlap tr(A B).  This equals the Uhlmann fidelity ONLY when one of the two
// states is pure; for two mixed states the fidelity is
// (tr sqrt(sqrt(A) B sqrt(A)))^2, which is not what this computes.  It is
// named for what it does rather than for what it is often assumed to do, and
// every call site here compares against a pure target.
inline double state_overlap(const Mat& a, const Mat& b) {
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
    // see readout_correct: the assignment matrix maps prepared -> measured,
    // so the correction inverts its transpose
    const Mat inv = invert(transpose(assignment));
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
                                std::uint64_t seed,
                                CrosstalkEstimate* crosstalk = nullptr) {
    const std::vector<Mat> cliff = clifford_group_1q();
    if (cliff.empty() || lengths.empty()) return {};
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<std::size_t> pick(0, cliff.size() - 1);
    NoiseModel nm;
    nm.depol1 = depol_per_gate;
    DensityMatrixBackend backend{nm};

    std::vector<double> mean(lengths.size(), 0.0);
    // Per-qubit curves for the null model, measured on the same sequences.
    std::vector<std::vector<double>> iso(
        crosstalk ? static_cast<std::size_t>(n_qubits) : 0,
        std::vector<double>(lengths.size(), 0.0));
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
            if (!crosstalk) continue;
            // the same Clifford sequence on its own, one qubit at a time
            for (int q = 0; q < n_qubits; ++q) {
                Circuit c1(1, 1);
                Mat prod = identity2();
                for (int i = 0; i < m; ++i) {
                    const Mat& g = cliff[chosen[static_cast<std::size_t>(q)][static_cast<std::size_t>(i)]];
                    prod = g * prod;
                    append_1q(c1, g, 0);
                }
                Mat inv(2, 2);
                for (std::size_t i = 0; i < 2; ++i)
                    for (std::size_t j = 0; j < 2; ++j)
                        inv(i, j) = std::conj(prod(j, i));
                append_1q(c1, inv, 0);
                c1.measure(0, 0);
                iso[static_cast<std::size_t>(q)][li] +=
                    backend.run(c1, 800, seed + static_cast<std::uint64_t>(s))
                        .probability("0");
            }
        }
    }
    for (double& v : mean) v /= sequences;
    for (auto& curve : iso)
        for (double& v : curve) v /= sequences;

    // d = 2^n: the joint survival flattens at 1/4 for two qubits, not 1/2.
    const double dim = std::pow(2.0, n_qubits);
    const RbResult best = fit_rb_decay(lengths, mean, dim, 0.5, 0.99999, 20000);
    if (crosstalk) *crosstalk = crosstalk_from_curves(lengths, mean, iso, dim);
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

// Two-qubit randomized benchmarking over the full Clifford group.
inline RbResult two_qubit_rb(const std::vector<int>& lengths, int sequences,
                             double depol_per_gate, std::uint64_t seed) {
    const std::vector<Clifford2>& cliff = clifford_group_2q();
    if (cliff.empty() || lengths.empty()) return {};
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<std::size_t> pick(0, cliff.size() - 1);
    NoiseModel nm;
    nm.depol1 = depol_per_gate;
    nm.depol2 = depol_per_gate;
    DensityMatrixBackend backend{nm};

    std::vector<double> mean(lengths.size(), 0.0);
    for (int s = 0; s < sequences; ++s) {
        std::vector<std::size_t> chosen(static_cast<std::size_t>(lengths.back()), 0);
        for (auto& v : chosen) v = pick(rng);
        for (std::size_t li = 0; li < lengths.size(); ++li) {
            const int m = lengths[li];
            Circuit c(2, 2);
            for (int i = 0; i < m; ++i)
                for (int g : cliff[chosen[static_cast<std::size_t>(i)]].word)
                    append_generator(c, g);
            for (int i = m - 1; i >= 0; --i) {
                const auto& w = cliff[chosen[static_cast<std::size_t>(i)]].word;
                for (auto it = w.rbegin(); it != w.rend(); ++it)
                    append_generator_inverse(c, *it);
            }
            c.measure_all();
            const Result r = backend.run(c, 400, seed + static_cast<std::uint64_t>(s));
            mean[li] += r.probability("00");
        }
    }
    for (double& v : mean) v /= sequences;

    return fit_rb_decay(lengths, mean, 4.0, 0.5, 0.99999, 20000);
}

}  // namespace qhal
