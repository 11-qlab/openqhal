// Gate quality metrics on the full two-qutrit space (Layer 8 extension).
//
// The point of this header is that one number is not enough. A gate can look
// perfect on the computational subspace while leaking population out of it,
// and a conditional fidelity computed after projecting away the leakage will
// report that success without ever showing the failure it was conditioned on.
//
// Three separate outputs, never interchangeable:
//
//   conditional_ensemble_fidelity      fidelity given that no leakage occurred
//   ensemble_leakage                   probability of leaving the subspace
//   ensemble_operational_infidelity    average infidelity against the ideal,
//                                      with the ideal embedded in the full
//                                      space, so leaked population counts
//
// Basis convention: two qutrits, index = levels * q0 + q1, levels 0,1,2.
// The computational subspace is {|00>, |01>, |10>, |11>} = indices {0,1,3,4}.
#pragma once

#include <functional>
#include <stdexcept>
#include <vector>

#include "qhal/matrix.hpp"

namespace qhal {

// A channel as a callable on density matrices.  Keeping it a function rather
// than a superoperator means the metrics can be pointed at a Lindblad
// propagator, a Kraus set or a hand-built map without conversion.
using ChannelFn = std::function<Mat(const Mat&)>;

// These are ENSEMBLE averages, not process quantities.  A finite state set
// estimates an average fidelity; it is not the Haar-averaged process fidelity
// unless the set is a unitary 2-design, and this one is not.  The names say
// so, and `process_fidelity` is deliberately left unused until there is an
// actual restricted process to compute it from.
struct GateMetrics {
    double conditional_ensemble_fidelity = 0.0;
    double ensemble_survival = 0.0;             // mean Tr[P E(rho)]
    double ensemble_leakage = 0.0;              // mean 1 - Tr[P E(rho)]
    double ensemble_operational_infidelity = 0.0;
    double fidelity_standard_error = 0.0;       // standard error of the mean
    double ensemble_rotation_error = 0.0;       // mean of survival * (1 - cond)
    int ensemble_states = 0;
    bool conditioned_on_no_leakage = true;
    bool valid = false;
};

// Projector onto the computational subspace, embedded in the full space.
inline Mat computational_projector(int levels = 3, int n_qudits = 2) {
    const int dim = static_cast<int>(std::pow(levels, n_qudits));
    Mat p(dim, dim);
    const int comp = static_cast<int>(std::pow(2, n_qudits));
    for (int i = 0; i < comp; ++i) {
        // decode the computational index into base-2 digits, then re-encode
        // in base-`levels`
        int idx = 0;
        for (int q = 0; q < n_qudits; ++q) {
            const int digit = (i >> (n_qudits - 1 - q)) & 1;
            idx += digit * static_cast<int>(std::pow(levels, n_qudits - 1 - q));
        }
        p(idx, idx) = cx{1.0, 0.0};
    }
    return p;
}

// indices of the computational subspace inside the full space
inline std::vector<int> computational_indices(int levels = 3, int n_qudits = 2) {
    const int comp = static_cast<int>(std::pow(2, n_qudits));
    std::vector<int> out;
    out.reserve(static_cast<std::size_t>(comp));
    for (int i = 0; i < comp; ++i) {
        int idx = 0;
        for (int q = 0; q < n_qudits; ++q) {
            const int digit = (i >> (n_qudits - 1 - q)) & 1;
            idx += digit * static_cast<int>(std::pow(levels, n_qudits - 1 - q));
        }
        out.push_back(idx);
    }
    return out;
}

// The ideal CX on two qutrits: it swaps |10> and |11> and leaves every state
// that involves level 2 alone.  That embedding is what makes leaked population
// count against the operational error.
inline Mat ideal_cx_qutrit(int levels = 3) {
    const int dim = levels * levels;
    Mat u(dim, dim);
    for (int i = 0; i < dim; ++i) {
        const int q0 = i / levels;
        const int q1 = i % levels;
        int j = i;
        if (q0 == 1 && q1 < 2) j = q0 * levels + (1 - q1);
        u(j, i) = cx{1.0, 0.0};
    }
    return u;
}

// A seeded Haar-random sample of the COMPUTATIONAL SUBSPACE, embedded in the
// full space.
//
// Sampling Haar over the full 2^n-dimensional space is wrong and was wrong
// here: a random state in 9 dimensions puts only about 4/9 of its norm in the
// 4-dimensional computational subspace, so the measured "leakage" of a channel
// that does not leak at all came out at 0.559.  The average has to be over
// inputs that start inside the subspace, which is what the metric is about.
//
// Sampling converges as 1/sqrt(N): at N = 4096 the worst error against the
// closed-form average over a rotation sweep is about 4e-3.
inline std::vector<Mat> haar_ensemble(int n_states, int levels, std::uint64_t seed,
                                      int n_qudits = 2) {
    const int dim = static_cast<int>(std::pow(levels, n_qudits));
    const std::vector<int> comp = computational_indices(levels, n_qudits);
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> gauss(0.0, 1.0);
    std::vector<Mat> out;
    out.reserve(static_cast<std::size_t>(n_states));
    for (int n = 0; n < n_states; ++n) {
        std::vector<cx> vals(comp.size());
        double norm = 0.0;
        for (auto& v : vals) {
            const double re = gauss(rng);
            const double im = gauss(rng);
            v = cx{re, im};
            norm += re * re + im * im;
        }
        norm = std::sqrt(norm);
        if (norm < 1e-12) norm = 1.0;
        Mat v(dim, 1);
        for (std::size_t i = 0; i < comp.size(); ++i)
            v(static_cast<std::size_t>(comp[i]), 0) = vals[i] / norm;
        out.push_back(v);
    }
    return out;
}

// psi psi^dagger
inline Mat outer_state(const Mat& psi) {
    const std::size_t d = psi.r;
    Mat m(d, d);
    for (std::size_t i = 0; i < d; ++i)
        for (std::size_t j = 0; j < d; ++j)
            m(i, j) = psi(i, 0) * std::conj(psi(j, 0));
    return m;
}

// <a| M |b> for state vectors stored as columns.
inline cx bracket(const Mat& a, const Mat& m, const Mat& b) {
    const std::size_t d = a.r;
    cx sum{0.0, 0.0};
    for (std::size_t i = 0; i < d; ++i) {
        cx inner{0.0, 0.0};
        for (std::size_t j = 0; j < d; ++j) inner += m(i, j) * b(j, 0);
        sum += std::conj(a(i, 0)) * inner;
    }
    return sum;
}

inline double trace_real(const Mat& m) {
    double t = 0.0;
    for (std::size_t i = 0; i < m.r; ++i) t += std::real(m(i, i));
    return t;
}

// The three outputs, averaged over a seeded Haar sample, against an arbitrary
// target unitary embedded in the full space.
inline GateMetrics measure_gate_for(const ChannelFn& channel, const Mat& U,
                                    int levels = 3, int n_qudits = 2,
                                    int n_states = 4096,
                                    std::uint64_t seed = 20261222) {
    GateMetrics out;
    const Mat P = computational_projector(levels, n_qudits);
    const std::vector<Mat> ensemble = haar_ensemble(n_states, levels, seed, n_qudits);
    if (ensemble.empty()) return out;

    double cond = 0.0, surv = 0.0, leak = 0.0, op = 0.0, cond_sq = 0.0;
    double rot_weighted = 0.0;
    bool any_leakage = false;
    for (const Mat& psi : ensemble) {
        const Mat rho = outer_state(psi);
        const Mat out_rho = channel(rho);

        const double trP = trace_real(P * out_rho);
        surv += trP;
        leak += 1.0 - trP;
        if (trP < 1.0 - 1e-12) any_leakage = true;

        // conditional fidelity: renormalise the projected state, otherwise
        // this is a trace-decreasing map and understates the part that stayed
        Mat proj = P * out_rho * P;
        if (trP > 1e-15)
            for (std::size_t i = 0; i < proj.r; ++i)
                for (std::size_t j = 0; j < proj.c; ++j) proj(i, j) /= trP;

        Mat psi_cx(U.r, 1);
        for (std::size_t i = 0; i < U.r; ++i) {
            cx s{0.0, 0.0};
            for (std::size_t j = 0; j < U.c; ++j) s += U(i, j) * psi(j, 0);
            psi_cx(i, 0) = s;
        }
        const double f = std::real(bracket(psi_cx, proj, psi_cx));
        cond += f;
        cond_sq += f * f;
        // survival * rotation, accumulated per state: the average of the
        // product is not the product of the averages unless survival is
        // constant across the ensemble, and with leakage it is not
        rot_weighted += trP * (1.0 - f);
        // operational infidelity uses the unprojected output, so leakage counts
        op += 1.0 - std::real(bracket(psi_cx, out_rho, psi_cx));
    }

    const double n = static_cast<double>(ensemble.size());
    out.conditional_ensemble_fidelity = cond / n;
    out.ensemble_survival = surv / n;
    out.ensemble_leakage = leak / n;
    out.ensemble_operational_infidelity = op / n;
    out.ensemble_rotation_error = rot_weighted / n;
    const double var = std::max(cond_sq / n - out.conditional_ensemble_fidelity *
                                out.conditional_ensemble_fidelity, 0.0);
    out.fidelity_standard_error = std::sqrt(var / n);
    out.ensemble_states = static_cast<int>(ensemble.size());
    out.conditioned_on_no_leakage = !any_leakage;
    out.valid = true;
    return out;
}

// The two-qutrit CX case.
inline GateMetrics measure_gate(const ChannelFn& channel, int levels = 3,
                                int n_states = 4096, std::uint64_t seed = 20261222) {
    return measure_gate_for(channel, ideal_cx_qutrit(levels), levels, 2, n_states, seed);
}

// Exact Haar-averaged fidelity for a unitary acting on the subspace, used to
// check the sampler: E_psi |<psi|U|psi>|^2 = (d + |Tr U|^2) / (d (d+1)).
// `u` must be the SUBSPACE matrix, so d = 4 here, not 9.
inline double exact_haar_unitary_fidelity(const Mat& u) {
    const double d = static_cast<double>(u.r);
    cx tr{0.0, 0.0};
    for (std::size_t i = 0; i < u.r; ++i) tr += u(i, i);
    return (d + std::norm(tr)) / (d * (d + 1.0));
}

// Total operational infidelity split into the two ways a gate can fail.
//
//   leakage   population that left the computational subspace
//   rotation  infidelity of the part that stayed, renormalised
//
// They combine exactly as
//
//   total = leakage + survival * rotation
//
// because the conditional fidelity is measured on the renormalised projected
// state.  `consistent` records whether the identity holds for this measurement,
// so the split cannot silently drift away from the number it is splitting.
struct GateErrorBreakdown {
    double leakage = 0.0;
    double rotation = 0.0;
    double total = 0.0;      // leakage + survival * rotation
    double reported = 0.0;   // what measure_gate actually reported
    bool consistent = false;
};

inline GateErrorBreakdown gate_error_breakdown(const GateMetrics& m) {
    GateErrorBreakdown b;
    b.leakage = m.ensemble_leakage;
    b.rotation = 1.0 - m.conditional_ensemble_fidelity;
    // the per-state product, not the product of the averages
    b.total = b.leakage + m.ensemble_rotation_error;
    b.reported = m.ensemble_operational_infidelity;
    b.consistent = std::abs(b.total - b.reported) < 1e-9;
    return b;
}

// A unitary channel: rho -> U rho U^dagger.
inline ChannelFn unitary_channel(const Mat& u) {
    return [u](const Mat& rho) {
        Mat udag(u.c, u.r);
        for (std::size_t i = 0; i < u.r; ++i)
            for (std::size_t j = 0; j < u.c; ++j) udag(j, i) = std::conj(u(i, j));
        return u * rho * udag;
    };
}

// A unitary channel with a probability p of leaking the whole state into a
// chosen non-computational level instead.  Used to build two channels with
// identical conditional fidelity and different leakage.
inline ChannelFn leaky_unitary_channel(const Mat& u, double p, int leak_index) {
    return [u, p, leak_index](const Mat& rho) {
        Mat udag(u.c, u.r);
        for (std::size_t i = 0; i < u.r; ++i)
            for (std::size_t j = 0; j < u.c; ++j) udag(j, i) = std::conj(u(i, j));
        Mat out = u * rho * udag;
        for (std::size_t i = 0; i < out.r; ++i)
            for (std::size_t j = 0; j < out.c; ++j) out(i, j) *= (1.0 - p);
        out(static_cast<std::size_t>(leak_index),
            static_cast<std::size_t>(leak_index)) += cx{p, 0.0};
        return out;
    };
}

}  // namespace qhal
