// Simultaneous coverage for a scan of tests.
//
// A per-point interval is not a sweep-wide guarantee. Scanning m points and
// reporting every point whose interval clears a threshold gives m chances to
// fire, and Sidak only corrects that exactly when the m tests are independent.
// Adjacent sweep points are not: they share drift, calibration and readout
// error. This header measures the family-wise error rate rather than assuming
// it, and compares the three corrections that matter:
//
//   none        per-point confidence level = the nominal level
//   bonferroni  1 - (1 - level)/m, valid under any dependence, conservative
//   sidak       level^(1/m), exact only under independence
//
// A higher level is the stricter test: 0.999 flags less often than 0.95.
//
// and, separately, the empirical level that actually delivers the nominal rate
// on a given noise model.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "qhal/discovery_stats.hpp"
#include "qhal/rare_event.hpp"

namespace qhal {

enum class Multiplicity { None, Bonferroni, Sidak };

inline const char* multiplicity_name(Multiplicity m) {
    switch (m) {
        case Multiplicity::None: return "none";
        case Multiplicity::Bonferroni: return "bonferroni";
        case Multiplicity::Sidak: return "sidak";
    }
    return "?";
}

// Per-test level for a requested family-wise level.
inline double per_test_level(Multiplicity method, double family_level, long tests) {
    if (tests <= 1) return family_level;
    const double alpha = 1.0 - family_level;
    switch (method) {
        case Multiplicity::None:
            return family_level;
        case Multiplicity::Bonferroni:
            return 1.0 - alpha / static_cast<double>(tests);
        case Multiplicity::Sidak:
            return std::pow(family_level, 1.0 / static_cast<double>(tests));
    }
    return family_level;
}

// How the sweep deviates from a constant rate.  `shared_sigma` is a common
// multiplicative calibration error drawn once per sweep, which is what a
// drifting readout assignment matrix looks like from the counts: every point
// moves together.
struct SweepNoise {
    double shared_sigma = 0.0;   // one draw per sweep, applied to every point
    double point_sigma = 0.0;    // independent per-point multiplicative noise
};

struct CoverageResult {
    std::string method;
    double nominal = 0.95;
    double per_test = 0.0;
    double measured_fwer = 0.0;
    WilsonInterval interval;
    int trials = 0;
    long false_sweeps = 0;
    long false_points = 0;
};

// Measure the family-wise error rate of a rare-event scan under a constant true
// rate.  `floor` is set to the true rate, so any point the classifier calls
// "detected" is a false discovery by construction.
inline CoverageResult measure_rare_fwer(Multiplicity method, double true_rate,
                                        long shots, int points, int trials,
                                        double family_level, long min_events,
                                        const SweepNoise& noise, std::uint64_t seed) {
    CoverageResult r;
    r.method = multiplicity_name(method);
    r.nominal = family_level;
    r.per_test = per_test_level(method, family_level, points);
    r.trials = trials;
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> gauss(0.0, 1.0);
    long sweeps_with_false = 0;
    long false_points = 0;
    for (int t = 0; t < trials; ++t) {
        const double shared = (noise.shared_sigma > 0.0)
                                  ? std::exp(noise.shared_sigma * gauss(rng))
                                  : 1.0;
        bool any = false;
        for (int i = 0; i < points; ++i) {
            const double local = (noise.point_sigma > 0.0)
                                     ? std::exp(noise.point_sigma * gauss(rng))
                                     : 1.0;
            const double p = std::min(1.0, std::max(0.0, true_rate * shared * local));
            std::binomial_distribution<long> bin(shots, p);
            const long k = bin(rng);
            const RareEventVerdict v =
                rare_event(k, shots, r.per_test, min_events, true_rate, -1.0);
            if (v.status == RareEventVerdict::Status::Detected) {
                any = true;
                ++false_points;
            }
        }
        if (any) ++sweeps_with_false;
    }
    r.false_sweeps = sweeps_with_false;
    r.false_points = false_points;
    r.measured_fwer = static_cast<double>(sweeps_with_false) / static_cast<double>(trials);
    r.interval = wilson(sweeps_with_false, trials);
    return r;
}

// The per-test level that actually delivers `target_fwer` on this noise model,
// found by bisection on the measured rate.  This is the empirical correction:
// it makes no assumption about dependence, at the cost of having to simulate
// the null you care about.
inline double empirical_per_test_level(double true_rate, long shots, int points,
                                       int trials, double target_fwer,
                                       long min_events, const SweepNoise& noise,
                                       std::uint64_t seed, double lo = 0.90,
                                       double hi = 0.9999999) {
    // A higher per-test level widens the interval, so fewer points clear the
    // floor: the measured rate falls as the level rises.  Bisection still
    // works, but the direction is the opposite of the obvious one.
    for (int it = 0; it < 30; ++it) {
        const double mid = 0.5 * (lo + hi);
        const CoverageResult c = measure_rare_fwer(
            Multiplicity::None, true_rate, shots, points, std::max(200, trials / 4),
            mid, min_events, noise, seed);
        if (c.measured_fwer > target_fwer) lo = mid;
        else hi = mid;
    }
    return 0.5 * (lo + hi);
}

}  // namespace qhal
