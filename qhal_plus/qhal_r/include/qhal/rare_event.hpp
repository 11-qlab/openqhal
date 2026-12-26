// Rare-event statistics for the discovery layer.
//
// A leakage probability near 3e-4 measured with 10^4 shots expects three
// events, and returns zero 36.8% of the time.  An observed zero is therefore
// not evidence that the effect is absent, and treating an estimated small
// probability as a Gaussian measurement is how a rare effect gets reported as
// noise, or noise as a rare effect.
//
// This header gives the three things that fixes:
//
//   exact binomial intervals   Clopper-Pearson, not a normal approximation
//   classification             detected / bounded / unresolved, stated as such
//   multiplicity               the interval is widened for the number of points
//
// The intervals are exact in the sense that they are the standard exact
// binomial interval: the coverage is at least the requested level for every
// true probability, at the cost of being conservative.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace qhal {

namespace rare_detail {

// Regularised incomplete beta I_x(a, b), by the standard continued fraction.
inline double betacf(double a, double b, double x) {
    const int kMaxIt = 300;
    const double eps = 3e-14, fpmin = 1e-300;
    double qab = a + b, qap = a + 1.0, qam = a - 1.0;
    double c = 1.0;
    double d = 1.0 - qab * x / qap;
    if (std::abs(d) < fpmin) d = fpmin;
    d = 1.0 / d;
    double h = d;
    for (int m = 1; m <= kMaxIt; ++m) {
        const double m2 = 2.0 * m;
        double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if (std::abs(d) < fpmin) d = fpmin;
        c = 1.0 + aa / c;
        if (std::abs(c) < fpmin) c = fpmin;
        d = 1.0 / d;
        h *= d * c;
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if (std::abs(d) < fpmin) d = fpmin;
        c = 1.0 + aa / c;
        if (std::abs(c) < fpmin) c = fpmin;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::abs(del - 1.0) < eps) break;
    }
    return h;
}

inline double betai(double a, double b, double x) {
    if (x <= 0.0) return 0.0;
    if (x >= 1.0) return 1.0;
    const double log_beta = std::lgamma(a) + std::lgamma(b) - std::lgamma(a + b);
    const double lbeta =
        a * std::log(x) + b * std::log(1.0 - x) - log_beta;
    const double front = std::exp(lbeta);
    if (x < (a + 1.0) / (a + b + 2.0))
        return front * betacf(a, b, x) / a;
    return 1.0 - front * betacf(b, a, 1.0 - x) / b;
}

// Solve betai(a, b, x) = target for x, by bisection.  The function is
// monotone in x, so this is safe and needs no derivative.
inline double beta_inv(double a, double b, double target) {
    if (target <= 0.0) return 0.0;
    if (target >= 1.0) return 1.0;
    double lo = 0.0, hi = 1.0;
    for (int i = 0; i < 200; ++i) {
        const double mid = 0.5 * (lo + hi);
        if (betai(a, b, mid) < target) lo = mid;
        else hi = mid;
        if (hi - lo < 1e-14) break;
    }
    return 0.5 * (lo + hi);
}

}  // namespace rare_detail

struct BinomialInterval {
    long events = 0;
    long trials = 0;
    double rate = 0.0;
    double low = 0.0;
    double high = 0.0;
    double level = 0.95;
    bool valid = false;
};

// Exact (Clopper-Pearson) interval for a binomial proportion.
//
//   low  = BetaInv(alpha/2;       k,     n - k + 1)   for k > 0, else 0
//   high = BetaInv(1 - alpha/2;   k + 1, n - k)       for k < n, else 1
inline BinomialInterval clopper_pearson(long events, long trials, double level = 0.95) {
    BinomialInterval r;
    r.events = events;
    r.trials = trials;
    r.level = level;
    if (trials <= 0 || events < 0 || events > trials) return r;
    const double alpha = 1.0 - level;
    r.rate = static_cast<double>(events) / static_cast<double>(trials);
    r.low = (events == 0)
                ? 0.0
                : rare_detail::beta_inv(static_cast<double>(events),
                                        static_cast<double>(trials - events + 1),
                                        alpha / 2.0);
    r.high = (events == trials)
                 ? 1.0
                 : rare_detail::beta_inv(static_cast<double>(events + 1),
                                         static_cast<double>(trials - events),
                                         1.0 - alpha / 2.0);
    r.valid = true;
    return r;
}

// How the result is allowed to be described.
struct RareEventVerdict {
    enum class Status {
        Detected,     // enough events, and the interval excludes the floor
        Bounded,      // too few events to detect, but the interval still bounds it
        Unresolved    // not even a useful bound: more shots are needed
    };
    Status status = Status::Unresolved;
    BinomialInterval interval;
    long min_events = 0;
    double p_zero = 0.0;   // P(0 events) if the true rate were `reference_rate`
    std::string text;
};

// A rare effect is only "detected" once the interval excludes the level you
// would call absent, and there are enough events for the interval to mean
// something.  Below that it is bounded or unresolved, and the report says so
// rather than printing a number that looks like a measurement.
// `reference_rate`, when non-negative, is a rate the caller cares about (for
// example the leakage the model predicts).  It is used only to say how often
// the observed counts would have come out as they did if that rate were true,
// which is the number that turns "we saw nothing" into a statement.
inline RareEventVerdict rare_event(long events, long trials, double level = 0.95,
                                   long min_events = 5, double floor = 0.0,
                                   double reference_rate = -1.0) {
    RareEventVerdict v;
    v.interval = clopper_pearson(events, trials, level);
    v.min_events = min_events;
    if (!v.interval.valid) {
        v.text = "invalid: no trials";
        return v;
    }
    const double p = v.interval.rate;
    v.p_zero = (reference_rate >= 0.0)
                   ? std::pow(std::max(0.0, 1.0 - reference_rate),
                              static_cast<double>(trials))
                   : -1.0;

    char buf[256];
    if (events >= min_events && v.interval.low > floor) {
        v.status = RareEventVerdict::Status::Detected;
        std::snprintf(buf, sizeof buf,
                      "detected: %ld/%ld = %.3g [%.3g, %.3g] at level %.4g",
                      events, trials, p, v.interval.low, v.interval.high,
                      level);
    } else if (events == 0) {
        // The rule of three, exactly: 1 - (alpha/2)^(1/n).
        v.status = RareEventVerdict::Status::Bounded;
        if (v.p_zero >= 0.0)
            std::snprintf(buf, sizeof buf,
                          "bounded: 0/%ld events, rate below %.3g at level %.4g; "
                          "at the reference rate %.3g you would see zero %.0f%% "
                          "of the time",
                          trials, v.interval.high, level, reference_rate,
                          100.0 * v.p_zero);
        else
            std::snprintf(buf, sizeof buf,
                          "bounded: 0/%ld events, rate below %.3g at level %.4g",
                          trials, v.interval.high, level);
        if (v.interval.high <= 0.0) v.status = RareEventVerdict::Status::Unresolved;
    } else if (events < min_events) {
        v.status = RareEventVerdict::Status::Unresolved;
        std::snprintf(buf, sizeof buf,
                      "unresolved: %ld/%ld events is below the %ld needed; "
                      "interval [%.3g, %.3g] is too wide to claim an effect",
                      events, trials, min_events, v.interval.low, v.interval.high);
    } else {
        v.status = RareEventVerdict::Status::Bounded;
        std::snprintf(buf, sizeof buf,
                      "bounded: %ld/%ld = %.3g [%.3g, %.3g], interval includes "
                      "the floor %.3g",
                      events, trials, p, v.interval.low, v.interval.high, floor);
    }
    v.text = buf;
    return v;
}

// Sidak correction: the per-test level that keeps the family-wise error rate at
// `alpha` across `tests` independent comparisons.
inline double sidak_alpha(double alpha, long tests) {
    if (tests <= 1) return alpha;
    return 1.0 - std::pow(1.0 - alpha, 1.0 / static_cast<double>(tests));
}

// One sweep point of a rare-event measurement.
struct EventPoint {
    double x = 0.0;
    long events = 0;
    long trials = 0;
};

struct RareEventScan {
    std::string knob;
    std::string what;
    std::vector<EventPoint> points;
    double level = 0.95;          // family-wise
    long min_events = 5;
    double floor = 0.0;
    double reference_rate = -1.0;
    int detected = 0;
    int bounded = 0;
    int unresolved = 0;
    std::vector<RareEventVerdict> verdicts;   // per point, at the corrected level
};

// Classify every point of a sweep at a multiplicity-corrected level, so that
// scanning m points does not turn m chances to fire into m discoveries.
inline RareEventScan rare_event_scan(const std::string& knob, const std::string& what,
                                     const std::vector<EventPoint>& points,
                                     double level = 0.95, long min_events = 5,
                                     double floor = 0.0,
                                     double reference_rate = -1.0) {
    RareEventScan s;
    s.knob = knob;
    s.what = what;
    s.points = points;
    s.level = level;
    s.min_events = min_events;
    s.floor = floor;
    s.reference_rate = reference_rate;
    const long m = static_cast<long>(points.size());
    const double per_test = 1.0 - sidak_alpha(1.0 - level, m);
    for (const auto& p : points) {
        const RareEventVerdict v = rare_event(p.events, p.trials, per_test,
                                              min_events, floor, reference_rate);
        s.verdicts.push_back(v);
        switch (v.status) {
            case RareEventVerdict::Status::Detected: ++s.detected; break;
            case RareEventVerdict::Status::Bounded: ++s.bounded; break;
            case RareEventVerdict::Status::Unresolved: ++s.unresolved; break;
        }
    }
    return s;
}

}  // namespace qhal
