// Automated anomaly discovery on parameter sweeps (research layer).
//
// The point of a sweep is to find what the model does *not* do smoothly.  A
// scan is a sequence of measurements of one metric against one knob; a smooth
// response is the null hypothesis, and anything the scan's own local structure
// cannot explain is a candidate feature that has to be traced before it is
// believed.
//
// Two detectors run together, because they catch different things:
//
//   shape     - local extrema whose prominence exceeds a fraction of the scan
//               range.  A resonance, a level crossing or an interference lobe
//               shows up here even when it is broad, because prominence is a
//               local measurement and does not care about a global trend.
//   residual  - a median-filter baseline and a MAD-scaled z score, which catch
//               the things that are not extrema at all: spikes, steps and
//               slope breaks.
//
// Every candidate then gets a trace: is it symmetric, what do its neighbours
// do, and how far does it stand above the scan's own scatter.  An anomaly with
// no trace is reported as unexplained rather than promoted to a discovery.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace qhal {

struct ScanPoint {
    double x = 0.0;
    double y = 0.0;
};

struct Scan {
    std::string knob;    // what was swept, e.g. "delta"
    std::string metric;  // what was measured, e.g. "p_correct"
    std::vector<ScanPoint> points;

    std::size_t size() const { return points.size(); }
};

// Build a scan by evaluating f on a uniform grid, endpoints included.
template <class F>
inline Scan sweep(const std::string& knob, const std::string& metric,
                  double from, double to, int n, F f) {
    Scan s;
    s.knob = knob;
    s.metric = metric;
    if (n < 2) return s;
    for (int i = 0; i < n; ++i) {
        const double x = from + (to - from) * static_cast<double>(i) /
                                    static_cast<double>(n - 1);
        s.points.push_back({x, f(x)});
    }
    return s;
}

// Robust noise level of a scan, from its second differences.
//
//   sigma = median(|y[i+1] - 2 y[i] + y[i-1]|) / (0.6745 sqrt(6))
//
// A smooth trend has almost no second difference, so this sees the noise and
// not the signal, which is what makes it usable as a prominence floor.  It is
// the standard estimator; the constants come from the median of a half-normal
// and from var(second difference) = 6 sigma^2 for white noise.
inline double estimate_noise(const Scan& s) {
    const std::size_t n = s.size();
    if (n < 3) return 0.0;
    std::vector<double> d2;
    d2.reserve(n - 2);
    for (std::size_t i = 1; i + 1 < n; ++i)
        d2.push_back(std::abs(s.points[i + 1].y - 2.0 * s.points[i].y + s.points[i - 1].y));
    std::sort(d2.begin(), d2.end());
    const std::size_t mid = d2.size() / 2;
    const double med = (d2.size() % 2 == 1)
                           ? d2[mid]
                           : 0.5 * (d2[mid - 1] + d2[mid]);
    return med / (0.6745 * std::sqrt(6.0));
}

struct Anomaly {
    double x = 0.0;
    double y = 0.0;
    double score = 0.0;  // how far it stands out, as a fraction of the scan range
    std::string shape;   // local minimum, local maximum, spike, step, slope break
    std::string trace;   // symmetry and neighbourhood, or why it is unexplained
};

namespace discovery_detail {

inline double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    const std::size_t mid = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid), v.end());
    double m = v[mid];
    if (v.size() % 2 == 0) {
        std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(mid - 1), v.end());
        m = 0.5 * (m + v[mid - 1]);
    }
    return m;
}

// A robust sigma from the median absolute deviation, floored so that a
// deterministic model with round-off noise does not report every wiggle.
inline double robust_sigma(const std::vector<double>& r, double floor_sigma) {
    std::vector<double> a(r.size());
    for (std::size_t i = 0; i < r.size(); ++i) a[i] = std::abs(r[i]);
    const double mad = median_of(a);
    return std::max(1.4826 * mad, floor_sigma);
}

}  // namespace discovery_detail

// Find candidate features in a scan.
//
//   min_prominence_frac  an extremum must stand this far above its neighbours,
//                        as a fraction of the scan's full range, to count
//   k                    residual threshold in robust sigma
//   window               half-width of the neighbourhood used for both
// `prominence_sigma`, when positive, replaces the range-relative prominence
// floor with one measured in units of the scan's own noise.  On noisy data the
// range-relative floor is the wrong normalisation: the scan range is set by the
// trend, while the features the detector chases are set by the noise, so a
// fraction-of-range floor either passes everything or nothing.  Measured on
// 10,000 null sweeps, the range-relative floor fired on every scan at every
// shot count down to 100; see discovery_stats.hpp.
inline std::vector<Anomaly> find_anomalies(const Scan& s,
                                           double min_prominence_frac = 0.005,
                                           double k = 6.0, int window = 6,
                                           double min_jump_frac = 0.01,
                                           double prominence_sigma = 0.0) {
    std::vector<Anomaly> out;
    const std::size_t n = s.size();
    if (n < 5) return out;

    double lo = s.points[0].y, hi = s.points[0].y;
    for (const auto& p : s.points) {
        lo = std::min(lo, p.y);
        hi = std::max(hi, p.y);
    }
    const double range = hi - lo;
    if (!(range > 0.0)) return out;   // a flat scan has nothing to explain
    const double noise = (prominence_sigma > 0.0) ? estimate_noise(s) : 0.0;
    const double prom_floor = (prominence_sigma > 0.0)
                                  ? prominence_sigma * noise
                                  : min_prominence_frac * range;

    const int w = std::max(1, window);
    auto idx = [&](long i) -> std::size_t {
        return static_cast<std::size_t>(std::min<long>(std::max<long>(i, 0),
                                                       static_cast<long>(n) - 1));
    };

    // --- jump detector first: first differences, median-filtered -----------
    //
    // A median filter on the values themselves reconstructs a step exactly when
    // the step sits at the centre of its window, so it cannot be the only
    // detector.  A step and a spike are both localised anomalies in the
    // *differences*, where a smooth trend is not.
    std::vector<bool> outlier(n, false);
    {
        std::vector<double> d(n - 1), base_d(n - 1, 0.0), resid_d(n - 1, 0.0);
        for (std::size_t i = 0; i + 1 < n; ++i) d[i] = s.points[i + 1].y - s.points[i].y;
        double maxd = 0.0;
        for (double v : d) maxd = std::max(maxd, std::abs(v));
        for (std::size_t i = 0; i < d.size(); ++i) {
            std::vector<double> win;
            for (long j = static_cast<long>(i) - w; j <= static_cast<long>(i) + w; ++j)
                win.push_back(d[idx(j)]);
            base_d[i] = discovery_detail::median_of(win);
            resid_d[i] = d[i] - base_d[i];
        }
        const double sig = discovery_detail::robust_sigma(
            resid_d, std::max(1e-12, 1e-9 * std::max(maxd, 1e-30)));

        // A jump also has to be a real level change.  Curvature leaves a small
        // residual in the difference sequence however smooth the curve is, and
        // without this gate every turning point of a Gaussian reads as a step.
        const double jump_gate = (prominence_sigma > 0.0)
                                     ? prominence_sigma * noise
                                     : min_jump_frac * range;
        std::vector<long> flagged;
        for (std::size_t i = 0; i < d.size(); ++i)
            if (std::abs(resid_d[i]) > k * sig && std::abs(resid_d[i]) > jump_gate)
                flagged.push_back(static_cast<long>(i));
        for (std::size_t f = 0; f < flagged.size();) {
            std::size_t g = f;
            while (g + 1 < flagged.size() && flagged[g + 1] == flagged[g] + 1) ++g;
            const long first = flagged[f], last = flagged[g];
            const bool spike = (g == f + 1) && (d[idx(first)] * d[idx(last)] < 0.0);
            const std::size_t at = static_cast<std::size_t>(spike ? first + 1 : last);
            double worst = 0.0;
            for (std::size_t j = f; j <= g; ++j)
                worst = std::max(worst, std::abs(resid_d[idx(flagged[j])]));
            Anomaly a;
            a.x = s.points[idx(static_cast<long>(at))].x;
            a.y = s.points[idx(static_cast<long>(at))].y;
            a.score = worst / range;   // same units as the prominence score
            a.shape = spike ? "spike" : "step";
            out.push_back(a);
            // a spike is a bad point, and the extrema either side of it are
            // artefacts of it, so keep the shape detector away from them
            if (spike) outlier[idx(static_cast<long>(at))] = true;
            f = g + 1;
        }
    }

    // --- shape detector: local extrema with prominence ---------------------
    //
    // Prominence is a local measurement, so a broad resonance is found even
    // when it sits on a steep global trend.  Points already reported as spikes
    // are skipped, both as extrema and as shoulders.
    for (long i = 1; i + 1 < static_cast<long>(n); ++i) {
        if (outlier[idx(i)]) continue;
        const double y = s.points[idx(i)].y;
        const double yl = s.points[idx(i - 1)].y;
        const double yr = s.points[idx(i + 1)].y;
        const bool is_min = (y <= yl && y <= yr) && (y < yl || y < yr);
        const bool is_max = (y >= yl && y >= yr) && (y > yl || y > yr);
        if (!is_min && !is_max) continue;

        bool has_l = false, has_r = false;
        double left = 0.0, right = 0.0;
        for (long j = std::max<long>(0, i - w); j < i; ++j) {
            if (outlier[idx(j)]) continue;
            const double v = s.points[idx(j)].y;
            left = has_l ? (is_min ? std::max(left, v) : std::min(left, v)) : v;
            has_l = true;
        }
        for (long j = i + 1; j <= std::min<long>(static_cast<long>(n) - 1, i + w); ++j) {
            if (outlier[idx(j)]) continue;
            const double v = s.points[idx(j)].y;
            right = has_r ? (is_min ? std::max(right, v) : std::min(right, v)) : v;
            has_r = true;
        }
        if (!has_l || !has_r) continue;
        const double prominence =
            is_min ? std::min(left, right) - y : y - std::max(left, right);
        if (prominence < prom_floor) continue;

        Anomaly a;
        a.x = s.points[idx(i)].x;
        a.y = y;
        a.score = (prom_floor > 0.0) ? prominence / prom_floor : 0.0;
        a.shape = is_min ? "local minimum" : "local maximum";
        out.push_back(a);
    }

    std::sort(out.begin(), out.end(), [](const Anomaly& a, const Anomaly& b) {
        return a.x < b.x;
    });
    return out;
}

// Trace one anomaly: how symmetric is the feature, and what do its immediate
// neighbours say.  This is the step that separates a feature from noise, so it
// is reported next to every candidate rather than folded into a boolean.
inline void trace_anomaly(const Scan& s, Anomaly& a, int span = 3) {
    const std::size_t n = s.size();
    if (n < 3) return;
    std::size_t at = 0;
    double best = 1e300;
    for (std::size_t i = 0; i < n; ++i) {
        const double d = std::abs(s.points[i].x - a.x);
        if (d < best) { best = d; at = i; }
    }
    double lo = s.points[0].y, hi = s.points[0].y;
    for (const auto& p : s.points) {
        lo = std::min(lo, p.y);
        hi = std::max(hi, p.y);
    }
    const double range = std::max(hi - lo, 1e-300);

    double asym = 0.0;
    int pairs = 0;
    for (int d = 1; d <= span; ++d) {
        if (at < static_cast<std::size_t>(d) || at + static_cast<std::size_t>(d) >= n) break;
        asym += std::abs(s.points[at + d].y - s.points[at - d].y);
        ++pairs;
    }
    if (pairs > 0) asym /= static_cast<double>(pairs);

    char buf[256];
    const double asym_pct = 100.0 * asym / range;
    if (asym_pct < 5.0)
        std::snprintf(buf, sizeof buf,
                      "symmetric about %s=%.4g to %.1f%% of the range",
                      s.knob.c_str(), a.x, asym_pct);
    else
        std::snprintf(buf, sizeof buf,
                      "asymmetric about %s=%.4g (neighbours differ by %.1f%% of "
                      "the range)",
                      s.knob.c_str(), a.x, asym_pct);
    a.trace = buf;
}

// The detector's settings in one place, so that the detection path and the
// tracking path cannot silently disagree.  A blind benchmark found exactly
// that: tracking ran with the defaults while detection used the noise-aware
// floor, so a feature found at q = 6 could not be followed.
struct DetectionSettings {
    double min_prominence_frac = 0.005;
    double k = 6.0;
    int window = 6;
    double min_jump_frac = 0.01;
    double prominence_sigma = 0.0;
};

// Detect and trace in one call.
inline std::vector<Anomaly> discover(const Scan& s, double min_prominence_frac = 0.005,
                                     double k = 6.0, int window = 6,
                                     double min_jump_frac = 0.01,
                                     double prominence_sigma = 0.0) {
    std::vector<Anomaly> a = find_anomalies(s, min_prominence_frac, k, window,
                                            min_jump_frac, prominence_sigma);
    for (auto& x : a) trace_anomaly(s, x);
    return a;
}

// Settings-based entry point, defined after the positional one so that the two
// cannot drift apart.
inline std::vector<Anomaly> discover(const Scan& s, const DetectionSettings& cfg) {
    return discover(s, cfg.min_prominence_frac, cfg.k, cfg.window,
                    cfg.min_jump_frac, cfg.prominence_sigma);
}

}  // namespace qhal
