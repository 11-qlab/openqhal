// Statistics for the discovery layer: noise, null calibration, and controlled
// interventions.
//
// The deterministic detector in discovery.hpp answers "is there structure in
// this curve". It does not answer "would a curve with no structure have
// produced the same answer", and that is the only question that turns a feature
// into evidence. This header adds the three things that answer it:
//
//   noise regimes       shot noise, Gaussian, correlated (AR1), drift, outliers
//   null calibration    run the detector on scans that contain nothing and
//                       measure how often it still fires
//   interventions       repeat a sweep while changing one coupling, and track
//                       whether the feature follows that coupling
//
// A fixed k-sigma threshold has no known false-positive rate on a correlated
// scan: adjacent points share noise, and a scan of n points is n chances to
// fire. Only the empirical rate is trustworthy, so it is measured, not assumed.
#pragma once

#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "qhal/discovery.hpp"

namespace qhal {

// ---------------------------------------------------------------------------
// Noise regimes
// ---------------------------------------------------------------------------

struct NoiseSpec {
    enum class Kind { Shot, Gaussian, Ar1, Drift, Outliers };
    std::string name = "gaussian";
    Kind kind = Kind::Gaussian;
    double shots = 10000.0;   // Shot: counts per point
    double sigma = 0.0;       // Gaussian / Ar1 / Outliers: absolute scale
    double rho = 0.8;         // Ar1: correlation between neighbours
    double drift = 0.0;       // Drift: total change across the scan
    double outlier_frac = 0.0;
    double outlier_size = 0.0;
};

// Apply one noise regime to a smooth baseline scan.  The baseline is the null
// hypothesis: whatever the caller believes the response would be with no
// feature present.
inline Scan add_noise(const Scan& baseline, const NoiseSpec& spec,
                      std::uint64_t seed) {
    Scan out = baseline;
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> gauss(0.0, 1.0);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const std::size_t n = out.size();
    if (n == 0) return out;

    switch (spec.kind) {
        case NoiseSpec::Kind::Shot: {
            // a probability measured with a finite number of shots
            for (auto& p : out.points) {
                const double prob = std::min(1.0, std::max(0.0, p.y));
                std::binomial_distribution<long> bin(
                    static_cast<long>(std::max(1.0, spec.shots)), prob);
                p.y = static_cast<double>(bin(rng)) / std::max(1.0, spec.shots);
            }
            break;
        }
        case NoiseSpec::Kind::Gaussian: {
            for (auto& p : out.points) p.y += spec.sigma * gauss(rng);
            break;
        }
        case NoiseSpec::Kind::Ar1: {
            // correlated measurement noise: neighbouring points share a draw
            double e = 0.0;
            for (auto& p : out.points) {
                e = spec.rho * e + std::sqrt(std::max(0.0, 1.0 - spec.rho * spec.rho)) * gauss(rng);
                p.y += spec.sigma * e;
            }
            break;
        }
        case NoiseSpec::Kind::Drift: {
            // a slow linear drift that the scan cannot separate from structure
            for (std::size_t i = 0; i < n; ++i) {
                const double t = static_cast<double>(i) / static_cast<double>(n - 1);
                out.points[i].y += spec.drift * (t - 0.5);
            }
            break;
        }
        case NoiseSpec::Kind::Outliers: {
            for (auto& p : out.points) {
                p.y += spec.sigma * gauss(rng);
                if (uni(rng) < spec.outlier_frac) p.y += spec.outlier_size;
            }
            break;
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Null calibration
// ---------------------------------------------------------------------------

// Wilson score interval for a proportion.  Unlike the normal approximation it
// stays inside [0, 1] and does not collapse to a point when k = 0, which is
// exactly the case a false-discovery rate has to report honestly.
struct WilsonInterval {
    double low = 0.0, high = 0.0, point = 0.0;
    long k = 0, n = 0;
};

inline WilsonInterval wilson(long k, long n, double z = 1.959964) {
    WilsonInterval w;
    w.k = k;
    w.n = n;
    if (n <= 0) return w;
    const double p = static_cast<double>(k) / static_cast<double>(n);
    const double z2 = z * z;
    const double den = 1.0 + z2 / static_cast<double>(n);
    const double centre = (p + z2 / (2.0 * static_cast<double>(n))) / den;
    const double half = z * std::sqrt(p * (1.0 - p) / static_cast<double>(n) +
                                      z2 / (4.0 * static_cast<double>(n) *
                                            static_cast<double>(n))) / den;
    w.point = p;
    w.low = std::max(0.0, centre - half);
    w.high = std::min(1.0, centre + half);
    return w;
}

// Noise level of a scan measured locally, then taken as the largest local
// value.  Shot noise is heteroscedastic: a sweep that runs from p = 0.02 to
// p = 0.5 has five times the sigma at one end as at the other, so one global
// estimate is either too loose somewhere or too tight somewhere else.  Taking
// the maximum keeps the false-discovery rate at or below the calibrated level.
inline double estimate_noise_local(const Scan& s, int block = 40) {
    const std::size_t n = s.size();
    if (n < 5) return 0.0;
    const std::size_t b = static_cast<std::size_t>(std::max(5, block));
    double worst = 0.0;
    for (std::size_t from = 0; from + 2 < n; from += b) {
        const std::size_t to = std::min(n, from + b + 2);
        Scan part;
        part.knob = s.knob;
        part.metric = s.metric;
        for (std::size_t i = from; i < to; ++i) part.points.push_back(s.points[i]);
        worst = std::max(worst, estimate_noise(part));
    }
    return worst;
}

struct NullCalibration {
    std::string regime;
    int trials = 0;
    double k = 6.0;
    double fdr_scan = 0.0;    // fraction of null scans with at least one feature
    double fdr_point = 0.0;   // mean features per null scan
    double min_score = 0.0;   // the prominence floor this was measured at
    double prominence_sigma = 0.0;  // non-zero when the floor was noise-relative
    long fired = 0;           // scans with at least one feature (numerator)
    long features = 0;        // total features reported across all scans
    WilsonInterval interval;  // on fdr_scan
    double expected_false = 0.0;  // false features expected per scan under the null
};

// How often does the detector fire on scans that contain nothing?
//
// `baseline` is the smooth response the caller expects with no feature present;
// noise is added to it `trials` times and the detector is run on each.
inline NullCalibration calibrate_null(const Scan& baseline, const NoiseSpec& spec,
                                      int trials, std::uint64_t seed, double k = 6.0,
                                      double min_prominence_frac = 0.005,
                                      double prominence_sigma = 0.0) {
    NullCalibration c;
    c.regime = spec.name;
    c.trials = trials;
    c.k = k;
    c.min_score = min_prominence_frac;
    c.prominence_sigma = prominence_sigma;
    if (trials <= 0 || baseline.size() < 5) return c;
    int fired = 0;
    long total = 0;
    for (int t = 0; t < trials; ++t) {
        const Scan noisy = add_noise(baseline, spec, seed + static_cast<std::uint64_t>(t));
        const auto found = find_anomalies(noisy, min_prominence_frac, k, 6, 0.01,
                                          prominence_sigma);
        if (!found.empty()) ++fired;
        total += static_cast<long>(found.size());
    }
    c.fired = fired;
    c.features = total;
    c.fdr_scan = static_cast<double>(fired) / static_cast<double>(trials);
    c.fdr_point = static_cast<double>(total) / static_cast<double>(trials);
    c.interval = wilson(fired, trials);
    // Every feature found on a null scan is false by construction, so the
    // expected number of false features per scan is just fdr_point.  Dividing
    // that by what the detector reports on real data gives the number a reader
    // means by "false discovery rate"; see estimated_fdr.
    c.expected_false = c.fdr_point;
    return c;
}

// Expected fraction of reported features that are false, given what the null
// calibration says and what the detector actually reported on real data.
inline double estimated_fdr(double expected_false_per_scan, double observed_per_scan) {
    if (observed_per_scan <= 0.0) return 0.0;
    return std::min(1.0, expected_false_per_scan / observed_per_scan);
}

// ---------------------------------------------------------------------------
// Feature characterisation
// ---------------------------------------------------------------------------

struct Feature {
    double centre = 0.0;      // vertex of the parabola through the point and its neighbours
    double centre_err = 0.0;  // half a grid step: a feature cannot be located finer than the sampling
    double width = 0.0;       // full width at half prominence; 0 when it runs off the window
    double left_depth = 0.0;
    double right_depth = 0.0;
    double asymmetry = 0.0;   // |left - right| / (left + right)
    double prominence = 0.0;
    bool resolved = false;    // both half-prominence crossings found inside the window
};

// Measure a feature rather than describing it.  The width is taken at half
// prominence by linear interpolation, which is the one number that makes two
// features comparable across scans and resolutions.
inline Feature characterize(const Scan& s, const Anomaly& a, int window = 8) {
    Feature f;
    const std::size_t n = s.size();
    if (n < 3) return f;
    std::size_t at = 0;
    double best = 1e300;
    for (std::size_t i = 0; i < n; ++i) {
        const double d = std::abs(s.points[i].x - a.x);
        if (d < best) { best = d; at = i; }
    }
    if (at == 0 || at + 1 >= n) return f;

    const double x0 = s.points[at - 1].x, x1 = s.points[at].x;
    const double y0 = s.points[at - 1].y, y1 = s.points[at].y, y2 = s.points[at + 1].y;
    const double dx = x1 - x0;
    const double den = y0 - 2.0 * y1 + y2;
    f.centre = (std::abs(den) > 1e-300) ? x1 + 0.5 * dx * (y0 - y2) / den : x1;
    // the vertex can only move inside its own cell; anything further is noise
    if (std::abs(f.centre - x1) > dx) f.centre = x1;
    f.centre_err = 0.5 * dx;

    const bool is_min = (a.shape == "local minimum");
    // half prominence level, in the direction the feature points
    const double half = is_min ? 0.5 : -0.5;
    double prom = 0.0;
    for (long j = std::max<long>(0, static_cast<long>(at) - window);
         j < static_cast<long>(at); ++j) {
        const double v = s.points[static_cast<std::size_t>(j)].y;
        prom = (j == std::max<long>(0, static_cast<long>(at) - window))
                   ? v : (is_min ? std::max(prom, v) : std::min(prom, v));
    }
    double prom_r = 0.0;
    bool has_r = false;
    for (std::size_t j = at + 1;
         j <= std::min(n - 1, at + static_cast<std::size_t>(window)); ++j) {
        const double v = s.points[j].y;
        prom_r = has_r ? (is_min ? std::max(prom_r, v) : std::min(prom_r, v)) : v;
        has_r = true;
    }
    if (!has_r) return f;
    f.left_depth = std::abs(prom - y1);
    f.right_depth = std::abs(prom_r - y1);
    const double sum = f.left_depth + f.right_depth;
    f.asymmetry = (sum > 1e-300) ? std::abs(f.left_depth - f.right_depth) / sum : 0.0;
    f.prominence = is_min ? std::min(prom, prom_r) - y1 : y1 - std::max(prom, prom_r);

    const double level = y1 + half * f.prominence;
    auto cross = [&](long from, long to, long step) -> double {
        for (long j = from; j != to; j += step) {
            const long k = j + step;
            if (k < 0 || k >= static_cast<long>(n)) break;
            const double ya = s.points[static_cast<std::size_t>(j)].y;
            const double yb = s.points[static_cast<std::size_t>(k)].y;
            if ((ya - level) * (yb - level) <= 0.0 && std::abs(yb - ya) > 1e-300) {
                const double t = (level - ya) / (yb - ya);
                return s.points[static_cast<std::size_t>(j)].x +
                       t * (s.points[static_cast<std::size_t>(k)].x -
                            s.points[static_cast<std::size_t>(j)].x);
            }
        }
        return 0.0;
    };
    const double xl = cross(static_cast<long>(at),
                            std::max<long>(0, static_cast<long>(at) - window), -1);
    const double xr = cross(static_cast<long>(at),
                            std::min<long>(static_cast<long>(n) - 1,
                                           static_cast<long>(at) + window), +1);
    if (xl != 0.0 && xr != 0.0 && xr > xl) {
        f.width = xr - xl;
        f.resolved = true;
    }
    return f;
}

// ---------------------------------------------------------------------------
// Interventions: does the feature follow the coupling you blame?
// ---------------------------------------------------------------------------

struct Track {
    double knob = 0.0;        // the intervention value at which it was followed
    double x = 0.0;           // where the feature sits
    double y = 0.0;
    std::string shape;
};

struct TrackResult {
    std::string name;
    std::vector<Track> points;   // one per intervention value, matched in order
    double slope = 0.0;          // least-squares d(feature position)/d(knob)
    double slope_err = 0.0;
    double depth_change = 0.0;   // last y minus first y
    bool branch_swap = false;    // the track jumped to a different feature
    // A slope across a branch swap is not a dependence, so when the track jumps
    // it is reported as two segments with their own slopes and the interval
    // where the transition happened.
    std::vector<double> segment_slope, segment_slope_err;
    std::vector<std::size_t> segment_from, segment_to;   // inclusive index ranges
    double transition_knob = 0.0;
    bool valid = false;
};

// How to pick the feature to follow in each scan.  Nearest keeps one feature's
// identity across the series but loses the thread when the feature moves
// further than the tolerance; DeepestMinimum re-identifies by depth each time,
// which is what a resonance study wants.
enum class TrackSelector { Nearest, DeepestMinimum };

// Follow one feature across a series of scans taken at increasing intervention
// strength.  A mechanism claim is only as good as this: if the feature does not
// move when the coupling is changed, the coupling is not what makes it.
inline TrackResult track_feature(const std::vector<Scan>& scans,
                                 const std::vector<double>& knob,
                                 double start_x, double match_tol,
                                 TrackSelector sel = TrackSelector::Nearest,
                                 const DetectionSettings& cfg = DetectionSettings{}) {
    TrackResult r;
    if (scans.size() != knob.size() || scans.empty()) return r;
    double x = start_x;
    std::string want_shape;   // identity includes the kind of feature, not just where it is
    for (std::size_t i = 0; i < scans.size(); ++i) {
        const auto found = discover(scans[i], cfg);
        const Anomaly* pick = nullptr;
        if (sel == TrackSelector::DeepestMinimum) {
            for (const auto& a : found)
                if (a.shape == "local minimum" && (!pick || a.y < pick->y)) pick = &a;
            if (!pick) return r;
        } else {
            double best = 1e300;
            for (const auto& a : found) {
                if (!want_shape.empty() && a.shape != want_shape) continue;
                const double d = std::abs(a.x - x);
                if (d < best) { best = d; pick = &a; }
            }
            if (!pick || best > match_tol) return r;   // lost the thread
        }
        if (want_shape.empty()) want_shape = pick->shape;
        Track t;
        t.knob = knob[i];
        t.x = pick->x;
        t.y = pick->y;
        t.shape = pick->shape;
        r.points.push_back(t);
        x = pick->x;
    }
    if (r.points.size() < 3) return r;

    // A jump much larger than every other step means the track changed branch
    // rather than moved, and a slope fitted through it would be meaningless.
    if (scans[0].size() >= 2) {
        const double grid = std::abs(scans[0].points[1].x - scans[0].points[0].x);
        std::vector<double> steps;
        for (std::size_t i = 1; i < r.points.size(); ++i)
            steps.push_back(std::abs(r.points[i].x - r.points[i - 1].x));
        std::sort(steps.begin(), steps.end());
        const double largest = steps.back();
        const double second = steps.size() >= 2 ? steps[steps.size() - 2] : 0.0;
        if (largest > std::max(4.0 * second, 3.0 * grid)) r.branch_swap = true;
    }

    // least squares of position against the intervention
    const std::size_t m = r.points.size();
    double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
    for (const auto& p : r.points) {
        sx += p.knob;
        sy += p.x;
        sxx += p.knob * p.knob;
        sxy += p.knob * p.x;
    }
    const double den = static_cast<double>(m) * sxx - sx * sx;
    if (std::abs(den) > 1e-300) r.slope = (static_cast<double>(m) * sxy - sx * sy) / den;
    double ss = 0.0;
    for (const auto& p : r.points) {
        const double e = p.x - (sy / static_cast<double>(m) +
                                r.slope * (p.knob - sx / static_cast<double>(m)));
        ss += e * e;
    }
    r.slope_err = std::sqrt(ss / static_cast<double>(m - 2) / std::max(1e-300, sxx)) ;
    r.depth_change = r.points.back().y - r.points.front().y;

    // Segment the track.  A single slope across a jump is not a dependence, so
    // when the track jumps it is split at the largest step and each piece gets
    // its own fit.
    auto fit = [&](std::size_t a, std::size_t b, double& slope, double& err) {
        const std::size_t cnt = b - a + 1;
        slope = 0.0;
        err = 0.0;
        if (cnt < 2) return;
        double mx = 0.0, my = 0.0;
        for (std::size_t i = a; i <= b; ++i) { mx += r.points[i].knob; my += r.points[i].x; }
        mx /= static_cast<double>(cnt);
        my /= static_cast<double>(cnt);
        double sxy = 0.0, sxx = 0.0;
        for (std::size_t i = a; i <= b; ++i) {
            sxy += (r.points[i].knob - mx) * (r.points[i].x - my);
            sxx += (r.points[i].knob - mx) * (r.points[i].knob - mx);
        }
        if (sxx <= 1e-300) return;
        slope = sxy / sxx;
        double ss2 = 0.0;
        for (std::size_t i = a; i <= b; ++i) {
            const double e = r.points[i].x - (my + slope * (r.points[i].knob - mx));
            ss2 += e * e;
        }
        err = (cnt > 2) ? std::sqrt(ss2 / static_cast<double>(cnt - 2) / sxx) : 0.0;
    };
    if (r.branch_swap) {
        std::size_t jump = 1;
        double worst = -1.0;
        for (std::size_t i = 1; i < r.points.size(); ++i) {
            const double d = std::abs(r.points[i].x - r.points[i - 1].x);
            if (d > worst) { worst = d; jump = i; }
        }
        r.transition_knob = r.points[jump].knob;
        double s1 = 0.0, e1 = 0.0, s2 = 0.0, e2 = 0.0;
        fit(0, jump - 1, s1, e1);
        fit(jump, r.points.size() - 1, s2, e2);
        r.segment_from = {0, jump};
        r.segment_to = {jump - 1, r.points.size() - 1};
        r.segment_slope = {s1, s2};
        r.segment_slope_err = {e1, e2};
    } else {
        r.segment_from = {0};
        r.segment_to = {r.points.size() - 1};
        r.segment_slope = {r.slope};
        r.segment_slope_err = {r.slope_err};
    }
    r.valid = true;
    return r;
}

}  // namespace qhal
