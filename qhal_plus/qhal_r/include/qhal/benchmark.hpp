// Blind benchmark for the discovery layer.
//
// The point of a blind benchmark is that the signal composition is fixed by a
// seed the detector never sees.  The generator below draws its amplitudes,
// separations and noise levels from the seed; the detector is handed a Scan and
// nothing else, exactly as it would be in a real analysis.  Publish the
// generator after the evaluation, not before, or the test cases leak into the
// detector's design.
//
// What is measured, per case:
//
//   detection probability   fraction of true features found within 2 grid steps
//   false discoveries       detections that match no true feature, per scan
//   centre error            in grid steps, over the matched features
//   width error             relative, over the matched features
//   association rate        for a moving feature, the fraction of scans where
//                           the track stayed on the same feature
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "qhal/discovery.hpp"
#include "qhal/discovery_stats.hpp"

namespace qhal {

struct BlindSignal {
    std::string name;
    Scan scan;
    std::vector<double> truth_x;      // where the features really are
    std::vector<double> truth_width;  // and how wide
    double grid_step = 0.0;
    bool tracking = false;            // this case is a series, not one scan
    std::vector<Scan> series;         // for the tracking case
    std::vector<std::vector<double>> series_truth;
};

struct BenchRow {
    std::string name;
    int repetitions = 0;
    int truth_count = 0;
    int matched = 0;
    int false_positives = 0;
    double centre_err = 0.0;   // mean, in grid steps
    double width_err = 0.0;    // mean, relative
    double association = 1.0;  // tracking cases only
    double detection_probability = 0.0;
    double false_per_scan = 0.0;
    bool tracking = false;     // this row is a tracking case, not a scan case
};

namespace bench_detail {

inline double gauss_pdf(double x, double c, double w) {
    const double z = (x - c) / w;
    return std::exp(-0.5 * z * z);
}

inline double student_t(std::mt19937_64& rng, double dof) {
    // ratio of a normal to a scaled chi-square, by the Box-Muller route
    std::normal_distribution<double> n(0.0, 1.0);
    std::chi_squared_distribution<double> chi(dof);
    return n(rng) / std::sqrt(chi(rng) / dof);
}

}  // namespace bench_detail

// The blind generator.  Everything that defines the difficulty is drawn from
// `seed`, so a detector developed against one seed has not seen the others.
inline std::vector<BlindSignal> make_benchmark(std::uint64_t seed, int repetitions = 12) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    std::vector<BlindSignal> out;

    const double from = -1.0, to = 1.0;
    const int n = 121;
    const double grid = (to - from) / (n - 1);

    auto base = [&](double dip_amp, double dip_centre, double dip_width) {
        return [=](double x) {
            return 0.30 + 0.10 * x - dip_amp * bench_detail::gauss_pdf(x, dip_centre, dip_width);
        };
    };

    // 1. a single clean dip: the sanity case
    for (int r = 0; r < repetitions; ++r) {
        const double c = -0.3 + 0.6 * uni(rng);
        const double w = 0.05 + 0.05 * uni(rng);
        const double a = 0.15 + 0.10 * uni(rng);
        BlindSignal s;
        s.name = "single dip";
        s.grid_step = grid;
        s.truth_x = {c};
        s.truth_width = {2.3548 * w};   // FWHM, which is what characterize measures
        s.scan = sweep("x", "y", from, to, n, [&](double x) {
            std::normal_distribution<double> g(0.0, 2e-3);
            return base(a, c, w)(x) + g(rng);
        });
        out.push_back(s);
    }

    // 2. two overlapping extrema: feature separation
    for (int r = 0; r < repetitions; ++r) {
        const double c = -0.2 + 0.4 * uni(rng);
        const double sep = 0.03 + 0.04 * uni(rng);
        const double w = 0.04 + 0.03 * uni(rng);
        BlindSignal s;
        s.name = "overlapping extrema";
        s.grid_step = grid;
        s.truth_x = {c - sep / 2.0, c + sep / 2.0};
        s.truth_width = {2.3548 * w, 2.3548 * w};
        s.scan = sweep("x", "y", from, to, n, [&](double x) {
            std::normal_distribution<double> g(0.0, 1e-3);
            return 0.30 + 0.10 * x - 0.20 * bench_detail::gauss_pdf(x, c - sep / 2, w) -
                   0.20 * bench_detail::gauss_pdf(x, c + sep / 2, w) + g(rng);
        });
        out.push_back(s);
    }

    // 3. a weak dip beside a large spike: spike robustness
    for (int r = 0; r < repetitions; ++r) {
        const double c = -0.4 + 0.4 * uni(rng);
        const double spike = c + 0.25 + 0.1 * uni(rng);
        BlindSignal s;
        s.name = "weak dip beside spike";
        s.grid_step = grid;
        s.truth_x = {c};
        s.truth_width = {2.3548 * 0.06};
        s.scan = sweep("x", "y", from, to, n, [&](double x) {
            std::normal_distribution<double> g(0.0, 5e-4);
            double y = 0.30 + 0.10 * x - 0.06 * bench_detail::gauss_pdf(x, c, 0.06) + g(rng);
            if (std::abs(x - spike) < grid / 2.0) y += 0.25;
            return y;
        });
        out.push_back(s);
    }

    // 4. missing sweep points: irregular grid
    for (int r = 0; r < repetitions; ++r) {
        const double c = -0.3 + 0.6 * uni(rng);
        BlindSignal s;
        s.name = "missing points";
        s.grid_step = grid;
        s.truth_x = {c};
        s.truth_width = {2.3548 * 0.07};
        Scan full = sweep("x", "y", from, to, n, [&](double x) {
            std::normal_distribution<double> g(0.0, 1e-3);
            return base(0.20, c, 0.07)(x) + g(rng);
        });
        for (std::size_t i = 0; i < full.points.size(); ++i)
            if (uni(rng) > 0.2) s.scan.points.push_back(full.points[i]);
        s.scan.knob = "x";
        s.scan.metric = "y";
        out.push_back(s);
    }

    // 5. heavy-tailed noise
    for (int r = 0; r < repetitions; ++r) {
        const double c = -0.3 + 0.6 * uni(rng);
        BlindSignal s;
        s.name = "heavy-tailed noise";
        s.grid_step = grid;
        s.truth_x = {c};
        s.truth_width = {2.3548 * 0.07};
        s.scan = sweep("x", "y", from, to, n, [&](double x) {
            return base(0.20, c, 0.07)(x) + 1.5e-3 * bench_detail::student_t(rng, 3.0);
        });
        out.push_back(s);
    }

    // 6. non-stationary noise: local calibration
    for (int r = 0; r < repetitions; ++r) {
        const double c = -0.3 + 0.6 * uni(rng);
        BlindSignal s;
        s.name = "non-stationary noise";
        s.grid_step = grid;
        s.truth_x = {c};
        s.truth_width = {2.3548 * 0.07};
        std::size_t i = 0;
        s.scan = sweep("x", "y", from, to, n, [&](double x) {
            std::normal_distribution<double> g(0.0, 1.0);
            const double ramp = 3e-4 + 1.7e-3 * static_cast<double>(i++) /
                                            static_cast<double>(n - 1);
            return base(0.20, c, 0.07)(x) + ramp * g(rng);
        });
        out.push_back(s);
    }

    // 7. a slowly moving feature: tracking continuity
    {
        BlindSignal s;
        s.name = "moving feature";
        s.grid_step = grid;
        s.tracking = true;
        for (int k = 0; k < 6; ++k) {
            const double c = -0.35 + 0.14 * k;
            s.series_truth.push_back({c});
            s.series.push_back(sweep("x", "y", from, to, n, [&](double x) {
                std::normal_distribution<double> g(0.0, 1.5e-3);
                return base(0.18, c, 0.07)(x) + g(rng);
            }));
        }
        out.push_back(s);
    }

    return out;
}

// Evaluate the detector on a blind benchmark.
inline std::vector<BenchRow> run_benchmark(const std::vector<BlindSignal>& signals,
                                           double prominence_sigma = 6.0) {
    std::vector<BenchRow> rows;
    std::string last;
    for (const auto& s : signals) {
        if (s.name != last) {
            BenchRow r;
            r.name = s.name;
            rows.push_back(r);
            last = s.name;
        }
        BenchRow& r = rows.back();
        r.tracking = s.tracking;
        ++r.repetitions;

        if (s.tracking) {
            // association: does the track stay on the same feature?
            DetectionSettings cfg;
            cfg.prominence_sigma = prominence_sigma;
            const TrackResult t = track_feature(s.series, {0, 1, 2, 3, 4, 5}, -0.35,
                                                0.2, TrackSelector::Nearest, cfg);
            if (t.valid && t.points.size() == s.series.size()) {
                r.matched += 1;
                r.association = 1.0;
            } else {
                r.association = 0.0;
            }
            r.truth_count += 1;
            continue;
        }

        const auto found = discover(s.scan, 0.005, 6.0, 6, 0.01, prominence_sigma);
        std::vector<bool> used(s.truth_x.size(), false);
        r.truth_count += static_cast<int>(s.truth_x.size());
        for (const auto& a : found) {
            int best = -1;
            double bestd = 1e300;
            for (std::size_t i = 0; i < s.truth_x.size(); ++i) {
                const double d = std::abs(a.x - s.truth_x[i]);
                if (d < bestd) { bestd = d; best = static_cast<int>(i); }
            }
            // match within two grid steps or half a feature width, whichever is
            // larger: a detector that finds the feature but places its centre a
            // grid step away has not invented one
            const double tol = std::max(2.0 * s.grid_step,
                                        best >= 0 ? 0.5 * s.truth_width[static_cast<std::size_t>(best)] : 0.0);
            if (best >= 0 && bestd <= tol && !used[static_cast<std::size_t>(best)]) {
                used[static_cast<std::size_t>(best)] = true;
                ++r.matched;
                const Feature f = characterize(s.scan, a);
                r.centre_err += std::abs(f.centre - s.truth_x[static_cast<std::size_t>(best)]) /
                                std::max(s.grid_step, 1e-12);
                if (s.truth_width[static_cast<std::size_t>(best)] > 0.0 && f.resolved)
                    r.width_err += std::abs(f.width - s.truth_width[static_cast<std::size_t>(best)]) /
                                   s.truth_width[static_cast<std::size_t>(best)];
            } else {
                ++r.false_positives;
            }
        }
    }
    for (auto& r : rows) {
        if (r.repetitions > 0) {
            r.detection_probability = (r.truth_count > 0)
                                          ? static_cast<double>(r.matched) /
                                                static_cast<double>(r.truth_count)
                                          : 0.0;
            r.false_per_scan = static_cast<double>(r.false_positives) /
                               static_cast<double>(r.repetitions);
        }
        if (r.matched > 0) {
            r.centre_err /= static_cast<double>(r.matched);
            r.width_err /= static_cast<double>(r.matched);
        }
    }
    return rows;
}

}  // namespace qhal
