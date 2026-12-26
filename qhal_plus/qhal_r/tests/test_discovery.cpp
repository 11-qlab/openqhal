#include "qhal/discovery.hpp"
#include "qhal/discovery_stats.hpp"
#include "qhal/two_qubit.hpp"
#include "harness.hpp"
#include <cmath>
using namespace qhal;
using namespace qtest;

int main() {
    // A smooth response is the null hypothesis: nothing to report.
    const Scan line = sweep("x", "y", -1.0, 1.0, 41, [](double x) { return 2.0 + 3.0 * x; });
    truth("smooth line has no anomalies", discover(line).empty());

    // A dip: one local minimum, and it should come back symmetric.
    const Scan dip = sweep("x", "y", -2.0, 2.0, 81, [](double x) {
        return 0.5 - std::exp(-x * x);
    });
    const std::vector<Anomaly> d = discover(dip);
    truth("dip found exactly once", d.size() == 1);
    if (!d.empty()) {
        near("dip location", d[0].x, 0.0, 0.05);
        truth("dip is a local minimum", d[0].shape == "local minimum");
        truth("dip traces as symmetric", d[0].trace.find("symmetric") != std::string::npos);
    }

    // A peak, same idea the other way up.
    const Scan peak = sweep("x", "y", -2.0, 2.0, 81, [](double x) {
        return 0.5 + std::exp(-x * x);
    });
    const std::vector<Anomaly> p = discover(peak);
    truth("peak found exactly once", p.size() == 1);
    if (!p.empty()) truth("peak is a local maximum", p[0].shape == "local maximum");

    // A step is not an extremum at all: the residual detector has to catch it.
    const Scan step = sweep("x", "y", -1.0, 1.0, 81, [](double x) {
        return x < 0.0 ? 0.0 : 1.0;
    });
    const std::vector<Anomaly> st = discover(step);
    truth("step found", !st.empty());
    if (!st.empty()) {
        near("step location", st[0].x, 0.0, 0.05);
        truth("step is labelled a step", st[0].shape == "step");
    }

    // A single bad point in an otherwise smooth scan.
    Scan spike = sweep("x", "y", -1.0, 1.0, 41, [](double x) { return 1.0 + 0.5 * x; });
    spike.points[20].y += 1.0;
    const std::vector<Anomaly> sp = discover(spike);
    truth("spike found", sp.size() == 1);
    if (!sp.empty()) near("spike location", sp[0].x, spike.points[20].x, 1e-12);

    // A scan with no range has nothing to explain and must not divide by zero.
    const Scan flat = sweep("x", "y", 0.0, 1.0, 21, [](double) { return 3.0; });
    truth("flat scan reports nothing", discover(flat).empty());

    // Deterministic physics: the monotone models must stay quiet.  This is the
    // false-positive check that matters, because these curves are noise-free
    // and a median filter would happily report round-off as a feature.
    const Scan cx = sweep("T", "coherent", 20.0, 320.0, 21,
                          [](double T) { return cx_gate(T).coherent; });
    truth("monotone CX curve has no anomalies", discover(cx).empty());
    const Scan cz = sweep("T", "fidelity", 20.0, 500.0, 25,
                          [](double T) { return cz_gate(T).fidelity; });
    truth("monotone CZ curve has no anomalies", discover(cz).empty());

    // And the real sweep the CLI uses: the driven three-level response against
    // detuning has a double dip straddling zero.
    const Scan cr = sweep("delta", "p_correct", -0.05, 0.05, 51, [](double d) {
        return cr_drive_error(350.0, 0.05, d, 0.01).p_correct;
    });
    const std::vector<Anomaly> a = discover(cr);
    truth("driven response has structure", a.size() >= 4);
    int minima = 0, central_peak = 0;
    for (const auto& x : a) {
        if (x.shape == "local minimum" && std::abs(x.x) < 0.03) ++minima;
        if (x.shape == "local maximum" && std::abs(x.x) < 0.002) ++central_peak;
    }
    truth("two minima straddle zero detuning", minima >= 2);
    truth("a local maximum sits at zero detuning", central_peak == 1);

    // --- noise estimation -------------------------------------------------
    const Scan clean = sweep("x", "y", -1.0, 1.0, 201, [](double x) { return 0.5 + 2.0 * x; });
    truth("smooth scan has no measurable noise", estimate_noise(clean) < 1e-12);
    {
        NoiseSpec g{.name = "g", .kind = NoiseSpec::Kind::Gaussian, .sigma = 1e-3};
        const Scan noisy = add_noise(clean, g, 7);
        const double est = estimate_noise(noisy);
        truth("noise estimate is within a factor of two",
              est > 5e-4 && est < 2e-3);
    }

    // --- null calibration -------------------------------------------------
    // A smooth baseline with shot noise must not fire often at q = 6, and the
    // rate has to fall as the threshold rises, or the threshold is not doing
    // anything.
    {
        const Scan base = sweep("x", "y", -0.05, 0.05, 101,
                                [](double x) { return 0.30 + 0.4 * x; });
        NoiseSpec shot{.name = "shot", .kind = NoiseSpec::Kind::Shot, .shots = 10000};
        const NullCalibration loose = calibrate_null(base, shot, 200, 11, 6.0, 0.005, 3.0);
        const NullCalibration tight = calibrate_null(base, shot, 200, 11, 6.0, 0.005, 8.0);
        truth("a loose threshold fires on null scans", loose.fdr_scan > 0.2);
        truth("a tight threshold rarely fires", tight.fdr_scan < 0.05);
        truth("the rate falls as the threshold rises", tight.fdr_scan < loose.fdr_scan);
    }

    // --- characterisation -------------------------------------------------
    {
        const Scan g = sweep("x", "y", -2.0, 2.0, 81, [](double x) {
            return 0.5 - std::exp(-x * x);
        });
        const auto found = discover(g);
        truth("dip found for characterisation", found.size() == 1);
        if (!found.empty()) {
            const Feature f = characterize(g, found[0]);
            near("feature centre", f.centre, 0.0, 0.05);
            truth("feature width resolved", f.resolved && f.width > 0.0);
            truth("symmetric feature has low asymmetry", f.asymmetry < 0.1);
            truth("centre error is half a grid step", std::abs(f.centre_err - 0.025) < 1e-9);
        }
    }

    // --- interventions ----------------------------------------------------
    // A dip that moves linearly with the knob must give back that slope.
    {
        std::vector<double> knob{0.0, 1.0, 2.0, 3.0, 4.0};
        std::vector<Scan> scans;
        for (double k : knob)
            scans.push_back(sweep("x", "y", -1.0, 1.0, 81, [&](double x) {
                const double c = -0.2 + 0.1 * k;
                return 0.5 - std::exp(-(x - c) * (x - c) / 0.02);
            }));
        const TrackResult t = track_feature(scans, knob, -0.2, 0.15);
        truth("track follows the feature", t.valid && t.points.size() == 5);
        near("track slope", t.slope, 0.1, 0.01);
        truth("no branch swap on a smooth track", !t.branch_swap);
    }
    // A feature that jumps to another branch must be flagged, not fitted.
    {
        std::vector<double> knob{0.0, 1.0, 2.0, 3.0, 4.0};
        std::vector<Scan> scans;
        for (std::size_t i = 0; i < knob.size(); ++i) {
            const double c = (i < 2) ? -0.3 : 0.3;
            scans.push_back(sweep("x", "y", -1.0, 1.0, 81, [&](double x) {
                return 0.5 - std::exp(-(x - c) * (x - c) / 0.02);
            }));
        }
        const TrackResult t = track_feature(scans, knob, -0.3, 0.1,
                                            TrackSelector::DeepestMinimum);
        truth("branch swap detected", t.valid && t.branch_swap);
    }

    return report("discovery");
}
