#include "qhal/discovery.hpp"
#include "qhal/discovery_stats.hpp"
#include "qhal/mechanism.hpp"
#include "qhal/rare_event.hpp"
#include "harness.hpp"
#include <cmath>
using namespace qhal;
using namespace qtest;

int main() {
    // --- exact binomial intervals -----------------------------------------
    {
        const BinomialInterval a = clopper_pearson(3, 100, 0.95);
        near("CP lower k=3 n=100", a.low, 0.00623, 1e-4);
        near("CP upper k=3 n=100", a.high, 0.08518, 1e-4);
        truth("interval brackets the estimate", a.low < a.rate && a.rate < a.high);

        // zero events: the exact rule of three, 1 - (alpha/2)^(1/n)
        const BinomialInterval z = clopper_pearson(0, 1000, 0.95);
        near("zero-event upper bound", z.high, 0.003682, 1e-5);
        near("zero-event lower bound", z.low, 0.0, 1e-12);

        const BinomialInterval h = clopper_pearson(500, 1000, 0.95);
        near("CP symmetric lower", h.low, 0.46855, 1e-4);
        near("CP symmetric upper", h.high, 0.53145, 1e-4);

        // same rate, more trials, narrower interval
        truth("more trials narrows the interval",
              (clopper_pearson(300, 10000).high - clopper_pearson(300, 10000).low) <
                  (clopper_pearson(30, 1000).high - clopper_pearson(30, 1000).low));
    }

    // --- classification ---------------------------------------------------
    {
        const RareEventVerdict none = rare_event(0, 10000, 0.95, 5, 0.0, 3.19e-4);
        truth("zero events is bounded, not detected",
              none.status == RareEventVerdict::Status::Bounded);
        // at the model's rate you would see zero about 4% of the time
        near("P(0 events) at the reference rate", none.p_zero, 0.041, 0.005);

        const RareEventVerdict few = rare_event(3, 10000, 0.95, 5);
        truth("three events is unresolved", few.status == RareEventVerdict::Status::Unresolved);

        const RareEventVerdict many = rare_event(12, 10000, 0.95, 5);
        truth("twelve events is detected", many.status == RareEventVerdict::Status::Detected);
    }

    // --- multiplicity -----------------------------------------------------
    near("sidak over 51 tests", sidak_alpha(0.05, 51), 0.001005, 1e-5);
    {
        std::vector<EventPoint> pts;
        for (int i = 0; i < 51; ++i) pts.push_back({-0.05 + 0.002 * i, 0, 10000});
        const RareEventScan s = rare_event_scan("delta", "leakage", pts, 0.95, 5);
        truth("zero events everywhere is bounded, never detected",
              s.detected == 0 && s.bounded == 51);
    }

    // --- Wilson interval --------------------------------------------------
    {
        const WilsonInterval w = wilson(0, 200);
        near("wilson lower at zero", w.low, 0.0, 1e-12);
        truth("wilson upper at zero is positive", w.high > 0.0 && w.high < 0.05);
        const WilsonInterval w2 = wilson(100, 200);
        truth("wilson brackets the estimate", w2.low < 0.5 && w2.high > 0.5);
    }

    // --- the noise estimator's scaling factor ----------------------------
    // For white noise of sigma, the second difference has variance 6 sigma^2,
    // so the MAD estimator needs the 0.6745 and the sqrt(6).  This is the check
    // that those constants are right.
    {
        std::mt19937_64 rng(99);
        std::normal_distribution<double> g(0.0, 1.0);
        Scan s = sweep("x", "y", 0.0, 1.0, 2001, [](double) { return 0.0; });
        for (auto& p : s.points) p.y = g(rng);
        const double est = estimate_noise(s);
        near("noise estimate recovers sigma=1", est, 1.0, 0.1);
        // and a local estimate on a heteroscedastic scan picks the worst part
        Scan het = sweep("x", "y", 0.0, 1.0, 2001, [](double) { return 0.0; });
        std::normal_distribution<double> g2(0.0, 1.0);
        for (std::size_t i = 0; i < het.points.size(); ++i) {
            const double t = static_cast<double>(i) / het.points.size();
            het.points[i].y = (0.1 + 0.9 * t) * g2(rng);
        }
        // one global number splits the difference and describes neither end
        const double glob = estimate_noise(het);
        const double loc = estimate_noise_local(het, 40);
        truth("local estimate sees the noisy end", loc > 0.8 && loc < 1.6);
        truth("local estimate exceeds the global one", loc > 2.0 * glob);
    }

    // --- branch segments --------------------------------------------------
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
        truth("branch track is valid and flagged", t.valid && t.branch_swap);
        truth("a branch swap is reported as two segments",
              t.segment_slope.size() == 2 && t.segment_from.size() == 2);
        if (t.segment_slope.size() == 2) {
            near("each segment is flat", t.segment_slope[0], 0.0, 0.02);
            truth("the transition is reported",
                  std::abs(t.transition_knob - 2.0) < 1e-9);
        }
    }

    // --- mechanism ranking ------------------------------------------------
    {
        // survives every removal, and one coupling moves it materially
        std::vector<RemovalTest> rm{{"ZZ", 2, 2}, {"anharmonicity", 2, 2}, {"exchange", 1, 2}};
        std::vector<Intervention> iv;
        iv.push_back({"Omega", -0.59, 0.067, false, 5, 0.08});
        iv.push_back({"alpha", 0.0008, 0.0001, false, 5, 1.5});
        iv.push_back({"zeta", -0.044, 0.0085, true, 5, 1.0});
        const MechanismVerdict v = rank_mechanisms(2, rm, iv, 1.0, 0.001);
        truth("ranking is not inconclusive", !v.inconclusive);
        truth("the drive is named", v.conclusion.find("Omega") != std::string::npos);
        truth("the general hypothesis is named too",
              v.conclusion.find("driven response") != std::string::npos);

        // significance without materiality must not count: alpha moves eight
        // sigma but less than one grid step
        bool alpha_supported = false;
        for (const auto& h : v.ranked)
            if (h.name.find("alpha") != std::string::npos) alpha_supported = h.supported;
        truth("a significant but negligible slope is not supported", !alpha_supported);

        // a feature that moves with the grid is an artefact first
        const MechanismVerdict art = rank_mechanisms(2, rm, iv, 8.0, 0.001);
        truth("grid dependence makes the verdict inconclusive", art.inconclusive);
        truth("the artefact hypothesis is supported",
              art.ranked.front().name == "numerical artifact" &&
                  art.ranked.front().supported);

        // nothing supported: allowed to say so
        std::vector<Intervention> weak{{"zeta", 0.0, 0.01, false, 5, 1.0}};
        const MechanismVerdict none = rank_mechanisms(0, {{"ZZ", 0, 2}}, weak, 0.0, 0.001);
        truth("an unsupported ranking is inconclusive", none.inconclusive);
    }

    return report("rare_mechanism");
}
