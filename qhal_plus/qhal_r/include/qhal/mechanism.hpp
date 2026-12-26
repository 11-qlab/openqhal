// Competing-mechanism ranking.
//
// A controlled intervention tells you whether a feature follows a coupling. It
// does not, on its own, name a mechanism. This header turns the interventions
// into a ranked set of hypotheses with the evidence behind each one, and it is
// allowed to return inconclusive: a system that must always name a mechanism
// will eventually manufacture one.
//
// The hypotheses are the ones the tree can actually test:
//
//   driven-response     the feature is a property of the driven system, so it
//                       survives removing any single coupling
//   <coupling>-dependent the feature moves when that coupling is varied
//   numerical-artifact  the feature changes when the grid or solver changes,
//                       which would make every other test meaningless
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace qhal {

// Declared before any intervention is run, and printed by the CLI before any
// result is shown.  A threshold chosen after seeing the slopes turns the
// ranking into a way of rationalising whatever came out, which is the failure
// mode this structure exists to prevent.
struct MaterialityPolicy {
    double min_move_steps = 3.0;          // the feature must move this far, in grid steps
    double min_slope_sigma = 3.0;         // and the slope must be this significant
    double max_grid_change_steps = 3.0;   // beyond this the feature may be an artefact
    double max_solver_change_steps = 3.0; // same, for a change of solver or step size
};

inline const MaterialityPolicy kMateriality{};

struct Intervention {
    std::string coupling;      // "zeta", "alpha", "Omega"
    double slope = 0.0;        // d(feature position) / d(coupling)
    double slope_err = 0.0;
    bool branch_swap = false;  // the track jumped instead of moving
    int points = 0;            // how many intervention values it was followed through
    double knob_range = 0.0;   // span of the intervention values
};

struct RemovalTest {
    std::string removed;             // "ZZ", "anharmonicity", "exchange"
    int features_remaining = 0;      // features still present with it removed
    int baseline_features = 0;
};

struct Hypothesis {
    std::string name;
    std::string evidence;
    double score = 0.0;      // sigma for a slope test, count for a removal test
    double movement = 0.0;   // how far the feature moves, in grid steps
    bool supported = false;
    bool ruled_out = false;
};

struct MechanismVerdict {
    std::vector<Hypothesis> ranked;   // supported first, strongest first
    std::string conclusion;
    bool inconclusive = true;
};

// `grid_change_sigma` is how far the feature moves when the grid resolution or
// the solver tolerance changes, in units of the grid step.  Anything above a
// few steps means the feature may be an artefact of the discretisation, and
// that has to be settled before any physical claim.
// `grid_step` is the spacing of the sweep the features were found on.  It
// matters because a slope can be significant and negligible at the same time:
// a shift of one grid step fitted over five points can be eight sigma and still
// be smaller than the resolution of the measurement.  A coupling only counts as
// an explanation if the feature also *moves* by several grid steps across the
// intervention range.
inline MechanismVerdict rank_mechanisms(int baseline_features,
                                        const std::vector<RemovalTest>& removals,
                                        const std::vector<Intervention>& interventions,
                                        double grid_change_steps = 0.0,
                                        double grid_step = 1.0,
                                        double solver_change_steps = 0.0,
                                        const MaterialityPolicy& policy = kMateriality) {
    MechanismVerdict v;

    Hypothesis artefact;
    artefact.name = "numerical artifact";
    const double worst_change = std::max(grid_change_steps, solver_change_steps);
    artefact.score = worst_change;
    artefact.supported = grid_change_steps > policy.max_grid_change_steps ||
                         solver_change_steps > policy.max_solver_change_steps;
    artefact.ruled_out = !artefact.supported;
    artefact.evidence = artefact.supported
                            ? "the feature moves with the grid or solver, so it "
                              "may not exist in the continuum"
                            : "stable under a change of grid resolution and of "
                              "solver step";
    v.ranked.push_back(artefact);

    // Does the feature survive removing each coupling?
    bool persists_everywhere = !removals.empty();
    std::vector<std::string> necessary;
    for (const auto& r : removals) {
        if (r.features_remaining <= 0) {
            persists_everywhere = false;
            necessary.push_back(r.removed);
        }
    }

    Hypothesis driven;
    driven.name = "driven-response structure";
    driven.score = static_cast<double>(baseline_features);
    driven.supported = persists_everywhere && baseline_features > 0;
    driven.evidence = driven.supported
                          ? "survives removing every coupling tested (" +
                                std::to_string(removals.size()) + " of them)"
                          : ("does not survive removing " +
                             (necessary.empty() ? std::string("a coupling")
                                                : necessary.front()));
    v.ranked.push_back(driven);

    // Does the feature follow any single coupling?
    for (const auto& it : interventions) {
        Hypothesis h;
        h.name = it.coupling + "-dependent structure";
        if (it.points < 3) {
            h.evidence = "too few intervention points to fit a trend";
            v.ranked.push_back(h);
            continue;
        }
        if (it.branch_swap) {
            h.evidence = "the track jumps branch, so no continuous dependence "
                         "can be fitted";
            v.ranked.push_back(h);
            continue;
        }
        const double sig = (it.slope_err > 0.0) ? std::abs(it.slope) / it.slope_err : 0.0;
        // the pre-registered thresholds are applied below, not tuned here
        h.score = sig;
        h.movement = (grid_step > 0.0)
                         ? std::abs(it.slope) * it.knob_range / grid_step
                         : 0.0;
        h.supported = (sig > policy.min_slope_sigma) &&
                      (h.movement >= policy.min_move_steps);
        char buf[192];
        std::snprintf(buf, sizeof buf,
                      "moves %.1f grid steps over the range at %.0f sigma",
                      h.movement, sig);
        h.evidence = h.supported
                         ? std::string(buf)
                         : (std::string("does not move it materially: ") + buf);
        v.ranked.push_back(h);
    }

    std::stable_sort(v.ranked.begin(), v.ranked.end(),
                     [](const Hypothesis& a, const Hypothesis& b) {
                         if (a.supported != b.supported) return a.supported;
                         return a.score > b.score;
                     });

    // A conclusion, or an honest refusal to draw one.
    const Hypothesis* best = nullptr;
    for (const auto& h : v.ranked)
        if (h.supported) { best = &h; break; }
    bool artefact_supported = false;
    for (std::size_t i = 0; i < v.ranked.size(); ++i)
        if (v.ranked[i].name == "numerical artifact" && v.ranked[i].supported) {
            artefact_supported = true;
            // it outranks everything: put it where a reader will see it
            std::rotate(v.ranked.begin(), v.ranked.begin() + static_cast<long>(i),
                        v.ranked.begin() + static_cast<long>(i) + 1);
        }

    // A grid-dependent feature outranks every physical explanation, whatever
    // the other scores are: if it is an artefact, there is nothing to explain.
    if (artefact_supported) {
        v.conclusion = "inconclusive until the discretisation is settled: the "
                       "feature moves when the grid does.";
        v.inconclusive = true;
    } else if (!best) {
        v.conclusion = "inconclusive: no tested hypothesis is supported by the "
                       "interventions.";
        v.inconclusive = true;
    } else {
        // Name the general hypothesis and the specific coupling together: the
        // feature being a driven response and the drive amplitude moving it are
        // both true, and the reader needs both.
        std::vector<std::string> couplings;
        for (const auto& h : v.ranked)
            if (h.supported && h.name != "driven-response structure" &&
                h.name != "numerical artifact")
                couplings.push_back(h.name.substr(0, h.name.find("-dependent")));
        v.conclusion = best->name + " is the best supported explanation (" +
                       best->evidence + ").";
        if (driven.supported && !couplings.empty())
            v.conclusion = "the feature is a property of the driven response, and "
                           "among the couplings tested only " + couplings.front() +
                           " moves it (" + best->evidence + ").";
        v.inconclusive = false;
    }
    return v;
}

}  // namespace qhal
