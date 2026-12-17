// Hybrid experiment planner: a classical loop around circuit execution.
//
// This is the smallest honest version of the blueprint's Layer 2 - it drives
// a parameter sweep (or any classical update rule) over a backend, records
// every point, and keeps the raw results so a later fit can be re-run.
#pragma once

#include <cstdint>
#include <functional>
#include <vector>

#include "qhal/backend.hpp"
#include "qhal/circuit.hpp"

namespace qhal {

struct SweepPoint {
    double parameter = 0.0;
    Result result;
};

struct SweepReport {
    std::vector<SweepPoint> points;
    double best_parameter = 0.0;
    double best_score = 0.0;
    bool maximising = true;
};

// Runs build(parameter) -> Circuit on the backend for each value.
// score() maps a Result to a scalar; empty means "probability of the most
// likely bitstring".
inline SweepReport run_sweep(Backend& backend,
                             const std::function<Circuit(double)>& build,
                             const std::vector<double>& values, int shots,
                             std::uint64_t seed,
                             const std::function<double(const Result&)>& score = {},
                             bool maximising = true) {
    SweepReport rep;
    rep.maximising = maximising;
    bool first = true;
    for (double v : values) {
        SweepPoint pt;
        pt.parameter = v;
        pt.result = backend.run(build(v), shots, seed);
        double sc = 0.0;
        if (score) {
            sc = score(pt.result);
        } else {
            sc = pt.result.probability(pt.result.most_likely());
        }
        rep.points.push_back(pt);
        if (first) {
            rep.best_parameter = v;
            rep.best_score = sc;
            first = false;
        } else if (maximising ? (sc > rep.best_score) : (sc < rep.best_score)) {
            rep.best_parameter = v;
            rep.best_score = sc;
        }
    }
    return rep;
}

}  // namespace qhal
