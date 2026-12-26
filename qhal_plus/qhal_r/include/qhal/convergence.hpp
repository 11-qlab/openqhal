// Numerical convergence of the gate metrics.
//
// The metrics are integrals over a time-dependent evolution.  If the reported
// leakage changes when the integrator takes twice as many steps, it is a
// property of the step size, not of the device.  Populations converging is not
// enough: the three gate metrics have to converge separately, because leakage
// and operational error are computed from off-diagonal and out-of-subspace
// structure that a population check does not see.
#pragma once

#include <functional>
#include <vector>

#include "qhal/gate_metrics.hpp"

namespace qhal {

// Refine a sampled envelope by `factor` using linear interpolation, so the
// same pulse shape is integrated with factor times as many steps.
inline std::vector<double> refine_envelope(const std::vector<double>& v, int factor) {
    if (v.size() < 2 || factor < 1) return v;
    const std::size_t n = v.size();
    std::vector<double> out((n - 1) * static_cast<std::size_t>(factor) + 1, 0.0);
    for (std::size_t i = 0; i + 1 < n; ++i)
        for (int k = 0; k < factor; ++k) {
            const double t = static_cast<double>(k) / factor;
            out[i * static_cast<std::size_t>(factor) + static_cast<std::size_t>(k)] =
                v[i] * (1.0 - t) + v[i + 1] * t;
        }
    out.back() = v.back();
    return out;
}

struct ConvergenceReport {
    std::vector<int> refinements;
    std::vector<GateMetrics> points;
    double d_conditional = 0.0;   // between the last two refinements
    double d_leakage = 0.0;
    double d_operational = 0.0;
    double tol_conditional = 1e-3;
    double tol_leakage = 1e-6;
    double tol_operational = 1e-3;
    bool converged = false;
    bool valid = false;
};

// Run `evolve` at each refinement and compare the last two results.
inline ConvergenceReport convergence_study(
    const std::function<GateMetrics(int)>& evolve,
    const std::vector<int>& refinements,
    double tol_conditional = 1e-3, double tol_leakage = 1e-6,
    double tol_operational = 1e-3) {
    ConvergenceReport rep;
    rep.refinements = refinements;
    rep.tol_conditional = tol_conditional;
    rep.tol_leakage = tol_leakage;
    rep.tol_operational = tol_operational;
    if (refinements.size() < 2) return rep;

    for (int r : refinements) {
        GateMetrics m = evolve(r);
        if (!m.valid) return rep;
        rep.points.push_back(m);
    }
    const GateMetrics& a = rep.points[rep.points.size() - 2];
    const GateMetrics& b = rep.points.back();
    rep.d_conditional = std::abs(b.conditional_ensemble_fidelity -
                                 a.conditional_ensemble_fidelity);
    rep.d_leakage = std::abs(b.ensemble_leakage - a.ensemble_leakage);
    rep.d_operational = std::abs(b.ensemble_operational_infidelity -
                                 a.ensemble_operational_infidelity);
    rep.converged = rep.d_conditional <= tol_conditional &&
                    rep.d_leakage <= tol_leakage &&
                    rep.d_operational <= tol_operational;
    rep.valid = true;
    return rep;
}

}  // namespace qhal
