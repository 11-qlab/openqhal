// Drift tracking: estimate a slow linear trend in a repeatedly measured
// parameter, so a calibration can be extrapolated instead of re-run.
#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

namespace qhal {

struct DriftFit {
    double slope = 0.0;      // parameter units per unit time
    double intercept = 0.0;  // value at t = 0
    double sigma = 0.0;      // residual scatter
    int points = 0;
    bool valid = false;

    double predict(double t) const { return intercept + slope * t; }
};

// Weighted least squares on (t, value) with optional per-point sigma.
inline DriftFit fit_drift(const std::vector<double>& t,
                          const std::vector<double>& value,
                          const std::vector<double>& sigma = {}) {
    DriftFit f;
    const std::size_t n = std::min(t.size(), value.size());
    if (n < 2) return f;

    double sw = 0.0, swt = 0.0, swy = 0.0, swtt = 0.0, swty = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double w = (sigma.size() == n && sigma[i] > 0)
                             ? 1.0 / (sigma[i] * sigma[i]) : 1.0;
        sw += w;
        swt += w * t[i];
        swy += w * value[i];
        swtt += w * t[i] * t[i];
        swty += w * t[i] * value[i];
    }
    const double denom = sw * swtt - swt * swt;
    if (std::abs(denom) < 1e-300) return f;

    f.slope = (sw * swty - swt * swy) / denom;
    f.intercept = (swy - f.slope * swt) / sw;
    f.points = static_cast<int>(n);
    f.valid = true;

    double ss = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double r = value[i] - f.predict(t[i]);
        ss += r * r;
    }
    f.sigma = std::sqrt(ss / static_cast<double>(n));
    return f;
}

}  // namespace qhal
