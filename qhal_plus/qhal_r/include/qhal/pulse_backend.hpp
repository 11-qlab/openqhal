// Pulse backend: compiles a circuit to pulses through the transmon layer and
// executes it with pulse-derived noise.
//
// Honest scope: the transmon simulator is single-qubit, so a circuit is not
// propagated pulse-by-pulse as a multi-qubit state.  Instead each native gate
// is assigned a pulse, its (leakage, coherent error) is measured on the
// three-level model, and those numbers drive a density-matrix run.  The
// conversion leakage -> depolarising is documented and lossy: a leaked qubit
// is worse than a depolarised one, so the result is optimistic.
#pragma once

#include <map>
#include <string>

#include "qhal/backend.hpp"
#include "qhal/pulse.hpp"
#include "qhal/transpile.hpp"
#include "qhal/cma.hpp"
#include "qhal/two_qubit.hpp"
#include "qhal/transmon.hpp"

namespace qhal {

struct PulseConfig {
    double gate_time_ns = 6.0;
    double delta_MHz = 21.389;
    double beta = 0.8;
    std::string family = "drag";
    // CX error comes from the two-qutrit CZ model by default; the fallback
    // constants are used only when use_cz_model is false.
    bool use_cz_model = true;
    double cx_gate_time_ns = 350.0;
    double T1_ns = 250000.0;
    double T2_ns = 150000.0;
    double cx_leakage = 1e-3;
    double cx_pauli = 2e-3;
    // cross-resonance drive that generates the two-qubit leakage
    double cr_drive = 0.10;      // rad/ns
    double cr_detuning = 0.0;    // rad/ns
    double coupling_J = 0.01;    // rad/ns
    bool optimise_calibration = true;
    double max_qubits = 6;
};

// Per-gate error budget measured on the three-level transmon.
struct GateBudget {
    double leakage = 0.0;
    double coherent = 0.0;
    double fidelity = 1.0;
};

// One pulse calibration is only valid for the angle it was tuned at: a DRAG
// pulse optimised for pi is a poor pi/2.  Scan (beta, detuning) per angle and
// cache the best, which is what a real device does during calibration.
struct CalibKey {
    double theta, T, delta0;
    bool optimised;                       // grid-only and optimised differ
    bool operator<(const CalibKey& o) const {
        if (theta != o.theta) return theta < o.theta;
        if (T != o.T) return T < o.T;
        if (delta0 != o.delta0) return delta0 < o.delta0;
        return optimised < o.optimised;
    }
};

inline std::map<CalibKey, std::pair<double, double>>& calib_cache() {
    static std::map<CalibKey, std::pair<double, double>> c;
    return c;
}

inline GateBudget evaluate_rotation(double theta, const PulseConfig& cfg,
                                    double beta, double delta_MHz) {
    GateBudget b;
    const Pulse pi = make_pulse(cfg.family, cfg.gate_time_ns, beta);
    std::vector<double> oi(pi.oi.size()), oq(pi.oq.size());
    const double scale = theta / kPi;
    for (std::size_t k = 0; k < pi.oi.size(); ++k) {
        oi[k] = pi.oi[k] * scale;
        oq[k] = pi.oq[k] * scale;
    }
    const Mat U = propagator(oi, oq, delta_MHz * 2 * kPi / 1000.0);
    const double c = std::cos(theta / 2), sn = std::sin(theta / 2);
    Mat target(2, 2);
    target(0, 0) = cx{c, 0};    target(0, 1) = cx{0, -sn};
    target(1, 0) = cx{0, -sn};  target(1, 1) = cx{c, 0};
    const Metrics m = metrics(U, target);
    b.leakage = m.leakage;
    b.coherent = m.p_coh;
    b.fidelity = m.F_avg2;
    return b;
}

inline GateBudget measure_rotation(double theta, const PulseConfig& cfg) {
    GateBudget b;
    if (std::abs(theta) < 1e-12) return b;
    const CalibKey key{theta, cfg.gate_time_ns, cfg.delta_MHz,
                      cfg.optimise_calibration};
    auto& cache = calib_cache();
    auto it = cache.find(key);
    if (it != cache.end())
        return evaluate_rotation(theta, cfg, it->second.first, it->second.second);

    // coarse grid for a starting point
    double best_beta = cfg.beta, best_delta = cfg.delta_MHz, best_f = -1.0;
    for (int ib = 0; ib <= 8; ++ib) {
        const double beta = 0.2 + 0.15 * ib;              // 0.20 .. 1.40
        for (int id = 0; id <= 12; ++id) {
            const double delta = -20.0 + 5.0 * id;        // -20 .. +40 MHz
            const GateBudget t = evaluate_rotation(theta, cfg, beta, delta);
            if (t.fidelity > best_f) {
                best_f = t.fidelity;
                best_beta = beta;
                best_delta = delta;
            }
        }
    }
    if (cfg.optimise_calibration) {
        // CMA-ES refinement on (beta, delta), 2 parameters
        CmaEs es({best_beta, best_delta}, 0.10, 17u, 10);
        const std::vector<double> x = es.run(
            [&](const std::vector<double>& v) {
                const double b = std::min(std::max(v[0], 0.0), 1.8);
                const double d = std::min(std::max(v[1], -40.0), 60.0);
                return 1.0 - evaluate_rotation(theta, cfg, b, d).fidelity;
            }, 240);
        const double b = std::min(std::max(x[0], 0.0), 1.8);
        const double d = std::min(std::max(x[1], -40.0), 60.0);
        if (evaluate_rotation(theta, cfg, b, d).fidelity > best_f) {
            best_beta = b;
            best_delta = d;
        }
    }
    cache[key] = {best_beta, best_delta};
    return evaluate_rotation(theta, cfg, best_beta, best_delta);
}

inline GateBudget measure_rotation_uncached(double theta, const PulseConfig& cfg) {
    GateBudget b;
    if (std::abs(theta) < 1e-12) { return b; }
    const Pulse pi = make_pulse(cfg.family, cfg.gate_time_ns, cfg.beta);
    std::vector<double> oi(pi.oi.size()), oq(pi.oq.size());
    const double scale = theta / kPi;
    for (std::size_t k = 0; k < pi.oi.size(); ++k) {
        oi[k] = pi.oi[k] * scale;
        oq[k] = pi.oq[k] * scale;
    }
    const Mat U = propagator(oi, oq, cfg.delta_MHz * 2 * kPi / 1000.0);
    // the in-phase drive rotates about X, so the ideal is RX(theta);
    // any other axis is a drive-phase choice and has the same error budget
    const double c = std::cos(theta / 2), s = std::sin(theta / 2);
    Mat target(2, 2);
    target(0, 0) = cx{c, 0};   target(0, 1) = cx{0, -s};
    target(1, 0) = cx{0, -s};  target(1, 1) = cx{c, 0};
    const Metrics m = metrics(U, target);
    b.leakage = m.leakage;
    b.coherent = m.p_coh;
    b.fidelity = m.F_avg2;
    return b;
}

class PulseBackend : public Backend {
public:
    explicit PulseBackend(PulseConfig cfg) : cfg_(std::move(cfg)) {}

    Capabilities capabilities() const override {
        Capabilities c;
        c.name = "pulse (transmon, " + cfg_.family + ")";
        c.max_qubits = static_cast<int>(cfg_.max_qubits);
        c.noisy = true;
        c.pulse_level = true;
        c.native_gates = {"rz", "ry", "cx"};
        return c;
    }

    Result run(const Circuit& in, int shots, std::uint64_t seed) override {
        validate(in);
        TranspileOptions opt;
        opt.decompose_single_qubit = true;
        const TranspileResult t = transpile(in, opt);

        // per-CX budget from the two-qutrit CZ model
        double cx_leak = cfg_.cx_leakage, cx_coh = cfg_.cx_pauli;
        if (cfg_.use_cz_model) {
            // coherent error from the CZ window (decoherence)
            const CzMetrics cz = cz_gate(cfg_.cx_gate_time_ns, cfg_.T1_ns,
                                         cfg_.T2_ns);
            cx_coh = cz.coherent;
            // leakage from the cross-resonance drive, which the ZZ-only CZ
            // model cannot produce.  The two come from different models and
            // are added, which is an approximation.
            const CrMetrics cr = cr_drive_error(
                cfg_.cx_gate_time_ns, cfg_.cr_drive, cfg_.cr_detuning,
                cfg_.coupling_J, cfg_.T1_ns, cfg_.T2_ns);
            cx_leak = cr.leakage;
        }

        // budget every gate in the compiled circuit
        double leak = 0.0, coh = 0.0;
        int n1 = 0, n2 = 0;
        for (const auto& g : t.circuit.ops()) {
            if (!gate_is_unitary(g.kind)) continue;
            if (g.kind == GateKind::RZ) continue;          // virtual Z: free
            if (g.kind == GateKind::RY) {
                const GateBudget b = measure_rotation(g.params[0], cfg_);
                leak += b.leakage;
                coh += b.coherent;
                ++n1;
            } else if (g.kind == GateKind::CX) {
                leak += cx_leak;
                coh += cx_coh;
                ++n2;
            }
        }

        NoiseModel nm;
        // convert: a leaked qubit is treated as a depolarised one (optimistic)
        nm.depol1 = (n1 > 0) ? (coh + leak) / n1 : 0.0;
        nm.depol2 = (n2 > 0) ? (cx_coh + cx_leak) : 0.0;
        nm.readout_e0 = 0.010;
        nm.readout_e1 = 0.030;
        DensityMatrixBackend dm(nm);
        Result r = dm.run(t.circuit, shots, seed);
        r.backend = capabilities().name;
        r.metrics["gates_1q"] = n1;
        r.metrics["gates_2q"] = n2;
        r.metrics["leakage_total"] = leak;
        r.metrics["coherent_total"] = coh;
        r.metrics["depol1_used"] = nm.depol1;
        r.metrics["depol2_used"] = nm.depol2;
        r.metrics["cx_leakage"] = cx_leak;
        r.metrics["cx_coherent"] = cx_coh;
        r.metrics["estimated_fidelity"] =
            std::pow(1.0 - nm.depol1, n1) * std::pow(1.0 - nm.depol2, n2);
        return r;
    }

private:
    PulseConfig cfg_;
};

}  // namespace qhal
