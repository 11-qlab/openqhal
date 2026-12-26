// Backends, capability negotiation, noise models and result objects.
#pragma once

#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "qhal/circuit.hpp"
#include "qhal/sim.hpp"

namespace qhal {

struct NoiseModel {
    double depol1 = 0.0;      // depolarising probability after a 1q gate
    double depol2 = 0.0;      // after a 2q gate
    double amp_damp = 0.0;    // amplitude damping probability per gate
    double dephase = 0.0;     // pure dephasing probability per gate
    double readout_e0 = 0.0;  // P(read 1 | prepared 0)
    double readout_e1 = 0.0;  // P(read 0 | prepared 1)
    bool enabled() const {
        return depol1 > 0 || depol2 > 0 || amp_damp > 0 || dephase > 0
            || readout_e0 > 0 || readout_e1 > 0;
    }
};

struct Capabilities {
    std::string name;
    int max_qubits = 20;
    bool noisy = false;
    bool mid_circuit_measure = true;
    bool pulse_level = false;
    bool hardware = false;
    std::vector<std::string> native_gates;
};

struct Result {
    std::string backend;
    std::string build;
    int shots = 0;
    std::uint64_t seed = 0;
    std::map<std::string, int> counts;
    std::vector<std::string> memory;
    std::map<std::string, double> metrics;

    std::string most_likely() const {
        std::string best;
        int n = -1;
        for (const auto& kv : counts)
            if (kv.second > n) { n = kv.second; best = kv.first; }
        return best;
    }
    double probability(const std::string& bits) const {
        auto it = counts.find(bits);
        return shots > 0 && it != counts.end()
                   ? static_cast<double>(it->second) / shots : 0.0;
    }
};

class Backend {
public:
    virtual ~Backend() = default;
    virtual Capabilities capabilities() const = 0;
    virtual Result run(const Circuit& c, int shots, std::uint64_t seed) = 0;

    // Throws if this backend cannot execute the circuit.
    void validate(const Circuit& c) const {
        const Capabilities cap = capabilities();
        if (c.num_qubits() > cap.max_qubits)
            throw std::runtime_error(cap.name + ": circuit needs "
                                     + std::to_string(c.num_qubits())
                                     + " qubits, backend supports "
                                     + std::to_string(cap.max_qubits));
        bool any_measure = false;
        for (const auto& g : c.ops())
            if (g.kind == GateKind::MEASURE) any_measure = true;
        if (!any_measure && shots_required()) {
            // a circuit with no measurement is still runnable; counts are empty
        }
        (void)any_measure;
    }

protected:
    virtual bool shots_required() const { return true; }
};

// ---------------------------------------------------------------------
// ideal statevector backend
// ---------------------------------------------------------------------
class StatevectorBackend : public Backend {
public:
    Capabilities capabilities() const override {
        Capabilities c;
        c.name = "statevector";
        c.max_qubits = 24;
        c.noisy = false;
        c.native_gates = {"h", "x", "y", "z", "s", "t", "rx", "ry", "rz",
                          "cx", "cz", "cp", "swap", "ccx"};
        return c;
    }

    Result run(const Circuit& c, int shots, std::uint64_t seed) override {
        validate(c);
        Result r;
        r.backend = capabilities().name;
        r.shots = shots;
        r.seed = seed;
        std::mt19937_64 rng(seed);
        const int n = c.num_qubits(), nc = c.num_clbits();

        // Fast path: measurements only at the end -> sample once.
        std::size_t first_meas = c.size();
        bool trailing_only = true;
        for (const auto& g : c.ops())
            if (g.conditional()) trailing_only = false;
        for (std::size_t i = 0; i < c.size(); ++i)
            if (c.ops()[i].kind == GateKind::MEASURE) {
                first_meas = std::min(first_meas, i);
            } else if (first_meas != c.size()) {
                trailing_only = false;
            }
        for (std::size_t i = first_meas; i < c.size(); ++i)
            if (c.ops()[i].kind != GateKind::MEASURE) trailing_only = false;
        // A reset is a channel.  The fast path draws one trajectory and
        // reuses it for every shot, which is unbiased but carries the full
        // variance of that single draw however many shots are asked for:
        // resetting half a Bell pair gave all 2000 shots the same outcome.
        // One preparation per shot is the honest way to sample it.
        for (const auto& g : c.ops())
            if (g.kind == GateKind::RESET) trailing_only = false;

        if (trailing_only) {
            State psi = basis_state(n, 0);
            for (std::size_t i = 0; i < first_meas; ++i) {
                const Gate& g = c.ops()[i];
                if (g.kind == GateKind::RESET) {
                    // Defensive: resets are routed to the per-shot path above,
                    // because one trajectory reused for every shot is too
                    // noisy.  Handing a RESET to apply_gate threw "not a
                    // single-qubit gate", so handle it if it ever gets here.
                    reset_qubit(psi, g.qubits[0], n, rng);
                    continue;
                }
                apply_gate(psi, g, n);
            }
            std::vector<double> probs(psi.size());
            for (std::size_t i = 0; i < psi.size(); ++i) probs[i] = std::norm(psi[i]);
            std::discrete_distribution<std::size_t> pick(probs.begin(), probs.end());
            for (int s = 0; s < shots; ++s) {
                const std::size_t idx = pick(rng);
                int cl = 0;
                for (std::size_t i = first_meas; i < c.size(); ++i) {
                    const Gate& g = c.ops()[i];
                    const int bit = static_cast<int>(
                        (idx >> (n - 1 - g.qubits[0])) & 1);
                    cl = (cl & ~(1 << g.clbit)) | (bit ? (1 << g.clbit) : 0);
                }
                const std::string bits = Circuit::format_bits(cl, nc);
                r.counts[bits] += 1;
                if (r.memory.size() < 1000) r.memory.push_back(bits);
            }
            return r;
        }

        // General path: one simulation per shot (mid-circuit measurement).
        for (int s = 0; s < shots; ++s) {
            State psi = basis_state(n, 0);
            int cl = 0;
            for (const auto& g : c.ops()) {
                if (g.conditional()
                    && ((cl & g.cond_mask) != g.cond_value))
                    continue;                       // feed-forward: skipped
                if (g.kind == GateKind::MEASURE) {
                    const int out = measure_qubit(psi, g.qubits[0], n, rng);
                    cl = (cl & ~(1 << g.clbit)) | (out ? (1 << g.clbit) : 0);
                } else if (g.kind == GateKind::RESET) {
                    reset_qubit(psi, g.qubits[0], n, rng);
                } else {
                    apply_gate(psi, g, n);
                }
            }
            const std::string bits = Circuit::format_bits(cl, nc);
            r.counts[bits] += 1;
            if (r.memory.size() < 1000) r.memory.push_back(bits);
        }
        return r;
    }
};

// ---------------------------------------------------------------------
// noisy density-matrix backend
// ---------------------------------------------------------------------
class DensityMatrixBackend : public Backend {
public:
    explicit DensityMatrixBackend(NoiseModel nm) : noise_(nm) {}

    Capabilities capabilities() const override {
        Capabilities c;
        c.name = noise_.enabled() ? "density-matrix (noisy)"
                                  : "density-matrix";
        c.max_qubits = 8;
        c.noisy = noise_.enabled();
        c.native_gates = {"h", "x", "y", "z", "s", "t", "rx", "ry", "rz",
                          "cx", "cz", "cp", "swap"};
        return c;
    }

    Result run(const Circuit& c, int shots, std::uint64_t seed) override {
        validate(c);
        // The fast path samples the final diagonal, which is only valid when
        // every measurement is trailing and nothing depends on an outcome.
        // A mid-circuit measurement really collapses the state, so anything
        // else has to run shot by shot.
        bool needs_shots = false;
        std::size_t first_meas = c.size();
        for (std::size_t i = 0; i < c.size(); ++i) {
            const Gate& g = c.ops()[i];
            if (g.conditional()) needs_shots = true;
            if (g.kind == GateKind::MEASURE) {
                if (first_meas == c.size()) first_meas = i;
            } else if (first_meas != c.size()) {
                needs_shots = true;
            }
        }
        if (needs_shots) return run_per_shot(c, shots, seed);
        const int n = c.num_qubits();
        Dm s(n);
        s.rho(0, 0) = cx{1.0, 0.0};
        for (const auto& g : c.ops()) {
            if (g.kind == GateKind::MEASURE) continue;
            if (g.kind == GateKind::RESET) {
                // reset really resets; skipping it left the qubit in |1>, and
                // projecting on |0> zeroed the matrix when the population was
                // already in |1>
                for (int q : g.qubits) dm_reset(s, q);
                continue;
            }
            dm_apply_gate(s, g);
            // RZ is a virtual frame change on superconducting hardware: the
            // pulse compiler charges it nothing, so the execution model must
            // not charge it noise either.
            if (g.kind == GateKind::RZ) continue;
            const double p = (g.qubits.size() > 1) ? noise_.depol2 : noise_.depol1;
            for (int q : g.qubits) {
                dm_depolarize(s, q, p);
                dm_amplitude_damping(s, q, noise_.amp_damp);
                dm_dephase(s, q, noise_.dephase);
            }
        }
        std::vector<double> probs(s.rho.r);
        for (std::size_t i = 0; i < s.rho.r; ++i)
            probs[i] = std::max(std::real(s.rho(i, i)), 0.0);
        double z = 0.0;
        for (double v : probs) z += v;
        if (z <= 0) throw std::runtime_error("density matrix has zero trace");
        for (double& v : probs) v /= z;

        Result r;
        r.backend = capabilities().name;
        r.shots = shots;
        r.seed = seed;
        std::mt19937_64 rng(seed);
        std::discrete_distribution<std::size_t> pick(probs.begin(), probs.end());
        std::uniform_real_distribution<double> u(0.0, 1.0);
        const int nc = c.num_clbits();
        for (int t = 0; t < shots; ++t) {
            const std::size_t idx = pick(rng);
            int cl = 0;
            for (const auto& g : c.ops()) {
                if (g.kind != GateKind::MEASURE) continue;
                int bit = static_cast<int>((idx >> (n - 1 - g.qubits[0])) & 1);
                const double flip = bit ? noise_.readout_e1 : noise_.readout_e0;
                if (u(rng) < flip) bit ^= 1;
                cl = (cl & ~(1 << g.clbit)) | (bit ? (1 << g.clbit) : 0);
            }
            const std::string bits = Circuit::format_bits(cl, nc);
            r.counts[bits] += 1;
            if (r.memory.size() < 1000) r.memory.push_back(bits);
        }
        return r;
    }

private:
    // Correct path for conditional gates and mid-circuit measurement: the
    // state is evolved as a density matrix and genuinely collapses.
    Result run_per_shot(const Circuit& c, int shots, std::uint64_t seed) {
        const int n = c.num_qubits();
        const int nc = c.num_clbits();
        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<double> u(0.0, 1.0);
        Result r;
        r.backend = capabilities().name;
        r.shots = shots;
        r.seed = seed;
        for (int t = 0; t < shots; ++t) {
            Dm s(n);
            s.rho(0, 0) = cx{1.0, 0.0};
            int cl = 0;
            for (const auto& g : c.ops()) {
                if (g.conditional() && ((cl & g.cond_mask) != g.cond_value))
                    continue;
                if (g.kind == GateKind::MEASURE) {
                    const std::size_t bit =
                        std::size_t{1} << (n - 1 - g.qubits[0]);
                    double p1 = 0.0;
                    for (std::size_t i = 0; i < s.rho.r; ++i)
                        if (i & bit) p1 += std::max(std::real(s.rho(i, i)), 0.0);
                    const int outcome = (u(rng) < p1) ? 1 : 0;
                    dm_project(s, g.qubits[0], outcome);
                    int read = outcome;
                    const double flip =
                        outcome ? noise_.readout_e1 : noise_.readout_e0;
                    if (u(rng) < flip) read ^= 1;
                    cl = (cl & ~(1 << g.clbit)) | (read ? (1 << g.clbit) : 0);
                    continue;
                }
                if (g.kind == GateKind::RESET) {
                    dm_reset(s, g.qubits[0]);
                    continue;
                }
                dm_apply_gate(s, g);
                if (g.kind == GateKind::RZ) continue;   // virtual, no noise
                const double p =
                    (g.qubits.size() > 1) ? noise_.depol2 : noise_.depol1;
                for (int q : g.qubits) {
                    dm_depolarize(s, q, p);
                    dm_amplitude_damping(s, q, noise_.amp_damp);
                    dm_dephase(s, q, noise_.dephase);
                }
            }
            const std::string bits = Circuit::format_bits(cl, nc);
            r.counts[bits] += 1;
            if (r.memory.size() < 1000) r.memory.push_back(bits);
        }
        return r;
    }

    NoiseModel noise_;
};

}  // namespace qhal
