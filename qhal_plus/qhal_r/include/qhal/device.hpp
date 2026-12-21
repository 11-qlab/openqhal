// Platform-independent device model.
//
// Before this header the framework could only describe a superconducting
// transmon: anharmonicity, T1/T2 and a coupling map were hard-coded wherever
// they were needed.  A Device collects those into one object and derives the
// things the rest of the stack consumes -- a CouplingMap for the transpiler
// and a NoiseModel for the backends -- so a second platform is a new factory
// function, not a new code path.
#pragma once

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "qhal/backend.hpp"
#include "qhal/transpile.hpp"
#include "qhal/transmon.hpp"

namespace qhal {

enum class Platform { Superconducting, TrappedIon };

inline const char* platform_name(Platform p) {
    return p == Platform::Superconducting ? "superconducting" : "trapped-ion";
}

// Per-qubit parameters.  Times are ns, rates rad/ns, matching the rest of
// the framework.
struct QubitParams {
    double T1 = 250000.0;
    double T2 = 150000.0;
    double anharmonicity = kAlpha;
    double readout_e0 = 0.01;
    double readout_e1 = 0.03;
};

struct GateTiming {
    double one_q = 20.0;    // ns
    double two_q = 350.0;   // ns
    double readout = 500.0; // ns
};

struct Device {
    std::string name;
    Platform platform = Platform::Superconducting;
    int n = 0;
    std::vector<QubitParams> qubits;
    std::vector<std::pair<int, int>> edges;
    bool all_to_all = false;      // true: every pair is connected
    GateTiming timing;

    bool connected(int a, int b) const {
        if (a == b) return false;
        if (all_to_all) return true;
        for (const auto& e : edges)
            if ((e.first == a && e.second == b) ||
                (e.second == a && e.first == b))
                return true;
        return false;
    }

    double duration(int arity) const {
        return arity > 1 ? timing.two_q : timing.one_q;
    }

    // What the transpiler needs.
    CouplingMap coupling() const {
        CouplingMap m;
        m.n = n;
        if (all_to_all) {
            for (int a = 0; a < n; ++a)
                for (int b = a + 1; b < n; ++b) m.edges.push_back({a, b});
        } else {
            m.edges = edges;
        }
        return m;
    }

    // What the backends need, derived from the coherence times and the gate
    // durations rather than typed in by hand.  The model is deliberately
    // simple: a gate of duration t loses coherence as 1 - exp(-t/T), split
    // between amplitude damping (from T1) and pure dephasing (from T2).
    NoiseModel noise(double gate_error_floor = 0.0) const {
        NoiseModel nm;
        if (n == 0 || qubits.empty()) return nm;
        // worst qubit governs the device-level number
        double t1 = qubits[0].T1, t2 = qubits[0].T2;
        double e0 = qubits[0].readout_e0, e1 = qubits[0].readout_e1;
        for (const auto& q : qubits) {
            t1 = std::min(t1, q.T1);
            t2 = std::min(t2, q.T2);
            e0 = std::max(e0, q.readout_e0);
            e1 = std::max(e1, q.readout_e1);
        }
        const double t1q = timing.one_q, t2q = timing.two_q;
        nm.amp_damp = 1.0 - std::exp(-t1q / t1);
        const double gphi = std::max(1.0 / t2 - 1.0 / (2.0 * t1), 0.0);
        nm.dephase = 1.0 - std::exp(-t1q * gphi);
        nm.depol1 = gate_error_floor;
        // a two-qubit gate lasts longer, so it scales by the duration ratio
        const double ratio = t2q / std::max(t1q, 1e-9);
        nm.depol2 = std::min(1.0 - std::exp(-t2q / t2) + gate_error_floor, 0.999);
        (void)ratio;
        nm.readout_e0 = e0;
        nm.readout_e1 = e1;
        return nm;
    }
};

// Superconducting transmon on a line.  Nearest-neighbour coupling only, so a
// two-qubit gate between distant qubits needs routing.
inline Device transmon_device(int n, double T1 = 250000.0, double T2 = 150000.0) {
    Device d;
    d.name = "transmon-line-" + std::to_string(n);
    d.platform = Platform::Superconducting;
    d.n = n;
    d.qubits.assign(n, QubitParams{T1, T2, kAlpha, 0.01, 0.03});
    for (int i = 0; i + 1 < n; ++i) d.edges.push_back({i, i + 1});
    d.all_to_all = false;
    d.timing.one_q = 20.0;
    d.timing.two_q = 350.0;
    d.timing.readout = 500.0;
    return d;
}

// Trapped ion: every pair couples, so routing never needs a swap.  T2 is
// usually the limiting coherence time, and the gates are slower.
inline Device trapped_ion_device(int n, double T1 = 1.0e9, double T2 = 1.0e6) {
    Device d;
    d.name = "trapped-ion-" + std::to_string(n);
    d.platform = Platform::TrappedIon;
    d.n = n;
    d.qubits.assign(n, QubitParams{T1, T2, 0.0, 0.005, 0.01});
    d.all_to_all = true;
    d.timing.one_q = 10000.0;    // 10 us
    d.timing.two_q = 200000.0;   // 200 us
    d.timing.readout = 100000.0;
    return d;
}

}  // namespace qhal
