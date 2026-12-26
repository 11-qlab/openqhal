// A shared, deterministic device ensemble.
//
// The problem this solves: device generation that depends on the ORDER of
// random draws silently changes the population when a program draws in a
// different order.  Two benchmarks can both say "seed 2024, 30 devices" and
// measure different devices - which happened twice in this project (v4.8.0 and
// again at v4.9.0).
//
// The fix is structural, not documentary: a counter-based generator keyed by
// (master_seed, device_id, parameter_id).  Adding a new parameter cannot change
// the value of an existing one, and the draw order is irrelevant.
#ifndef QHAL_ENSEMBLE_HPP
#define QHAL_ENSEMBLE_HPP

#include <cstdint>
#include <string>
#include <vector>

#include "qhal/units.hpp"

namespace qhal {

// splitmix64 - a counter-based mixer, no state carried between calls.
inline std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// A uniform double in [0, 1) keyed by (seed, device, parameter).
inline double keyed_uniform(std::uint64_t seed, std::uint64_t device,
                            std::uint64_t parameter) {
    const std::uint64_t h =
        splitmix64(seed ^ splitmix64(device * 0x100000001B3ULL ^ parameter));
    return static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);
}

struct EnsembleDevice {
    std::uint64_t id = 0;
    double coupling = 0.0;      // rad/ns
    double alpha = 0.0;         // rad/ns
};

struct DeviceEnsemble {
    std::uint64_t seed = 0;
    int version = 1;
    std::vector<EnsembleDevice> devices;

    std::size_t size() const { return devices.size(); }
};

// The canonical ranges used throughout the calibration work.
inline constexpr double kEnsembleAlphaLo = -2.20;
inline constexpr double kEnsembleAlphaHi = -1.26;
inline constexpr double kEnsembleCouplingLo = 0.0314;
inline constexpr double kEnsembleCouplingHi = 0.1257;

// Parameters are generated in a fixed order by parameter id:
//   0 -> alpha, 1 -> coupling
// and each is keyed independently, so the order in which a caller reads them
// cannot matter.
inline DeviceEnsemble generate_device_ensemble(std::uint64_t master_seed,
                                               std::size_t count) {
    DeviceEnsemble e;
    e.seed = master_seed;
    e.version = 1;
    e.devices.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        EnsembleDevice d;
        d.id = i;
        d.alpha = kEnsembleAlphaLo +
                  keyed_uniform(master_seed, i, 0) * (kEnsembleAlphaHi - kEnsembleAlphaLo);
        d.coupling = kEnsembleCouplingLo +
                     keyed_uniform(master_seed, i, 1) *
                         (kEnsembleCouplingHi - kEnsembleCouplingLo);
        e.devices.push_back(d);
    }
    return e;
}

// A fingerprint of the ensemble: a hash of every device's parameters in order.
// Record it with any result so two runs can be compared for identical devices.
inline std::uint64_t ensemble_fingerprint(const DeviceEnsemble& e) {
    std::uint64_t h = splitmix64(e.seed ^ (static_cast<std::uint64_t>(e.version) << 32));
    for (const auto& d : e.devices) {
        const std::uint64_t a = static_cast<std::uint64_t>(d.alpha * 1e12);
        const std::uint64_t j = static_cast<std::uint64_t>(d.coupling * 1e12);
        h = splitmix64(h ^ splitmix64(d.id + 1));
        h = splitmix64(h ^ a);
        h = splitmix64(h ^ j);
    }
    return h;
}

inline std::string ensemble_fingerprint_hex(const DeviceEnsemble& e) {
    static const char* hex = "0123456789abcdef";
    std::uint64_t h = ensemble_fingerprint(e);
    std::string s(16, '0');
    for (int i = 15; i >= 0; --i) {
        s[static_cast<std::size_t>(i)] = hex[h & 0xF];
        h >>= 4;
    }
    return s;
}

// A per-(device, purpose) noise stream, independent of the device parameters.
// Purpose 1 = alpha estimate, 2 = gate evaluation, and so on.
inline std::uint64_t noise_seed(std::uint64_t master_seed, std::uint64_t device,
                                std::uint64_t purpose) {
    return splitmix64(master_seed ^ splitmix64(device * 0x9E3779B97F4A7C15ULL ^
                                               purpose * 0xBF58476D1CE4E5B9ULL));
}

}  // namespace qhal

#endif
