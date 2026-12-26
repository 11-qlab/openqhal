// Physical units, made explicit.
//
// The library's propagators evaluate exp(-i H t) with t in ns and no factor of
// 2*pi.  That means every Hamiltonian coefficient must be an ANGULAR frequency
// in rad/ns.  Several constants were labelled "GHz" while being used that way,
// which is a factor of 2*pi: a value of 0.330 labelled GHz is really
// 0.330 rad/ns, i.e. 52.5 MHz, not 330 MHz.
//
// This header does not change any physics.  It names what the code already
// does, so the labels and the numbers agree, and makes the conversion explicit
// at the boundary where a value really is in cycles/ns.
#ifndef QHAL_UNITS_HPP
#define QHAL_UNITS_HPP

#include <cmath>

#include "qhal/matrix.hpp"

namespace qhal {

// A frequency in cycles per ns, i.e. what "GHz" means numerically.
struct FrequencyGHz {
    double value = 0.0;
};

// An angular frequency in rad/ns, which is what a Hamiltonian coefficient must
// be for exp(-i H t) with t in ns to be correct.
struct AngularFrequencyRadPerNs {
    double value = 0.0;
};

inline constexpr AngularFrequencyRadPerNs to_angular(FrequencyGHz f) {
    return {2.0 * kPi * f.value};
}

inline constexpr FrequencyGHz to_cycles(AngularFrequencyRadPerNs w) {
    return {w.value / (2.0 * kPi)};
}

// The anharmonicity the drive module actually simulates.
//
// kAnharmonicity = -0.330 has always been used as rad/ns, so the device in the
// drive module has alpha = -0.330 rad/ns = -52.5 MHz, not -330 MHz.  Naming
// both values makes the difference impossible to overlook.
inline constexpr AngularFrequencyRadPerNs kAnharmonicityRadPerNs{-0.330};
inline constexpr FrequencyGHz kAnharmonicityGHz{-0.330 / (2.0 * kPi)};

// The exchange coupling the drive module actually simulates: 0.020 rad/ns is
// 3.18 MHz, not 20 MHz.  The swap at T = pi/(2J) = 78.5 ns is what confirms it.
inline constexpr AngularFrequencyRadPerNs kExchangeRadPerNs{0.020};

// The same physical quantities in cycles/ns, for comparison with a datasheet.
inline constexpr double kAnharmonicityInGHz =
    kAnharmonicityRadPerNs.value / (2.0 * kPi);   // about -0.0525 GHz
inline constexpr double kExchangeInGHz =
    kExchangeRadPerNs.value / (2.0 * kPi);        // about 0.00318 GHz

// A device, with its units stated in the type.
struct DeviceParams {
    AngularFrequencyRadPerNs alpha;
    AngularFrequencyRadPerNs coupling;
    double t1_ns = 0.0;
    double t2_ns = 0.0;
    const char* name = "";
};

// What the library has actually simulated since v3.20.0: a weakly anharmonic
// transmon with alpha = 52.5 MHz and J = 3.18 MHz.  Kept as the legacy baseline
// so old results stay reproducible and comparable.
inline constexpr DeviceParams kLegacyDevice{
    kAnharmonicityRadPerNs, kExchangeRadPerNs, 0.0, 0.0, "legacy (alpha 52.5 MHz)"};

// A realistic transmon: alpha = 330 MHz, coupling 20 MHz, both converted once
// at this boundary and never again.
inline constexpr DeviceParams kRealisticTransmon{
    to_angular(FrequencyGHz{-0.330}), to_angular(FrequencyGHz{0.020}), 0.0, 0.0,
    "realistic (alpha 330 MHz)"};

}  // namespace qhal

#endif
