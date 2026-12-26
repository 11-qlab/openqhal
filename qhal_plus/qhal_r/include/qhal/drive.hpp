// Three-level drive on two transmons, and the gate metrics it produces.
//
// The point of this module is that leakage is *produced* by the physics, not
// added afterwards as a probability.  Each transmon keeps |0>, |1> and |2>,
// the drive couples both the 0-1 and the 1-2 transition with the different
// matrix elements the ladder implies (sqrt(1) and sqrt(2)), and the third level
// is carried through the whole evolution rather than projected away before the
// error is computed.
//
// Frame and units: rotating frame at w01 for both qubits, so the only energy
// left in H0 is the anharmonicity.  Energies in rad/ns, times in ns, so H*t is
// dimensionless and exp(-i H t) needs no conversion.
//
// Two propagation paths, deliberately kept apart:
//   drive_propagator         constant drive, the original path, unchanged
//   drive_shaped_propagator  sampled envelope with optional DRAG
#pragma once

#include <algorithm>
#include <cmath>
#include <random>
#include <cstddef>
#include <vector>

#include "qhal/gate_metrics.hpp"
#include "qhal/matrix.hpp"
#include "qhal/units.hpp"
#include "qhal/two_qubit.hpp"

namespace qhal {

// NOTE: this is rad/ns, not GHz, despite what earlier comments said.  The
// propagator applies exp(-i H t) with t in ns and no 2*pi, so -0.330 here is
// -0.330 rad/ns = -52.5 MHz.  See include/qhal/units.hpp.
inline constexpr double kAnharmonicity = kAnharmonicityRadPerNs.value;
inline constexpr double kDriveT = 20.0;            // ns

// annihilation operator truncated at three levels
inline Mat qutrit_annihilation() {
    Mat a(3, 3);
    a(0, 1) = cx{1.0, 0.0};
    a(1, 2) = cx{std::sqrt(2.0), 0.0};
    return a;
}

inline Mat qutrit_identity() {
    Mat m(3, 3);
    for (int i = 0; i < 3; ++i) m(i, i) = cx{1.0, 0.0};
    return m;
}

inline Mat qutrit_dag(const Mat& a) {
    Mat d(a.c, a.r);
    for (std::size_t i = 0; i < a.r; ++i)
        for (std::size_t j = 0; j < a.c; ++j) d(j, i) = std::conj(a(i, j));
    return d;
}

// H0 in the rotating frame: diag(0, 0, alpha) on each qubit, tensored.
inline Mat drive_h0(double alpha = kAnharmonicity) {
    Mat h(3, 3);
    h(2, 2) = cx{alpha, 0.0};
    const Mat i3 = qutrit_identity();
    return kron(h, i3) + kron(i3, h);
}

// In-phase drive on qubit 0: 0.5 * Omega * (a + a^dagger), which couples
// |0>-|1> and |1>-|2> with amplitudes 1 and sqrt(2).
inline Mat drive_hamiltonian(double omega) {
    const Mat a = qutrit_annihilation();
    const Mat i3 = qutrit_identity();
    return (kron(a, i3) + kron(qutrit_dag(a), i3)) * cx{0.5 * omega, 0.0};
}

// Quadrature drive: 0.5 * Omega * i * (a - a^dagger) on qubit 0.
inline Mat drive_quadrature(double omega) {
    const Mat a = qutrit_annihilation();
    const Mat i3 = qutrit_identity();
    return (kron(a, i3) - kron(qutrit_dag(a), i3)) * cx{0.0, 0.5 * omega};
}

// Exchange coupling J (a (x) a^dagger + a^dagger (x) a).
inline Mat drive_coupling(double j) {
    const Mat a = qutrit_annihilation();
    return (kron(a, qutrit_dag(a)) + kron(qutrit_dag(a), a)) * cx{j, 0.0};
}

inline Mat drive_identity() {
    Mat m(9, 9);
    for (int i = 0; i < 9; ++i) m(i, i) = cx{1.0, 0.0};
    return m;
}

// RK4 for U' = -i H U with a constant H over the step.
inline Mat drive_step(const Mat& H, const Mat& U, double dt) {
    const cx mi{0.0, -1.0};
    const Mat k1 = (H * U) * mi;
    const Mat k2 = (H * (U + k1 * cx{0.5 * dt, 0.0})) * mi;
    const Mat k3 = (H * (U + k2 * cx{0.5 * dt, 0.0})) * mi;
    const Mat k4 = (H * (U + k3 * cx{dt, 0.0})) * mi;
    return U + (k1 + k2 * cx{2.0, 0.0} + k3 * cx{2.0, 0.0} + k4) * cx{dt / 6.0, 0.0};
}

struct DriveConfig {
    double omega = 0.05;      // rad/ns (a Hamiltonian coefficient, not GHz)
    double detuning = 0.0;    // rad/ns, added to the drive frequency
    double coupling = 0.0;    // rad/ns
    double alpha = kAnharmonicity;
    double T = kDriveT;       // ns
    int substeps = 2000;
    // NOTE: there is deliberately no `decoherence` flag.  One existed and was
    // never read, so setting it silently did nothing while T1/T2 worked - a
    // config field that looks functional and is not.  Use T1/T2.
    double drag_beta = 0.0;   // DRAG quadrature scale; 0 means no DRAG
    double sigma_frac = 0.25; // gaussian width as a fraction of T
    double T1 = 0.0;          // ns, 0 disables decoherence
    double T2 = 0.0;          // ns, 0 disables decoherence
};

// The boundary between a typed device and the drive module.
//
// DeviceParams carries AngularFrequencyRadPerNs; DriveConfig carries raw
// doubles that ARE rad/ns.  This is the one place the two meet, and there is no
// conversion here because the types already agree - a FrequencyGHz value must
// have gone through to_angular() before it could be a DeviceParams field.
inline DriveConfig drive_config_from(const DeviceParams& d) {
    DriveConfig c;
    c.alpha = d.alpha.value;
    c.coupling = d.coupling.value;
    c.T1 = d.t1_ns;
    c.T2 = d.t2_ns;
    return c;
}

// Propagator for a constant drive (the original path, unchanged).
inline Mat drive_propagator(const DriveConfig& cfg) {
    Mat H = drive_h0(cfg.alpha) + drive_hamiltonian(cfg.omega) +
            drive_coupling(cfg.coupling);
    if (cfg.detuning != 0.0) {
        Mat n(3, 3);
        n(1, 1) = cx{1.0, 0.0};
        n(2, 2) = cx{2.0, 0.0};
        const Mat i3 = qutrit_identity();
        H = H + (kron(n, i3) + kron(i3, n)) * cx{-cfg.detuning, 0.0};
    }
    const int n = cfg.substeps < 1 ? 1 : cfg.substeps;
    const double dt = cfg.T / static_cast<double>(n);
    Mat U = drive_identity();
    for (int k = 0; k < n; ++k) U = drive_step(H, U, dt);
    return U;
}

// ---------------------------------------------------------------------------
// Shaped pulses
// ---------------------------------------------------------------------------

// Normalised gaussian envelope: zero at both ends, peak 1.
inline std::vector<double> drive_envelope(int n, double sigma_frac) {
    std::vector<double> g(static_cast<std::size_t>(n), 0.0);
    if (n < 2) return g;
    const double centre = 0.5 * static_cast<double>(n - 1);
    const double s = sigma_frac * static_cast<double>(n - 1);
    if (s <= 0.0) return g;
    for (int k = 0; k < n; ++k) {
        const double x = (static_cast<double>(k) - centre) / s;
        g[static_cast<std::size_t>(k)] = std::exp(-0.5 * x * x);
    }
    const double g0 = g[0];
    double mx = 0.0;
    for (auto& v : g) {
        v -= g0;
        if (v > mx) mx = v;
    }
    if (mx > 0.0)
        for (auto& v : g) v /= mx;
    return g;
}

// Central-difference derivative of a sampled envelope.
inline std::vector<double> drive_derivative(const std::vector<double>& g,
                                            double dt) {
    const std::size_t n = g.size();
    std::vector<double> d(n, 0.0);
    if (n < 2 || dt <= 0.0) return d;
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t a = (i == 0) ? 0 : i - 1;
        const std::size_t b = (i + 1 < n) ? i + 1 : n - 1;
        d[i] = (g[b] - g[a]) / (static_cast<double>(b - a) * dt);
    }
    return d;
}

// Propagator for a sampled envelope with optional DRAG.
//
// The two conventions here are the ones that were wrong in the first Python
// harness, and both matter:
//
//   * the quadrature scales with the drive amplitude, because DRAG corrects
//     the derivative of the drive and the drive is amplitude * envelope;
//   * it divides by |alpha|, not alpha, because alpha is negative and dividing
//     by it flips the correction so DRAG works against itself.
//
// With both fixed, leakage at T = 100 ns falls from 2.2e-5 at beta = 0 to
// 2.1e-8 at beta = 1, a factor of about 1000, and rises again on either side.
inline Mat drive_shaped_propagator(const DriveConfig& cfg) {
    const int n = cfg.substeps < 1 ? 1 : cfg.substeps;
    const double dt = cfg.T / static_cast<double>(n);
    const std::vector<double> g = drive_envelope(n, cfg.sigma_frac);
    const std::vector<double> dg = drive_derivative(g, dt);

    const Mat h0 = drive_h0(cfg.alpha);
    const Mat coupling = drive_coupling(cfg.coupling);
    Mat det(9, 9);
    if (cfg.detuning != 0.0) {
        Mat nn(3, 3);
        nn(1, 1) = cx{1.0, 0.0};
        nn(2, 2) = cx{2.0, 0.0};
        const Mat i3 = qutrit_identity();
        det = (kron(nn, i3) + kron(i3, nn)) * cx{-cfg.detuning, 0.0};
    }

    Mat U = drive_identity();
    for (int k = 0; k < n; ++k) {
        const std::size_t idx = static_cast<std::size_t>(k);
        const double oi = cfg.omega * g[idx];
        const double oq = -cfg.drag_beta * cfg.omega * dg[idx] /
                          std::abs(cfg.alpha);
        const Mat H = h0 + drive_hamiltonian(oi) + drive_quadrature(oq) +
                      coupling + det;
        U = drive_step(H, U, dt);
    }
    return U;
}

// Leakage out of the computational subspace for the CONSTANT drive, starting
// from |00>.  This is a different quantity from the ensemble average: from
// |00> the only route to |2> is two-photon, so the resonance sits at alpha/2,
// whereas the ensemble average is dominated by states that already carry |1>
// population and therefore peaks at the direct 1-2 transition, alpha.
inline double drive_leak00_const(const DriveConfig& cfg) {
    const Mat U = drive_propagator(cfg);
    const int comp[4] = {0, 1, 3, 4};
    double inside = 0.0;
    for (int i = 0; i < 4; ++i)
        inside += std::norm(U(static_cast<std::size_t>(comp[i]), std::size_t{0}));
    return 1.0 - inside;
}

// Population transferred from |00> to |10> by a shaped pulse.
inline double drive_p10(const DriveConfig& cfg) {
    const Mat U = drive_shaped_propagator(cfg);
    return std::norm(U(std::size_t{3}, std::size_t{0}));
}

// Leakage out of the computational subspace, starting from |00>.
inline double drive_leak_from_00(const DriveConfig& cfg) {
    const Mat U = drive_shaped_propagator(cfg);
    const int comp[4] = {0, 1, 3, 4};
    double inside = 0.0;
    for (int i = 0; i < 4; ++i)
        inside += std::norm(U(static_cast<std::size_t>(comp[i]), std::size_t{0}));
    return 1.0 - inside;
}

// Amplitude for a pi pulse, by bisecting the half-trace.
//
// The obvious calibration maximises P(|10>), but P = sin^2(theta/2) is FLAT at
// theta = pi - its derivative vanishes exactly where the answer is - so the
// recovered amplitude is imprecise however fine the grid.  Measured: the
// rotation angle came out 2.3e-4 off at 40 grid points and, worse, 4.7e-5 off
// at 640, because a flat objective does not improve monotonically with
// resolution.
//
// cos(theta/2) = (Re Tr U2)/2 crosses zero at theta = pi with slope -1/2, so a
// sign bisection is well conditioned: it reaches 1e-10 in twenty iterations.
inline double drive_calibrate_pi(const DriveConfig& base, int samples = 60) {
    const double pi = std::acos(-1.0);
    const int n = base.substeps < 1 ? 1 : base.substeps;
    const double dt = base.T / static_cast<double>(n);
    const std::vector<double> g = drive_envelope(n, base.sigma_frac);
    double area = 0.0;
    for (double v : g) area += v * dt;
    // A degenerate envelope would otherwise yield amplitude 0.0, and a
    // zero-amplitude pulse is the identity: every downstream metric would then
    // measure nothing and report a plausible number.  NaN propagates instead,
    // so the failure names itself.
    if (!(area > 0.0)) return std::nan("");

    auto half_trace = [&](double amp) {
        DriveConfig c = base;
        c.omega = amp;
        const Mat U = drive_shaped_propagator(c);
        return (std::real(U(std::size_t{0}, std::size_t{0})) +
                std::real(U(std::size_t{3}, std::size_t{3}))) * 0.5;
    };

    double lo = 0.0;
    double hi = 1.5 * pi / area;
    double flo = half_trace(lo);
    double fhi = half_trace(hi);
    if (flo * fhi > 0.0) {
        // no sign change in the bracket: fall back to the peak scan so the
        // caller still gets a usable number
        double best_p = -1.0;
        double best_a = 0.0;
        const int steps = samples < 2 ? 2 : samples;
        for (int i = 0; i <= steps; ++i) {
            const double amp = hi * static_cast<double>(i) /
                               static_cast<double>(steps);
            DriveConfig c = base;
            c.omega = amp;
            const double p = drive_p10(c);
            if (p > best_p) {
                best_p = p;
                best_a = amp;
            }
        }
        return best_a;
    }
    const int iters = samples < 10 ? 40 : samples;
    for (int i = 0; i < iters; ++i) {
        const double mid = 0.5 * (lo + hi);
        const double fm = half_trace(mid);
        if (flo * fm <= 0.0) {
            hi = mid;
            fhi = fm;
        } else {
            lo = mid;
            flo = fm;
        }
    }
    (void)fhi;
    return 0.5 * (lo + hi);
}

// Amplitude that transfers the most population from |00> to |10>.
// The ideal single-qubit pi rotation on qubit 0, embedded in the two-qutrit
// space: RX(pi) on |00><->|10> and on |01><->|11>, leaving level 2 alone.
inline Mat drive_pi_target() {
    Mat t(9, 9);
    for (int i = 0; i < 9; ++i) t(i, i) = cx{1.0, 0.0};
    const int pairs[2][2] = {{0, 3}, {1, 4}};
    for (int k = 0; k < 2; ++k) {
        const int a = pairs[k][0];
        const int b = pairs[k][1];
        t(a, a) = cx{0.0, 0.0};
        t(b, b) = cx{0.0, 0.0};
        t(a, b) = cx{0.0, -1.0};
        t(b, a) = cx{0.0, -1.0};
    }
    return t;
}

// ---------------------------------------------------------------------------
// Two-qubit exchange gate
// ---------------------------------------------------------------------------

// Time at which the exchange J (a x a^dag + a^dag x a) completes a full swap
// between |01> and |10>. The coupling is J, so the exchange period is pi/J.
inline double drive_iswap_time(double j) {
    // Same reasoning: a zero duration is not a gate.  Returning 0.0 let a
    // caller build a zero-length "evolution" that every metric scored as a
    // plausible number.
    if (!(j > 0.0)) return std::nan("");
    return std::acos(-1.0) / (2.0 * j);
}

// The ideal iSWAP on {|00>,|01>,|10>,|11>} = indices {0,1,3,4}, identity on
// level 2.  The phase is -i, not +i: that is what this Hamiltonian produces,
// and using +i makes two of the four basis states orthogonal to the target.
inline Mat drive_iswap_target() {
    Mat t(9, 9);
    for (int i = 0; i < 9; ++i) t(i, i) = cx{1.0, 0.0};
    t(1, 1) = cx{0.0, 0.0};
    t(3, 3) = cx{0.0, 0.0};
    t(1, 3) = cx{0.0, -1.0};
    t(3, 1) = cx{0.0, -1.0};
    return t;
}

// The exchange gate and its three metrics at a chosen coupling and time.
inline GateMetrics drive_iswap_metrics(double j, double T, int n_states = 256,
                                       std::uint64_t seed = 20261222) {
    DriveConfig c;
    c.T = T;
    c.omega = 0.0;
    c.coupling = j;
    c.substeps = 3000;
    return measure_gate_for(unitary_channel(drive_shaped_propagator(c)),
                            drive_iswap_target(), 3, 2, n_states, seed);
}

// The phase picked up by |11> during the exchange, which is the main residual
// error once the swap itself is correct.  It comes from the anharmonicity: |11>
// is not exchanged, but it does evolve under H0.
inline double drive_iswap_11_phase(double j, double T) {
    DriveConfig c;
    c.T = T;
    c.omega = 0.0;
    c.coupling = j;
    c.substeps = 3000;
    const Mat U = drive_shaped_propagator(c);
    return std::arg(U(std::size_t{4}, std::size_t{4}));
}

// The |11> phase predicted analytically.
//
// The exchange leaves |11> alone in first order, but a (x) a^dag also connects
// it to |02> and |20> with amplitude sqrt(2) J, detuned by alpha.  Second order
// gives a shift of (sqrt(2) J)^2 / alpha per channel, two channels, integrated
// over the gate time:
//
//     phase = 4 J^2 T / alpha
//
// Measured against the simulation across J from 0.010 to 0.030 and alpha from
// -0.20 to -0.80, the ratio measured/predicted stays between 0.95 and 1.05, so
// this is the mechanism and not a coincidence of one parameter choice.
inline double drive_zz_phase_predicted(double j, double T, double alpha) {
    if (alpha == 0.0) return 0.0;
    return 4.0 * j * j * T / alpha;
}

// A local Z correction that cancels most of the |11> phase.
//
// RZ(phi) on both qubits adds phi to |01>, phi to |10> and 2*phi to |11>.  With
// phi = -phase/2 the |11> phase cancels and the single-excitation states pick
// up a common phase, which iSWAP maps onto itself.  Measured: it lifts the
// conditional fidelity from 0.9817 to 0.9933 and halves the total error.
inline Mat drive_zz_correction(double phase) {
    Mat rz(3, 3);
    for (int i = 0; i < 3; ++i) rz(i, i) = std::polar(1.0, -0.5 * phase * i);
    return kron(rz, rz);
}

// The exchange gate with the analytic ZZ correction applied.
inline GateMetrics drive_iswap_corrected_metrics(double j, double T,
                                                 int n_states = 256,
                                                 std::uint64_t seed = 20261222) {
    DriveConfig c;
    c.T = T;
    c.omega = 0.0;
    c.coupling = j;
    c.substeps = 3000;
    const Mat U = drive_zz_correction(drive_iswap_11_phase(j, T)) *
                  drive_shaped_propagator(c);
    return measure_gate_for(unitary_channel(U), drive_iswap_target(), 3, 2,
                            n_states, seed);
}

// ---------------------------------------------------------------------------
// Decoherence
// ---------------------------------------------------------------------------

inline Mat drive_dag(const Mat& a) {
    Mat d(a.c, a.r);
    for (std::size_t i = 0; i < a.r; ++i)
        for (std::size_t j = 0; j < a.c; ++j) d(j, i) = std::conj(a(i, j));
    return d;
}

// Amplitude damping on each qubit plus pure dephasing.  With
// 1/T2 = 1/(2 T1) + 1/Tphi the dephasing rate is 1/T2 - 1/(2 T1), clamped at
// zero because a reported T2 longer than 2 T1 is not physical.
inline std::vector<Mat> drive_collapse_operators(const DriveConfig& cfg) {
    std::vector<Mat> L;
    if (cfg.T1 <= 0.0) return L;
    const Mat a = qutrit_annihilation();
    const Mat i3 = qutrit_identity();
    Mat n(3, 3);
    n(1, 1) = cx{1.0, 0.0};
    n(2, 2) = cx{2.0, 0.0};

    const double g1 = 1.0 / cfg.T1;
    L.push_back(kron(a, i3) * cx{std::sqrt(g1), 0.0});
    L.push_back(kron(i3, a) * cx{std::sqrt(g1), 0.0});

    double gphi = 0.0;
    if (cfg.T2 > 0.0) gphi = 1.0 / cfg.T2 - 0.5 / cfg.T1;
    if (gphi > 0.0) {
        const double sc = std::sqrt(gphi);
        L.push_back(kron(n, i3) * cx{sc, 0.0});
        L.push_back(kron(i3, n) * cx{sc, 0.0});
    }
    return L;
}

inline Mat drive_lindblad_rhs(const Mat& rho, const Mat& H,
                              const std::vector<Mat>& L) {
    Mat out = (H * rho - rho * H) * cx{0.0, -1.0};
    for (const Mat& l : L) {
        const Mat ld = drive_dag(l);
        const Mat ldl = ld * l;
        out = out + (l * rho * ld) - (ldl * rho + rho * ldl) * cx{0.5, 0.0};
    }
    return out;
}

inline Mat drive_lindblad_step(const Mat& rho, const Mat& H,
                               const std::vector<Mat>& L, double dt) {
    const Mat k1 = drive_lindblad_rhs(rho, H, L);
    const Mat k2 = drive_lindblad_rhs(rho + k1 * cx{0.5 * dt, 0.0}, H, L);
    const Mat k3 = drive_lindblad_rhs(rho + k2 * cx{0.5 * dt, 0.0}, H, L);
    const Mat k4 = drive_lindblad_rhs(rho + k3 * cx{dt, 0.0}, H, L);
    return rho + (k1 + k2 * cx{2.0, 0.0} + k3 * cx{2.0, 0.0} + k4) *
                     cx{dt / 6.0, 0.0};
}

inline Mat drive_lindblad(const DriveConfig& cfg, const Mat& rho0) {
    const int n = cfg.substeps < 1 ? 1 : cfg.substeps;
    const double dt = cfg.T / static_cast<double>(n);
    const std::vector<double> g = drive_envelope(n, cfg.sigma_frac);
    const std::vector<double> dg = drive_derivative(g, dt);
    const std::vector<Mat> L = drive_collapse_operators(cfg);

    const Mat h0 = drive_h0(cfg.alpha);
    const Mat coupling = drive_coupling(cfg.coupling);
    Mat det(9, 9);
    if (cfg.detuning != 0.0) {
        Mat nn(3, 3);
        nn(1, 1) = cx{1.0, 0.0};
        nn(2, 2) = cx{2.0, 0.0};
        const Mat i3 = qutrit_identity();
        det = (kron(nn, i3) + kron(i3, nn)) * cx{-cfg.detuning, 0.0};
    }

    Mat rho = rho0;
    for (int k = 0; k < n; ++k) {
        const std::size_t idx = static_cast<std::size_t>(k);
        const double oi = cfg.omega * g[idx];
        const double oq = -cfg.drag_beta * cfg.omega * dg[idx] /
                          std::abs(cfg.alpha);
        const Mat H = h0 + drive_hamiltonian(oi) + drive_quadrature(oq) +
                      coupling + det;
        rho = drive_lindblad_step(rho, H, L, dt);
    }
    return rho;
}

inline ChannelFn drive_dm_channel(const DriveConfig& cfg) {
    return [cfg](const Mat& rho) { return drive_lindblad(cfg, rho); };
}

inline GateMetrics drive_dm_metrics(const DriveConfig& cfg,
                                    int n_states = 512,
                                    std::uint64_t seed = 20261222) {
    return measure_gate_for(drive_dm_channel(cfg), ideal_cx_qutrit(3), 3, 2,
                            n_states, seed);
}

// The exchange gate with decoherence, optionally with the ZZ correction.
//
// The correction is a coherent rotation, so decoherence dilutes it rather than
// removing it: measured against the ideal iSWAP the improvement falls from
// 1.93x at T1 = infinite to 1.40x at 5000 ns, 1.21x at 2000 and 1.12x at 1000.
// It never falls below 1, unlike a technique that only reshapes the error.
inline GateMetrics drive_iswap_decohered_metrics(double j, double T, double t1,
                                                 double t2, bool corrected,
                                                 int n_states = 128,
                                                 std::uint64_t seed = 20261222) {
    DriveConfig c;
    c.T = T;
    c.omega = 0.0;
    c.coupling = j;
    c.substeps = 600;
    c.T1 = t1;
    c.T2 = t2;
    if (!corrected)
        return measure_gate_for(drive_dm_channel(c), drive_iswap_target(), 3, 2,
                                n_states, seed);
    const Mat R = drive_zz_correction(drive_iswap_11_phase(j, T));
    const Mat Rd = drive_dag(R);
    auto channel = [c, R, Rd](const Mat& rho) {
        return R * drive_lindblad(c, rho) * Rd;
    };
    return measure_gate_for(channel, drive_iswap_target(), 3, 2, n_states, seed);
}


// The gate time that minimises total error, with or without decoherence.
//
// The coherent optimum is not the swap time: leakage grows monotonically with T,
// so the best total error sits a few ns early (75.5 ns against a 78.5 ns swap
// for J = 0.02).  Decoherence pushes it earlier still, but only just - 75.50 ns
// at T1 = infinite against 74.50 ns at T1 = 1000 ns, a 1.3% shift.  Leakage
// sets the optimum; decoherence only nudges it.
inline double drive_iswap_optimal_time(double j, double t1, double t2,
                                       bool corrected, int n_states = 64) {
    const double Tsw = drive_iswap_time(j);
    double best_T = Tsw;
    double best = 1e300;
    for (int i = 0; i <= 16; ++i) {
        const double T = Tsw - 5.0 + i * 0.5;
        if (T <= 0.0) continue;
        const GateMetrics m =
            drive_iswap_decohered_metrics(j, T, t1, t2, corrected, n_states);
        if (m.ensemble_operational_infidelity < best) {
            best = m.ensemble_operational_infidelity;
            best_T = T;
        }
    }
    return best_T;
}

// The optimal gate time as a continuous quantity, with its curvature.
//
// Scanning on a grid answers "which grid point is lowest", which is not the
// same as the minimum of a smooth function.  This fits a parabola through the
// three points around the best grid point and returns its vertex, so the
// optimum is resolved to well below the grid step.  The curvature comes back
// with it: a shallow minimum means the exact position hardly matters.
//
// The quadratic is only used to LOCATE the optimum.  The error reported for it
// is evaluated on the original simulator, never read off the fit.
struct OptimalTime {
    double t = 0.0;          // vertex of the local quadratic
    double curvature = 0.0;  // second derivative at the vertex
    double error = 0.0;      // objective evaluated at t, not from the fit
    double grid_t = 0.0;     // best point on the scan grid, for comparison
    bool valid = false;
};

inline OptimalTime drive_iswap_vertex(double j, double t1, double t2,
                                      int substeps = 300, int n_states = 64,
                                      double window_lo = -20.0,
                                      double window_hi = 5.0) {
    OptimalTime out;
    const double Tsw = drive_iswap_time(j);
    // The window has to be wide enough for strong decoherence: at T1 = 250 ns
    // the optimum moves to about 71 ns, which is outside a +/-5 ns window and
    // made the vertex silently invalid.  -20/+5 covers the measured range.
    const double step = 0.5;
    const int n = static_cast<int>((window_hi - window_lo) / step);
    std::vector<double> Ts, Es;
    for (int i = 0; i <= n; ++i) {
        const double T = Tsw + window_lo + i * step;
        if (T <= 0.0) continue;
        DriveConfig c;
        c.T = T;
        c.omega = 0.0;
        c.coupling = j;
        c.substeps = substeps;
        c.T1 = t1;
        c.T2 = t2;
        const Mat R = drive_zz_correction(drive_iswap_11_phase(j, T));
        const Mat Rd = drive_dag(R);
        auto ch = [c, R, Rd](const Mat& rho) { return R * drive_lindblad(c, rho) * Rd; };
        const GateMetrics m =
            measure_gate_for(ch, drive_iswap_target(), 3, 2, n_states);
        Ts.push_back(T);
        Es.push_back(m.ensemble_operational_infidelity);
    }
    if (Ts.size() < 3) return out;

    std::size_t k = 0;
    for (std::size_t i = 0; i < Es.size(); ++i)
        if (Es[i] < Es[k]) k = i;
    if (k == 0 || k + 1 >= Es.size()) return out;

    const double x1 = Ts[k - 1], x2 = Ts[k], x3 = Ts[k + 1];
    const double y1 = Es[k - 1], y2 = Es[k], y3 = Es[k + 1];
    const double den = (x1 - x2) * (x1 - x3) * (x2 - x3);
    if (std::abs(den) < 1e-30) return out;
    const double A = (x3 * (y2 - y1) + x2 * (y1 - y3) + x1 * (y3 - y2)) / den;
    const double B = (x3 * x3 * (y1 - y2) + x2 * x2 * (y3 - y1) +
                      x1 * x1 * (y2 - y3)) / den;
    if (std::abs(A) < 1e-30) return out;

    out.t = -B / (2.0 * A);
    out.curvature = 2.0 * A;
    out.grid_t = x2;

    // evaluate the real objective at the vertex, not the fitted value
    DriveConfig c;
    c.T = out.t;
    c.omega = 0.0;
    c.coupling = j;
    c.substeps = substeps;
    c.T1 = t1;
    c.T2 = t2;
    const Mat R = drive_zz_correction(drive_iswap_11_phase(j, out.t));
    const Mat Rd = drive_dag(R);
    auto ch = [c, R, Rd](const Mat& rho) { return R * drive_lindblad(c, rho) * Rd; };
    out.error = measure_gate_for(ch, drive_iswap_target(), 3, 2, n_states)
                    .ensemble_operational_infidelity;
    out.valid = true;
    return out;
}

// Adaptive optimal-time search.
//
// The fixed-window version returned a silently invalid vertex when the minimum
// left the interval - which happened at T1 = 250 ns, where the optimum moves to
// about 71 ns.  This one expands the interval whenever the best sampled point
// sits on a boundary, then checks that the answer is converged in the
// integration step, and reports what it did instead of only a number.
enum class SearchStatus { Valid, Boundary, NotConverged };

struct AdaptiveOptimal {
    SearchStatus status = SearchStatus::Boundary;
    double t = 0.0;             // continuous optimum
    double error = 0.0;         // objective at t, from the simulator
    double curvature = 0.0;
    double lo = 0.0;            // final search interval
    double hi = 0.0;
    double boundary_distance = 0.0;  // min(t - lo, hi - t)
    bool integration_converged = false;
    int expansions = 0;
    bool valid() const { return status == SearchStatus::Valid; }
};

namespace detail {

inline double iswap_objective(double j, double T, double t1, double t2,
                              int substeps, int n_states) {
    DriveConfig c;
    c.T = T;
    c.omega = 0.0;
    c.coupling = j;
    c.substeps = substeps;
    c.T1 = t1;
    c.T2 = t2;
    const Mat R = drive_zz_correction(drive_iswap_11_phase(j, T));
    const Mat Rd = drive_dag(R);
    auto ch = [c, R, Rd](const Mat& rho) { return R * drive_lindblad(c, rho) * Rd; };
    return measure_gate_for(ch, drive_iswap_target(), 3, 2, n_states)
        .ensemble_operational_infidelity;
}

}  // namespace detail

inline AdaptiveOptimal drive_iswap_adaptive(double j, double t1, double t2,
                                            int substeps = 200,
                                            int n_states = 64,
                                            double window_lo = -20.0,
                                            double window_hi = 5.0,
                                            int max_expansions = 4) {
    AdaptiveOptimal out;
    const double Tsw = drive_iswap_time(j);
    const double step = 0.5;
    double lo = window_lo;
    double hi = window_hi;

    double best_t = 0.0;
    double best_e = 1e300;
    int best_idx = -1;
    int n = 0;
    for (int attempt = 0; attempt <= max_expansions; ++attempt) {
        n = static_cast<int>((hi - lo) / step);
        if (n < 2) return out;
        best_e = 1e300;
        best_idx = -1;
        best_t = 0.0;
        for (int i = 0; i <= n; ++i) {
            const double T = Tsw + lo + i * step;
            if (T <= 0.0) continue;
            const double e =
                detail::iswap_objective(j, T, t1, t2, substeps, n_states);
            if (e < best_e) {
                best_e = e;
                best_idx = i;
                best_t = T;
            }
        }
        if (best_idx > 0 && best_idx < n) break;      // interior: done
        // boundary: widen that side and try again
        if (best_idx == 0) {
            lo -= 10.0;
        } else {
            hi += 10.0;
        }
        out.expansions = attempt + 1;
    }

    out.lo = Tsw + lo;
    out.hi = Tsw + hi;
    if (best_idx <= 0 || best_idx >= n) {
        out.status = SearchStatus::Boundary;
        out.t = best_t;
        out.error = best_e;
        out.boundary_distance = 0.0;
        return out;
    }

    // local quadratic through the three points around the best sample
    const double x1 = best_t - step, x2 = best_t, x3 = best_t + step;
    const double y2 = best_e;
    const double y1 = detail::iswap_objective(j, x1, t1, t2, substeps, n_states);
    const double y3 = detail::iswap_objective(j, x3, t1, t2, substeps, n_states);
    const double den = (x1 - x2) * (x1 - x3) * (x2 - x3);
    if (std::abs(den) < 1e-30) return out;
    const double A = (x3 * (y2 - y1) + x2 * (y1 - y3) + x1 * (y3 - y2)) / den;
    const double B = (x3 * x3 * (y1 - y2) + x2 * x2 * (y3 - y1) +
                      x1 * x1 * (y2 - y3)) / den;
    if (std::abs(A) < 1e-30) return out;

    out.t = -B / (2.0 * A);
    out.curvature = 2.0 * A;
    out.error = detail::iswap_objective(j, out.t, t1, t2, substeps, n_states);
    out.boundary_distance =
        std::min(out.t - out.lo, out.hi - out.t);

    // convergence in the integration step
    const double fine =
        detail::iswap_objective(j, out.t, t1, t2, substeps * 2, n_states);
    out.integration_converged = std::abs(fine - out.error) < 1e-6;
    out.status = out.integration_converged ? SearchStatus::Valid
                                           : SearchStatus::NotConverged;
    return out;
}

// How wide a timing window keeps the error within E* + epsilon.
//
// A sharp optimum that needs picosecond control is worth less than a slightly
// worse one with a broad acceptable window, so this reports the width rather
// than only the minimum.
inline double drive_iswap_timing_window(double j, double t1, double t2,
                                        double epsilon, double t_star,
                                        int substeps = 200, int n_states = 64,
                                        double span = 20.0, double step = 0.25) {
    const double e_star =
        detail::iswap_objective(j, t_star, t1, t2, substeps, n_states);
    const int n = static_cast<int>(span / step);
    double left = t_star;
    double right = t_star;
    for (int i = 1; i <= n; ++i) {
        const double T = t_star - i * step;
        if (T <= 0.0) break;
        if (detail::iswap_objective(j, T, t1, t2, substeps, n_states) >
            e_star + epsilon)
            break;
        left = T;
    }
    for (int i = 1; i <= n; ++i) {
        const double T = t_star + i * step;
        if (detail::iswap_objective(j, T, t1, t2, substeps, n_states) >
            e_star + epsilon)
            break;
        right = T;
    }
    return right - left;
}

// Timing window at a FIXED ABSOLUTE error target, which is the physically
// meaningful comparison.
//
// The relative definition - E <= E* + eps - widens automatically when E* is
// large, so it made a noisy gate look more forgiving.  At a fixed absolute
// target the opposite is true: with E* already above the target there is no
// window at all.  Measured at J = 0.02:
//
//   T1 = inf   E* = 0.0082   window 29.75 ns at E <= 0.05
//   T1 = 1000  E* = 0.0784   no window at E <= 0.05, 17.50 ns at E <= 0.10
//   T1 = 250   E* = 0.2452   no window below 0.25, 15.75 ns at E <= 0.25
//
// Returns a negative width when the target is unreachable, so the caller can
// distinguish "no window" from "a very small window".
inline double drive_iswap_timing_window_abs(double j, double t1, double t2,
                                            double abs_target, double t_star,
                                            int substeps = 200,
                                            int n_states = 64,
                                            double span = 20.0,
                                            double step = 0.25) {
    const double e_star =
        detail::iswap_objective(j, t_star, t1, t2, substeps, n_states);
    if (e_star > abs_target) return -1.0;
    const int n = static_cast<int>(span / step);
    double left = t_star;
    double right = t_star;
    for (int i = 1; i <= n; ++i) {
        const double T = t_star - i * step;
        if (T <= 0.0) break;
        if (detail::iswap_objective(j, T, t1, t2, substeps, n_states) >
            abs_target)
            break;
        left = T;
    }
    for (int i = 1; i <= n; ++i) {
        const double T = t_star + i * step;
        if (detail::iswap_objective(j, T, t1, t2, substeps, n_states) >
            abs_target)
            break;
        right = T;
    }
    return right - left;
}

// Least-squares fit of T*(T1) against a model with one or two inverse powers
// of T1, holding the coherent optimum as the intercept.  Reported as an
// empirical description, not a physical law: five points cannot tell the two
// apart with confidence.
struct TstarFit {
    double a = 0.0;
    double b = 0.0;          // zero for the one-term model
    double rmse = 0.0;
    double loo_rmse = 0.0;   // leave-one-out
    bool two_term = false;
    bool valid = false;
};

inline TstarFit drive_fit_tstar(const std::vector<double>& t1,
                                const std::vector<double>& tstar,
                                double coherent_t, bool two_term) {
    TstarFit out;
    out.two_term = two_term;
    const std::size_t n = t1.size();
    if (n < 3 || tstar.size() != n) return out;

    auto solve = [&](const std::vector<double>& x, const std::vector<double>& y,
                     double& a, double& b) {
        // normal equations for y = a*u + b*v (v omitted for one term)
        double suu = 0, suv = 0, svv = 0, suy = 0, svy = 0;
        for (std::size_t i = 0; i < x.size(); ++i) {
            const double u = 1.0 / x[i];
            const double v = two_term ? 1.0 / (x[i] * x[i]) : 0.0;
            suu += u * u;
            suv += u * v;
            svv += v * v;
            suy += u * y[i];
            svy += v * y[i];
        }
        if (!two_term) {
            a = suu > 0 ? suy / suu : 0.0;
            b = 0.0;
            return;
        }
        const double det = suu * svv - suv * suv;
        if (std::abs(det) < 1e-30) {
            a = suy / suu;
            b = 0.0;
            return;
        }
        a = (suy * svv - svy * suv) / det;
        b = (svy * suu - suy * suv) / det;
    };

    std::vector<double> y(n);
    for (std::size_t i = 0; i < n; ++i) y[i] = coherent_t - tstar[i];

    double a = 0, b = 0;
    solve(t1, y, a, b);
    double ss = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double pred = coherent_t - a / t1[i] -
                            (two_term ? b / (t1[i] * t1[i]) : 0.0);
        const double r = tstar[i] - pred;
        ss += r * r;
    }
    out.a = a;
    out.b = b;
    out.rmse = std::sqrt(ss / static_cast<double>(n));

    // leave-one-out
    double loo = 0.0;
    for (std::size_t k = 0; k < n; ++k) {
        std::vector<double> x, yy;
        for (std::size_t i = 0; i < n; ++i)
            if (i != k) {
                x.push_back(t1[i]);
                yy.push_back(y[i]);
            }
        double la = 0, lb = 0;
        solve(x, yy, la, lb);
        const double pred = coherent_t - la / t1[k] -
                            (two_term ? lb / (t1[k] * t1[k]) : 0.0);
        const double r = tstar[k] - pred;
        loo += r * r;
    }
    out.loo_rmse = std::sqrt(loo / static_cast<double>(n));
    out.valid = true;
    return out;
}

// All local minima of E(T), not just the lowest point.
//
// The J/alpha map showed T* jumping between about 75 and 83 ns for neighbouring
// anharmonicities, which is not a smooth trend. It is two competing minima: at
// alpha = -0.36 there is a shallow one near 75 ns (E = 1.547e-02) and a deeper
// one near 82 ns (E = 1.172e-02), and which wins depends on alpha. A single
// window reports whichever is lower and hides the switch.
struct LocalMinimum {
    double t = 0.0;
    double error = 0.0;
    double curvature = 0.0;
};

inline std::vector<LocalMinimum> drive_iswap_minima(double j, double t1,
                                                    double t2, double alpha,
                                                    int substeps = 100,
                                                    int n_states = 32,
                                                    double lo = -20.0,
                                                    double hi = 5.0,
                                                    double step = 0.5) {
    const double Tsw = drive_iswap_time(j);
    auto obj = [&](double T) {
        DriveConfig c;
        c.T = T;
        c.omega = 0.0;
        c.coupling = j;
        c.substeps = substeps;
        c.T1 = t1;
        c.T2 = t2;
        c.alpha = alpha;
        const Mat R = drive_zz_correction(drive_iswap_11_phase(j, T));
        const Mat Rd = drive_dag(R);
        auto ch = [c, R, Rd](const Mat& rho) {
            return R * drive_lindblad(c, rho) * Rd;
        };
        return measure_gate_for(ch, drive_iswap_target(), 3, 2, n_states)
            .ensemble_operational_infidelity;
    };

    const int n = static_cast<int>((hi - lo) / step);
    std::vector<double> Ts, Es;
    for (int i = 0; i <= n; ++i) {
        const double T = Tsw + lo + i * step;
        if (T <= 0.0) continue;
        Ts.push_back(T);
        Es.push_back(obj(T));
    }
    std::vector<LocalMinimum> out;
    for (std::size_t k = 1; k + 1 < Es.size(); ++k) {
        if (!(Es[k] < Es[k - 1] && Es[k] < Es[k + 1])) continue;
        LocalMinimum m;
        m.t = Ts[k];
        m.error = Es[k];
        m.curvature = (Es[k - 1] - 2.0 * Es[k] + Es[k + 1]) / (step * step);
        out.push_back(m);
    }
    // deepest first
    std::sort(out.begin(), out.end(),
              [](const LocalMinimum& a, const LocalMinimum& b) {
                  return a.error < b.error;
              });
    return out;
}

// A local minimum labelled by which side of the ideal swap it sits on.
//
// Two branches compete: gating slightly before the swap, and gating slightly
// after.  Labelling by side turns a jagged table of 90 optima into two branches
// with a crossover, which is the more useful object - the jaggedness is the
// switch between them, not noise.
enum class Branch { Short, Long };

struct BranchPoint {
    double t = 0.0;
    double error = 0.0;
    double curvature = 0.0;
    Branch branch = Branch::Short;
};

inline std::vector<BranchPoint> drive_iswap_branches(double j, double t1,
                                                     double t2, double alpha,
                                                     int substeps = 100,
                                                     int n_states = 32,
                                                     double lo = -20.0,
                                                     double hi = 5.0) {
    const double swap = drive_iswap_time(j);
    std::vector<BranchPoint> out;
    for (const auto& m : drive_iswap_minima(j, t1, t2, alpha, substeps,
                                            n_states, lo, hi)) {
        BranchPoint b;
        b.t = m.t;
        b.error = m.error;
        b.curvature = m.curvature;
        b.branch = (m.t < swap) ? Branch::Short : Branch::Long;
        out.push_back(b);
    }
    return out;
}

// The ZZ correction as a real pulse segment rather than a post-hoc rotation.
//
// RZ(phi) on both qubits is a frequency offset applied to both: H includes
// -detuning (n0 + n1), so over a time tau the phase on |01> and |10> is
// detuning*tau and on |11> it is 2*detuning*tau.  With detuning*tau = -phase/2
// the |11> phase cancels exactly.
//
// It cannot be folded INTO the exchange: doing that detunes the swap itself and
// the conditional fidelity falls from 0.9935 to 0.9469.  It has to be a
// separate segment with the coupling off, which is what a flux-tunable coupler
// allows.
//
// The cost is real: tau of extra gate time, which the post-hoc rotation does not
// pay.  Under decoherence that shows up as extra error.
// Returns a CHANNEL, always.  An earlier version returned a unitary in the
// coherent case and a density matrix when decoherence was on, which silently
// turned "conjugate by the result" into nonsense - an 18x error that looked
// like a physics result.  One return type, no overloading of meaning.
inline ChannelFn drive_iswap_z_channel(double j, double T, double tau,
                                       double t1 = 0.0, double t2 = 0.0,
                                       int substeps = 600) {
    DriveConfig c;
    c.T = T;
    c.omega = 0.0;
    c.coupling = j;
    c.substeps = substeps;
    c.T1 = t1;
    c.T2 = t2;

    DriveConfig z;
    z.T = tau;
    z.omega = 0.0;
    z.coupling = 0.0;
    z.substeps = 200;
    z.detuning = (-0.5 * drive_iswap_11_phase(j, T)) / tau;
    z.T1 = t1;
    z.T2 = t2;

    const bool lossy = t1 > 0.0;
    const Mat U = lossy ? Mat(9, 9) : drive_shaped_propagator(c);
    const Mat Uz = lossy ? Mat(9, 9) : drive_shaped_propagator(z);
    return [c, z, lossy, U, Uz](const Mat& rho) {
        const Mat mid = lossy ? drive_lindblad(c, rho) : U * rho * drive_dag(U);
        return lossy ? drive_lindblad(z, mid) : Uz * mid * drive_dag(Uz);
    };
}

// ---------------------------------------------------------------------------
// Local equivalence: what can and cannot be compiled from the exchange gate
// ---------------------------------------------------------------------------

// The 4x4 computational block of a 9x9 two-qutrit unitary.
inline Mat drive_block4(const Mat& U) {
    const int idx[4] = {0, 1, 3, 4};
    Mat b(4, 4);
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            b(static_cast<std::size_t>(i), static_cast<std::size_t>(j)) =
                U(static_cast<std::size_t>(idx[i]),
                  static_cast<std::size_t>(idx[j]));
    return b;
}

// Makhlin invariants of a two-qubit unitary.  They are unchanged by any local
// operation (A (x) B), so two gates with different invariants are in different
// local-equivalence classes and NO sequence of local gates can turn one into
// the other.
struct MakhlinInvariants {
    cx g1{0.0, 0.0};
    cx g2{0.0, 0.0};
    bool valid = false;
};

inline MakhlinInvariants drive_makhlin(const Mat& u4) {
    MakhlinInvariants out;
    if (u4.r != 4 || u4.c != 4) return out;
    const double s = 1.0 / std::sqrt(2.0);
    Mat M(4, 4);
    M(0, 0) = cx{s, 0};
    M(0, 3) = cx{0, s};
    M(1, 1) = cx{0, s};
    M(1, 2) = cx{s, 0};
    M(2, 1) = cx{0, s};
    M(2, 2) = cx{-s, 0};
    M(3, 0) = cx{s, 0};
    M(3, 3) = cx{0, -s};
    const Mat Md = drive_dag(M);
    const Mat m = Md * u4 * M;
    cx t{0.0, 0.0};
    cx t2{0.0, 0.0};
    for (std::size_t i = 0; i < 4; ++i) {
        t += m(i, i);
        const Mat m2 = m * m;
        t2 += m2(i, i);
    }
    out.g1 = t * t * cx{1.0 / 16.0, 0.0};
    out.g2 = (t2 - t * t) * cx{0.25, 0.0};
    out.valid = true;
    return out;
}

// The native exchange gate's invariants, at a coupling and time.
inline MakhlinInvariants drive_exchange_makhlin(double j, double T,
                                                bool corrected = true) {
    DriveConfig c;
    c.T = T;
    c.omega = 0.0;
    c.coupling = j;
    c.substeps = 600;
    Mat U = drive_shaped_propagator(c);
    if (corrected) U = drive_zz_correction(drive_iswap_11_phase(j, T)) * U;
    return drive_makhlin(drive_block4(U));
}

// Cross-resonance gate as a 9x9 unitary, so it can be compared with the
// exchange gate on the same footing.
//
// The drive sits on qubit 0 and `delta` detunes qubit 0 relative to qubit 1 -
// that detuning is what makes it a CROSS-resonance rather than a direct drive.
// With delta = 0 the drive is resonant with both qubits and there is no
// conditional effect at all: a scan at delta = 0 found G1 = 0.005, essentially
// a product gate, which is a parameter mistake and not a property of the gate.
// The one cross-resonance Hamiltonian, shared by the unitary and the Lindblad
// paths.  An earlier version built them separately and they disagreed, which
// made the decohered result meaningless.
inline Mat cr_hamiltonian(double Omega, double delta, double J,
                          double alpha = kAnharmonicity, double zeta = 1.0) {
    const Mat i3 = qutrit_identity();
    const Mat a = qutrit_annihilation();
    const Mat ad = qutrit_dag(a);
    const Mat n3 = ad * a;
    Mat H = cz_hamiltonian(1.0, alpha, alpha, zeta);
    H = H + kron(n3, i3) * cx{delta, 0.0};
    H = H + (kron(ad, a) + kron(a, ad)) * cx{J, 0.0};
    H = H + kron(a + ad, i3) * cx{0.5 * Omega, 0.0};
    return H;
}

inline Mat cr_propagator(double T, double Omega, double delta, double J,
                         double alpha = kAnharmonicity, double zeta = 1.0) {
    return expm(cr_hamiltonian(Omega, delta, J, alpha, zeta) * cx{0.0, -T});
}

inline MakhlinInvariants cr_makhlin(double T, double Omega, double delta,
                                    double J, double alpha = kAnharmonicity) {
    return drive_makhlin(drive_block4(cr_propagator(T, Omega, delta, J, alpha)));
}

// How far a gate's computational block is from unitary.  Invariants computed
// from a non-unitary block are meaningless, so this is checked first: the CR
// block is clean at 1e-4 while the exchange gate's is 2.7e-2.
inline double drive_block_nonunitarity(const Mat& U) {
    const Mat b = drive_block4(U);
    double worst = 0.0;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            cx s{0.0, 0.0};
            for (int k = 0; k < 4; ++k)
                s += b(static_cast<std::size_t>(i), static_cast<std::size_t>(k)) *
                     std::conj(b(static_cast<std::size_t>(j),
                                 static_cast<std::size_t>(k)));
            const cx target{i == j ? 1.0 : 0.0, 0.0};
            worst = std::max(worst, std::abs(s - target));
        }
    return worst;
}

// Lindblad evolution under the cross-resonance Hamiltonian.
//
// drive_lindblad cannot be used for this: it builds its Hamiltonian from the
// drive envelope, so with omega = 0 it has no CR term at all and evolves a
// different system.  Using it here gave a conditional fidelity of 0.55 at
// T1 = 5000 ns, which looked like catastrophic decoherence and was a missing
// Hamiltonian term.
inline Mat cr_lindblad(double T, double Omega, double delta, double J,
                       double alpha, double t1, double t2, const Mat& rho0,
                       int substeps = 600) {
    const Mat H = cr_hamiltonian(Omega, delta, J, alpha);
    const int n = substeps < 1 ? 1 : substeps;
    const double dt = T / static_cast<double>(n);
    const std::vector<Mat> L = drive_collapse_operators([&] {
        DriveConfig c;
        c.T1 = t1;
        c.T2 = t2;
        return c;
    }());
    Mat rho = rho0;
    for (int k = 0; k < n; ++k) rho = drive_lindblad_step(rho, H, L, dt);
    return rho;
}

// ---------------------------------------------------------------------------
// Compiling a CX from the cross-resonance gate
// ---------------------------------------------------------------------------

// A single-qubit SU(2) in the 0-1 block, level 2 untouched, from ZYZ angles.
inline Mat su2_zyz(double a, double b, double c) {
    Mat m(3, 3);
    m(0, 0) = std::polar(1.0, -(a + c) / 2.0) * std::cos(b / 2.0);
    m(0, 1) = std::polar(1.0, -(a - c) / 2.0) * (-std::sin(b / 2.0));
    m(1, 0) = std::polar(1.0, (a - c) / 2.0) * std::sin(b / 2.0);
    m(1, 1) = std::polar(1.0, (a + c) / 2.0) * std::cos(b / 2.0);
    m(2, 2) = cx{1.0, 0.0};
    return m;
}

// Process fidelity on the four-state computational subspace.
inline double process_fidelity_subspace(const Mat& U, const Mat& target) {
    const int idx[4] = {0, 1, 3, 4};
    cx tr{0.0, 0.0};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            const std::size_t a = static_cast<std::size_t>(idx[i]);
            const std::size_t b = static_cast<std::size_t>(idx[j]);
            tr += std::conj(target(a, b)) * U(a, b);
        }
    return std::norm(tr) / 16.0;
}

struct CxCompilation {
    Mat unitary;             // the compiled sequence
    Mat before;              // local frame applied before the entangling segment
    Mat after;               // local frame applied after it
    // The 12 angles, so a physical implementation can build pulses from them
    // instead of reverse-engineering the matrices.
    double angles[12] = {0};
    double fidelity = 0.0;   // process fidelity to CX after local rotations
    double raw_fidelity = 0.0;  // before local rotations, for comparison
    bool valid = false;
};

// Compile a CX from a cross-resonance evolution by allowing local single-qubit
// rotations before and after.
//
// The raw gate is nowhere near a CX in the computational basis - process
// fidelity 0.22 - but the local-equivalence class is right, so the local
// rotations recover most of it: 0.97 at the operating point used here.  This is
// the step that turns "in the right class" into an actual gate.
inline CxCompilation cx_from_cr(double T, double Omega, double delta, double J,
                                double alpha, int passes = 60,
                                double step0 = 0.4) {
    CxCompilation out;
    const Mat G = cr_propagator(T, Omega, delta, J, alpha);
    const Mat tgt = ideal_cx_qutrit(3);
    out.raw_fidelity = process_fidelity_subspace(G, tgt);

    std::vector<double> p(12, 0.0);
    auto build = [&](const std::vector<double>& x) {
        const Mat before = kron(su2_zyz(x[0], x[1], x[2]), su2_zyz(x[3], x[4], x[5]));
        const Mat after = kron(su2_zyz(x[6], x[7], x[8]), su2_zyz(x[9], x[10], x[11]));
        return after * G * before;
    };
    double best = process_fidelity_subspace(build(p), tgt);
    double step = step0;
    for (int pass = 0; pass < passes; ++pass) {
        bool improved = false;
        for (int k = 0; k < 12; ++k)
            for (double d : {step, -step}) {
                std::vector<double> q = p;
                q[static_cast<std::size_t>(k)] += d;
                const double f = process_fidelity_subspace(build(q), tgt);
                if (f > best) {
                    best = f;
                    p = q;
                    improved = true;
                }
            }
        if (!improved) step *= 0.6;
    }
    for (int i = 0; i < 12; ++i) out.angles[i] = p[static_cast<std::size_t>(i)];
    out.before = kron(su2_zyz(p[0], p[1], p[2]), su2_zyz(p[3], p[4], p[5]));
    out.after = kron(su2_zyz(p[6], p[7], p[8]), su2_zyz(p[9], p[10], p[11]));
    out.unitary = out.after * G * out.before;
    out.fidelity = best;
    out.valid = true;
    return out;
}

// The compiled CX with decoherence on the entangling segment and idle
// decoherence over the local-rotation budget.
inline ChannelFn cx_decohered_channel(const CxCompilation& cx, double T,
                                      double Omega, double delta, double J,
                                      double alpha, double t1, double t2,
                                      double tau_local) {
    const Mat Bd = drive_dag(cx.before);
    const Mat Ad = drive_dag(cx.after);
    const double idle = 4.0 * tau_local;
    return [cx, Bd, Ad, T, Omega, delta, J, alpha, t1, t2, idle](const Mat& rho) {
        const Mat r1 = cx.before * rho * Bd;
        const Mat r2 = cr_lindblad(T, Omega, delta, J, alpha, t1, t2, r1);
        const Mat r3 = cx.after * r2 * Ad;
        if (idle <= 0.0) return r3;
        DriveConfig id;
        id.T = idle;
        id.omega = 0.0;
        id.coupling = 0.0;
        id.substeps = 200;
        id.T1 = t1;
        id.T2 = t2;
        return drive_lindblad(id, r3);
    };
}


// The compiled CX's error under a control error, holding the nominal local
// rotations fixed - which is what a laboratory would see after one calibration.
//
// This is the test that decides whether a point is usable.  Searching on
// operational infidelity alone finds Omega = 0.36, T = 105 ns at 1.99e-02,
// better than the 3.16e-02 at Omega = 0.31, T = 54 ns.  But the sharper point
// is 3x more sensitive to timing and 18% worse under decoherence, because it is
// twice as long.  The broader optimum is the better gate.
inline double cx_control_error(const CxCompilation& cx, double T, double Omega,
                               double delta, double J, double alpha,
                               double dOmega, double dT,
                               int n_states = 128) {
    const Mat G = cr_propagator(T * (1.0 + dT), Omega * (1.0 + dOmega), delta, J, alpha);
    const Mat U = cx.after * G * cx.before;
    return measure_gate_for(unitary_channel(U), ideal_cx_qutrit(3), 3, 2, n_states)
        .ensemble_operational_infidelity;
}

// A physical single-qubit rotation pulse, with the anharmonicity present.
//
// The compiled local frames are ideal SU(2) operations. Implementing one
// physically costs a real pulse: at the drive strength this gate uses
// (Omega = 0.31 rad/ns), a pi rotation flips 98.4% of the population and leaks
// 1.0% into |2>. Two of the four compiled angles are near pi, so the pulses
// roughly double the gate's own 1.9% leakage.
//
// Duration is theta/Omega, so a pi pulse at this amplitude is 10 ns - the
// 20 ns per-pair budget used in the decoherence study was optimistic for the
// large angles and pessimistic for the small ones.
inline Mat su_pulse(double theta, double Omega, int qubit, double alpha,
                    int substeps = 400) {
    // SIGNED duration: a negative angle is the inverse rotation, which is the
    // same Hamiltonian run backwards.  Taking the absolute value made every
    // negative angle rotate the wrong way, and two of the four compiled angles
    // are negative.
    const double T = theta / Omega;
    if (std::abs(T) < 1e-12) return Mat::eye(9);
    const Mat i3 = qutrit_identity();
    const Mat a = qutrit_annihilation();
    const Mat ad = qutrit_dag(a);
    const Mat drive = (qubit == 0) ? kron(a + ad, i3) : kron(i3, a + ad);
    const Mat H = drive_h0(alpha) + drive * cx{0.5 * Omega, 0.0};
    const int n = substeps < 1 ? 1 : substeps;
    const double dt = T / static_cast<double>(n);
    Mat acc = Mat::eye(9);
    for (int k = 0; k < n; ++k) {
        const Mat k1 = (H * acc) * cx{0.0, -1.0};
        const Mat k2 = (H * (acc + k1 * cx{0.5 * dt, 0.0})) * cx{0.0, -1.0};
        const Mat k3 = (H * (acc + k2 * cx{0.5 * dt, 0.0})) * cx{0.0, -1.0};
        const Mat k4 = (H * (acc + k3 * cx{dt, 0.0})) * cx{0.0, -1.0};
        acc = acc + (k1 + k2 * cx{2.0, 0.0} + k3 * cx{2.0, 0.0} + k4) *
                        cx{dt / 6.0, 0.0};
    }
    return acc;
}

// A virtual Z on one qubit: a frame redefinition, free of time and decoherence.
inline Mat virtual_rz(double phi, int qubit) {
    Mat z(3, 3);
    z(0, 0) = std::polar(1.0, -phi / 2.0);
    z(1, 1) = std::polar(1.0, phi / 2.0);
    z(2, 2) = cx{1.0, 0.0};
    const Mat i3 = qutrit_identity();
    return (qubit == 0) ? kron(z, i3) : kron(i3, z);
}

// An ideal Rx in the 0-1 block of one qutrit, for comparison with su_pulse.
inline Mat rx_ideal(double theta) {
    Mat m(3, 3);
    const cx cc{std::cos(theta / 2.0), 0.0};
    const cx ss{0.0, -std::sin(theta / 2.0)};
    m(0, 0) = cc;
    m(1, 1) = cc;
    m(0, 1) = ss;
    m(1, 0) = ss;
    m(2, 2) = cx{1.0, 0.0};
    return m;
}

// The compiled CX with its local frames built from real single-qubit pulses.
//
// Each frame is ZYZ; as ZXZ it is Rz(a+pi/2) Rx(b) Rz(c-pi/2), so only the
// middle rotation costs a pulse.  The Z rotations are virtual and free.
//
// Measured against the ideal-rotation version: operational infidelity rises
// from 3.162e-02 to 8.223e-02 and leakage from 1.88e-02 to 6.70e-02.  The
// pulses roughly double the gate error, and leakage is where it goes.
//
// su_pulse already returns a full 9x9 operator - do NOT wrap it in kron, which
// was the shape bug that produced 27x27 matrices and a nonsense result.
inline Mat cx_pulse_frames(const CxCompilation& cx, double T, double Omega,
                           double delta, double J, double alpha,
                           double pulse_omega, int substeps = 400) {
    const double h = std::acos(-1.0) / 2.0;
    const double* q = cx.angles;
    const Mat i3 = qutrit_identity();

    auto ideal_frame = [&](int o) {
        return virtual_rz(q[o + 0] + h, 0) * virtual_rz(q[o + 3] + h, 1) *
               kron(rx_ideal(q[o + 1]), i3) * kron(i3, rx_ideal(q[o + 4])) *
               virtual_rz(q[o + 2] - h, 0) * virtual_rz(q[o + 5] - h, 1);
    };
    auto pulse_frame = [&](int o) {
        return virtual_rz(q[o + 0] + h, 0) * virtual_rz(q[o + 3] + h, 1) *
               su_pulse(q[o + 4], pulse_omega, 1, alpha, substeps) *
               su_pulse(q[o + 1], pulse_omega, 0, alpha, substeps) *
               virtual_rz(q[o + 2] - h, 0) * virtual_rz(q[o + 5] - h, 1);
    };
    (void)ideal_frame;
    return pulse_frame(6) * cr_propagator(T, Omega, delta, J, alpha) * pulse_frame(0);
}

// Total duration of the four local pulses at a given drive strength.
inline double cx_pulse_duration(const CxCompilation& cx, double pulse_omega) {
    double total = 0.0;
    for (int i : {1, 4, 7, 10}) total += std::abs(cx.angles[i]) / pulse_omega;
    return total;
}

// su_pulse with decoherence: the same Hamiltonian, evolved as a density matrix
// with the collapse operators active for the pulse's own duration.
inline Mat su_pulse_lindblad(double theta, double Omega, int qubit, double alpha,
                             double t1, double t2, const Mat& rho0,
                             int substeps = 400) {
    const double T = theta / Omega;
    if (std::abs(T) < 1e-12) return rho0;
    const Mat i3 = qutrit_identity();
    const Mat a = qutrit_annihilation();
    const Mat ad = qutrit_dag(a);
    const Mat drive = (qubit == 0) ? kron(a + ad, i3) : kron(i3, a + ad);
    const Mat H = drive_h0(alpha) + drive * cx{0.5 * Omega, 0.0};

    const int n = substeps < 1 ? 1 : substeps;
    const double dt = T / static_cast<double>(n);
    DriveConfig c;
    c.T1 = t1;
    c.T2 = t2;
    const std::vector<Mat> L = drive_collapse_operators(c);
    Mat rho = rho0;
    for (int k = 0; k < n; ++k) rho = drive_lindblad_step(rho, H, L, dt);
    return rho;
}

// The complete noisy CX: local frames as real pulses with decoherence, and the
// entangling segment under the same Lindblad model.  This is the end of the
// idealisation chain - no free rotations, no uncharged time.
inline ChannelFn cx_full_channel(const CxCompilation& cx, double T, double Omega,
                                 double delta, double J, double alpha,
                                 double t1, double t2, double pulse_omega,
                                 int substeps = 400) {
    const double h = std::acos(-1.0) / 2.0;
    const double* q = cx.angles;
    const Mat pre_z = virtual_rz(q[0] + h, 0) * virtual_rz(q[3] + h, 1);
    const Mat pre_z2 = virtual_rz(q[2] - h, 0) * virtual_rz(q[5] - h, 1);
    const Mat post_z = virtual_rz(q[6] + h, 0) * virtual_rz(q[9] + h, 1);
    const Mat post_z2 = virtual_rz(q[8] - h, 0) * virtual_rz(q[11] - h, 1);
    const Mat pre_zd = drive_dag(pre_z), pre_z2d = drive_dag(pre_z2);
    const Mat post_zd = drive_dag(post_z), post_z2d = drive_dag(post_z2);

    return [=](const Mat& rho) {
        Mat r = pre_z2 * rho * pre_z2d;
        // qubit 0 first, so the operator product is pulse1 . pulse0, matching
        // cx_pulse_frames.  They do not commute: su_pulse carries H0 for BOTH
        // qubits, so each one phases the other.
        r = su_pulse_lindblad(q[1], pulse_omega, 0, alpha, t1, t2, r, substeps);
        r = su_pulse_lindblad(q[4], pulse_omega, 1, alpha, t1, t2, r, substeps);
        r = pre_z * r * pre_zd;
        r = cr_lindblad(T, Omega, delta, J, alpha, t1, t2, r, 600);
        r = post_z2 * r * post_z2d;
        r = su_pulse_lindblad(q[7], pulse_omega, 0, alpha, t1, t2, r, substeps);
        r = su_pulse_lindblad(q[10], pulse_omega, 1, alpha, t1, t2, r, substeps);
        return post_z * r * post_zd;
    };
}

// The operating point, re-searched once the local frames became real pulses.
//
// The original point (Omega 0.31, T 54 ns) was chosen while the rotations were
// ideal.  With real pulses costing 6.7% leakage - more than the entangling
// segment's 1.9% - the optimum moved a long way: a stronger drive over a
// shorter window.
struct CxOperatingPoint {
    double T_ns = 0.0;
    double omega = 0.0;      // CR drive, rad/ns
    double delta = 0.0;      // differential detuning, rad/ns
    double pulse_omega = 0.0;
    const char* name = "";
};

inline constexpr CxOperatingPoint kCxNominal{54.0, 0.31, 0.5, 0.31,
                                             "nominal (ideal rotations)"};
// Pulse amplitude searched as a third dimension.  The surface is rough - on a
// 0.005 grid the error runs 5.4e-02 at 0.160, 1.7e-02 at 0.185, 7.0e-02 at
// 0.220 - but locally it is not razor-sharp: +/-2% moves the error by only
// about 20%.  The roughness is real physics (the pulse's spectral width against
// the anharmonicity), not integration error: 300, 1200 and 4800 substeps agree
// to six digits.
// Joint local refinement of all three dimensions.  A coarse 3-D grid (4 ns in
// T, 0.05 in Omega) found only 3.66e-02 - worse than the fine sequential point
// - because the surface is rough enough that resolution matters more than
// dimensionality.  Fine local refinement around the known good point gives:
//   Omega 0.50, T 30 ns, pulse amplitude 0.185
//   coherent 1.418e-02, at T1 = 2000 ns 3.049e-02
inline constexpr CxOperatingPoint kCxResearched{30.0, 0.50, 0.5, 0.185,
                                               "re-searched (joint refinement)"};

// Calibrate an operating point for a given device.
//
// A single fixed point does not transfer across devices: across alpha 200-350
// MHz and J 5-20 MHz the worst case is 53% error.  But real hardware is
// calibrated per device, and doing that changes the picture completely:
//
//   fixed point across 20 devices       mean 1.92e-01   worst 5.33e-01
//   per-device, coarse search           mean 5.48e-02   worst 1.40e-01
//   per-device, fine search (worst dev) mean -           worst 6.34e-02
//
// So the gate is a viable device design provided the frequency and duration are
// derived from the measured parameters rather than assumed.
inline CxOperatingPoint cx_calibrate(double J, double alpha, double delta = 0.5,
                                     int steps = 6, int n_states = 64) {
    CxOperatingPoint best;
    best.T_ns = 0.0;
    const Mat tgt = ideal_cx_qutrit(3);
    double best_err = 1e300;
    auto evaluate = [&](double Om, double T, double pw) {
        const CxCompilation cx = cx_from_cr(T, Om, delta, J, alpha, 30, 0.3);
        return measure_gate_for(
                   unitary_channel(cx_pulse_frames(cx, T, Om, delta, J, alpha, pw, 200)),
                   tgt, 3, 2, n_states)
            .ensemble_operational_infidelity;
    };
    const double T0 = 2.4 * std::acos(-1.0) / (2.0 * J);
    for (int i = 0; i < steps; ++i) {
        const double Om = 0.30 + i * (0.36 / static_cast<double>(steps - 1));
        for (int j = 0; j < steps; ++j) {
            const double T = T0 * (0.7 + j * (0.6 / static_cast<double>(steps - 1)));
            for (int k = 0; k < steps; ++k) {
                const double pw = 0.13 + k * (0.10 / static_cast<double>(steps - 1));
                const double e = evaluate(Om, T, pw);
                if (e < best_err) {
                    best_err = e;
                    best.T_ns = T;
                    best.omega = Om;
                    best.delta = delta;
                    best.pulse_omega = pw;
                    best.name = "calibrated";
                }
            }
        }
    }
    // A coarse grid misses a rough surface - the same lesson as the joint
    // search.  Refine locally, three shrinking passes around the best point.
    double span_T = 0.15 * best.T_ns, span_Om = 0.06, span_pw = 0.02;
    for (int pass = 0; pass < 3; ++pass) {
        const double cT = best.T_ns, cOm = best.omega, cpw = best.pulse_omega;
        for (int i = -2; i <= 2; ++i)
            for (int j = -2; j <= 2; ++j)
                for (int k = -2; k <= 2; ++k) {
                    const double T = cT + i * span_T / 2.0;
                    const double Om = cOm + j * span_Om / 2.0;
                    const double pw = cpw + k * span_pw / 2.0;
                    if (T <= 0.0 || Om <= 0.0 || pw <= 0.0) continue;
                    const double e = evaluate(Om, T, pw);
                    if (e < best_err) {
                        best_err = e;
                        best.T_ns = T;
                        best.omega = Om;
                        best.pulse_omega = pw;
                    }
                }
        span_T *= 0.5;
        span_Om *= 0.5;
        span_pw *= 0.5;
    }
    return best;
}

// Estimate the exchange coupling from simulated swap oscillations.
//
// Starting in |01>, the population in |10> follows sin^2(J T), so the first
// half-transfer - P(|10>) = 0.5 - sits at J T = pi/4.  Bisecting that crossing
// recovers J to machine precision across a 4x range of coupling.
//
// This closes the loop that cx_calibrate assumed: that J is known.  It is not
// known on a real device, it is measured, and this is the measurement.
//
// Index note: the swap is |01> -> |10>, which is U(3,1), not U(3,0).  |00>
// never moves under an excitation-conserving exchange, so U(3,0) is identically
// zero and a bisection built on it silently returns nonsense.
struct CouplingEstimate {
    double J = 0.0;
    double half_transfer_ns = 0.0;
    bool valid = false;
};

inline CouplingEstimate estimate_coupling(double true_J, int substeps = 300,
                                          int iterations = 50) {
    CouplingEstimate out;
    if (!(true_J > 0.0)) return out;
    auto p10 = [&](double T) {
        DriveConfig c;
        c.T = T;
        c.omega = 0.0;
        c.coupling = true_J;
        c.substeps = substeps;
        return std::norm(drive_shaped_propagator(c)(std::size_t{3}, std::size_t{1}));
    };
    double lo = 0.0;
    double hi = std::acos(-1.0) / (2.0 * true_J);
    if (!(p10(hi) > 0.5)) return out;
    for (int i = 0; i < iterations; ++i) {
        const double mid = 0.5 * (lo + hi);
        if (p10(mid) < 0.5)
            lo = mid;
        else
            hi = mid;
    }
    out.half_transfer_ns = 0.5 * (lo + hi);
    out.J = (std::acos(-1.0) / 4.0) / out.half_transfer_ns;
    out.valid = true;
    return out;
}

// Estimate the anharmonicity from the |11> phase accumulated during a swap.
//
// The exchange leaves |11> alone in first order but phases it through virtual
// transitions to |02> and |20>: phase = 4 J^2 T / alpha.  Inverting that gives
// alpha from a measured phase and a measured J.
//
// Accuracy is 0.2% to 3.1% across J in 0.063-0.126 and alpha in -1.26 to -2.20
// (typically about 1.5%), because the relation is second-order perturbation
// theory.  That is much looser than estimate_coupling, which is exact by
// construction - and worth stating rather than rounding away.
struct AnharmonicityEstimate {
    double alpha = 0.0;
    double phase = 0.0;
    bool valid = false;
};

inline AnharmonicityEstimate estimate_anharmonicity(double J, double true_alpha,
                                                    int substeps = 600) {
    AnharmonicityEstimate out;
    if (!(J > 0.0) || true_alpha == 0.0) return out;
    const double T = std::acos(-1.0) / (2.0 * J);
    DriveConfig c;
    c.T = T;
    c.omega = 0.0;
    c.coupling = J;
    c.substeps = substeps;
    c.alpha = true_alpha;
    const Mat U = drive_shaped_propagator(c);
    const double phase = std::arg(U(std::size_t{4}, std::size_t{4}));
    if (phase == 0.0) return out;
    out.phase = phase;
    out.alpha = 4.0 * J * J * T / phase;
    out.valid = true;
    return out;
}

// The alpha estimator with a noisy phase measurement.
//
// The estimator is alpha = 4 J^2 T / phase, so first-order propagation gives
//
//   sigma_alpha / |alpha| = sqrt( 4 (sigma_J/J)^2 + (sigma_phase/phase)^2 )
//
// Verified by Monte Carlo: across sigma_phase from 0.001 to 0.05 rad the
// measured spread is within 4% of that prediction for small noise and 16% below
// it at sigma_phase = 0.05, where the first-order expansion stops being enough.
//
// The dangerous part is not the noise but the bias.  A systematic phase offset
// of 0.02 rad shifts alpha by 5.9% - the same size as the estimator's own model
// error - and does it without looking noisy.
inline AnharmonicityEstimate estimate_anharmonicity_noisy(double J,
                                                          double true_alpha,
                                                          double sigma_phase,
                                                          std::uint64_t seed = 1) {
    AnharmonicityEstimate out = estimate_anharmonicity(J, true_alpha);
    if (!out.valid) return out;
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> n(0.0, sigma_phase);
    const double T = std::acos(-1.0) / (2.0 * J);
    out.phase += n(rng);
    out.alpha = 4.0 * J * J * T / out.phase;
    return out;
}

// First-order relative uncertainty on alpha from the two measurements.
//
// The factor on sigma_J is 1, not 2, and that is not obvious.  alpha goes as
// J^2, so one might write 2 sigma_J/J - but the estimator also sets
// T = pi/(2J), and the two cancel: alpha = 4 J^2 T / phase = 2 pi J / phase,
// which is linear in J.  Injecting a deliberate J error gives a relative alpha
// shift exactly equal to the relative J error (measured ratio 1.00 at five
// values of the error).
inline double alpha_uncertainty(double rel_sigma_J, double sigma_phase,
                                double phase) {
    if (phase == 0.0) return std::nan("");
    const double a = rel_sigma_J;
    const double b = sigma_phase / phase;
    return std::sqrt(a * a + b * b);
}

// The exact |11> amplitude under the exchange, in the {|11>, |20>, |02>} block.
//
// H = [[0, sqrt2 J, sqrt2 J], [sqrt2 J, alpha, 0], [sqrt2 J, 0, alpha]], whose
// symmetric 2x2 block [[0, 2J], [2J, alpha]] has splitting
// Omega = sqrt(alpha^2 + 16 J^2).  So
//
//   A(T) = exp(-i alpha T/2) [ cos(Omega T/2) + i (alpha/Omega) sin(Omega T/2) ]
//
// This is exact (verified to 1e-9 against the 9-level propagator), unlike the
// perturbative phase = 4 J^2 T / alpha, whose correction oscillates by about 10%.
inline cx exchange_11_amplitude_exact(double J, double alpha, double T) {
    const double Om = std::sqrt(alpha * alpha + 16.0 * J * J);
    return std::exp(cx{0.0, -alpha * T / 2.0}) *
           (cx{std::cos(Om * T / 2.0), 0.0} +
            cx{0.0, alpha / Om} * std::sin(Om * T / 2.0));
}

// Anharmonicity from the exact amplitude, not from the perturbative phase.
//
// Matching the complex amplitude rather than the wrapped argument is what makes
// the inversion work: the |11> amplitude crosses zero, so arg() jumps by pi at
// some durations and a phase-matching inversion picks the wrong branch (measured
// errors of 10-18% even though the model itself is exact).  Matching the complex
// amplitude removes the branch ambiguity entirely.
//
// Recovered to machine precision across alpha from -1.0 to -2.5 at J = 0.1257,
// against 0.5-14% for the perturbative estimator.
struct ExactAnharmonicityEstimate {
    double alpha = 0.0;
    double residual = 0.0;
    bool valid = false;
};

inline ExactAnharmonicityEstimate estimate_anharmonicity_exact(
    double J, double true_alpha, int substeps = 800, double lo = -0.5,
    double hi = -6.0, int steps = 11000) {
    ExactAnharmonicityEstimate out;
    if (!(J > 0.0)) return out;
    const double T = std::acos(-1.0) / (2.0 * J);
    DriveConfig c;
    c.T = T;
    c.omega = 0.0;
    c.coupling = J;
    c.substeps = substeps;
    c.alpha = true_alpha;
    const cx measured = drive_shaped_propagator(c)(std::size_t{4}, std::size_t{4});

    double best = 0.0, best_res = 1e300;
    for (int i = 0; i <= steps; ++i) {
        const double a = lo + (hi - lo) * static_cast<double>(i) / steps;
        const double d = std::abs(exchange_11_amplitude_exact(J, a, T) - measured);
        if (d < best_res) {
            best_res = d;
            best = a;
        }
    }
        // The scan only resolves alpha to its grid step (5e-4 here, 2.4e-4 relative
    // at the reference).  Refine inside a bracket of one step around the best
    // point: the scan has already found the global minimum, so a narrow bracket
    // is safe - unlike the wide bracket that failed in the scratch program.
    {
        const double step = (hi - lo) / steps;
        double a_lo = best - step, a_hi = best + step;
        for (int it = 0; it < 60; ++it) {
            const double m1 = a_lo + (a_hi - a_lo) * 0.382;
            const double m2 = a_lo + (a_hi - a_lo) * 0.618;
            const double d1 = std::abs(exchange_11_amplitude_exact(J, m1, T) - measured);
            const double d2 = std::abs(exchange_11_amplitude_exact(J, m2, T) - measured);
            if (d1 < d2) a_hi = m2; else a_lo = m1;
        }
        best = 0.5 * (a_lo + a_hi);
        best_res = std::abs(exchange_11_amplitude_exact(J, best, T) - measured);
    }
out.alpha = best;
    out.residual = best_res;
    out.valid = best_res < 1e-3;
    return out;
}

// Relative uncertainty on alpha for the exact estimator, from complex-amplitude
// noise sigma_A (per component).
//
// The map is alpha -> A(alpha) in the complex plane, so linear propagation gives
//
//   sigma_alpha / |alpha| = sigma_A / ( |dA/dalpha| * |alpha| )
//
// Verified by Monte Carlo at N = 5000: predicted 2.076e-04 against a measured
// 2.043e-04 (ratio 0.984) for sigma_A = 1e-4.
//
// Note this is a different quantity from alpha_uncertainty(), which is for the
// perturbative estimator where the measured quantity is the phase.  The two
// are not interchangeable.
inline double exact_alpha_uncertainty(double J, double alpha, double sigma_A,
                                      double T = 0.0) {
    const double TT = (T > 0.0) ? T : std::acos(-1.0) / (2.0 * J);
    const double h = 1e-5;
    const cx d = (exchange_11_amplitude_exact(J, alpha + h, TT) -
                  exchange_11_amplitude_exact(J, alpha - h, TT)) /
                 cx{2.0 * h, 0.0};
    const double mag = std::abs(d);
    if (mag == 0.0) return std::nan("");
    return sigma_A / (mag * std::abs(alpha));
}

// The exact estimator with a noisy amplitude measurement.
//
// The inversion is a global scan followed by a local refinement, NOT a
// golden-section search in a bracket: |A(alpha)| is not unimodal, and a bracket
// search lands on a different local minimum for some devices (measured: alpha
// off by 2.7% on J = 0.0628, alpha = -1.88, which then costs the gate a factor
// of four).  The global scan is what makes the inversion reliable.
inline ExactAnharmonicityEstimate estimate_anharmonicity_exact_noisy(
    double J, double true_alpha, double sigma_A, std::uint64_t seed = 1,
    int substeps = 800, double lo = -0.5, double hi = -6.0, int steps = 11000) {
    ExactAnharmonicityEstimate out;
    if (!(J > 0.0)) return out;
    const double T = std::acos(-1.0) / (2.0 * J);
    DriveConfig c;
    c.T = T;
    c.omega = 0.0;
    c.coupling = J;
    c.substeps = substeps;
    c.alpha = true_alpha;
    cx measured = drive_shaped_propagator(c)(std::size_t{4}, std::size_t{4});
    if (sigma_A > 0.0) {
        std::mt19937_64 rng(seed);
        std::normal_distribution<double> n(0.0, sigma_A);
        measured += cx{n(rng), n(rng)};
    }
    double best = 0.0, best_res = 1e300;
    for (int i = 0; i <= steps; ++i) {
        const double a = lo + (hi - lo) * static_cast<double>(i) / steps;
        const double d = std::abs(exchange_11_amplitude_exact(J, a, T) - measured);
        if (d < best_res) {
            best_res = d;
            best = a;
        }
    }
    out.alpha = best;
    out.residual = best_res;
    // Validity must account for the noise: with sigma_A = 1e-3 the residual
    // after the best fit IS about 1e-3, so the noiseless threshold flagged half
    // the good estimates as failures.  The residual is compared with the noise
    // instead.
    out.valid = best_res < std::max(1e-3, 5.0 * sigma_A);
    return out;
}

// Shots needed to measure a complex |11> amplitude to sigma_A.
//
// Binomial model: N shots estimate the population p = |A|^2 with variance
// p(1-p)/N, and the phase with variance 1/N.  Both give amplitude noise:
//
//   sigma_|A| = sqrt(p(1-p)/N) / (2|A|),   sigma_phase_contribution = |A|/sqrt(N)
//
// so sigma_A^2 = [ (1-p)/4 + p ] / N and N = [ (1-p)/4 + p ] / sigma_A^2.
//
// Checked by Monte Carlo: the binomial spread matches the 1/sqrt(N) form to 1%
// at N = 1000, 10000 and 100000.
//
// The phase term dominates by about 12x at p = 0.973 - the shot count is set by
// the phase measurement, not the population.  And the 1/sqrt(N) law holds only
// for independent statistical noise: a systematic error does not shrink with N.
inline double shots_for_sigma_A(double sigma_A, double amplitude) {
    if (!(sigma_A > 0.0) || !(amplitude > 0.0)) return std::nan("");
    const double p = amplitude * amplitude;
    if (p > 1.0) return std::nan("");
    return ((1.0 - p) / 4.0 + p) / (sigma_A * sigma_A);
}

// The sigma_A expected at a given shot count, from the same model.
inline double sigma_A_for_shots(double shots, double amplitude) {
    if (!(shots > 0.0) || !(amplitude > 0.0)) return std::nan("");
    const double p = amplitude * amplitude;
    if (p > 1.0) return std::nan("");
    return std::sqrt(((1.0 - p) / 4.0 + p) / shots);
}

// Hybrid calibration: the model-based prediction, then a local measurement-based
// correction.
//
// The model-based pipeline has a good median and a bad tail (v4.0.0).  A direct
// search has a good tail and a bad median at small budget.  This combines them:
// predict with the model, then evaluate the prediction and a small local set on
// the device and keep the best.
//
// `measure` is the measurement of the gate error at a candidate point - on real
// hardware that is a gate-characterisation experiment, here it is the simulated
// channel.  Held-out devices (seed 7777, N = 20), budget 13 evaluations:
//
//   model only      median 4.31e-02  p90 1.29e-01  worst 2.43e-01  frac<0.05 0.60
//   hybrid          median 3.40e-02  p90 1.29e-01  worst 1.30e-01  frac<0.05 0.65
//   direct, 13      median 1.35e-01  p90 2.45e-01  frac<0.05 0.00
//   direct, 300     median 5.45e-02  p90 1.12e-01  frac<0.05 0.50
//
// The hybrid halves the worst case and improves the median at 13 evaluations.
// Verification alone (evaluating the predicted point without any candidates)
// changes nothing - the ablation shows the gain is in the candidate set.
//
// NOTE on independent evaluation: the gate error here is deterministic, so
// selecting the best of several candidates carries no selection bias.  With a
// noisy gate measurement it would, and the final number would have to be taken
// on fresh measurements.
template <typename Measure>
inline CxOperatingPoint cx_calibrate_hybrid(double J_est, double alpha_est,
                                            Measure&& measure, double delta = 0.5,
                                            int steps = 4, int n_states = 32,
                                            int* evaluations = nullptr,
                                            double target = 0.0) {
    CxOperatingPoint p = cx_calibrate(J_est, alpha_est, delta, steps, n_states);
    double best = measure(p.omega, p.T_ns, p.pulse_omega);
    int used = 1;
    // Adaptive stopping: if the prediction already meets the target, stop.
    // Measured on held-out devices: at target 0.05 the mean cost falls from 13
    // evaluations to 5.8 (12 of 20 devices stop at the first check) at the cost
    // of a median of 4.54e-02 against 3.40e-02 for the fixed 13.  A trade, not
    // a free win.
    if (target > 0.0 && best <= target) {
        if (evaluations) *evaluations = used;
        return p;
    }
    for (double dT : {-4.0, -2.0, 2.0, 4.0})
        for (double dO : {-0.03, 0.0, 0.03}) {
            const double e = measure(p.omega + dO, p.T_ns + dT, p.pulse_omega);
            ++used;
            if (e < best) {
                best = e;
                p.omega += dO;
                p.T_ns += dT;
            }
        }
    if (evaluations) *evaluations = used;
    return p;
}

// ---------------------------------------------------------------------------
// Rotation split
// ---------------------------------------------------------------------------

struct RotationSplit {
    double theta = 0.0;   // rotation angle of the {|00>,|10>} block
    double tilt = 0.0;    // angle between the rotation axis and X, radians
    double angle = 0.0;   // infidelity from theta alone
    double axis = 0.0;    // infidelity from the tilt alone
    double total = 0.0;   // angle + axis
    bool valid = false;
};

// For U = a0 I - i (a . sigma): theta = 2 atan2(|a|, |a0|), axis = a/|a|.
// Against RX(pi) the fidelity is sin^2(theta/2) cos^2(phi), so
//   infidelity = (1 - sin^2(theta/2)) + sin^2(theta/2) sin^2(phi)
// exactly, both terms MEASURED from the same three numbers.
inline RotationSplit drive_rotation_split(const DriveConfig& cfg,
                                          const Mat& target,
                                          int n_states = 128) {
    RotationSplit out;
    const Mat U = drive_shaped_propagator(cfg);
    const cx u00 = U(std::size_t{0}, std::size_t{0});
    const cx u01 = U(std::size_t{0}, std::size_t{3});
    const cx u10 = U(std::size_t{3}, std::size_t{0});
    const cx u11 = U(std::size_t{3}, std::size_t{3});
    const cx u[2][2] = {{u00, u01}, {u10, u11}};
    const cx sx[2][2] = {{cx{0.0, 0.0}, cx{1.0, 0.0}}, {cx{1.0, 0.0}, cx{0.0, 0.0}}};
    const cx sy[2][2] = {{cx{0.0, 0.0}, cx{0.0, -1.0}}, {cx{0.0, 1.0}, cx{0.0, 0.0}}};
    const cx sz[2][2] = {{cx{1.0, 0.0}, cx{0.0, 0.0}}, {cx{0.0, 0.0}, cx{-1.0, 0.0}}};

    auto overlap = [&](const cx p[2][2]) {
        cx t{0.0, 0.0};
        for (int r = 0; r < 2; ++r)
            for (int c = 0; c < 2; ++c) t += p[r][c] * u[c][r];
        return t;
    };
    const cx a0 = (u00 + u11) * cx{0.5, 0.0};
    const cx ax = overlap(sx) * cx{0.0, 0.5};
    const cx ay = overlap(sy) * cx{0.0, 0.5};
    const cx az = overlap(sz) * cx{0.0, 0.5};
    const double amag = std::sqrt(std::norm(ax) + std::norm(ay) + std::norm(az));
    if (amag < 1e-15) return out;

    out.theta = 2.0 * std::atan2(amag, std::abs(a0));
    out.tilt = std::acos(std::min(1.0, std::abs(ax) / amag));
    const double s2 = std::pow(std::sin(out.theta / 2.0), 2);
    out.angle = 1.0 - s2;
    out.axis = s2 * std::pow(std::sin(out.tilt), 2);
    out.total = out.angle + out.axis;
    out.valid = true;
    (void)target;
    (void)n_states;
    return out;
}

// The DRAG beta that minimises TOTAL operational error, not leakage.
//
// These are different optima.  Leakage falls monotonically as beta rises, but
// the quadrature also perturbs the rotation, so the pulse stops being an exact
// pi pulse.  At T = 100 ns the total error minimises near beta = 0.5, where
// P(|10>) is largest (0.999748); beta = 1 has ~1000x less leakage and 25x more
// total error.  Optimising leakage alone over-optimises the gate.
inline double drive_optimal_beta(const DriveConfig& base, const Mat& target,
                                 double lo = 0.0, double hi = 1.2,
                                 int samples = 13, int n_states = 64) {
    double best_beta = 0.0;
    double best_err = 1e300;
    for (int i = 0; i <= samples; ++i) {
        const double b = lo + (hi - lo) * static_cast<double>(i) /
                                  static_cast<double>(samples);
        DriveConfig c = base;
        c.drag_beta = b;
        c.omega = drive_calibrate_pi(c, 40);   // recalibrate WITH the quadrature
        const GateMetrics m = measure_gate_for(drive_dm_channel(c), target, 3, 2,
                                               n_states);
        if (m.ensemble_operational_infidelity < best_err) {
            best_err = m.ensemble_operational_infidelity;
            best_beta = b;
        }
    }
    return best_beta;
}

// The three metrics for one drive configuration, against the ideal CX.
inline GateMetrics drive_metrics(const DriveConfig& cfg, int n_states = 2048,
                                 std::uint64_t seed = 20261222) {
    const Mat U = drive_propagator(cfg);
    return measure_gate_for(unitary_channel(U), ideal_cx_qutrit(3), 3, 2,
                            n_states, seed);
}

// The same, for a shaped pulse.
inline GateMetrics drive_shaped_metrics(const DriveConfig& cfg,
                                        int n_states = 2048,
                                        std::uint64_t seed = 20261222) {
    const Mat U = drive_shaped_propagator(cfg);
    return measure_gate_for(unitary_channel(U), ideal_cx_qutrit(3), 3, 2,
                            n_states, seed);
}

}  // namespace qhal
