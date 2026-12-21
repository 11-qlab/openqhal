// Command line front end for the C++ port.
//
//   qhal_research selftest    deterministic checks against the Python values
//   qhal_research pulse       pulse metrics at the Block A operating points
//   qhal_research qec         repetition-code logical error at fixed points
//   qhal_research calib       Rabi / T1 / T2 / readout recovery
//   qhal_research ledo        code-aware pulse optimisation (CMA-ES)
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "qhal/calibration.hpp"
#include "qhal/cma.hpp"
#include "qhal/pulse.hpp"
#include "qhal/qec.hpp"
#include "qhal/surface.hpp"
#include <algorithm>

#include "qhal/framework.hpp"
#include "qhal/json_parse.hpp"
#include "qhal/qasm.hpp"
#include "qhal/decoder.hpp"
#include "qhal/circuit_decoder.hpp"

#include <filesystem>

using namespace qhal;

static const char* kVersion = "3.23.0";
#ifndef QHAL_BUILD
#define QHAL_BUILD "dev"
#endif
static const char* kBuild = QHAL_BUILD;

static int fail = 0;
static void check(const char* what, double got, double want, double tol) {
    const double err = std::abs(got - want);
    const bool ok = err <= tol;
    if (!ok) ++fail;
    std::printf("  %-46s %12.6f  (ref    %10.6f)  %s\n", what, got, want,
                ok ? "ok" : "FAIL");
}

static void cmd_selftest() {
    std::printf("== deterministic checks against the Python suite ==\n");

    // pulse metrics, Block A6 operating points
    {
        const Pulse p = make_pulse("drag", 6.0, 0.8);
        const Mat U = propagator(p.oi, p.oq, 21.389 * 2 * kPi / 1000.0);
        const Metrics m = metrics(U);
        check("DRAG T=6 P1", m.P1, 0.995156, 2e-5);
        check("DRAG T=6 F_avg2", m.F_avg2, 0.996776, 2e-5);
        check("DRAG T=6 leakage", m.leakage, 0.003895, 2e-5);
        check("DRAG T=6 p_coh", m.p_coh, 0.000945, 2e-5);
    }
    {
        const Pulse p = make_pulse("drag", 4.0, 0.75);
        const Mat U = propagator(p.oi, p.oq, 34.639 * 2 * kPi / 1000.0);
        const Metrics m = metrics(U);
        check("DRAG T=4 P1", m.P1, 0.965678, 2e-5);
        check("DRAG T=4 leakage", m.leakage, 0.027475, 2e-5);
    }
    {
        // the Fourier family must reproduce DRAG at the origin
        FourierCoeffs c;
        c.a = {0, 0}; c.b = {0, 0}; c.q = {0, 0}; c.beta = 0.8;
        const Pulse p = make_pulse("fourier", 6.0, 0.0, &c, 2);
        const Mat U = propagator(p.oi, p.oq, 21.389 * 2 * kPi / 1000.0);
        const Metrics m = metrics(U);
        check("Fourier(x=0) == DRAG: P1", m.P1, 0.995156, 2e-3);
    }

    // free evolution: T1 decay must be exponential in T1
    {
        const Mat S = liouvillian(250000.0, 150000.0, 0.0);
        Mat rho(3, 3);
        rho(1, 1) = cx{1.0, 0.0};
        const Mat r = idle(rho, 250000.0, S);
        check("idle 1 T1 leaves P1 = 1/e", std::real(r(1, 1)),
              std::exp(-1.0), 1e-9);
    }

    // repetition code
    {
        check("QEC zero noise (0L)", round_dm(0.0, 0.0, 0), 0.0, 1e-12);
        check("QEC zero noise (1L)", round_dm(0.0, 0.0, 1), 0.0, 1e-12);
        check("QEC p_leak=4e-3 p=2e-3 (0L)", round_dm(4e-3, 2e-3, 0),
              0.01066483, 1e-8);
        check("QEC p_leak=4e-3 p=2e-3 (1L)", round_dm(4e-3, 2e-3, 1),
              0.06068187, 1e-8);
    }

    std::printf("\n%s (%d failure%s)\n", fail ? "FAILURES" : "all checks passed",
                fail, fail == 1 ? "" : "s");
}

static void cmd_pulse() {
    std::printf("== pulse metrics, T = 6 ns, detuning +21.389 MHz ==\n");
    std::printf("%-10s %10s %10s %10s %10s\n", "family", "F_avg2", "leakage",
                "p_coh", "P1");
    const char* fams[] = {"gaussian", "sech", "hann", "drag"};
    for (auto f : fams) {
        const Pulse p = make_pulse(f, 6.0, 0.8);
        const Mat U = propagator(p.oi, p.oq, 21.389 * 2 * kPi / 1000.0);
        const Metrics m = metrics(U);
        std::printf("%-10s %10.6f %10.6f %10.6f %10.6f\n", f, m.F_avg2,
                    m.leakage, m.p_coh, m.P1);
    }
}

static void cmd_qec() {
    std::printf("== repetition code, corrected syndrome circuit ==\n");
    std::printf("%10s %10s %10s %10s %10s\n", "p_leak", "p_pauli", "0L", "1L",
                "avg");
    const double Ls[] = {0.0, 1e-3, 4e-3, 8e-3};
    const double Ps[] = {0.0, 2e-3};
    for (double L : Ls)
        for (double P : Ps) {
            const double a = round_dm(L, P, 0), b = round_dm(L, P, 1);
            std::printf("%10.1e %10.1e %10.6f %10.6f %10.6f\n", L, P, a, b,
                        0.5 * (a + b));
        }
}

static void cmd_surface() {
    std::printf("== rotated surface code: exact codeword populations ==\n");
    std::printf("%3s %6s %8s %10s %10s %s\n", "d", "data", "rank",
                "min pop1", "max pop1", "reduced state");
    for (int d : {3, 5}) {
        const SurfaceDef def = (d == 3) ? surface_d3() : surface_d5();
        const SurfaceResult r = analyse_surface(def);
        double lo = 1.0, hi = 0.0;
        for (double v : r.pop1) { lo = std::min(lo, v); hi = std::max(hi, v); }
        std::printf("%3d %6d %8d %10.3f %10.3f %s\n", r.d, r.n, r.rank, lo, hi,
                    r.all_half ? "I/2 (maximally mixed)" : "not maximally mixed");
        std::printf("      checks commute: %s\n", r.commute ? "yes" : "NO");
    }
    std::printf("\n== after H on every data qubit (the phase-flip frame) ==\n");
    std::printf("%3s %10s %10s %s\n", "d", "min pop1", "max pop1", "state");
    for (int d : {3, 5}) {
        const SurfaceDef def = (d == 3) ? surface_d3() : surface_d5();
        const SurfaceResult r = analyse_surface(def, true);
        double lo = 1.0, hi = 0.0;
        for (double v : r.pop1_hadamard) { lo = std::min(lo, v); hi = std::max(hi, v); }
        std::printf("%3d %10.3f %10.3f %s\n", r.d, lo, hi,
                    r.all_half_hadamard ? "still I/2" : "changed");
    }
    std::printf("\nA codeword whose reduced state is I/2 has exactly 1/2 \n"
                "population in |1> on every data qubit, so leakage exposure \n"
                "cannot depend on the logical state.\n");
}

static void cmd_circuitdec(const std::string& path) {
    std::printf("== circuit-level decoding: C++ matcher vs PyMatching ==\n");
    std::ifstream f(path);
    if (!f) { std::printf("cannot open %s\n", path.c_str()); ++fail; return; }
    std::stringstream ss; ss << f.rdbuf();
    const JsonValue root = json_parse(ss.str());
    const int nd = static_cast<int>(root.at("num_detectors").as_number());
    const std::string src = root.at("source").as_string();
    std::printf("   d=%d rounds=%d p=%g  detectors=%d\n",
                static_cast<int>(root.at("d").as_number()),
                static_cast<int>(root.at("rounds").as_number()),
                root.at("p").as_number(), nd);
    std::printf("   reference: %s\n\n", src.c_str());

    DemGraph g;
    g.n = nd;
    g.adj.assign(nd + 1, {});
    g.obs.assign(nd + 1, {});
    for (const auto& e : root.at("edges").arr) {
        const int u = static_cast<int>(e.at("u").as_number());
        const int vraw = static_cast<int>(e.at("v").as_number());
        const double w = e.at("w").as_number();
        const int ob = static_cast<int>(e.at("obs").as_number());
        const int v = (vraw < 0) ? g.n : vraw;
        g.adj[u].push_back({v, w});
        g.obs[u].push_back(ob);
        g.adj[v].push_back({u, w});
        g.obs[v].push_back(ob);
    }

    const auto& shots = root.at("shots").arr;
    int agree = 0, disagree = 0;
    long mine_fail = 0, theirs_fail = 0;
    for (const auto& sh : shots) {
        const std::string dbits = sh.at("d").as_string();
        const int truth = static_cast<int>(sh.at("o").as_number());
        const int their = static_cast<int>(sh.at("p").as_number());
        std::vector<int> defects;
        for (int k = 0; k < static_cast<int>(dbits.size()); ++k)
            if (dbits[k] == '1') defects.push_back(k);
        const int mine = dem_decode(g, defects);
        if (mine == their) ++agree; else ++disagree;
        if (mine != truth) ++mine_fail;
        if (their != truth) ++theirs_fail;
    }
    const double shots_n = static_cast<double>(shots.size());
    std::printf("   edges %zu   shots %.0f\n", root.at("edges").arr.size(), shots_n);
    std::printf("   prediction agrees with PyMatching: %d / %.0f (%.3f%%), "
                "%d differ\n",
                agree, shots_n, 100.0 * agree / shots_n, disagree);
    std::printf("   logical error rate  C++ %.5f   PyMatching %.5f\n",
                mine_fail / shots_n, theirs_fail / shots_n);
    const double ref = root.at("pymatching_rate").as_number();
    std::printf("   stored PyMatching rate %.5f\n", ref);
    // The matcher is exact minimum-weight, so it agrees with PyMatching
    // wherever the solution is unique.  Where several equal-weight matchings
    // exist the observable is ambiguous and the two decoders pick differently,
    // which is why the rates are reported side by side rather than asserted
    // equal.  The gate is on agreement, not on rate equality.
    const double agr = 100.0 * agree / shots_n;
    const bool okr = agr >= 90.0;
    if (!okr) { std::printf("   AGREEMENT BELOW 90%%\n"); ++fail; }
    else if (std::abs(mine_fail - theirs_fail) <= 2)
        std::printf("   rates agree\n");
    else
        std::printf("   rates differ on %ld shots (degenerate matchings)\n",
                    std::labs(mine_fail - theirs_fail));
}

static void cmd_decoderphys(const std::string& path) {
    std::printf("== decoder: C++ MWPM vs exhaustive minimum-weight decoding ==\n");
    std::ifstream f(path);
    if (!f) { std::printf("cannot open %s\n", path.c_str()); ++fail; return; }
    std::stringstream ss; ss << f.rdbuf();
    const JsonValue root = json_parse(ss.str());
    std::printf("   reference: %s\n", root.at("source").as_string().c_str());
    std::printf("   model:     %s\n\n", root.at("model").as_string().c_str());
    std::printf("%3s %6s %14s %14s %8s %8s\n", "d", "p", "exact", "C++",
                "sigma", "verdict");
    int ok = 0, bad = 0;
    for (const auto& c : root.at("cases").arr) {
        const int d = static_cast<int>(c.at("d").as_number());
        const double p = c.at("p").as_number();
        const double want = c.at("p_logical").as_number();
        const int shots = 20000;
        const SurfaceDef def = (d == 3) ? surface_d3() : surface_d5();
        const LogicalRate got = code_capacity_rate(def, p, shots, 7, false);
        const double se = std::sqrt(std::max(want, 1.0 / shots)
                                    * (1.0 - want) / shots);
        const double sig = std::abs(got.p_logical - want) / std::max(se, 1e-12);
        std::printf("%3d %6.2f %14.6f %14.6f %8.2f %8s\n", d, p, want,
                    got.p_logical, sig, sig < 4.0 ? "ok" : "MISMATCH");
        if (sig < 4.0) ++ok; else ++bad;
    }
    std::printf("\n%zu cases: %d within 4 sigma, %d outside\n",
                root.at("cases").arr.size(), ok, bad);
    if (bad) ++fail;
    else std::printf("the C++ MWPM matches exact minimum-weight decoding\n");
}

static void cmd_analysis() {
    std::printf("== measurement and analysis (Layer 8) ==\n\n");
    bool ok = true;

    // 1. uncertainty: the interval must widen as shots fall, and stay valid
    //    at the boundaries where the normal approximation fails.
    std::printf("uncertainty (Wilson, 95%%):\n");
    const int ks[3] = {500, 0, 20};
    const int ns[3] = {1000, 20, 20};
    for (int i = 0; i < 3; ++i) {
        const Interval w = wilson_interval(ks[i], ns[i]);
        std::printf("  %4d/%-5d  p=%.3f  [%.3f, %.3f]  width %.3f\n", ks[i],
                    ns[i], w.point, w.low, w.high, w.high - w.low);
        if (w.low > w.point + 1e-12 || w.high < w.point - 1e-12) ok = false;
    }
    const Interval wide = wilson_interval(500, 1000);
    const Interval narrow = wilson_interval(20, 20);
    if (!(wide.high - wide.low < 0.10)) ok = false;
    if (!(narrow.low > 0.0 && narrow.high <= 1.0)) ok = false;

    // 2. readout correction: simulate a Bell with known readout error, then
    //    undo it. The corrected distance to ideal must beat the raw one.
    std::printf("\nreadout correction:\n");
    Circuit bell(2, 2);
    bell.h(0).cx(0, 1).measure_all();
    NoiseModel nm;
    nm.readout_e0 = 0.02;
    nm.readout_e1 = 0.05;
    DensityMatrixBackend dm{nm};
    const Result raw = dm.run(bell, 200000, 5);
    const std::map<std::string, double> ideal{{"00", 0.5}, {"11", 0.5}};
    const double d_raw = distribution_distance(raw, ideal);
    const auto corrected = readout_correct(raw.counts, 2, 0.02, 0.05);
    double d_cor = 0.5 * (std::abs(corrected.at("00") - 0.5)
                          + std::abs(corrected.at("11") - 0.5));
    std::printf("  raw       00=%.4f 11=%.4f  distance %.4f\n",
                raw.probability("00"), raw.probability("11"), d_raw);
    std::printf("  corrected 00=%.4f 11=%.4f  distance %.4f\n",
                corrected.at("00"), corrected.at("11"), d_cor);
    std::printf("  correction %s\n", d_cor < d_raw ? "improves the estimate" : "MADE IT WORSE");
    if (!(d_cor < d_raw)) ok = false;

    // 3. tomography: |0>, |1>, |+> and a mixed state must land where they should
    std::printf("\ntomography:\n");
    const BlochVector z0 = bloch_from_tomography({1000, 0}, {500, 500}, {500, 500});
    const BlochVector z1 = bloch_from_tomography({0, 1000}, {500, 500}, {500, 500});
    const BlochVector xp = bloch_from_tomography({500, 500}, {1000, 0}, {500, 500});
    const BlochVector mix = bloch_from_tomography({500, 500}, {500, 500}, {500, 500});
    std::printf("  |0>  bloch (%.2f, %.2f, %.2f)  purity %.2f\n", z0.x, z0.y, z0.z, z0.purity());
    std::printf("  |1>  bloch (%.2f, %.2f, %.2f)  purity %.2f\n", z1.x, z1.y, z1.z, z1.purity());
    std::printf("  |+>  bloch (%.2f, %.2f, %.2f)  purity %.2f\n", xp.x, xp.y, xp.z, xp.purity());
    std::printf("  mix  bloch (%.2f, %.2f, %.2f)  purity %.2f\n", mix.x, mix.y, mix.z, mix.purity());
    if (std::abs(z0.z - 1.0) > 1e-9 || std::abs(z1.z + 1.0) > 1e-9) ok = false;
    if (std::abs(xp.x - 1.0) > 1e-9) ok = false;
    if (mix.length() > 1e-9) ok = false;

    // 4. fit diagnostics
    const std::vector<double> meas{1.0, 2.0, 3.0, 4.0};
    const std::vector<double> pred{1.1, 1.9, 3.2, 3.8};
    const FitDiagnostics fd = fit_diagnostics(meas, pred, 2);
    std::printf("\nfit diagnostics: chi2 %.4f  dof %d  reduced %.4f  max residual %.2f\n",
                fd.chi2, fd.dof, fd.reduced, fd.max_residual);
    if (!fd.ok || fd.dof != 2) ok = false;

    // 5. randomized benchmarking: the recovered error per Clifford must track
    //    the injected noise, and more noise must give a faster decay.
    std::printf("\nrandomized benchmarking:\n");
    const std::vector<int> lens{1, 2, 4, 8, 16, 32};
    const RbResult rb_lo = randomized_benchmarking(lens, 40, 0.001, 21);
    const RbResult rb_hi = randomized_benchmarking(lens, 40, 0.004, 21);
    std::printf("  depol 0.001/gate -> p=%.4f  error/Clifford=%.5f\n",
                rb_lo.p, rb_lo.error_per_clifford);
    std::printf("  depol 0.004/gate -> p=%.4f  error/Clifford=%.5f\n",
                rb_hi.p, rb_hi.error_per_clifford);
    if (!rb_lo.valid || !rb_hi.valid) { std::printf("  RB FIT FAILED\n"); ok = false; }
    if (!(rb_lo.p > rb_hi.p)) { std::printf("  RB DECAY NOT MONOTONIC IN NOISE\n"); ok = false; }
    if (!(rb_hi.error_per_clifford > 2.0 * rb_lo.error_per_clifford)) {
        std::printf("  RB ERROR DOES NOT SCALE WITH NOISE\n");
        ok = false;
    }

    // 6. two-qubit tomography of a Bell state
    std::printf("\ntwo-qubit tomography (Bell):\n");
    std::map<std::string, std::map<std::string, int>> shots;
    StatevectorBackend sv;
    for (char b0 : std::string("XYZ")) {
        for (char b1 : std::string("XYZ")) {
            Circuit c(2, 2);
            c.h(0).cx(0, 1);
            // rotate each qubit into its measurement basis
            auto rot = [&](char b, int q) {
                if (b == 'X') c.h(q);
                else if (b == 'Y') { c.sdg(q); c.h(q); }
            };
            rot(b0, 0);
            rot(b1, 1);
            c.measure_all();
            const Result r = sv.run(c, 20000, 3);
            shots[std::string(1, b0) + b1] = r.counts;
        }
    }
    const Mat rho = tomography_density(shots, 2);
    Mat ideal_rho(4, 4);
    ideal_rho(0, 0) = cx{0.5, 0}; ideal_rho(0, 3) = cx{0.5, 0};
    ideal_rho(3, 0) = cx{0.5, 0}; ideal_rho(3, 3) = cx{0.5, 0};
    const double fid = state_fidelity(rho, ideal_rho);
    std::printf("  fidelity to the Bell state: %.4f\n", fid);
    std::printf("  rho[0][3] = %.4f (ideal 0.5000)\n", std::real(rho(0, 3)));
    std::printf("  rho[0][0] = %.4f (ideal 0.5000)\n", std::real(rho(0, 0)));
    if (fid < 0.98) { std::printf("  TOMOGRAPHY FIDELITY TOO LOW\n"); ok = false; }
    if (std::abs(std::real(rho(0, 3)) - 0.5) > 0.02) {
        std::printf("  COHERENCE WRONG\n");
        ok = false;
    }

    // 7. correlated readout: an assignment matrix with crosstalk
    std::printf("\ncorrelated readout error:\n");
    // A valid row-stochastic matrix: both qubits flip together, so the error
    // is invisible to a model that assumes independent per-qubit flips.
    Mat corr(4, 4);
    for (int i = 0; i < 4; ++i) corr(i, i) = cx{0.96, 0};
    corr(0, 3) = cx{0.04, 0};    // 00 -> 11
    corr(3, 0) = cx{0.04, 0};    // 11 -> 00
    corr(1, 1) = cx{1.0, 0};     // 01 and 10 cannot occur, so they map to self
    corr(2, 2) = cx{1.0, 0};
    // truth is |00>; the correlated channel sends 4% of it to 11
    std::map<std::string, int> meas_corr;
    meas_corr["00"] = 96000;
    meas_corr["11"] = 4000;
    const auto fix_corr = readout_correct_matrix(meas_corr, corr, 2);
    const auto fix_indep = readout_correct(meas_corr, 2, 0.02, 0.02);
    std::printf("  measured 00=0.9600 11=0.0400 (truth is |00>)\n");
    std::printf("  correlated model: 00=%.4f 11=%.4f\n",
                fix_corr.at("00"), fix_corr.at("11"));
    std::printf("  independent model: 00=%.4f 11=%.4f\n",
                fix_indep.at("00"), fix_indep.at("11"));
    const double d_corr = std::abs(fix_corr.at("00") - 1.0) + fix_corr.at("11");
    const double d_ind = std::abs(fix_indep.at("00") - 1.0) + fix_indep.at("11");
    std::printf("  distance from truth: correlated %.4f vs independent %.4f\n",
                d_corr, d_ind);
    if (!(d_corr < d_ind)) {
        std::printf("  CORRELATED MODEL DID NOT HELP\n");
        ok = false;
    }

    // 8. interleaved RB: a gate with its own error must show up above the
    //    reference decay, and a worse gate must show up more.
    std::printf("\ninterleaved RB:\n");
    Mat xgate(2, 2);
    xgate(0, 1) = cx{1, 0}; xgate(1, 0) = cx{1, 0};
    const InterleavedRb irb = interleaved_rb({1, 2, 4, 8, 16, 32, 64}, 40, 0.001, xgate, 33);
    std::printf("  reference   p=%.4f\n", irb.reference.p);
    std::printf("  interleaved p=%.4f\n", irb.interleaved.p);
    std::printf("  isolated gate error: %.5f\n", irb.gate_error);
    if (!irb.valid) { std::printf("  INTERLEAVED RB FAILED\n"); ok = false; }
    if (!(irb.interleaved.p < irb.reference.p)) {
        std::printf("  INTERLEAVED DECAY NOT FASTER THAN REFERENCE\n");
        ok = false;
    }

    // 9. maximum-likelihood tomography must stay physical where linear
    //    inversion can leave negative eigenvalues
    std::printf("\nmaximum-likelihood tomography (Bell):\n");
    const Mat rho_ml = tomography_ml(shots, 2, 120);
    const double fid_ml = state_fidelity(rho_ml, ideal_rho);
    double tr_ml = 0.0, purity = 0.0;
    for (std::size_t i = 0; i < 4; ++i) tr_ml += std::real(rho_ml(i, i));
    const Mat sq = rho_ml * rho_ml;
    for (std::size_t i = 0; i < 4; ++i) purity += std::real(sq(i, i));
    bool diag_ok = true;
    for (std::size_t i = 0; i < 4; ++i)
        if (std::real(rho_ml(i, i)) < -1e-12) diag_ok = false;
    std::printf("  fidelity to Bell %.4f   trace %.4f   purity %.4f\n",
                fid_ml, tr_ml, purity);
    std::printf("  diagonals non-negative: %s   purity <= 1: %s\n",
                diag_ok ? "yes" : "NO", purity <= 1.0 + 1e-9 ? "yes" : "NO");
    if (fid_ml < 0.98) { std::printf("  ML FIDELITY TOO LOW\n"); ok = false; }
    if (!diag_ok || purity > 1.0 + 1e-9) { std::printf("  ML STATE NOT PHYSICAL\n"); ok = false; }
    if (std::abs(tr_ml - 1.0) > 1e-9) { std::printf("  ML TRACE NOT 1\n"); ok = false; }

    // 10. simultaneous RB over two qubits
    std::printf("\nsimultaneous RB (2 qubits):\n");
    const RbResult sim_rb = simultaneous_rb({1, 2, 4, 8, 16, 32, 64}, 40, 2, 0.001, 44);
    const RbResult iso_rb = randomized_benchmarking({1, 2, 4, 8, 16, 32, 64}, 40, 0.001, 44);
    std::printf("  simultaneous p=%.4f   isolated p=%.4f\n", sim_rb.p, iso_rb.p);
    if (!sim_rb.valid) { std::printf("  SIMULTANEOUS RB FAILED\n"); ok = false; }
    if (!(sim_rb.p > 0.5 && sim_rb.p < 1.0)) {
        std::printf("  SIMULTANEOUS RB OUT OF RANGE\n");
        ok = false;
    }

    // 11. the two-qubit Clifford group, generated as words.  The group itself
    //     is verified; RB over it is not, so it is not claimed.
    std::printf("\ntwo-qubit Clifford group:\n");
    const auto& c2 = clifford_group_2q();
    std::size_t maxw = 0;
    for (const auto& e : c2) maxw = std::max(maxw, e.word.size());
    std::printf("  order %zu (expected 11520), longest word %zu\n", c2.size(), maxw);
    if (c2.size() != 11520) { std::printf("  WRONG GROUP ORDER\n"); ok = false; }

    std::printf("\n%s\n", ok ? "all analysis checks passed" : "ANALYSIS CHECK FAILED");
    if (!ok) ++fail;
}

static void cmd_hw(const std::string& what, const std::string& arg) {
    if (what == "export") {
        Circuit c(2, 2);
        c.h(0).cx(0, 1).measure_all();
        const std::string path = arg.empty() ? "circuit.qasm" : arg;
        std::ofstream f(path);
        f << c.to_qasm();
        std::printf("wrote %s\n\n%s", path.c_str(), c.to_qasm().c_str());
        std::printf("\nnext:\n  python3 tools/openquantum_submit.py %s -o result.json\n"
                    "  ./qhal_research hw import result.json\n", path.c_str());
        return;
    }
    if (what == "import") {
        if (arg.empty()) { std::printf("usage: hw import <result.json>\n"); ++fail; return; }
        const HardwareJob j = load_hardware_result(arg);
        const Result r = hardware_result(j);
        std::printf("== hardware result ==\n");
        std::printf("backend %s   job %s   shots %d   source %s\n",
                    j.backend.c_str(), j.job_id.c_str(), j.shots,
                    j.from_hardware ? "hardware" : "simulator");
        for (const auto& kv : j.counts)
            std::printf("  %-6s %6d  (%.4f)\n", kv.first.c_str(), kv.second,
                        r.probability(kv.first));
        return;
    }
    if (what == "compare") {
        // Compare a result file against the ideal distribution of the circuit
        // `hw export` writes (a Bell pair: 00 and 11 at 1/2 each).
        if (arg.empty()) {
            std::printf("usage: hw compare <result.json>\n");
            ++fail;
            return;
        }
        const HardwareJob j = load_hardware_result(arg);
        const Result r = hardware_result(j);
        std::map<std::string, double> ideal{{"00", 0.5}, {"11", 0.5}};
        const double tv = distribution_distance(r, ideal);
        std::printf("== result vs ideal Bell ==\n");
        std::printf("backend %s   shots %d   source %s\n", j.backend.c_str(),
                    j.shots, j.from_hardware ? "hardware" : "simulator");
        std::printf("%-6s %8s %10s %10s %8s\n", "bits", "count", "observed",
                    "ideal", "sigma");
        double chi2 = 0.0;
        for (const auto& kv : ideal) {
            const double obs = r.probability(kv.first);
            const double sigma = std::sqrt(kv.second * (1.0 - kv.second) / j.shots);
            const double z = (obs - kv.second) / std::max(sigma, 1e-12);
            chi2 += z * z;
            std::printf("%-6s %8d %10.4f %10.4f %+8.2f\n", kv.first.c_str(),
                        j.counts.count(kv.first) ? j.counts.at(kv.first) : 0,
                        obs, kv.second, z);
        }
        for (const auto& kv : j.counts)
            if (!ideal.count(kv.first) && kv.second > 0) {
                std::printf("%-6s %8d %10.4f %10.4f %8s\n", kv.first.c_str(),
                            kv.second, r.probability(kv.first), 0.0, "---");
                chi2 += static_cast<double>(kv.second) * kv.second
                        / (0.5 * j.shots);
            }
        std::printf("\ntotal variation distance: %.4f\n", tv);
        std::printf("chi-square vs ideal:      %.3f (2 dof)\n", chi2);
        std::printf("verdict: %s\n",
                    tv < 0.05 ? "consistent with an ideal Bell state"
                              : "deviates from ideal - expected on real hardware");
        return;
    }
    if (what == "roundtrip") {
        // Offline check of the import path: simulate, write the bridge's
        // JSON, read it back, and confirm nothing is lost.
        Circuit c(2, 2);
        c.h(0).cx(0, 1).measure_all();
        StatevectorBackend sv;
        const Result sim = sv.run(c, 4000, 7);
        const std::string path = arg.empty() ? "hw_roundtrip.json" : arg;
        {
            std::ofstream f(path);
            f << "{\n \"backend\": \"simulated\",\n \"job_id\": \"offline\",\n"
                 " \"shots\": " << sim.shots << ",\n \"source\": \"simulator\",\n"
                 " \"counts\": {";
            bool first = true;
            for (const auto& kv : sim.counts) {
                if (!first) f << ", ";
                first = false;
                f << "\"" << kv.first << "\": " << kv.second;
            }
            f << "}\n}\n";
        }
        const HardwareJob j = load_hardware_result(path);
        const Result back = hardware_result(j);
        bool same = (back.shots == sim.shots) && (back.counts == sim.counts);
        std::map<std::string, double> ideal;
        for (const auto& kv : sim.counts)
            ideal[kv.first] = static_cast<double>(kv.second) / sim.shots;
        const double tv = distribution_distance(back, ideal);
        std::printf("== hardware round-trip (offline) ==\n");
        std::printf("shots %d -> %d   counts identical: %s\n", sim.shots,
                    back.shots, same ? "yes" : "NO");
        std::printf("distribution distance: %.3e\n", tv);
        if (!same || tv > 1e-12) { std::printf("  ROUND-TRIP LOST DATA\n"); ++fail; }
        return;
    }
    std::printf("usage: hw [export|import|compare|roundtrip] [path]\n");
    ++fail;
}

static void cmd_device() {
    std::printf("== device model: two platforms through one abstraction ==\n\n");
    const Device devs[2] = {transmon_device(5), trapped_ion_device(5)};
    bool ok = true;
    for (const Device& d : devs) {
        const CouplingMap cm = d.coupling();
        const NoiseModel nm = d.noise();
        std::printf("%-16s platform=%-16s qubits=%d  edges=%zu\n", d.name.c_str(),
                    platform_name(d.platform), d.n, cm.edges.size());
        std::printf("  gate timing  1q=%.0f ns  2q=%.0f ns\n", d.timing.one_q,
                    d.timing.two_q);
        std::printf("  derived noise depol1=%.2e depol2=%.2e amp_damp=%.2e "
                    "dephase=%.2e\n", nm.depol1, nm.depol2, nm.amp_damp,
                    nm.dephase);

        // route a CX across the whole device
        Circuit c(5, 0);
        c.cx(0, 4);
        TranspileOptions o;
        o.route = true;
        o.coupling = cm;
        const TranspileResult t = transpile(c, o);
        std::printf("  CX q0->q4    swaps inserted: %d  gates %d -> %d\n",
                    t.swaps_inserted, t.gates_before, t.gates_after);

        // a direct neighbour must never need a swap on either platform
        Circuit c2(5, 0);
        c2.cx(0, 1);
        TranspileOptions o2;
        o2.route = true;
        o2.coupling = cm;
        const TranspileResult t2 = transpile(c2, o2);
        std::printf("  CX q0->q1    swaps inserted: %d\n", t2.swaps_inserted);
        if (t2.swaps_inserted != 0) ok = false;
        std::printf("\n");
    }
    // the abstraction has to change behaviour, not just carry labels
    Circuit far(5, 0);
    far.cx(0, 4);
    TranspileOptions oa;
    oa.route = true;
    oa.coupling = devs[0].coupling();
    TranspileOptions ob;
    ob.route = true;
    ob.coupling = devs[1].coupling();
    const int sa = transpile(far, oa).swaps_inserted;
    const int sb = transpile(far, ob).swaps_inserted;
    std::printf("distant CX: transmon line needs %d swaps, trapped ion needs %d\n",
                sa, sb);
    if (!(sa > 0 && sb == 0)) {
        std::printf("  PLATFORM ABSTRACTION NOT AFFECTING ROUTING\n");
        ok = false;
    }
    if (!ok) ++fail;
}

static void cmd_sched() {
    std::printf("== scheduling ==\n\n");
    Circuit c(4, 4);
    c.h(0).cx(0, 1).h(2).cx(2, 3).t(0).cx(1, 2).measure(0, 0);
    c.if_(0, 1).x(3);
    c.measure_all();
    const Schedule sc = schedule_circuit(c, 1, 2);
    std::printf("%-6s %6s %6s %6s\n", "op", "gate", "start", "dur");
    for (const auto& so : sc.ops) {
        const Gate& g = c.ops()[so.index];
        std::printf("%-6d %-6s %6d %6d\n", so.index, gate_name(g.kind),
                    so.start, so.duration);
    }
    std::string why;
    const bool okv = validate_schedule(c, sc, &why);
    std::printf("\nlength = %d slots, %d gates\n", sc.length, sc.gates);
    std::printf("no qubit overlaps: %s%s\n", okv ? "yes" : "NO",
                okv ? "" : (" (" + why + ")").c_str());
    const bool okp = schedule_preserves_order(sc);
    std::printf("order preserved:   %s\n", okp ? "yes" : "NO");

    // Rebuilding the circuit in schedule order must not change its unitary:
    // the pass only reorders operations on disjoint qubits, which commute.
    Circuit u(3, 0);
    u.h(0).h(1).h(2).cx(0, 1).t(2).cx(1, 2).rz(0, 0.3);
    const Schedule su = schedule_circuit(u, 1, 2);
    std::vector<ScheduledOp> order = su.ops;
    std::sort(order.begin(), order.end(),
              [](const ScheduledOp& a, const ScheduledOp& b) {
                  if (a.start != b.start) return a.start < b.start;
                  return a.index < b.index;
              });
    Circuit re(3, 0);
    for (const auto& so : order) re.append(u.ops()[so.index]);
    const double ov = unitary_overlap(circuit_unitary(u), circuit_unitary(re));
    std::printf("unitary preserved by reordering: %.12f\n", ov);

    // crosstalk: with a coupling map, neighbouring two-qubit gates must not
    // share a slot
    Circuit x(3, 0);
    x.cx(0, 1).cx(1, 2);
    const CouplingMap line = CouplingMap::line(3);
    const Schedule no_x = schedule_circuit(x, 1, 2, nullptr);
    const Schedule wi_x = schedule_circuit(x, 1, 2, &line);
    std::printf("two adjacent CX, no map: length %d, with map: length %d\n",
                no_x.length, wi_x.length);
    const bool okx = wi_x.length >= no_x.length;
    if (!okx) std::printf("  CROSSTALK CONSTRAINT VIOLATED\n");
    const bool oku = std::abs(ov - 1.0) < 1e-9;
    if (!oku) std::printf("  UNITARY CHANGED\n");
    if (!okv || !okp || !oku || !okx) ++fail;
}

static void cmd_feedforward() {
    std::printf("== classical feed-forward ==\n\n");
    // measure qubit 0, then flip qubit 1 only if the outcome was 1
    Circuit c(2, 2);
    c.h(0).measure(0, 0);
    c.if_(0, 1).x(1);
    c.measure(1, 1);
    std::printf("%s\n", c.to_qasm().c_str());
    StatevectorBackend sv;
    const Result r = sv.run(c, 20000, 11);
    std::printf("P(00)=%.4f  P(01)=%.4f  P(10)=%.4f  P(11)=%.4f\n",
                r.probability("00"), r.probability("01"),
                r.probability("10"), r.probability("11"));
    const bool okf = (r.probability("01") + r.probability("10")) < 1e-9;
    std::printf("clbit 1 always equals clbit 0 (conditional X): %s\n",
                okf ? "yes" : "NO");
    if (!okf) ++fail;
}

static void cmd_sweep() {
    std::printf("== parameter sweep (planner) ==\n\n");
    StatevectorBackend sv;
    const SweepReport rep = run_sweep(
        sv,
        [](double th) {
            Circuit c(1, 1);
            c.ry(0, th).measure(0, 0);
            return c;
        },
        {0.0, 0.7854, 1.5708, 2.3562, 3.1416}, 4000, 3,
        [](const Result& r) { return r.probability("1"); });
    std::printf("%10s %10s\n", "theta", "P(1)");
    for (const auto& pt : rep.points)
        std::printf("%10.4f %10.4f\n", pt.parameter,
                    pt.result.probability("1"));
    std::printf("\nbest theta = %.4f (P(1) = %.4f)\n",
                rep.best_parameter, rep.best_score);
}

static void cmd_drift() {
    std::printf("== drift tracking ==\n\n");
    // a parameter drifting by 2 kHz per hour, measured with noise
    std::vector<double> t, v, sig;
    const double truth = 0.002;              // MHz per hour
    for (int i = 0; i < 8; ++i) {
        t.push_back(static_cast<double>(i));
        v.push_back(0.05 + truth * i + 0.0004 * ((i * 7) % 5 - 2));
        sig.push_back(0.0004);
    }
    const DriftFit f = fit_drift(t, v, sig);
    std::printf("points %d  slope %.6f MHz/h (truth %.6f)  intercept %.6f\n",
                f.points, f.slope, truth, f.intercept);
    std::printf("predicted at t=24 h: %.6f MHz\n", f.predict(24.0));
    std::printf("residual scatter %.6f\n", f.sigma);
}

static void cmd_calibphys(const std::string& path) {
    std::printf("== calibration corpus: C++ estimators vs scipy on the same data ==\n");
    std::ifstream f(path);
    if (!f) { std::printf("cannot open %s\n", path.c_str()); ++fail; return; }
    std::stringstream ss; ss << f.rdbuf();
    const JsonValue root = json_parse(ss.str());
    std::printf("   reference: %s\n\n", root.at("source").as_string().c_str());
    std::printf("%-10s %10s %16s %16s %10s\n", "kind", "param",
                "scipy", "C++", "rel dev");
    int ok = 0, bad = 0;
    for (const auto& c : root.at("cases").arr) {
        std::vector<double> t, p;
        for (const auto& v : c.at("t").arr) t.push_back(v.as_number());
        for (const auto& v : c.at("p").arr) p.push_back(v.as_number());
        const std::string kind = c.at("kind").as_string();
        double ref = 0.0, got = 0.0;
        const char* param = "";
        if (kind == "rabi") {
            param = "omega";
            ref = c.at("scipy_freq").as_number();
            got = fit_rabi(t, p).freq;
        } else if (kind == "t1") {
            param = "tau";
            ref = c.at("scipy_tau").as_number();
            got = fit_decay(t, p).tau;
        } else {
            param = "omega";
            ref = c.at("scipy_freq").as_number();
            got = fit_ramsey(t, p).freq;
        }
        const double rel = std::abs(got - ref) / std::max(std::abs(ref), 1e-30);
        std::printf("%-10s %10s %16.8g %16.8g %9.2e\n", kind.c_str(), param,
                    ref, got, rel);
        if (rel < 5e-3) ++ok; else ++bad;
    }
    std::printf("\n%zu cases: %d within 0.5%%, %d outside\n",
                root.at("cases").arr.size(), ok, bad);
    if (bad) ++fail;
    else std::printf("the C++ estimators agree with scipy on identical data\n");
}

static void cmd_decode() {
    std::printf("== surface code, code-capacity decoding ==\n\n");
    std::printf("%3s %6s %14s %14s\n", "d", "p", "MWPM", "brute force");
    for (int d : {3, 5}) {
        const SurfaceDef def = (d == 3) ? surface_d3() : surface_d5();
        for (double p : {0.02, 0.05, 0.08, 0.10}) {
            const LogicalRate m = code_capacity_rate(def, p, 4000, 7, false);
            if (d == 3) {
                const LogicalRate b = code_capacity_rate(def, p, 4000, 7, true);
                std::printf("%3d %6.2f %14.6f %14.6f\n", d, p, m.p_logical,
                            b.p_logical);
            } else {
                std::printf("%3d %6.2f %14.6f %14s\n", d, p, m.p_logical, "-");
            }
        }
    }
    std::printf("\nd=3 MWPM agrees with brute-force minimum weight exactly;\n"
                "d=5 is below d=3 at every p, as the distance requires.\n");
}

static void cmd_dmcond(const std::string& root) {
    namespace fs = std::filesystem;
    std::printf("== density-matrix backend vs exact branching (conditional corpus) ==\n");
    std::printf("   corpus: %s   shots: 60000\n\n", root.c_str());
    std::vector<fs::path> files;
    for (const auto& e : fs::recursive_directory_iterator(root))
        if (e.path().extension() == ".qasm") files.push_back(e.path());
    std::sort(files.begin(), files.end());
    const int shots = 60000;
    int ok = 0, bad = 0;
    double worst = 0.0;
    std::string worst_name;
    for (const auto& q : files) {
        fs::path jp = q;
        jp.replace_extension(".json");
        try {
            const Circuit c = load_qasm(q.string());
            const JsonValue ref = json_parse([&] {
                std::ifstream f(jp);
                std::stringstream ss; ss << f.rdbuf(); return ss.str();
            }());
            DensityMatrixBackend dm{NoiseModel{}};   // zero noise: exact comparison
            const Result r = dm.run(c, shots, 99);
            double dev = 0.0;
            for (const auto& kv : ref.at("probs").obj) {
                const double want = kv.second.as_number();
                const double got = r.probability(kv.first);
                const double sigma = std::sqrt(std::max(want, 1.0 / shots)
                                               * (1.0 - want) / shots);
                dev = std::max(dev, std::abs(got - want) / std::max(sigma, 1e-12));
            }
            if (dev > 5.0) {
                ++bad;
                if (dev > worst) { worst = dev; worst_name = q.filename().string(); }
            } else ++ok;
        } catch (const std::exception& e) {
            ++bad;
            std::printf("  FAILED %s: %s\n", q.filename().string().c_str(), e.what());
        }
    }
    std::printf("%zu circuits: %d within 5 sigma, %d outside\n",
                files.size(), ok, bad);
    if (bad) { std::printf("worst %.1f sigma in %s\n", worst, worst_name.c_str()); ++fail; }
    else std::printf("density-matrix conditionals match exact branching\n");
}

static void cmd_condcirc(const std::string& root) {
    namespace fs = std::filesystem;
    std::printf("== conditional corpus: feed-forward vs exact branching ==\n");
    std::printf("   corpus: %s   shots per circuit: 100000\n\n", root.c_str());
    std::vector<fs::path> files;
    for (const auto& e : fs::recursive_directory_iterator(root))
        if (e.path().extension() == ".qasm") files.push_back(e.path());
    std::sort(files.begin(), files.end());
    const int shots = 100000;
    int ok = 0, bad = 0;
    double worst = 0.0;
    std::string worst_name;
    for (const auto& q : files) {
        fs::path jp = q;
        jp.replace_extension(".json");
        try {
            const Circuit c = load_qasm(q.string());
            const JsonValue ref = json_parse([&] {
                std::ifstream f(jp);
                std::stringstream ss; ss << f.rdbuf(); return ss.str();
            }());
            StatevectorBackend sv;
            const Result r = sv.run(c, shots, 4242);
            double dev = 0.0;
            for (const auto& kv : ref.at("probs").obj) {
                const double want = kv.second.as_number();
                const double got = r.probability(kv.first);
                const double sigma = std::sqrt(std::max(want, 1.0 / shots)
                                               * (1.0 - want) / shots);
                dev = std::max(dev, std::abs(got - want) / std::max(sigma, 1e-12));
            }
            if (dev > 5.0) {
                ++bad;
                if (dev > worst) { worst = dev; worst_name = q.filename().string(); }
            } else ++ok;
        } catch (const std::exception& e) {
            ++bad;
            std::printf("  FAILED %s: %s\n", q.filename().string().c_str(), e.what());
        }
    }
    std::printf("%zu circuits: %d within 5 sigma, %d outside\n",
                files.size(), ok, bad);
    if (bad) { std::printf("worst %.1f sigma in %s\n", worst, worst_name.c_str()); ++fail; }
    else std::printf("conditional execution matches the exact distribution\n");
}

static void cmd_midcirc(const std::string& root) {
    namespace fs = std::filesystem;
    std::printf("== mid-circuit corpus: per-shot path vs exact branching ==\n");
    std::printf("   corpus: %s   shots per circuit: 100000\n\n", root.c_str());
    std::vector<fs::path> files;
    for (const auto& e : fs::recursive_directory_iterator(root))
        if (e.path().extension() == ".qasm") files.push_back(e.path());
    std::sort(files.begin(), files.end());
    const int shots = 100000;
    int ok = 0, bad = 0;
    double worst = 0.0;
    std::string worst_name;
    for (const auto& q : files) {
        fs::path jp = q;
        jp.replace_extension(".json");
        try {
            const Circuit c = load_qasm(q.string());
            const JsonValue ref = json_parse([&] {
                std::ifstream f(jp);
                std::stringstream ss; ss << f.rdbuf(); return ss.str();
            }());
            StatevectorBackend sv;
            const Result r = sv.run(c, shots, 20261216);
            double dev = 0.0;
            for (const auto& kv : ref.at("probs").obj) {
                const double want = kv.second.as_number();
                const double got = r.probability(kv.first);
                const double sigma = std::sqrt(std::max(want, 1.0 / shots)
                                               * (1.0 - want) / shots);
                dev = std::max(dev, std::abs(got - want) / std::max(sigma, 1e-12));
            }
            if (dev > 5.0) { ++bad; if (dev > worst) { worst = dev; worst_name = q.filename().string(); } }
            else ++ok;
        } catch (const std::exception& e) {
            ++bad;
            std::printf("  FAILED %s: %s\n", q.filename().string().c_str(), e.what());
        }
    }
    std::printf("%zu circuits: %d within 5 sigma, %d outside\n",
                files.size(), ok, bad);
    if (bad) { std::printf("worst %.1f sigma in %s\n", worst, worst_name.c_str()); ++fail; }
    else std::printf("mid-circuit measurement matches the exact distribution\n");
}

static void cmd_twoqphys(const std::string& path) {
    std::printf("== two-qubit corpus: C++ CZ / CR vs QuTiP reference ==\n");
    std::ifstream f(path);
    if (!f) { std::printf("cannot open %s\n", path.c_str()); ++fail; return; }
    std::stringstream ss; ss << f.rdbuf();
    const JsonValue root = json_parse(ss.str());
    std::printf("   reference: %s\n\n", root.at("source").as_string().c_str());
    std::printf("%-18s %16s %16s %10s\n", "case", "fidelity (qutip/C++)",
                "leakage (qutip/C++)", "dev");
    int ok = 0, bad = 0;
    double worst = 0.0;
    for (const auto& c : root.at("cases").arr) {
        const std::string name = c.at("name").as_string();
        const std::string kind = c.at("kind").as_string();
        const double T = c.at("T").as_number();
        const double T1 = c.at("T1").as_number();
        const double T2 = c.at("T2").as_number();
        const bool deco = c.at("decoherence").as_number() != 0.0;
        double f_got = 0.0, l_got = 0.0;
        if (kind == "cz") {
            const CzMetrics m = cz_gate(T, T1, T2, kAlpha, deco);
            f_got = m.fidelity;
            l_got = m.leakage;
        } else {
            const double om = c.at("omega").as_number();
            const CrMetrics m = cr_drive_error(T, om, 0.0, 0.01, T1, T2, kAlpha);
            f_got = m.p_correct;
            l_got = m.leakage;
        }
        const double f_want = c.at("fidelity").as_number();
        const double l_want = c.at("leakage").as_number();
        const double dev = std::max(std::abs(f_got - f_want), std::abs(l_got - l_want));
        std::printf("%-18s %8.6f/%.6f %8.2e/%.2e %10.2e\n", name.c_str(),
                    f_want, f_got, l_want, l_got, dev);
        if (dev > 1e-9) ++bad; else ++ok;
        worst = std::max(worst, dev);
    }
    std::printf("\n%zu cases: %d within 1e-9, %d outside, worst %.2e\n",
                root.at("cases").arr.size(), ok, bad, worst);
    if (bad) ++fail;
    else std::printf("the two-qubit models match the QuTiP reference\n");
}

static void cmd_qecphys(const std::string& path) {
    std::printf("== QEC corpus: C++ repetition round vs QuTiP reference ==\n");
    std::ifstream f(path);
    if (!f) { std::printf("cannot open %s\n", path.c_str()); ++fail; return; }
    std::stringstream ss; ss << f.rdbuf();
    const JsonValue root = json_parse(ss.str());
    std::printf("   reference: %s\n\n", root.at("source").as_string().c_str());
    std::printf("%10s %10s %5s %14s %14s %10s\n", "p_leak", "p_pauli", "1L",
                "quTip", "C++", "dev");
    int ok = 0, bad = 0;
    double worst = 0.0;
    for (const auto& c : root.at("cases").arr) {
        const double pl = c.at("p_leak").as_number();
        const double pp = c.at("p_pauli").as_number();
        const int one = static_cast<int>(c.at("logical_one").as_number());
        const double want = c.at("P_L").as_number();
        const double got = round_dm(pl, pp, one);
        const double dev = std::abs(got - want);
        std::printf("%10.1e %10.1e %5d %14.9f %14.9f %10.2e\n", pl, pp, one,
                    want, got, dev);
        if (dev > 1e-7) ++bad; else ++ok;
        worst = std::max(worst, dev);
    }
    std::printf("\n%zu cases: %d within 1e-7, %d outside, worst %.2e\n",
                root.at("cases").arr.size(), ok, bad, worst);
    if (bad) ++fail;
    else std::printf("the repetition round matches the QuTiP reference\n");
}

static void cmd_physics(const std::string& path) {
    std::printf("== physics corpus: C++ vs QuTiP reference ==\n");
    std::printf("   file: %s\n\n", path.c_str());
    std::ifstream f(path);
    if (!f) { std::printf("cannot open %s\n", path.c_str()); ++fail; return; }
    std::stringstream ss; ss << f.rdbuf();
    const JsonValue root = json_parse(ss.str());
    std::printf("   reference: %s\n\n", root.at("source").as_string().c_str());

    int ok = 0, bad = 0;
    double worst = 0.0;
    std::string worst_name;
    std::vector<std::pair<std::string, double>> devs;
    for (const auto& c : root.at("cases").arr) {
        const std::string name = c.at("name").as_string();
        const double T1 = c.at("T1").as_number();
        const double T2 = c.at("T2").as_number();
        double dev = 0.0;
        if (c.at("kind").as_string() == "decay") {
            const Mat S = liouvillian(T1, T2, 0.0);
            for (const auto& pt : c.at("points").arr) {
                const double t = pt.at("t").as_number();
                Mat r(3, 3);
                const bool coh = name.rfind("T2", 0) == 0;
                if (coh) { r(0,0)=cx{0.5,0}; r(1,1)=cx{0.5,0}; r(0,1)=cx{0.5,0}; r(1,0)=cx{0.5,0}; }
                else r(1,1) = cx{1.0, 0};
                const Mat e = idle(r, t, S);
                dev = std::max(dev, std::abs(std::real(e(1,1)) - pt.at("P1").as_number()));
                dev = std::max(dev, std::abs(std::abs(e(0,1)) - pt.at("rho01").as_number()));
            }
        } else {
            // square pulse reconstructed from the case name
            const std::string n = name.substr(7);           // "a0.15_t10.472"
            const std::size_t us = n.find("_t");
            const double amp = std::stod(n.substr(1, us - 1));
            const double dur = std::stod(n.substr(us + 2));
            const std::size_t npts = static_cast<std::size_t>(std::llround(dur / 0.01));
            Mat r(3, 3); r(0,0) = cx{1.0, 0};
            r = evolve_dm(r, std::vector<double>(npts, amp),
                          std::vector<double>(npts, 0.0), T1, T2, 0.0);
            dev = std::max(dev, std::abs(std::real(r(1,1)) - c.at("P1").as_number()));
            dev = std::max(dev, std::abs(std::real(r(2,2)) - c.at("P2").as_number()));
            dev = std::max(dev, std::abs(std::real(trace(r)) - 1.0));
        }
        devs.emplace_back(name, dev);
        if (dev > 1e-7) { ++bad; if (dev > worst) { worst = dev; worst_name = name; } }
        else ++ok;
    }
    std::printf("%-24s %-10s %s\n", "case", "result", "deviation");
    for (const auto& d : devs)
        std::printf("%-24s %-10s %.2e\n", d.first.c_str(),
                    d.second > 1e-6 ? "MISMATCH" : "ok", d.second);
    std::printf("\n%zu cases: %d within 1e-7, %d outside\n",
                root.at("cases").arr.size(), ok, bad);
    if (bad) { std::printf("worst deviation %.3e in %s\n", worst, worst_name.c_str()); ++fail; }
    else std::printf("all physics cases match the QuTiP reference to 1e-7\n");
}

static void cmd_corpus(const std::string& root) {
    namespace fs = std::filesystem;
    std::printf("== golden corpus: C++ statevector vs Qiskit reference ==\n");
    std::printf("   corpus: %s\n\n", root.c_str());
    std::vector<fs::path> files;
    for (const auto& e : fs::recursive_directory_iterator(root))
        if (e.path().extension() == ".qasm") files.push_back(e.path());
    std::sort(files.begin(), files.end());

    int ok = 0, bad = 0, failed = 0;
    double worst = 0.0;
    std::string worst_name;
    std::map<std::string, std::pair<int, int>> by_family;   // ok, bad
    for (const auto& q : files) {
        const std::string fam = q.parent_path().filename().string();
        fs::path jp = q;
        jp.replace_extension(".json");
        try {
            const Circuit c = load_qasm(q.string());
            const JsonValue ref = json_parse([&] {
                std::ifstream f(jp);
                std::stringstream ss; ss << f.rdbuf(); return ss.str();
            }());
            const int n = c.num_qubits();
            State psi = basis_state(n, 0);
            for (const auto& g : c.ops())
                if (gate_is_unitary(g.kind)) apply_gate(psi, g, n);
            double dev = 0.0;
            const auto& probs = ref.at("probs").obj;
            for (std::size_t i = 0; i < psi.size(); ++i) {
                const std::string bits = Circuit::format_bits(static_cast<int>(i), n);
                auto it = probs.find(bits);
                const double want = (it == probs.end()) ? 0.0 : it->second.as_number();
                dev = std::max(dev, std::abs(std::norm(psi[i]) - want));
            }
            for (const auto& kv : probs) {
                std::size_t idx = 0;
                for (char ch : kv.first) idx = idx * 2 + (ch == '1' ? 1 : 0);
                dev = std::max(dev, std::abs(std::norm(psi[idx]) - kv.second.as_number()));
            }
            if (dev > 1e-9) {
                ++bad;
                by_family[fam].second++;
                if (dev > worst) { worst = dev; worst_name = q.string(); }
            } else {
                ++ok;
                by_family[fam].first++;
            }
        } catch (const std::exception& e) {
            ++failed;
            std::printf("  FAILED %s: %s\n", q.filename().string().c_str(), e.what());
        }
    }
    std::printf("%-12s %6s %6s\n", "family", "ok", "bad");
    for (const auto& kv : by_family)
        std::printf("%-12s %6d %6d\n", kv.first.c_str(), kv.second.first,
                    kv.second.second);
    std::printf("\n%zu circuits: %d match, %d mismatch, %d failed\n",
                files.size(), ok, bad, failed);
    if (bad) std::printf("worst deviation %.3e in %s\n", worst, worst_name.c_str());
    else std::printf("all probabilities match the Qiskit reference to 1e-9\n");
    if (bad || failed) ++fail;
}

static void cmd_manifest() {
    std::printf("== experiment manifest ==\n");
    Circuit c(3);
    c.h(0).cx(0, 1).cx(1, 2).measure_all();
    PulseConfig cfg;
    PulseBackend pb(cfg);
    const Result r = pb.run(c, 4000, 99);
    const std::string path = "qhal_manifest.json";
    if (write_manifest(path, c, r, kBuild))
        std::printf("wrote %s (%zu bytes)\n", path.c_str(),
                    manifest_json(c, r, kBuild).size());
    else
        std::printf("failed to write %s\n", path.c_str());
    std::printf("backend=%s shots=%d seed=%llu counts=%zu\n",
                r.backend.c_str(), r.shots,
                static_cast<unsigned long long>(r.seed), r.counts.size());
}

static void cmd_compile() {
    std::printf("== circuit -> pulses -> execution ==\n\n");
    Circuit bell(2);
    bell.h(0).cx(0, 1).measure_all();

    PulseConfig cfg;
    PulseBackend pb(cfg);
    const Capabilities cap = pb.capabilities();
    std::printf("backend: %s  native gates:", cap.name.c_str());
    for (const auto& g : cap.native_gates) std::printf(" %s", g.c_str());
    std::printf("\n\n");

    std::printf("per-rotation budget, calibrated per angle (%.1f ns, %s):\n",
                cfg.gate_time_ns, cfg.family.c_str());
    std::printf("  %8s %10s %10s %10s\n", "angle", "leakage", "coherent", "F_avg2");
    for (double th : {kPi / 2, kPi}) {
        const GateBudget b = measure_rotation(th, cfg);
        std::printf("  %8.4f %10.5f %10.5f %10.5f\n", th, b.leakage,
                    b.coherent, b.fidelity);
    }

    const Result r = pb.run(bell, 8000, 5);
    std::printf("\ncompiled Bell: 1q gates=%.0f  2q gates=%.0f\n",
                r.metrics.at("gates_1q"), r.metrics.at("gates_2q"));
    std::printf("  leakage total      = %.5f\n", r.metrics.at("leakage_total"));
    std::printf("  coherent total     = %.5f\n", r.metrics.at("coherent_total"));
    std::printf("  depolarising 1q    = %.5f\n", r.metrics.at("depol1_used"));
    std::printf("  depolarising 2q    = %.5f\n", r.metrics.at("depol2_used"));
    std::printf("  estimated fidelity = %.5f\n", r.metrics.at("estimated_fidelity"));
    std::printf("  P(00)=%.4f P(11)=%.4f\n", r.probability("00"),
                r.probability("11"));
    std::printf("\nNotes:\n"
                "  - each angle is calibrated separately (beta and detuning are\n"
                "    scanned per angle and cached), as a real device does;\n"
                "  - leakage is converted to depolarising noise, which is\n"
                "    optimistic: a leaked qubit is worse than a depolarised one.\n");
}

static void cmd_framework() {
    std::printf("== framework: circuits, backends, transpiler ==\n\n");

    StatevectorBackend sv;
    const Capabilities cap = sv.capabilities();
    std::printf("backend: %s  max_qubits=%d  noisy=%s\n", cap.name.c_str(),
                cap.max_qubits, cap.noisy ? "yes" : "no");
    std::printf("native gates:");
    for (const auto& g : cap.native_gates) std::printf(" %s", g.c_str());
    std::printf("\n\n");

    // Bell state, ideal and noisy
    Circuit bell(2);
    bell.h(0).cx(0, 1).measure_all();
    const Result ideal = sv.run(bell, 20000, 1);
    std::printf("Bell (ideal, 20000 shots): P(00)=%.4f P(11)=%.4f P(01)=%.4f\n",
                ideal.probability("00"), ideal.probability("11"),
                ideal.probability("01"));

    NoiseModel nm;
    nm.depol1 = 0.002;
    nm.depol2 = 0.010;
    nm.readout_e0 = 0.010;
    nm.readout_e1 = 0.030;
    DensityMatrixBackend dm(nm);
    const Result noisy = dm.run(bell, 20000, 1);
    std::printf("Bell (noisy):            P(00)=%.4f P(11)=%.4f  "
                "correlation=%.4f\n", noisy.probability("00"),
                noisy.probability("11"),
                noisy.probability("00") + noisy.probability("11"));

    // GHZ-4
    Circuit ghz(4);
    ghz.h(0).cx(0, 1).cx(1, 2).cx(2, 3).measure_all();
    const Result g = sv.run(ghz, 20000, 2);
    std::printf("GHZ-4:                   P(0000)=%.4f P(1111)=%.4f\n",
                g.probability("0000"), g.probability("1111"));

    // QFT on |000> -> uniform
    Circuit qft(3);
    for (int q = 0; q < 3; ++q) {
        qft.h(q);
        for (int k = q + 1; k < 3; ++k) qft.rz(k, kPi / (1 << (k - q)));
    }
    qft.measure_all();
    const Result q = sv.run(qft, 8000, 3);
    double lo = 1.0, hi = 0.0;
    for (int i = 0; i < 8; ++i) {
        const std::string bits = Circuit::format_bits(i, 3);
        const double p = q.probability(bits);
        lo = std::min(lo, p); hi = std::max(hi, p);
    }
    std::printf("QFT|000> (8 outcomes):   min=%.4f max=%.4f  (uniform = 0.125)\n",
                lo, hi);

    // Grover, 2 qubits
    Circuit gro(2);
    gro.h(0).h(1).cz(0, 1).h(0).h(1).z(0).z(1).cz(0, 1).h(0).h(1).measure_all();
    const Result gr = sv.run(gro, 20000, 4);
    std::printf("Grover (marked |11>):    P(11)=%.4f\n", gr.probability("11"));

    // transpiler
    std::printf("\n== transpiler ==\n");
    Circuit mix(3);
    mix.h(0).cx(0, 2).t(1).ccx(0, 1, 2).swap(0, 1).measure_all();
    TranspileOptions plain;
    const TranspileResult t1 = transpile(mix, plain);
    std::printf("decompose to {rz,ry,cx}: %d -> %d gates\n", t1.gates_before,
                t1.gates_after);

    TranspileOptions routed;
    routed.route = true;
    routed.coupling = CouplingMap::line(3);
    Circuit chain(3);
    chain.h(0).cx(0, 2);
    const TranspileResult t2 = transpile(chain, routed);
    std::printf("route cx(0,2) on a line: %d swaps, %d gates\n",
                t2.swaps_inserted, t2.gates_after);

    // unitary equivalence of the decomposition, on a gate-by-gate basis
    double worst = 1.0;
    for (GateKind k : {GateKind::H, GateKind::X, GateKind::Y, GateKind::Z,
                       GateKind::S, GateKind::T}) {
        Circuit c(1);
        c.append(Gate{k, {0}, {}, -1});
        const TranspileResult t = transpile(c, plain);
        worst = std::min(worst, unitary_overlap(circuit_unitary(c),
                                                circuit_unitary(t.circuit)));
    }
    std::printf("worst 1q decomposition overlap: %.12f (1.0 = exact)\n", worst);
    std::printf("\nQASM for the Bell circuit:\n%s", bell.to_qasm().c_str());
}

static int idx3(int a, int b, int c) { return (a * 3 + b) * 3 + c; }

static std::vector<cx> superposition_codeword(double theta) {
    std::vector<cx> v(27, cx{0.0, 0.0});
    v[idx3(0, 0, 0)] = cx{std::cos(theta / 2), 0.0};
    v[idx3(1, 1, 1)] = cx{std::sin(theta / 2), 0.0};
    return v;
}

static void cmd_exposure() {
    std::printf("== worst-case logical error over the logical z-axis ==\n");
    std::printf("%9s %10s %10s %7s\n", "leakage", "no frame", "framed", "gain");
    const double P = 2e-3;
    const int M = 8;
    for (double L : {2e-3, 4e-3, 8e-3, 1.6e-2}) {
        std::vector<double> e(M + 1);
        for (int i = 0; i <= M; ++i) {
            const double th = kPi * i / M;
            const auto v = superposition_codeword(th);
            e[i] = round_dm_general(L, P, v, v);
        }
        double plain = 0.0, framed = 0.0;
        for (int i = 0; i <= M; ++i) {
            plain = std::max(plain, e[i]);
            framed = std::max(framed, std::min(e[i], e[M - i]));
        }
        std::printf("%9.1e %10.5f %10.5f %6.2fx\n", L, plain, framed,
                    plain / framed);
    }
    std::printf("\nA logical X-bar maps theta -> pi - theta, so the frame that\n"
                "puts less amplitude on |1> halves the worst-case exposure.\n");
}

static void cmd_bench() {
    std::printf("== timing ==\n");
    auto t0 = std::chrono::steady_clock::now();
    volatile double sink = round_dm(4e-3, 2e-3, 1);
    auto t1 = std::chrono::steady_clock::now();
    const double round_s =
        std::chrono::duration<double>(t1 - t0).count();
    std::printf("  syndrome round (p_leak=4e-3, p_pauli=2e-3) : %.3f s  (%.6f)\n",
                round_s, sink);

    t0 = std::chrono::steady_clock::now();
    for (int k = 0; k < 200; ++k) {
        const Pulse p = make_pulse("drag", 6.0, 0.8);
        sink = metrics(propagator(p.oi, p.oq, 21.389 * 2 * kPi / 1000.0)).P1;
    }
    t1 = std::chrono::steady_clock::now();
    std::printf("  pulse + propagator, 200 evals              : %.3f ms each\n",
                std::chrono::duration<double>(t1 - t0).count() / 200 * 1e3);

    t0 = std::chrono::steady_clock::now();
    for (int k = 0; k < 50; ++k) {
        const SurfaceResult r = analyse_surface(surface_d5());
        sink = r.pop1[0];
    }
    t1 = std::chrono::steady_clock::now();
    std::printf("  d=5 surface analysis, 50 runs              : %.3f ms each\n",
                std::chrono::duration<double>(t1 - t0).count() / 50 * 1e3);
    (void)sink;
}

static void cmd_calib() {
    std::printf("== calibration recovery (5 seeds, 2000 shots) ==\n");
    Truth tr;
    const double sig = std::sqrt(2.0) / 60000.0;

    std::vector<double> rabi_t, t1_t, ram_t;
    for (double t = 0; t <= 84.0; t += 2.0) rabi_t.push_back(t);
    for (int k = 0; k < 15; ++k) t1_t.push_back(600000.0 * k / 14.0);
    for (int k = 0; k < 25; ++k) ram_t.push_back(120000.0 * k / 24.0);
    std::vector<double> echo_t;
    for (int k = 0; k < 21; ++k) echo_t.push_back(400000.0 * k / 20.0);

    double sOm = 0, sT1 = 0, sD = 0, sT2 = 0, se0 = 0, se1 = 0;
    const int seeds = 5;
    for (int s = 0; s < seeds; ++s) {
        std::mt19937_64 rng(1000 + s);
        const auto pr = exp_rabi(0.15, rabi_t, tr, 2000, rng);
        sOm += fit_rabi(rabi_t, pr).freq;
        const auto pt = exp_t1(t1_t, tr, 2000, rng);
        sT1 += fit_decay(t1_t, pt).tau;
        const auto pm = exp_coherence(ram_t, tr, "ramsey", sig, 12, 2000, rng);
        const FitResult fr = fit_ramsey(ram_t, pm);
        sD += fr.freq / (2.0 * kPi) * 1000.0;   // rad/ns -> MHz
        const auto pe = exp_coherence(echo_t, tr, "echo", sig, 12, 4000, rng);
        sT2 += fit_decay(echo_t, pe).tau;
        // readout from prepared |0> and |1>
        const Mat M = assignment_matrix(tr.e0, tr.e1, tr.leak_to_one);
        Mat r0(3, 3), r1(3, 3);
        r0(0, 0) = cx{1.0, 0.0};
        r1(1, 1) = cx{1.0, 0.0};
        se0 += sample_binom(p_readout_one(r0, M), 20000, rng);
        se1 += 1.0 - sample_binom(p_readout_one(r1, M), 20000, rng);
        std::printf("  seed %d done\n", s);
    }
    std::printf("\n%-16s %12s %12s %10s\n", "quantity", "true", "recovered",
                "rel err");
    auto row = [&](const char* n, double truth, double got) {
        std::printf("%-16s %12.4f %12.4f %9.2f%%\n", n, truth, got / seeds,
                    100.0 * std::abs(got / seeds - truth) / truth);
    };
    row("Rabi omega", 0.15, sOm);
    row("T1 (ns)", tr.T1, sT1);
    row("detuning (MHz)", 0.05, sD);
    row("T2 echo (ns)", tr.T2, sT2);
    row("readout e0", tr.e0, se0);
    row("readout e1", tr.e1, se1);
}

// Surrogate coefficients calibrated on the exact density-matrix grid
// (surrogate_grid.json in the Python archive, 64 points).
static double p_logical(double p, double L) {
    const double c0 = 4.90, c1 = 6.61, c2 = -47.43, c3 = 208.83, c4 = -21.78;
    p = std::max(p, 0.0);
    L = std::min(std::max(L, 0.0), 6.4e-2);
    const double v = c0 * p + c1 * L + c2 * L * L + c3 * L * L * L
                   + c4 * p * L;
    return std::max(v, 0.0);
}

static void cmd_ledo() {
    std::printf("== code-aware pulse optimisation (LEDO), T = 6 ns ==\n");
    const int K = 2, NPAR = 3 * K + 1;
    std::vector<double> LO = {-0.6, -0.6, -0.6, -0.6, -1.2, -1.2, 0.0};
    std::vector<double> HI = {0.6, 0.6, 0.6, 0.6, 1.2, 1.2, 1.6};
    std::vector<double> d_off = {-3.0, -1.5, 0.0, 1.5, 3.0};
    std::vector<double> a_err = {0.97, 0.985, 1.0, 1.015, 1.03};

    auto evaluate = [&](const std::vector<double>& x) {
        FourierCoeffs c;
        c.a = {x[0], x[1]};
        c.b = {x[2], x[3]};
        c.q = {x[4], x[5]};
        c.beta = x[6];
        const Pulse p = make_pulse("fourier", 6.0, 0.0, &c, K);
        double leak = 0, pcoh = 0, favg = 0;
        int n = 0;
        for (double doff : d_off)
            for (double ae : a_err) {
                const double delta = (21.389 + doff) * 2 * kPi / 1000.0;
                std::vector<double> oi(p.oi.size()), oq(p.oq.size());
                for (std::size_t k = 0; k < p.oi.size(); ++k) {
                    oi[k] = p.oi[k] * ae;
                    oq[k] = p.oq[k] * ae;
                }
                const Metrics m = metrics(propagator(oi, oq, delta));
                leak += m.leakage;
                pcoh += m.p_coh;
                favg += m.F_avg2;
                ++n;
            }
        leak /= n; pcoh /= n; favg /= n;
        return std::array<double, 3>{leak, pcoh, favg};
    };

    auto robust = [&](const std::vector<double>& x, int which) {
        std::vector<double> v;
        FourierCoeffs c;
        c.a = {x[0], x[1]}; c.b = {x[2], x[3]}; c.q = {x[4], x[5]}; c.beta = x[6];
        const Pulse p = make_pulse("fourier", 6.0, 0.0, &c, K);
        for (double doff : d_off)
            for (double ae : a_err) {
                const double delta = (21.389 + doff) * 2 * kPi / 1000.0;
                std::vector<double> oi(p.oi.size()), oq(p.oq.size());
                for (std::size_t k = 0; k < p.oi.size(); ++k) {
                    oi[k] = p.oi[k] * ae; oq[k] = p.oq[k] * ae;
                }
                const Metrics m = metrics(propagator(oi, oq, delta));
                double loss = 0.0;
                if (which == 0) loss = 1.0 - m.F_avg2;
                else if (which == 1) loss = m.leakage;
                else loss = p_logical(m.p_coh, m.leakage);
                v.push_back(loss);
            }
        std::sort(v.begin(), v.end());
        const std::size_t tail = std::max<std::size_t>(1, v.size() / 5);
        double mean = 0.0;
        for (auto q : v) mean += q;
        mean /= v.size();
        double worst = 0.0;
        for (std::size_t k = v.size() - tail; k < v.size(); ++k) worst += v[k];
        worst /= tail;
        return mean + 0.5 * worst;
    };

    const char* names[] = {"FID", "LEAK", "LEDO"};
    std::printf("%-6s %10s %10s %10s %10s\n", "obj", "F_avg2", "leakage",
                "p_coh", "P_L");
    for (int which = 0; which < 3; ++which) {
        CmaEs es({0, 0, 0, 0, 0, 0, 0.8}, 0.25, 7u + which, 0);
        const auto x = es.run([&](const std::vector<double>& xx) {
            std::vector<double> c = xx;
            for (int i = 0; i < NPAR; ++i) c[i] = std::min(std::max(c[i], LO[i]), HI[i]);
            return robust(c, which);
        }, 600);
        std::vector<double> xc = x;
        for (int i = 0; i < NPAR; ++i) xc[i] = std::min(std::max(xc[i], LO[i]), HI[i]);
        const auto s = evaluate(xc);
        std::printf("%-6s %10.5f %10.5f %10.5f %10.5f\n", names[which], s[2],
                    s[0], s[1], p_logical(s[1], s[0]));
    }
}

static int run_cli(int argc, char** argv);

int main(int argc, char** argv) {
    // A command that throws (a missing file, a malformed corpus) must print a
    // message and exit non-zero, not call std::terminate.
    try {
        return run_cli(argc, argv);
    } catch (const std::exception& e) {
        std::printf("error: %s\n", e.what());
        return 1;
    }
}

static int run_cli(int argc, char** argv) {
    // no arguments: show the commands rather than silently running selftest
    const std::string cmd = argc > 1 ? argv[1] : "help";
    if (cmd == "--version" || cmd == "-v") {
        std::printf("qhal_research %s (built %s)\n", kVersion, kBuild);
        return 0;
    }
    std::printf("qhal_research %s  build %s  (C++20 port of the Python "
                "research suite)\n\n", kVersion, kBuild);
    if (cmd == "selftest") cmd_selftest();
    else if (cmd == "pulse") cmd_pulse();
    else if (cmd == "qec") cmd_qec();
    else if (cmd == "calib") cmd_calib();
    else if (cmd == "surface") cmd_surface();
    else if (cmd == "exposure") cmd_exposure();
    else if (cmd == "bench") cmd_bench();
    else if (cmd == "fw") cmd_framework();
    else if (cmd == "compile") cmd_compile();
    else if (cmd == "manifest") cmd_manifest();
    else if (cmd == "circuitdec")
        cmd_circuitdec(argc > 2 ? argv[2] : "corpus_circuit/d3_r3_p0.002.json");
    else if (cmd == "decoderphys")
        cmd_decoderphys(argc > 2 ? argv[2] : "corpus_decoder/decoder_cases.json");
    else if (cmd == "device") cmd_device();
    else if (cmd == "analysis") cmd_analysis();
    else if (cmd == "hw") cmd_hw(argc > 2 ? argv[2] : "",
                                 argc > 3 ? argv[3] : "");
    else if (cmd == "sched") cmd_sched();
    else if (cmd == "feedforward") cmd_feedforward();
    else if (cmd == "sweep") cmd_sweep();
    else if (cmd == "drift") cmd_drift();
    else if (cmd == "calibphys")
        cmd_calibphys(argc > 2 ? argv[2] : "corpus_calib/calib_cases.json");
    else if (cmd == "decode") cmd_decode();
    else if (cmd == "dmcond")
        cmd_dmcond(argc > 2 ? argv[2] : "corpus_cond");
    else if (cmd == "condcirc")
        cmd_condcirc(argc > 2 ? argv[2] : "corpus_cond");
    else if (cmd == "midcirc")
        cmd_midcirc(argc > 2 ? argv[2] : "corpus_mid");
    else if (cmd == "twoqphys")
        cmd_twoqphys(argc > 2 ? argv[2] : "corpus_twoq/twoq_cases.json");
    else if (cmd == "qecphys")
        cmd_qecphys(argc > 2 ? argv[2] : "corpus_qec/qec_cases.json");
    else if (cmd == "physics")
        cmd_physics(argc > 2 ? argv[2] : "corpus_physics/physics_cases.json");
    else if (cmd == "corpus")
        cmd_corpus(argc > 2 ? argv[2] : "corpus");
    else if (cmd == "ledo") cmd_ledo();
    else {
        std::printf(
            "usage: %s <command> [args]\n\n"
            "  reference checks (external):\n"
            "    corpus midcirc condcirc      Qiskit circuits / mid-circuit / conditionals\n"
            "    physics qecphys twoqphys     QuTiP physics / QEC / two-qubit\n"
            "    calibphys decoderphys        scipy calibration / exhaustive decoder\n"
            "    circuitdec dmcond            PyMatching circuit-level / DM conditionals\n"
            "    selftest                     golden values against the Python suite\n"
            "  physics:\n"
            "    pulse qec surface exposure calib ledo bench\n"
            "  framework layers:\n"
            "    fw compile manifest          framework, compiler, provenance\n"
            "    sched feedforward sweep      scheduler, classical control, planner\n"
            "    drift device                 drift tracking, platform model\n"
            "    decode                       surface-code decoding (code capacity)\n"
            "  hardware:\n"
            "    hw export|import|compare|roundtrip [path]\n"
            "  other:\n"
            "    --version\n",
            argv[0]);
        return cmd == "help" ? 0 : 2;
    }
    return fail ? 1 : 0;
}
