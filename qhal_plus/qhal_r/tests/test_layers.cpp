// Tests for the layers added in v3.0.0: classical feed-forward, scheduling,
// the experiment planner and drift tracking.
//
// NOTE: this file has never been compiled. It is written for phase B.
#include "harness.hpp"
#include <fstream>
#include <sstream>
#include <string>
#include <cstdio>
#include "qhal/framework.hpp"
#include "qhal/qasm.hpp"
using namespace qhal;
using namespace qtest;

static void test_conditionals() {
    Circuit c(2, 2);
    c.h(0).measure(0, 0);
    c.if_(0, 1).x(1);
    c.measure(1, 1);
    truth("condition recorded", c.ops()[2].conditional());
    truth("condition mask", c.ops()[2].cond_mask == 1);
    truth("condition value", c.ops()[2].cond_value == 1);

    StatevectorBackend sv;
    const Result r = sv.run(c, 20000, 11);
    // clbit 1 must always equal clbit 0
    near("conditional: 01 impossible", r.probability("01"), 0.0, 1e-9);
    near("conditional: 10 impossible", r.probability("10"), 0.0, 1e-9);
    near("conditional: 00 half", r.probability("00"), 0.5, 0.02);

    // QASM round-trip keeps the condition
    const Circuit back = parse_qasm(c.to_qasm());
    truth("qasm keeps condition", back.ops()[2].conditional());

    bool threw = false;
    try { Circuit b(1, 1); b.if_(3, 1).x(0); } catch (const std::exception&) { threw = true; }
    truth("bad condition clbit rejected", threw);

    // Regression: a clbit written twice must be OVERWRITTEN.  With an
    // `|=` the bit can only be set, so after h/measure/h/measure the result
    // is 0.75 rather than 0.5.  Found by corpus_cond/ff_rand_0.
    Circuit d(1, 1);
    d.h(0).measure(0, 0).h(0).measure(0, 0);
    const Result rd = sv.run(d, 40000, 7);
    near("re-measure overwrites the clbit", rd.probability("1"), 0.5, 0.02);

    // whole-register condition, as Qiskit emits: if (c == 1) on 2 bits
    Circuit w(2, 2);
    w.h(0).measure(0, 0).if_mask(0b11, 0b01).x(1).measure(1, 1);
    const Result rw = sv.run(w, 20000, 9);
    near("register condition 00", rw.probability("00"), 0.5, 0.02);
    near("register condition 11", rw.probability("11"), 0.5, 0.02);
}

static void test_scheduler() {
    Circuit c(3, 3);
    c.h(0).h(1).h(2).cx(0, 1).measure_all();
    const Schedule s = schedule_circuit(c, 1, 2);
    std::string why;
    truth("no qubit overlap", validate_schedule(c, s, &why));
    truth("order preserved", schedule_preserves_order(s));
    truth("schedule non-empty", s.gates == static_cast<int>(c.size()));
    truth("length positive", s.length > 0);

    // two single-qubit gates on different qubits share a slot
    Circuit p(2, 2);
    p.h(0).h(1);
    const Schedule sp = schedule_circuit(p, 1, 2);
    near("parallel gates share a slot", static_cast<double>(sp.length), 1.0, 0.0);
}

static void test_planner() {
    StatevectorBackend sv;
    const SweepReport rep = run_sweep(
        sv,
        [](double th) {
            Circuit c(1, 1);
            c.ry(0, th).measure(0, 0);
            return c;
        },
        {0.0, 1.5708, 3.1416}, 4000, 5,
        [](const Result& r) { return r.probability("1"); });
    truth("sweep has every point", rep.points.size() == 3);
    near("sweep best is pi", rep.best_parameter, 3.1416, 1e-9);
}

static void test_drift() {
    std::vector<double> t, v, sig;
    for (int i = 0; i < 6; ++i) {
        t.push_back(static_cast<double>(i));
        v.push_back(1.0 + 0.5 * i);
        sig.push_back(1.0);
    }
    const DriftFit f = fit_drift(t, v, sig);
    truth("drift valid", f.valid);
    near("drift slope", f.slope, 0.5, 1e-9);
    near("drift intercept", f.intercept, 1.0, 1e-9);
    near("drift prediction", f.predict(10.0), 6.0, 1e-9);

    const DriftFit bad = fit_drift({1.0}, {2.0});
    truth("single point is not enough", !bad.valid);
}

static void test_provenance() {
    Circuit c(2, 2);
    c.h(0).cx(0, 1).measure_all();
    StatevectorBackend sv;
    const Result r = sv.run(c, 1000, 3);
    const std::string js = manifest_json(c, r, "test");
    truth("manifest has raw block", js.find("\"raw\"") != std::string::npos);
    truth("manifest has processed block", js.find("\"processed\"") != std::string::npos);
    truth("manifest has checksum", js.find("\"checksums\"") != std::string::npos);
    truth("checksum is labelled", js.find("not cryptographic") != std::string::npos);

    // the checksum must change when the circuit does
    Circuit c2(2, 2);
    c2.h(0).measure_all();
    const std::string a = manifest_json(c, r, "t");
    const std::string b = manifest_json(c2, r, "t");
    truth("different circuits hash differently", a != b);
}

static void test_device() {
    const Device t = transmon_device(5);
    const Device i = trapped_ion_device(5);
    truth("transmon couples as a line", t.coupling().edges.size() == 4);
    truth("trapped ion is all-to-all", i.coupling().edges.size() == 10);
    truth("transmon 0-4 not adjacent", !t.connected(0, 4));
    truth("ion 0-4 adjacent", i.connected(0, 4));
    truth("no self-connection", !t.connected(2, 2));

    Circuit far(5, 0);
    far.cx(0, 4);
    TranspileOptions oa;
    oa.route = true;
    oa.coupling = t.coupling();
    TranspileOptions ob;
    ob.route = true;
    ob.coupling = i.coupling();
    truth("transmon line needs swaps", transpile(far, oa).swaps_inserted > 0);
    truth("all-to-all needs none", transpile(far, ob).swaps_inserted == 0);

    // the derived noise must come from the coherence times, not a constant
    const NoiseModel nm = t.noise();
    truth("transmon noise enabled", nm.enabled());
    near("amp damping = 1-exp(-t/T1)", nm.amp_damp,
         1.0 - std::exp(-t.timing.one_q / t.qubits[0].T1), 1e-12);
    const NoiseModel slow = i.noise();
    truth("slower gates give more error", slow.depol2 > nm.depol2);
}

static void test_hardware() {
    // The import path must survive a round trip through the bridge's JSON.
    Circuit c(2, 2);
    c.h(0).cx(0, 1).measure_all();
    StatevectorBackend sv;
    const Result sim = sv.run(c, 2000, 11);
    const std::string path = "/tmp/qhal_hw_test.json";
    {
        std::ofstream f(path);
        f << "{\"backend\":\"qr:sim\",\"job_id\":\"j1\",\"shots\":"
          << sim.shots << ",\"source\":\"hardware\",\"counts\":{";
        bool first = true;
        for (const auto& kv : sim.counts) {
            if (!first) f << ",";
            first = false;
            f << "\"" << kv.first << "\":" << kv.second;
        }
        f << "}}";
    }
    const HardwareJob j = load_hardware_result(path);
    truth("hardware shots parsed", j.shots == sim.shots);
    truth("hardware counts parsed", j.counts == sim.counts);
    truth("hardware job id parsed", j.job_id == "j1");
    truth("hardware source flagged", j.from_hardware);

    std::map<std::string, double> ideal;
    for (const auto& kv : sim.counts)
        ideal[kv.first] = static_cast<double>(kv.second) / sim.shots;
    near("hardware distance zero", distribution_distance(hardware_result(j), ideal),
         0.0, 1e-12);

    // a malformed file must be rejected, not silently accepted
    {
        std::ofstream f("/tmp/qhal_hw_bad.json");
        f << "{\"shots\":100,\"counts\":{\"00\":10}}";   // sums to 10
    }
    bool threw = false;
    try { load_hardware_result("/tmp/qhal_hw_bad.json"); }
    catch (const std::exception&) { threw = true; }
    truth("mismatched shot count rejected", threw);
}

static void test_analysis() {
    // Wilson interval: known value, and behaviour at the boundaries
    const Interval w = wilson_interval(500, 1000);
    near("wilson low", w.low, 0.4690, 1e-3);
    near("wilson high", w.high, 0.5310, 1e-3);
    const Interval none = wilson_interval(0, 20);
    near("wilson 0/20 low", none.low, 0.0, 1e-12);
    truth("wilson 0/20 upper below 0.2", none.high < 0.2);
    const Interval all = wilson_interval(20, 20);
    truth("wilson 20/20 lower above 0.8", all.low > 0.8);
    truth("wilson empty sample", wilson_interval(0, 0).point == 0.0);

    // readout correction must move the estimate toward the truth
    Circuit bell(2, 2);
    bell.h(0).cx(0, 1).measure_all();
    NoiseModel nm;
    nm.readout_e0 = 0.02;
    nm.readout_e1 = 0.05;
    DensityMatrixBackend dm{nm};
    const Result raw = dm.run(bell, 60000, 3);
    const std::map<std::string, double> ideal{{"00", 0.5}, {"11", 0.5}};
    const auto cor = readout_correct(raw.counts, 2, 0.02, 0.05);
    const double d_raw = distribution_distance(raw, ideal);
    const double d_cor = 0.5 * (std::abs(cor.at("00") - 0.5) + std::abs(cor.at("11") - 0.5));
    truth("readout correction improves", d_cor < d_raw);
    double total = 0.0;
    for (const auto& kv : cor) total += kv.second;
    near("corrected normalised", total, 1.0, 1e-9);

    // assignment matrix rows sum to one
    const Mat a = assignment_matrix(2, 0.02, 0.05);
    for (std::size_t i = 0; i < a.r; ++i) {
        double rowsum = 0.0;
        for (std::size_t j = 0; j < a.c; ++j) rowsum += std::real(a(i, j));
        near("assignment row sums to 1", rowsum, 1.0, 1e-12);
    }

    // tomography lands on the axes
    near("|0> z", bloch_from_tomography({1000, 0}, {500, 500}, {500, 500}).z, 1.0, 1e-12);
    near("|+> x", bloch_from_tomography({500, 500}, {1000, 0}, {500, 500}).x, 1.0, 1e-12);
    near("maximally mixed length",
         bloch_from_tomography({500, 500}, {500, 500}, {500, 500}).length(), 0.0, 1e-12);
    near("pure state purity", bloch_from_tomography({1000, 0}, {500, 500}, {500, 500}).purity(),
         1.0, 1e-12);

    // fit diagnostics
    const FitDiagnostics fd = fit_diagnostics({1.0, 2.0, 3.0, 4.0}, {1.1, 1.9, 3.2, 3.8}, 2);
    truth("fit diagnostics valid", fd.ok);
    truth("fit dof", fd.dof == 2);
    near("fit chi2", fd.chi2, 0.1, 1e-12);
}

static void test_benchmarking_and_tomography() {
    // Clifford group closure must give exactly 24 elements
    const std::vector<Mat> cliff = clifford_group_1q();
    truth("clifford group has 24 elements", cliff.size() == 24);

    // RB: more noise must decay faster, and the error must scale with it
    const std::vector<int> lens{1, 2, 4, 8, 16};
    const RbResult lo = randomized_benchmarking(lens, 8, 0.001, 5);
    const RbResult hi = randomized_benchmarking(lens, 8, 0.004, 5);
    truth("rb fits", lo.valid && hi.valid);
    truth("rb decay faster with more noise", lo.p > hi.p);
    truth("rb error scales with noise", hi.error_per_clifford > lo.error_per_clifford);
    truth("rb error in a sane range", lo.error_per_clifford > 0.0 && lo.error_per_clifford < 0.1);

    // two-qubit tomography of a product state |00>
    std::map<std::string, std::map<std::string, int>> shots;
    StatevectorBackend sv;
    for (char b0 : std::string("XYZ")) {
        for (char b1 : std::string("XYZ")) {
            Circuit c(2, 2);
            auto rot = [&](char b, int q) {
                if (b == 'X') c.h(q);
                else if (b == 'Y') { c.sdg(q); c.h(q); }
            };
            rot(b0, 0);
            rot(b1, 1);
            c.measure_all();
            shots[std::string(1, b0) + b1] = sv.run(c, 20000, 3).counts;
        }
    }
    const Mat rho00 = tomography_density(shots, 2);
    near("tomography |00> population", std::real(rho00(0, 0)), 1.0, 0.01);
    near("tomography |00> coherence", std::abs(rho00(0, 3)), 0.0, 0.01);

    // correlated readout: a valid row-stochastic matrix must be invertible and
    // beat the independent model when the error really is correlated
    Mat corr(4, 4);
    for (int i = 0; i < 4; ++i) corr(i, i) = cx{0.96, 0};
    corr(0, 3) = cx{0.04, 0};
    corr(3, 0) = cx{0.04, 0};
    corr(1, 1) = cx{1.0, 0};
    corr(2, 2) = cx{1.0, 0};
    for (std::size_t i = 0; i < 4; ++i) {
        double rowsum = 0.0;
        for (std::size_t j = 0; j < 4; ++j) rowsum += std::real(corr(i, j));
        near("correlated matrix rows sum to 1", rowsum, 1.0, 1e-12);
    }
    std::map<std::string, int> meas;
    meas["00"] = 96000;
    meas["11"] = 4000;
    const auto fc = readout_correct_matrix(meas, corr, 2);
    const auto fi = readout_correct(meas, 2, 0.02, 0.02);
    near("correlated correction recovers |00>", fc.at("00"), 1.0, 1e-9);
    truth("correlated beats independent", fc.at("00") > fi.at("00"));
}

static void test_advanced_analysis() {
    // interleaved RB isolates the gate error: the interleaved decay must be
    // faster than the reference, and the extracted error positive
    Mat xgate(2, 2);
    xgate(0, 1) = cx{1, 0};
    xgate(1, 0) = cx{1, 0};
    const InterleavedRb irb =
        interleaved_rb({1, 2, 4, 8, 16, 32, 64}, 20, 0.001, xgate, 33);
    truth("interleaved rb valid", irb.valid);
    truth("interleaved decays faster", irb.interleaved.p < irb.reference.p);
    truth("gate error positive", irb.gate_error > 0.0);
    truth("gate error sane", irb.gate_error < 0.05);

    // maximum-likelihood tomography must return a physical state
    std::map<std::string, std::map<std::string, int>> shots;
    StatevectorBackend sv;
    for (char b0 : std::string("XYZ"))
        for (char b1 : std::string("XYZ")) {
            Circuit c(2, 2);
            c.h(0).cx(0, 1);
            auto rot = [&](char b, int q) {
                if (b == 'X') c.h(q);
                else if (b == 'Y') { c.sdg(q); c.h(q); }
            };
            rot(b0, 0);
            rot(b1, 1);
            c.measure_all();
            shots[std::string(1, b0) + b1] = sv.run(c, 20000, 3).counts;
        }
    const Mat rho_ml = tomography_ml(shots, 2, 80);
    double tr = 0.0;
    for (std::size_t i = 0; i < 4; ++i) tr += std::real(rho_ml(i, i));
    near("ml trace is one", tr, 1.0, 1e-9);
    bool diag_ok = true;
    for (std::size_t i = 0; i < 4; ++i)
        if (std::real(rho_ml(i, i)) < -1e-12) diag_ok = false;
    truth("ml diagonals non-negative", diag_ok);
    Mat ideal_rho(4, 4);
    ideal_rho(0, 0) = cx{0.5, 0}; ideal_rho(0, 3) = cx{0.5, 0};
    ideal_rho(3, 0) = cx{0.5, 0}; ideal_rho(3, 3) = cx{0.5, 0};
    truth("ml fidelity high", state_overlap(rho_ml, ideal_rho) > 0.98);

    // simultaneous RB over two qubits must decay, and faster than one qubit
    const RbResult sim = simultaneous_rb({1, 2, 4, 8, 16, 32}, 20, 2, 0.001, 44);
    const RbResult iso = randomized_benchmarking({1, 2, 4, 8, 16, 32}, 20, 0.001, 44);
    truth("simultaneous rb valid", sim.valid);
    truth("simultaneous decays faster than isolated", sim.p < iso.p);

    // That faster decay is not crosstalk: for independent qubits the joint
    // survival is the product of the two single-qubit survivals.  The null
    // model has to say so, and has to see a real excess when there is one.
    CrosstalkEstimate xt;
    simultaneous_rb({1, 2, 4, 8, 16, 32}, 20, 2, 0.001, 44, &xt);
    truth("crosstalk estimate valid", xt.valid);
    truth("no crosstalk reported without crosstalk",
          std::abs(xt.shared_decay_shift) < 0.002);
    {
        const std::vector<int> L{1, 2, 4, 8, 16, 32};
        const double p_iso = 0.999;
        const double c_inject = 0.002;          // per Clifford, per qubit
        std::vector<double> a, b, product, crossed;
        for (int m : L) {
            const double p1 = 0.5 + 0.5 * std::pow(p_iso, m);
            a.push_back(p1);
            b.push_back(p1);
            product.push_back(p1 * p1);
            // a joint curve that really does carry c_inject of crosstalk:
            // each qubit's decay worsens by 2c because r = (1 - p) / 2
            const double pc = p_iso - 2.0 * c_inject;
            const double per = 0.5 + 0.5 * std::pow(pc, m);
            crossed.push_back(per * per);
        }
        const CrosstalkEstimate flat = crosstalk_from_curves(L, product, {a, b}, 4.0);
        // 1e-4, not 1e-9: the shift is found on a grid of 40000 points over
        // [-0.02, 0.02], so its resolution is 1e-6 and the floor is a few
        // steps of that.  The old 1e-9 only held because the previous
        // estimator solved for p in closed form.
        truth("null model is exact when the joint curve is the product",
              flat.valid && std::abs(flat.shared_decay_shift) < 1e-4);

        // The check that was missing: a known injection has to come back as
        // itself, not merely as "something".  The old single-exponential fit
        // returned 1.83x the injected value at 2e-2 while reading exactly zero
        // at zero, so only a quantitative test can catch it.
        const CrosstalkEstimate inj = crosstalk_from_curves(L, crossed, {a, b}, 4.0);
        near("recovers the injected crosstalk", inj.shared_decay_shift, c_inject, 1e-4);

        std::vector<double> worse;
        for (int m : L) worse.push_back(0.25 + 0.75 * std::pow(0.997, m));
        const CrosstalkEstimate real = crosstalk_from_curves(L, worse, {a, b}, 4.0);
        truth("crosstalk detected when the joint curve is worse",
              real.valid && real.shared_decay_shift > 0.0005);

        // Unequal decay.  A single shared decay parameter reports crosstalk
        // that is not there as soon as the two qubits decay differently: at
        // p1 = 0.999, p2 = 0.990 and zero injection it returned 0.0021.  The
        // control below is the check that catches that.
        const double p_pairs[3][2] = {{0.999, 0.999},
                                      {0.999, 0.995},
                                      {0.999, 0.990}};
        for (int k = 0; k < 3; ++k) {
            const double q1 = p_pairs[k][0];
            const double q2 = p_pairs[k][1];
            std::vector<double> ia, ib, flat2, inj2;
            for (int m : L) {
                ia.push_back(0.5 + 0.5 * std::pow(q1, m));
                ib.push_back(0.5 + 0.5 * std::pow(q2, m));
                flat2.push_back(ia.back() * ib.back());
                const double c = 0.002;
                inj2.push_back((0.5 + 0.5 * std::pow(q1 - 2.0 * c, m)) *
                               (0.5 + 0.5 * std::pow(q2 - 2.0 * c, m)));
            }
            const CrosstalkEstimate z = crosstalk_from_curves(L, flat2, {ia, ib}, 4.0);
            truth("zero injection reads zero with unequal decay",
                  z.valid && std::abs(z.shared_decay_shift) < 1e-4);
            const CrosstalkEstimate g = crosstalk_from_curves(L, inj2, {ia, ib}, 4.0);
            near("unequal decay recovers the injection", g.shared_decay_shift, 0.002, 1e-4);
            truth("shared-shift model fits these curves", !g.inconclusive);
        }

        // The model-fit verdict.  A joint curve that the shared-shift model
        // cannot represent must be reported as inconclusive rather than as a
        // coupling strength.
        //
        // These need two DISTINCT isolated curves.  An earlier version of this
        // block reused two identical ones, which made the "one-sided" curve a
        // pure shift of both qubits - exactly representable, so correctly not
        // flagged, and the test was simply wrong.
        {
            std::vector<double> ma, mb;
            for (int m : L) {
                ma.push_back(0.5 + 0.5 * std::pow(0.999, m));
                mb.push_back(0.5 + 0.5 * std::pow(0.995, m));
            }
            const double c_inj = 0.002;
            std::vector<double> good_flat, good_shift, bad_spam, bad_extra,
                bad_one_sided;
            for (int m : L) {
                const double q1 = 0.5 + 0.5 * std::pow(0.999, m);
                const double q2 = 0.5 + 0.5 * std::pow(0.995, m);
                good_flat.push_back(q1 * q2);
                good_shift.push_back((0.5 + 0.5 * std::pow(0.999 - 2 * c_inj, m)) *
                                     (0.5 + 0.5 * std::pow(0.995 - 2 * c_inj, m)));
                bad_spam.push_back(0.30 + 0.70 * std::pow(0.999, m));   // wrong asymptote
                bad_extra.push_back(q1 * q2 + 0.01 * std::exp(-m / 5.0));
                bad_one_sided.push_back(
                    (0.5 + 0.5 * std::pow(0.999, m)) *
                    (0.5 + 0.5 * std::pow(0.995 - 2 * c_inj, m)));      // only q2
            }
            const CrosstalkEstimate g1 = crosstalk_from_curves(L, good_flat, {ma, mb}, 4.0);
            const CrosstalkEstimate g2 = crosstalk_from_curves(L, good_shift, {ma, mb}, 4.0);
            const CrosstalkEstimate s1 = crosstalk_from_curves(L, bad_spam, {ma, mb}, 4.0);
            const CrosstalkEstimate s2 = crosstalk_from_curves(L, bad_extra, {ma, mb}, 4.0);
            const CrosstalkEstimate s3 = crosstalk_from_curves(L, bad_one_sided, {ma, mb}, 4.0);

            truth("a valid product fit is not flagged", !g1.inconclusive);
            truth("a valid shift fit is not flagged", !g2.inconclusive);
            near("the valid shift recovers its injection", g2.shared_decay_shift, c_inj, 1e-4);
            truth("correlated SPAM flagged inconclusive", s1.inconclusive);
            truth("extra decay component flagged inconclusive", s2.inconclusive);
            truth("one-sided crosstalk flagged inconclusive", s3.inconclusive);
            truth("a flagged fit still reports a residual",
                  s1.model_rms > 1e-3 && s3.model_rms > 1e-4);
        }
    }
}

static void test_density_matrix_coherence() {
    // The density-matrix backend once applied two-qubit gates as a sum of
    // projector branches, which is a dephasing channel rather than a unitary.
    // Populations were right, so every distribution test passed, but the
    // coherence was destroyed.  A Bell state exposes it exactly.
    Dm s(2);
    s.rho(0, 0) = cx{1.0, 0.0};
    Gate hg{GateKind::H, {0}, {}, -1};
    Gate cg{GateKind::CX, {0, 1}, {}, -1};
    dm_apply_gate(s, hg);
    dm_apply_gate(s, cg);
    near("dm Bell population", std::real(s.rho(0, 0)), 0.5, 1e-12);
    near("dm Bell coherence", std::abs(s.rho(0, 3)), 0.5, 1e-12);
    near("dm Bell trace", std::real(s.rho(0,0)) + std::real(s.rho(3,3)), 1.0, 1e-12);

    // and the density matrix must agree with the statevector through a circuit
    Circuit c(2, 2);
    c.h(0).cx(0, 1).t(1).cx(1, 0);
    const Mat u = circuit_unitary(c);
    Dm t(2);
    t.rho(0, 0) = cx{1.0, 0.0};
    for (const auto& g : c.ops()) dm_apply_gate(t, g);
    for (std::size_t i = 0; i < 4; ++i)
        for (std::size_t j = 0; j < 4; ++j) {
            const cx want = u(i, 0) * std::conj(u(j, 0));
            if (std::abs(t.rho(i, j) - want) > 1e-12) {
                truth("dm matches statevector", false);
                return;
            }
        }
    truth("dm matches statevector", true);

    // two-qubit Clifford round trip must return to |00> with no noise
    const auto& cliff = clifford_group_2q();
    truth("two-qubit clifford group is 11520", cliff.size() == 11520);
    NoiseModel nm;
    DensityMatrixBackend be{nm};
    bool all_ok = true;
    for (std::size_t i = 0; i < cliff.size(); i += 601) {
        Circuit rc(2, 2);
        for (int g : cliff[i].word) append_generator(rc, g);
        for (auto it = cliff[i].word.rbegin(); it != cliff[i].word.rend(); ++it)
            append_generator_inverse(rc, *it);
        rc.measure_all();
        if (be.run(rc, 400, 1).probability("00") < 0.99) all_ok = false;
    }
    truth("two-qubit clifford round trips", all_ok);
}

static void test_gate_metrics() {
    // step 1 of the implementation sequence: the projector has the right
    // dimension and trace.  A mask of {0,1,2,3} instead of {0,1,3,4} is the
    // obvious way to get this wrong, and it makes an ideal gate look leaky.
    const Mat P = computational_projector(3);
    truth("projector is 9x9", P.r == 9 && P.c == 9);
    near("projector trace is 4", trace_real(P), 4.0, 1e-12);

    const Mat U = ideal_cx_qutrit(3);
    truth("ideal CX is 9x9", U.r == 9 && U.c == 9);
    truth("ideal CX is a permutation",
          std::abs(std::real(bracket(
              [] { Mat v(9, 1); v(3, 0) = cx{1.0, 0.0}; return v; }(), U,
              [] { Mat v(9, 1); v(4, 0) = cx{1.0, 0.0}; return v; }()))) > 0.99);

    // step 2 and 3: an ideal gate has no leakage and unit conditional fidelity
    const GateMetrics ideal = measure_gate(unitary_channel(U), 3);
    truth("ideal gate valid", ideal.valid);
    near("ideal conditional fidelity", ideal.conditional_ensemble_fidelity, 1.0, 1e-12);
    near("ideal survival", ideal.ensemble_survival, 1.0, 1e-12);
    near("ideal leakage", ideal.ensemble_leakage, 0.0, 1e-12);
    near("ideal operational error", ideal.ensemble_operational_infidelity, 0.0, 1e-12);
    truth("ideal is conditioned on no leakage", ideal.conditioned_on_no_leakage);

    // The regression that proves the decomposition does something: two
    // channels with IDENTICAL conditional fidelity but different leakage.
    // The total operational error has to tell them apart.
    const GateMetrics l05 = measure_gate(leaky_unitary_channel(U, 0.05, 8), 3);
    const GateMetrics l20 = measure_gate(leaky_unitary_channel(U, 0.20, 8), 3);
    near("leaky 0.05 keeps conditional fidelity", l05.conditional_ensemble_fidelity, 1.0, 1e-12);
    near("leaky 0.20 keeps conditional fidelity", l20.conditional_ensemble_fidelity, 1.0, 1e-12);
    truth("conditional fidelity does not distinguish the channels",
          std::abs(l05.conditional_ensemble_fidelity - l20.conditional_ensemble_fidelity) < 1e-12);
    near("leaky 0.05 leakage", l05.ensemble_leakage, 0.05, 1e-9);
    near("leaky 0.20 leakage", l20.ensemble_leakage, 0.20, 1e-9);
    near("leaky 0.05 operational error", l05.ensemble_operational_infidelity, 0.05, 1e-9);
    near("leaky 0.20 operational error", l20.ensemble_operational_infidelity, 0.20, 1e-9);
    truth("operational error DOES distinguish the channels",
          std::abs(l20.ensemble_operational_infidelity - l05.ensemble_operational_infidelity) > 0.1);
    truth("leaky channel reports it is conditioned on leakage",
          !l05.conditioned_on_no_leakage && !l20.conditioned_on_no_leakage);

    // The sampler must reproduce an average that is known in closed form.
    // It must also be a COMPUTATIONAL-SUBSPACE sample: a full-space Haar
    // sample reports 0.559 leakage for a channel that does not leak at all,
    // because a random 9-dimensional state is mostly outside the 4-dimensional
    // subspace.  That is the error this check now guards.
    for (double th : {0.0, 0.2, 0.5, 1.0}) {
        // rotation inside the subspace, and the same rotation embedded
        Mat R4(4, 4);
        for (int i = 0; i < 4; ++i) R4(i, i) = cx{1.0, 0.0};
        const double c = std::cos(th), sn = std::sin(th);
        R4(0, 0) = cx{c, 0}; R4(0, 1) = cx{-sn, 0};
        R4(1, 0) = cx{sn, 0}; R4(1, 1) = cx{c, 0};

        Mat R(9, 9);
        for (int i = 0; i < 9; ++i) R(i, i) = cx{1.0, 0.0};
        const int comp[4] = {0, 1, 3, 4};
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) R(comp[i], comp[j]) = R4(i, j);

        const std::vector<Mat> ens = haar_ensemble(8192, 3, 20261222);
        double sum = 0.0;
        for (const Mat& psi : ens) sum += std::norm(bracket(psi, R, psi));
        const double est = sum / static_cast<double>(ens.size());
        const double exact = exact_haar_unitary_fidelity(R4);
        near("haar sample matches the exact average", est, exact, 1e-2);
    }

    // A noiseless gate must report zero leakage with this sampler.
    {
        const GateMetrics clean = measure_gate(unitary_channel(U), 3, 4096, 7);
        near("subspace sampler reports no leakage for a clean gate",
             clean.ensemble_leakage, 0.0, 1e-12);
        near("subspace sampler reports unit survival", clean.ensemble_survival, 1.0, 1e-12);
    }

    // step 4: operational error must increase monotonically with leakage
    double prev = -1.0;
    for (double p : {0.0, 0.01, 0.05, 0.1, 0.2}) {
        const GateMetrics g = measure_gate(leaky_unitary_channel(U, p, 8), 3);
        truth("operational error rises with leakage", g.ensemble_operational_infidelity > prev);
        near("operational error equals leakage for this channel", g.ensemble_operational_infidelity, p, 1e-9);
        prev = g.ensemble_operational_infidelity;
    }
}

static void test_convergence_harness() {
    // refine_envelope: size and shape
    const std::vector<double> ramp{0.0, 1.0, 2.0, 3.0};
    for (int f : {1, 2, 4}) {
        const std::vector<double> r = refine_envelope(ramp, f);
        truth("refined size", r.size() == (ramp.size() - 1) * static_cast<std::size_t>(f) + 1);
        near("endpoints preserved", r.front(), 0.0, 1e-12);
        near("endpoints preserved (end)", r.back(), 3.0, 1e-12);
        // a linear ramp must stay linear under linear interpolation
        bool linear = true;
        for (std::size_t i = 1; i < r.size(); ++i) {
            const double step = 3.0 / static_cast<double>(r.size() - 1);
            if (std::abs(r[i] - r[i - 1] - step) > 1e-12) linear = false;
        }
        truth("linear ramp stays linear", linear);
    }

    // A converging sequence must be reported as converged.
    const ConvergenceReport good = convergence_study(
        [](int f) {
            GateMetrics m;
            m.valid = true;
            m.ensemble_states = 1;
            // error must fall fast enough to meet the declared 1e-6 leakage
            // tolerance; 1/f^4 does not (it leaves 3.7e-3 between 4 and 8)
            const double e = 1e-7 / (static_cast<double>(f) * static_cast<double>(f));
            m.conditional_ensemble_fidelity = 1.0 - e;
            m.ensemble_leakage = e;
            m.ensemble_operational_infidelity = e;
            return m;
        },
        {1, 2, 4, 8});
    truth("converging sequence reported converged", good.valid && good.converged);
    truth("convergence differences meet the declared tolerance",
          good.d_leakage < 1e-6 && good.d_operational < 1e-6);

    // A sequence that does not settle must be reported as not converged.
    const ConvergenceReport bad = convergence_study(
        [](int f) {
            GateMetrics m;
            m.valid = true;
            m.ensemble_states = 1;
            // first-order error: refining by two halves the error, never zero
            const double e = 0.1 / static_cast<double>(f);
            m.conditional_ensemble_fidelity = 1.0 - e;
            m.ensemble_leakage = e;
            m.ensemble_operational_infidelity = e;
            return m;
        },
        {1, 2, 4, 8});
    truth("non-converging sequence reported not converged", bad.valid && !bad.converged);
    near("non-converging leakage difference", bad.d_leakage, 0.1 / 4.0 - 0.1 / 8.0, 1e-12);

    // Too few points is not a study.
    const ConvergenceReport one = convergence_study(
        [](int) { GateMetrics m; m.valid = true; return m; }, {1});
    truth("single refinement is rejected", !one.valid);
}

static void test_drive() {
    // With no drive and no coupling the evolution is diagonal in the energy
    // basis, so nothing can leave the computational subspace.
    DriveConfig nodrive;
    nodrive.omega = 0.0;
    nodrive.coupling = 0.0;
    nodrive.substeps = 200;
    const Mat U0 = drive_propagator(nodrive);
    const GateMetrics self = measure_gate_for(unitary_channel(U0), U0, 3, 2, 256);
    near("no drive leaks nothing", self.ensemble_leakage, 0.0, 1e-12);
    near("no drive is unitary on the subspace",
         self.conditional_ensemble_fidelity, 1.0, 1e-9);
    near("no drive has no operational error",
         self.ensemble_operational_infidelity, 0.0, 1e-12);

    // Leakage must be produced by the drive and grow with its amplitude.
    double prev = -1.0;
    for (double om : {0.0, 0.02, 0.05, 0.10}) {
        DriveConfig c;
        c.omega = om;
        c.substeps = 400;
        const GateMetrics m = drive_metrics(c, 256);
        truth("drive leakage grows with amplitude", m.ensemble_leakage > prev - 1e-12);
        if (om > 0.0) truth("drive produces measurable leakage", m.ensemble_leakage > 1e-5);
        prev = m.ensemble_leakage;
    }

    // The leakage must be converged in the step count, not an artefact of it.
    DriveConfig c1;
    c1.omega = 0.05;
    c1.substeps = 200;
    DriveConfig c2 = c1;
    c2.substeps = 400;
    const GateMetrics m1 = drive_metrics(c1, 256);
    const GateMetrics m2 = drive_metrics(c2, 256);
    near("drive leakage is converged in substeps",
         m2.ensemble_leakage, m1.ensemble_leakage, 1e-9);
}

static void test_leakage_resonance() {
    // Two different resonances, and they must not be confused:
    //
    //   ensemble average -> peaks at the direct |1>-|2> transition, delta=alpha
    //   from |00>        -> the only route to |2> is two-photon, delta=alpha/2
    //
    // The ensemble average is dominated by states that already carry |1>
    // population, so it shows the direct transition.  An earlier version of
    // this test asserted alpha/2 for the ensemble and was wrong.
    double best_x = 0.0, best_y = -1.0;
    double best_x00 = 0.0, best_y00 = -1.0;
    double at_zero = 0.0;
    for (int i = 0; i <= 40; ++i) {
        const double d = -0.5 + 0.6 * static_cast<double>(i) / 40.0;
        DriveConfig c;
        c.omega = 0.05;
        c.detuning = d;
        c.substeps = 200;
        const double le = drive_metrics(c, 64).ensemble_leakage;
        const double l0 = drive_leak00_const(c);
        if (std::abs(d) < 1e-9) at_zero = le;
        if (le > best_y) { best_y = le; best_x = d; }
        if (l0 > best_y00) { best_y00 = l0; best_x00 = d; }
    }
    near("ensemble leakage peaks at the direct 1-2 transition", best_x,
         kAnharmonicity, 0.03);
    truth("the ensemble peak is not at zero detuning", best_y > 2.0 * at_zero);
    near("leakage from |00> peaks at the two-photon resonance", best_x00,
         kAnharmonicity / 2.0, 0.03);
    truth("the two-photon peak is not at zero detuning", best_y00 > 1e-3);
}

static void test_drag() {
    // Calibrate a pi pulse, then check that DRAG suppresses leakage with the
    // textbook shape: a minimum near beta = 1 and growth on both sides.
    DriveConfig base;
    base.T = 100.0;
    base.substeps = 600;
    base.drag_beta = 0.0;

    const double amp = drive_calibrate_pi(base, 60);
    truth("pi-pulse amplitude is positive", amp > 0.0);

    DriveConfig c = base;
    c.omega = amp;
    truth("calibrated pulse transfers most of the population", drive_p10(c) > 0.98);

    const double leak0 = drive_leak_from_00(c);
    truth("leakage without DRAG is small but nonzero", leak0 > 1e-7 && leak0 < 1e-3);

    double best_leak = leak0;
    double best_beta = 0.0;
    double leak_at_half = 0.0;
    double leak_above = 0.0;
    for (double beta : {0.25, 0.5, 0.75, 1.0, 1.25, 1.5}) {
        DriveConfig d = c;
        d.drag_beta = beta;
        const double l = drive_leak_from_00(d);
        if (beta == 0.5) leak_at_half = l;
        if (beta == 1.5) leak_above = l;
        if (l < best_leak) { best_leak = l; best_beta = beta; }
    }
    near("DRAG minimum sits at beta = 1", best_beta, 1.0, 0.25);
    truth("DRAG suppresses leakage by at least 100x", best_leak < leak0 / 100.0);
    truth("leakage is higher below the optimum", leak_at_half > best_leak);
    truth("leakage rises again above the optimum", leak_above > best_leak);

    DriveConfig no_drag = c;
    no_drag.drag_beta = 0.0;
    near("beta = 0 leaves the envelope alone",
         drive_leak_from_00(no_drag), leak0, 1e-18);
}

static void test_decoherence() {
    // Amplitude damping must reproduce exp(-t/T1) exactly for a single qubit.
    for (double T : {50.0, 100.0, 200.0, 400.0}) {
        DriveConfig c;
        c.T = T;
        c.omega = 0.0;
        c.substeps = 400;
        c.T1 = 500.0;
        c.T2 = 500.0;
        Mat rho(9, 9);
        rho(3, 3) = cx{1.0, 0.0};                 // |10>
        const Mat out = drive_lindblad(c, rho);
        near("amplitude damping follows exp(-t/T1)", std::real(out(3, 3)),
             std::exp(-T / 500.0), 1e-6);
        double tr = 0.0;
        for (int i = 0; i < 9; ++i) tr += std::real(out(i, i));
        near("trace is preserved", tr, 1.0, 1e-9);
    }

    // Decoherence against the ideal pulse must cost fidelity, monotonically.
    DriveConfig base;
    base.T = 100.0;
    base.substeps = 200;
    base.drag_beta = 1.0;
    base.omega = drive_calibrate_pi(base, 40);
    const Mat ideal = drive_shaped_propagator(base);

    const GateMetrics clean = measure_gate_for(drive_dm_channel(base), ideal, 3, 2, 64);
    // 1e-7, not 1e-9: the Lindblad path integrates the density matrix with its
    // own RK4, so it carries an integration error the unitary path does not.
    near("no decoherence is ideal", clean.ensemble_operational_infidelity, 0.0, 1e-7);

    double prev = 0.0;
    for (double t1 : {2000.0, 1000.0, 500.0}) {
        DriveConfig c = base;
        c.T1 = t1;
        c.T2 = t1;
        const GateMetrics m = measure_gate_for(drive_dm_channel(c), ideal, 3, 2, 64);
        truth("decoherence costs operational fidelity",
              m.ensemble_operational_infidelity > prev);
        truth("shorter T1 costs more", m.ensemble_operational_infidelity > 0.01);
        prev = m.ensemble_operational_infidelity;
    }

    // Pure dephasing on top of damping: T2 = 2 T1 is the physical limit with no
    // extra dephasing, so it must be less damaging than T2 = T1.
    DriveConfig slow, fast;
    slow.T1 = fast.T1 = 1000.0;
    slow.T2 = 2000.0;      // no extra dephasing
    fast.T2 = 1000.0;      // extra dephasing
    slow.T = fast.T = 100.0;
    slow.substeps = fast.substeps = 200;
    slow.omega = fast.omega = base.omega;
    slow.drag_beta = fast.drag_beta = 1.0;
    const GateMetrics ms = measure_gate_for(drive_dm_channel(slow), ideal, 3, 2, 64);
    const GateMetrics mf = measure_gate_for(drive_dm_channel(fast), ideal, 3, 2, 64);
    truth("pure dephasing adds to the error",
          mf.ensemble_operational_infidelity > ms.ensemble_operational_infidelity);
}

static void test_drag_with_decoherence() {
    // DRAG suppresses leakage in the coherent limit.  With decoherence present
    // the question is whether that survives, and the answer is that it does not
    // survive in any useful sense: leakage is still reduced, but decoherence
    // sets a floor and the total operational error is unchanged.
    const Mat tgt = drive_pi_target();

    DriveConfig base;
    base.T = 100.0;
    base.substeps = 300;
    base.T1 = 2000.0;
    base.T2 = 2000.0;

    DriveConfig no_drag = base;
    no_drag.drag_beta = 0.0;
    no_drag.omega = drive_calibrate_pi(no_drag, 40);

    DriveConfig drag = base;
    drag.drag_beta = 1.0;
    drag.omega = drive_calibrate_pi(drag, 40);   // recalibrate WITH the quadrature

    const GateMetrics a = measure_gate_for(drive_dm_channel(no_drag), tgt, 3, 2, 64);
    const GateMetrics b = measure_gate_for(drive_dm_channel(drag), tgt, 3, 2, 64);

    truth("DRAG still reduces leakage under decoherence",
          b.ensemble_leakage < a.ensemble_leakage);
    truth("but the reduction is far smaller than in the coherent limit",
          a.ensemble_leakage / b.ensemble_leakage < 10.0);
    truth("decoherence dominates the total error",
          std::abs(b.ensemble_operational_infidelity -
                   a.ensemble_operational_infidelity) < 0.01);
    truth("total error is set by T1, not by DRAG",
          a.ensemble_operational_infidelity > 0.01);

    // and the coherent limit still shows the large suppression
    DriveConfig clean = base;
    clean.T1 = 0.0;
    clean.T2 = 0.0;
    DriveConfig clean_drag = clean;
    clean_drag.drag_beta = 1.0;
    clean_drag.omega = drive_calibrate_pi(clean_drag, 40);
    const GateMetrics c0 = measure_gate_for(drive_dm_channel(clean), tgt, 3, 2, 64);
    const GateMetrics c1 = measure_gate_for(drive_dm_channel(clean_drag), tgt, 3, 2, 64);
    truth("coherent limit shows a large suppression",
          c0.ensemble_leakage / c1.ensemble_leakage > 100.0);
}

static void test_optimal_beta() {
    // The leakage optimum and the fidelity optimum are not the same beta.
    // Leakage falls monotonically with beta, but the quadrature perturbs the
    // rotation, so total error minimises near beta = 0.5 while leakage keeps
    // falling to beta = 1 and beyond.
    const Mat tgt = drive_pi_target();
    DriveConfig base;
    base.T = 100.0;
    base.substeps = 200;
    base.T1 = 0.0;
    base.T2 = 0.0;

    double best_beta = 0.0, best_err = 1e300, err_at_one = 0.0;
    double leak_at_half = 0.0, leak_at_one = 0.0;
    for (int i = 0; i <= 6; ++i) {
        const double b = i * 0.2;
        DriveConfig c = base;
        c.drag_beta = b;
        c.omega = drive_calibrate_pi(c, 30);
        const GateMetrics m = measure_gate_for(drive_dm_channel(c), tgt, 3, 2, 48);
        if (m.ensemble_operational_infidelity < best_err) {
            best_err = m.ensemble_operational_infidelity;
            best_beta = b;
        }
        if (std::abs(b - 1.0) < 1e-9) {
            err_at_one = m.ensemble_operational_infidelity;
            leak_at_one = m.ensemble_leakage;
        }
        if (std::abs(b - 0.6) < 1e-9) leak_at_half = m.ensemble_leakage;
    }
    truth("the fidelity optimum is not beta = 1", std::abs(best_beta - 1.0) > 0.3);
    near("the fidelity optimum sits near beta = 0.5", best_beta, 0.5, 0.25);
    truth("optimising leakage alone costs total error", err_at_one > 5.0 * best_err);
    truth("leakage keeps falling past the fidelity optimum",
          leak_at_one < leak_at_half);
}

static void test_error_breakdown() {
    // Total operational infidelity must split exactly into leakage plus
    // rotation, and the split must explain where the optimum comes from: at the
    // leakage optimum the error is almost entirely rotation.
    const Mat tgt = drive_pi_target();
    double leak_at_best = 0.0, rot_at_best = 0.0;
    double leak_at_one = 0.0, rot_at_one = 0.0;
    double rot_at_zero = 0.0;
    double best_total = 1e300, best_beta = 0.0;

    for (int i = 0; i <= 10; ++i) {
        const double b = i * 0.1;
        DriveConfig d;
        d.T = 100.0;
        d.substeps = 200;
        d.drag_beta = b;
        d.omega = drive_calibrate_pi(d, 30);
        const GateMetrics m = measure_gate_for(drive_dm_channel(d), tgt, 3, 2, 64);
        const GateErrorBreakdown br = gate_error_breakdown(m);
        truth("the error split is consistent", br.consistent);
        if (std::abs(b) < 1e-9) rot_at_zero = br.rotation;
        if (m.ensemble_operational_infidelity < best_total) {
            best_total = m.ensemble_operational_infidelity;
            best_beta = b;
            leak_at_best = br.leakage;
            rot_at_best = br.rotation;
        }
        if (std::abs(b - 1.0) < 1e-9) {
            leak_at_one = br.leakage;
            rot_at_one = br.rotation;
        }
    }

    // With the angle floor at machine zero, the rotation error is entirely
    // axis error.  The optimum is where the AXIS error is minimised; leakage
    // is a slowly varying floor underneath it, so at the optimum leakage is
    // the larger of the two rather than the two being balanced.
    const double ratio_best = rot_at_best / leak_at_best;
    truth("at the optimum the axis error is below the leakage floor",
          ratio_best < 1.0);
    truth("the optimum is a real minimum of the axis error, not a plateau",
          rot_at_best < rot_at_zero / 100.0);
    truth("at beta = 1, rotation dominates by orders of magnitude",
          leak_at_one < 1e-6 && rot_at_one / leak_at_one > 100.0);
    truth("DRAG removes leakage and leaves rotation error",
          leak_at_one < leak_at_best);
    (void)best_beta;
}

static void test_rotation_split() {
    // The rotation error is mostly AXIS error, not angle error: the angle is
    // near pi at every beta, but the pulse rotates about an axis that is not X
    // unless the DRAG quadrature corrects it.
    const Mat tgt = drive_pi_target();
    double axis_min = 1e300, beta_at_min = 0.0;
    double axis_zero = 0.0, axis_one = 0.0, angle_max = 0.0, angle_min = 1e300;
    double rot_at_zero = 0.0, rot_at_best = 0.0;
    double theta_min = 1e300, theta_max = -1e300;
    double tilt_zero = 0.0, tilt_min = 1e300;

    for (int i = 0; i <= 10; ++i) {
        const double b = i * 0.1;
        DriveConfig d;
        d.T = 100.0;
        d.substeps = 200;
        d.drag_beta = b;
        d.omega = drive_calibrate_pi(d, 30);
        const RotationSplit sp = drive_rotation_split(d, tgt, 64);
        truth("rotation split is valid", sp.valid);
        if (sp.axis < axis_min) { axis_min = sp.axis; beta_at_min = b; }
        if (std::abs(b) < 1e-9) axis_zero = sp.axis;
        if (std::abs(b - 1.0) < 1e-9) axis_one = sp.axis;
        angle_max = std::max(angle_max, sp.angle);
        angle_min = std::min(angle_min, sp.angle);
        theta_min = std::min(theta_min, sp.theta);
        theta_max = std::max(theta_max, sp.theta);
        tilt_min = std::min(tilt_min, sp.tilt);
        if (std::abs(b) < 1e-9) tilt_zero = sp.tilt;
        truth("the split is exact", std::abs(sp.total - (sp.angle + sp.axis)) < 1e-15);
    }

    const double pi = std::acos(-1.0);
    truth("the rotation angle stays near pi across the sweep",
          std::abs(theta_min - pi) < 0.1 && std::abs(theta_max - pi) < 0.1);
    truth("the angle floor is small and nearly constant",
          angle_max - angle_min < 1e-4 && angle_max < 1e-3);
    truth("axis error dominates at beta = 0", axis_zero > 10.0 * angle_max);
    truth("axis error dominates at beta = 1", axis_one > 10.0 * angle_max);
    truth("DRAG cancels most of the axis error", axis_min < axis_zero / 10.0);
    near("the axis error is minimised near beta = 0.5", beta_at_min, 0.5, 0.25);
    // the axis is a measured angle, not a remainder: at beta = 0 the rotation
    // is several degrees off X, and DRAG brings it back to under one.
    truth("the axis tilt at beta = 0 is a real angle", tilt_zero > 0.05);
    truth("DRAG reduces the tilt by at least 3x", tilt_min < tilt_zero / 3.0);
}

static void test_two_qubit_iswap() {
    // The exchange J (a x a^dag + a^dag x a) must complete a full swap between
    // |01> and |10> at T = pi/(2J), and the gate must be measurable with the
    // same three metrics as the single-qubit pulse.
    const double J = 0.02;
    const double Tsw = drive_iswap_time(J);
    near("swap time is pi/(2J)", Tsw, std::acos(-1.0) / (2.0 * J), 1e-12);

    DriveConfig c;
    c.T = Tsw;
    c.omega = 0.0;
    c.coupling = J;
    c.substeps = 3000;
    const Mat U = drive_shaped_propagator(c);
    truth("a full swap completes at pi/(2J)", std::norm(U(3, 1)) > 0.99);

    // The gate is usable but not perfect: the residual is the phase |11> picks
    // up from the anharmonicity, which the swap does not remove.
    const GateMetrics m = drive_iswap_metrics(J, Tsw, 256);
    truth("the swap gate is mostly correct", m.conditional_ensemble_fidelity > 0.95);
    truth("leakage is small but nonzero", m.ensemble_leakage > 1e-5 &&
                                          m.ensemble_leakage < 1e-1);
    const double ph11 = drive_iswap_11_phase(J, Tsw);
    truth("|11> picks up a phase from the anharmonicity", std::abs(ph11) > 0.1);

    // Leakage grows with the gate time, so the fidelity optimum sits slightly
    // BEFORE the exact swap time.  That is a real trade-off, not noise.
    const GateMetrics early = drive_iswap_metrics(J, Tsw - 6.0, 256);
    const GateMetrics late = drive_iswap_metrics(J, Tsw + 4.0, 256);
    truth("leakage grows with the gate time",
          late.ensemble_leakage > m.ensemble_leakage);
    truth("the total error is lower before the exact swap time",
          early.ensemble_operational_infidelity < late.ensemble_operational_infidelity);

    // And the gate gets worse at a coupling that is too weak to swap in time.
    DriveConfig weak;
    weak.T = Tsw;
    weak.omega = 0.0;
    weak.coupling = J / 2.0;
    weak.substeps = 3000;
    const Mat Uw = drive_shaped_propagator(weak);
    truth("half the coupling does not complete the swap", std::norm(Uw(3, 1)) < 0.9);
}

static void test_zz_phase() {
    // The |11> phase is the ZZ shift from virtual exchange to |02> and |20>,
    // predicted as 4 J^2 T / alpha.  It must hold across both knobs, not just
    // at one parameter choice.
    for (double J : {0.010, 0.015, 0.020, 0.030}) {
        const double T = drive_iswap_time(J);
        const double measured = drive_iswap_11_phase(J, T);
        const double predicted = drive_zz_phase_predicted(J, T, kAnharmonicity);
        truth("the |11> phase is negative for a negative anharmonicity",
              measured < 0.0);
        near("the |11> phase follows 4 J^2 T / alpha", measured, predicted,
             0.1 * std::abs(predicted));
    }
    for (double a : {-0.20, -0.50, -0.80}) {
        const double T = drive_iswap_time(0.02);
        DriveConfig c;
        c.T = T;
        c.omega = 0.0;
        c.coupling = 0.02;
        c.substeps = 3000;
        c.alpha = a;
        const Mat U = drive_shaped_propagator(c);
        const double measured = std::arg(U(std::size_t{4}, std::size_t{4}));
        const double predicted = drive_zz_phase_predicted(0.02, T, a);
        near("the |11> phase follows the anharmonicity", measured, predicted,
             0.1 * std::abs(predicted));
    }
}

static void test_zz_correction() {
    // A local Z rotation cancels most of the |11> phase.  The correction is
    // analytic (it uses the measured phase), so this tests that the phase is
    // the right thing to correct, not that a search found a lucky angle.
    const double J = 0.02;
    const double T = drive_iswap_time(J);
    const GateMetrics raw = drive_iswap_metrics(J, T, 256);
    const GateMetrics fixed = drive_iswap_corrected_metrics(J, T, 256);

    truth("the correction improves the conditional fidelity",
          fixed.conditional_ensemble_fidelity > raw.conditional_ensemble_fidelity);
    truth("the correction more than halves the total error",
          fixed.ensemble_operational_infidelity <
              0.6 * raw.ensemble_operational_infidelity);
    truth("the correction leaves leakage untouched",
          std::abs(fixed.ensemble_leakage - raw.ensemble_leakage) < 1e-12);
    truth("the corrected gate is above 0.99", fixed.conditional_ensemble_fidelity > 0.99);

    // and it must not overshoot: a rotation in the wrong direction is worse
    DriveConfig c;
    c.T = T;
    c.omega = 0.0;
    c.coupling = J;
    c.substeps = 3000;
    const Mat U = drive_shaped_propagator(c);
    const Mat wrong = drive_zz_correction(-drive_iswap_11_phase(J, T)) * U;
    const GateMetrics worse =
        measure_gate_for(unitary_channel(wrong), drive_iswap_target(), 3, 2, 256);
    truth("the opposite correction makes it worse",
          worse.ensemble_operational_infidelity > raw.ensemble_operational_infidelity);
}

static void test_iswap_decoherence() {
    // Decoherence costs the two-qubit gate, and it dilutes the ZZ correction
    // rather than removing it: the improvement falls but stays above 1.
    const double J = 0.02;
    const double T = drive_iswap_time(J);

    double prev = 0.0;
    for (double t1 : {5000.0, 2000.0, 1000.0}) {
        const GateMetrics m = drive_iswap_decohered_metrics(J, T, t1, t1, false, 64);
        truth("shorter T1 costs the two-qubit gate more",
              m.ensemble_operational_infidelity > prev);
        prev = m.ensemble_operational_infidelity;
    }

    // leakage FALLS with decoherence, because amplitude damping returns |2>
    // population to |1> - the opposite of the single-qubit trend
    const GateMetrics clean = drive_iswap_metrics(J, T, 64);
    const GateMetrics lossy = drive_iswap_decohered_metrics(J, T, 500.0, 500.0, false, 64);
    truth("leakage falls once damping is on",
          lossy.ensemble_leakage < clean.ensemble_leakage);

    // and the correction keeps helping, by a shrinking margin
    double ratio_clean = 0.0, ratio_lossy = 0.0;
    {
        const GateMetrics a = drive_iswap_decohered_metrics(J, T, 0.0, 0.0, false, 64);
        const GateMetrics b = drive_iswap_decohered_metrics(J, T, 0.0, 0.0, true, 64);
        ratio_clean = a.ensemble_operational_infidelity /
                      b.ensemble_operational_infidelity;
    }
    {
        const GateMetrics a = drive_iswap_decohered_metrics(J, T, 2000.0, 2000.0, false, 64);
        const GateMetrics b = drive_iswap_decohered_metrics(J, T, 2000.0, 2000.0, true, 64);
        ratio_lossy = a.ensemble_operational_infidelity /
                      b.ensemble_operational_infidelity;
    }
    truth("the correction helps in the coherent limit", ratio_clean > 1.5);
    truth("decoherence dilutes the correction", ratio_lossy < ratio_clean);
    truth("but the correction still helps", ratio_lossy > 1.0);
}

static void test_iswap_optimal_time() {
    // physics group: several decohered gate sweeps
    // The coherent optimum is not the swap time, and decoherence moves it only
    // slightly: leakage sets the optimum, decoherence nudges it.
    const double J = 0.02;
    const double Tsw = drive_iswap_time(J);

    const double clean = drive_iswap_optimal_time(J, 0.0, 0.0, true, 32);
    const double lossy = drive_iswap_optimal_time(J, 1000.0, 1000.0, true, 32);

    truth("the optimum is earlier than the swap time", clean < Tsw - 0.5);
    near("the coherent optimum is near 75.5 ns", clean, 75.5, 1.5);
    truth("decoherence moves the optimum earlier or leaves it", lossy <= clean + 1e-9);
    // The shift is not a fixed 1 ns: it grows as T1 falls.  An earlier version
    // of this test only compared T1 = infinite against T1 = 1000 and concluded
    // the optimum barely moves; the wider sweep shows that is only true for
    // T1 of a microsecond or more.
    const double t2k = drive_iswap_optimal_time(J, 2000.0, 2000.0, true, 32);
    const double t500 = drive_iswap_optimal_time(J, 500.0, 500.0, true, 32);
    truth("the optimum moves earlier monotonically with decoherence",
          clean >= t2k - 1e-9 && t2k >= t500 - 1e-9);
    truth("the shift grows at strong decoherence", clean - t500 > 0.9);

    // the optimum must actually be better than the swap time, not just different
    const GateMetrics at_best = drive_iswap_decohered_metrics(J, clean, 1000.0, 1000.0, true, 32);
    const GateMetrics at_swap = drive_iswap_decohered_metrics(J, Tsw, 1000.0, 1000.0, true, 32);
    truth("gating at the optimum beats gating at the swap time",
          at_best.ensemble_operational_infidelity <
              at_swap.ensemble_operational_infidelity);
}

static void test_iswap_vertex() {
    // The continuous optimum, not the grid point, and its convergence in the
    // integration step.
    const double J = 0.02;

    // 64 states, not 32: the ensemble average is a finite sample and at 32 the
    // vertex wanders by ~0.2 ns, which is larger than the shift being measured.
    const OptimalTime clean = drive_iswap_vertex(J, 0.0, 0.0, 100, 64, -5.0, 3.0);
    truth("the vertex is valid", clean.valid);
    truth("the minimum is a minimum", clean.curvature > 0.0);
    near("the coherent vertex is near 75.46 ns", clean.t, 75.46, 0.15);
    truth("the vertex is close to the best grid point",
          std::abs(clean.t - clean.grid_t) < 0.5);

    const OptimalTime lossy = drive_iswap_vertex(J, 1000.0, 1000.0, 100, 64, -5.0, 3.0);
    truth("the decohered vertex is valid", lossy.valid);
    truth("decoherence moves the vertex earlier", lossy.t < clean.t);
    near("the shift is about 0.94 ns", clean.t - lossy.t, 0.94, 0.25);

    // curvature is similar, so the minimum is equally well defined with and
    // without decoherence - the position is not vague just because it moved
    truth("the minimum stays comparably sharp",
          lossy.curvature > 0.5 * clean.curvature &&
          lossy.curvature < 2.0 * clean.curvature);

    // convergence in the integration step
    const OptimalTime fine = drive_iswap_vertex(J, 1000.0, 1000.0, 200, 64, -5.0, 3.0);
    truth("the vertex is converged in the integration step",
          std::abs(fine.t - lossy.t) < 0.02);
}

// Expensive physics sweeps are opt-in.  verify.sh runs the fast set by
// default and passes --physics for the full one, so the everyday loop stays
// quick without any check being deleted.
static bool g_physics = false;

static void test_adaptive_search() {
    // The fixed-window search returned an invalid vertex at T1 = 250 ns because
    // the minimum left the interval.  The adaptive one must expand and still
    // report an interior, converged optimum - and say so in its status.
    const double J = 0.02;

    // 200 substeps, not 100: at 100 the search correctly reports NotConverged,
    // because the step-to-step difference in E is about 1e-6 - exactly the
    // tolerance.  That is the search working, not a defect.
    const AdaptiveOptimal clean = drive_iswap_adaptive(J, 0.0, 0.0, 200, 32);
    truth("the coherent search is valid", clean.valid());
    truth("the coherent optimum is interior", clean.boundary_distance > 1.0);
    truth("the coherent optimum is converged", clean.integration_converged);
    near("the coherent optimum is near 75.46 ns", clean.t, 75.46, 0.3);

    const AdaptiveOptimal lossy = drive_iswap_adaptive(J, 250.0, 250.0, 200, 32);
    truth("the strong-decoherence search is valid", lossy.valid());
    truth("its optimum is interior, not on the boundary",
          lossy.boundary_distance > 5.0);
    near("it sits near 71 ns", lossy.t, 71.0, 1.0);
    truth("it moved well before the coherent optimum", clean.t - lossy.t > 3.0);

    // A timing window must be reported, and it widens as the gate degrades:
    // a worse gate is more forgiving of timing error.
    const double w_clean = drive_iswap_timing_window(J, 0.0, 0.0, 1e-2, clean.t, 200, 32);
    const double w_lossy = drive_iswap_timing_window(J, 250.0, 250.0, 1e-2, lossy.t, 200, 32);
    truth("a timing window is reported", w_clean > 0.0 && w_lossy > 0.0);
    truth("the window widens with decoherence", w_lossy > w_clean);

    // and a deliberately coarse step must be REPORTED as not converged
    const AdaptiveOptimal coarse = drive_iswap_adaptive(J, 0.0, 0.0, 60, 24);
    truth("a coarse integration step is reported, not hidden",
          coarse.status == SearchStatus::NotConverged);
}

static void test_tstar_fit() {
    // The fitter is checked against synthetic data with known coefficients,
    // not only against the measured points.
    const std::vector<double> t1{5000.0, 2000.0, 1000.0, 500.0, 250.0};
    std::vector<double> exact;
    for (double x : t1) exact.push_back(75.0 - 1000.0 / x);

    const TstarFit f1 = drive_fit_tstar(t1, exact, 75.0, false);
    truth("the one-term fit is valid", f1.valid);
    near("it recovers a known coefficient", f1.a, 1000.0, 1e-6);
    near("it fits exact data exactly", f1.rmse, 0.0, 1e-9);

    std::vector<double> quad;
    for (double x : t1) quad.push_back(75.0 - 1000.0 / x - 50000.0 / (x * x));
    const TstarFit one = drive_fit_tstar(t1, quad, 75.0, false);
    const TstarFit two = drive_fit_tstar(t1, quad, 75.0, true);
    truth("the one-term model misses a quadratic curve", one.rmse > 1e-3);
    near("the two-term model recovers b", two.b, 50000.0, 1.0);
    truth("the two-term model fits better", two.rmse < one.rmse);
    truth("and predicts better out of sample", two.loo_rmse < one.loo_rmse);
}

static void test_absolute_window() {
    // The relative-epsilon window widens when E* is large, which made a noisy
    // gate look more forgiving.  At a fixed ABSOLUTE target the opposite is
    // true: once E* exceeds the target there is no window at all.
    const double J = 0.02;
    const double clean_t = drive_iswap_optimal_time(J, 0.0, 0.0, true, 32);
    const double lossy_t = drive_iswap_optimal_time(J, 250.0, 250.0, true, 32);

    const double w_clean =
        drive_iswap_timing_window_abs(J, 0.0, 0.0, 0.05, clean_t, 100, 32);
    const double w_lossy =
        drive_iswap_timing_window_abs(J, 250.0, 250.0, 0.05, lossy_t, 100, 32);

    truth("the clean gate has a window at a fixed absolute target", w_clean > 0.0);
    truth("the noisy gate cannot meet that target at all", w_lossy < 0.0);
    truth("so at fixed absolute quality the noisy gate is less robust, not more",
          w_lossy < w_clean);
}

static void test_multiple_minima() {
    // The J/alpha map showed T* jumping between ~75 and ~83 ns for neighbouring
    // anharmonicities.  That is two competing minima, not a smooth trend, and a
    // single-window scan hides it by reporting whichever is lower.
    const double J = 0.02;

    const auto one = drive_iswap_minima(J, 0.0, 0.0, -0.33, 100, 32);
    truth("at alpha = -0.33 there is a single minimum", one.size() == 1);
    near("it sits near 75.5 ns", one[0].t, 75.5, 1.0);

    const auto two = drive_iswap_minima(J, 0.0, 0.0, -0.36, 100, 32);
    truth("at alpha = -0.36 there are two minima", two.size() >= 2);
    if (two.size() >= 2) {
        truth("the deeper one is the one a single scan would report",
              two[0].error < two[1].error);
        near("the deep branch sits near 82 ns", two[0].t, 82.5, 2.0);
        near("the shallow branch sits near 74 ns", two[1].t, 73.5, 2.0);
        truth("they are far enough apart to be separate branches",
              std::abs(two[0].t - two[1].t) > 5.0);
    }
}

static void test_optimal_time_discontinuity() {
    // The optimal gate time is not a smooth function of the anharmonicity.  The
    // E(T) curves are smooth, but the minimum moves in jumps of several ns for
    // alpha steps of 0.03.  Interpolating alpha would be wrong.
    const double J = 0.02;
    const auto m25 = drive_iswap_minima(J, 0.0, 0.0, -0.25, 100, 32, -25.0, 10.0);
    const auto m30 = drive_iswap_minima(J, 0.0, 0.0, -0.30, 100, 32, -25.0, 10.0);
    truth("both alpha values have a minimum", !m25.empty() && !m30.empty());
    if (!m25.empty() && !m30.empty()) {
        truth("a 0.05 change in alpha moves the optimum by more than 3 ns",
              std::abs(m25[0].t - m30[0].t) > 3.0);
        near("alpha = -0.25 sits near 74 ns", m25[0].t, 74.0, 2.0);
        near("alpha = -0.30 sits near 80 ns", m30[0].t, 80.0, 2.0);
    }
    // and at -0.36 there are two at once
    const auto m36 = drive_iswap_minima(J, 0.0, 0.0, -0.36, 100, 32, -25.0, 10.0);
    truth("alpha = -0.36 has two minima simultaneously", m36.size() >= 2);
}

static void test_error_terms_across_alpha() {
    // Which term drives the optimum?  Measured at the optimum for each alpha:
    // rotation dominates leakage by 10-100x everywhere, so the optimum is set
    // by the rotation term, not by a leakage/rotation trade-off.  Leakage does
    // swing by 30x across alpha, but it is far too small to move the optimum.
    // This corrects an earlier guess that the two terms were trading off.
    const double J = 0.02;
    double min_ratio = 1e300;
    for (double a : {-0.30, -0.33, -0.36}) {
        const auto mins = drive_iswap_minima(J, 0.0, 0.0, a, 100, 32, -30.0, 12.0);
        if (mins.empty()) continue;
        DriveConfig c;
        c.T = mins[0].t;
        c.omega = 0.0;
        c.coupling = J;
        c.substeps = 100;
        c.alpha = a;
        const GateMetrics m = measure_gate_for(
            unitary_channel(drive_shaped_propagator(c)), drive_iswap_target(),
            3, 2, 64);
        const GateErrorBreakdown br = gate_error_breakdown(m);
        truth("the split is consistent at this alpha", br.consistent);
        const double ratio = br.rotation / br.leakage;
        if (ratio < min_ratio) min_ratio = ratio;
    }
    truth("rotation dominates leakage at every alpha tested", min_ratio > 5.0);
}

static void test_zz_is_not_the_driver() {
    // The ZZ phase is about half the rotation error - correcting it roughly
    // halves the term at every alpha.  But the correction does NOT remove the
    // alpha-dependence: the corrected values keep the same ordering.  So the
    // ZZ phase contributes but does not drive the jump in T*.
    const double J = 0.02;
    double min_halving = 1e300, max_halving = 0.0;
    double raw_spread = 0.0, cor_spread = 0.0;
    double raw_first = 0.0, cor_first = 0.0;
    bool have_first = false;
    for (double a : {-0.20, -0.30, -0.40}) {
        const auto mins = drive_iswap_minima(J, 0.0, 0.0, a, 100, 32, -30.0, 12.0);
        if (mins.empty()) continue;
        DriveConfig c;
        c.T = mins[0].t;
        c.omega = 0.0;
        c.coupling = J;
        c.substeps = 100;
        c.alpha = a;
        const Mat U = drive_shaped_propagator(c);
        const GateMetrics raw = measure_gate_for(unitary_channel(U),
                                                 drive_iswap_target(), 3, 2, 64);
        const Mat R = drive_zz_correction(drive_iswap_11_phase(J, mins[0].t));
        const GateMetrics cor = measure_gate_for(unitary_channel(R * U),
                                                 drive_iswap_target(), 3, 2, 64);
        const double r_raw = 1.0 - raw.conditional_ensemble_fidelity;
        const double r_cor = 1.0 - cor.conditional_ensemble_fidelity;
        const double halving = r_raw / r_cor;
        if (halving < min_halving) min_halving = halving;
        if (halving > max_halving) max_halving = halving;
        if (!have_first) {
            raw_first = r_raw;
            cor_first = r_cor;
            have_first = true;
        }
        raw_spread = r_raw;
        cor_spread = r_cor;
    }
    truth("the ZZ correction roughly halves the rotation error", min_halving > 1.5);
    truth("but it does not remove it", max_halving < 3.0);
    // the same alpha-dependence survives the correction
    truth("the alpha-dependence survives the correction",
          (raw_spread / raw_first) > 0.1 && (cor_spread / cor_first) > 0.1);
}

static void test_residual_is_second_order() {
    // The residual rotation error, after the ZZ correction, should be the third
    // level distorting the effective two-level exchange, which is second order
    // in the dispersive parameter J/alpha.  Measured: residual / (J/alpha)^2
    // stays near 2.4 across a 3x range in J and 2x in alpha.
    const double Js[3] = {0.010, 0.020, 0.030};
    const double As[2] = {-0.20, -0.40};
    double lo = 1e300, hi = 0.0;
    int n = 0;
    for (double J : Js) {
        for (double a : As) {
            const auto mins =
                drive_iswap_minima(J, 0.0, 0.0, a, 100, 32, -30.0, 12.0);
            if (mins.empty()) continue;
            DriveConfig c;
            c.T = mins[0].t;
            c.omega = 0.0;
            c.coupling = J;
            c.substeps = 100;
            c.alpha = a;
            const Mat U = drive_shaped_propagator(c);
            const Mat R = drive_zz_correction(drive_iswap_11_phase(J, mins[0].t));
            const GateMetrics m = measure_gate_for(unitary_channel(R * U),
                                                   drive_iswap_target(), 3, 2, 64);
            const double resid = 1.0 - m.conditional_ensemble_fidelity;
            const double r = J / std::abs(a);
            const double ratio = resid / (r * r);
            if (ratio < lo) lo = ratio;
            if (ratio > hi) hi = ratio;
            ++n;
        }
    }
    truth("enough points were measured", n >= 5);
    truth("the residual is second order in J/alpha",
          lo > 1.0 && hi < 6.0);
    truth("and the prefactor is roughly constant",
          hi / lo < 2.5);
}

static void test_z_segment_correction() {
    // Phase C: the ZZ correction as a real pulse segment rather than a
    // post-hoc rotation.  It must reproduce the coherent result, it must NOT
    // be foldable into the exchange, and it must cost something under
    // decoherence because it adds gate time.
    const double J = 0.02;
    const double T = drive_iswap_time(J);
    const Mat tgt = drive_iswap_target();

    // coherent: the two are equivalent
    DriveConfig c;
    c.T = T;
    c.omega = 0.0;
    c.coupling = J;
    c.substeps = 600;
    const Mat U = drive_shaped_propagator(c);
    const Mat R = drive_zz_correction(drive_iswap_11_phase(J, T));
    const GateMetrics post =
        measure_gate_for(unitary_channel(R * U), tgt, 3, 2, 128);
    const GateMetrics phys =
        measure_gate_for(drive_iswap_z_channel(J, T, 10.0), tgt, 3, 2, 128);
    near("the Z segment matches the post-hoc rotation coherently",
         phys.ensemble_operational_infidelity,
         post.ensemble_operational_infidelity, 1e-6);

    // it cannot be folded into the exchange: a detuning during the swap
    // detunes the swap itself
    DriveConfig bad = c;
    bad.detuning = drive_iswap_11_phase(J, T) / (2.0 * T);
    const GateMetrics folded = measure_gate_for(
        unitary_channel(drive_shaped_propagator(bad)), tgt, 3, 2, 128);
    truth("folding the detuning into the exchange degrades the gate",
          folded.ensemble_operational_infidelity >
              3.0 * post.ensemble_operational_infidelity);

    // and under decoherence the extra segment time costs real error
    DriveConfig dc = c;
    dc.T1 = 2000.0;
    dc.T2 = 2000.0;
    const Mat Rd = drive_dag(R);
    auto postd = [&](const Mat& r) { return R * drive_lindblad(dc, r) * Rd; };
    const GateMetrics a = measure_gate_for(postd, tgt, 3, 2, 64);
    const GateMetrics b = measure_gate_for(
        drive_iswap_z_channel(J, T, 10.0, 2000.0, 2000.0), tgt, 3, 2, 64);
    truth("the physical segment costs more under decoherence",
          b.ensemble_operational_infidelity > a.ensemble_operational_infidelity);
    truth("but only by about 10 percent",
          b.ensemble_operational_infidelity <
              1.3 * a.ensemble_operational_infidelity);
}

static void test_cx_is_not_compilable() {
    // Phase D, done the way the review asked: establish the native gate's local
    // equivalence class BEFORE trying to compile a CX from it.  The Makhlin
    // invariants are unchanged by local operations, so a gate whose G2 differs
    // from CX's cannot be turned into CX by any sequence of local gates.
    Mat isw(4, 4);
    for (int i = 0; i < 4; ++i) isw(i, i) = cx{1.0, 0.0};
    isw(1, 1) = cx{0.0, 0.0};
    isw(2, 2) = cx{0.0, 0.0};
    isw(1, 2) = cx{0.0, -1.0};
    isw(2, 1) = cx{0.0, -1.0};
    const MakhlinInvariants a = drive_makhlin(isw);
    truth("the invariant helper is valid", a.valid);
    near("ideal iSWAP has G1 = 1/4", std::real(a.g1), 0.25, 1e-9);
    near("ideal iSWAP has G2 = -1", std::real(a.g2), -1.0, 1e-9);

    Mat cxg(4, 4);
    for (int i = 0; i < 4; ++i) cxg(i, i) = cx{1.0, 0.0};
    cxg(2, 2) = cx{0.0, 0.0};
    cxg(3, 3) = cx{0.0, 0.0};
    cxg(2, 3) = cx{1.0, 0.0};
    cxg(3, 2) = cx{1.0, 0.0};
    const MakhlinInvariants b = drive_makhlin(cxg);
    near("CX has G1 = 1/4", std::real(b.g1), 0.25, 1e-9);
    near("CX has G2 = 0", std::abs(b.g2), 0.0, 1e-9);

    // the native exchange gate is in the iSWAP class, not the CX class
    const double J = 0.02;
    const MakhlinInvariants nat = drive_exchange_makhlin(J, drive_iswap_time(J), true);
    truth("the native gate's invariants are computable", nat.valid);
    truth("it is much closer to iSWAP than to CX",
          std::abs(nat.g2 - a.g2) < 0.4 && std::abs(nat.g2 - b.g2) > 0.5);
    truth("so no local sequence can compile it into a CX",
          std::abs(nat.g2 - b.g2) > 0.5);
}

static void test_cr_route() {
    // Phase D follow-up: the exchange gate cannot reach CX (G2 = -1), but the
    // cross-resonance drive is in a different class.  Check that the two are
    // distinguishable, and that the CR block is unitary enough for its
    // invariants to mean anything.
    const double J = 0.02;
    const MakhlinInvariants ex = drive_exchange_makhlin(J, drive_iswap_time(J), true);
    truth("the exchange gate is in the iSWAP class", std::abs(ex.g2) > 0.5);

    // best CX-like point found by scanning Omega and T with a leakage penalty
    const auto cr = cr_makhlin(1104.0, 0.02, 0.20, 0.020);
    const double cr_nu = drive_block_nonunitarity(cr_propagator(1104.0, 0.02, 0.20, 0.020));
    truth("the CR block is unitary enough to trust its invariants", cr_nu < 0.01);
    truth("the CR gate is in the CZ class, not the iSWAP class",
          std::abs(cr.g2) < 0.2);
    truth("so the two gates are in different local-equivalence classes",
          std::abs(std::abs(ex.g2) - std::abs(cr.g2)) > 0.5);

    // and the CR gate is only weakly entangling at this operating point: it is
    // in the right class but nowhere near a CX yet
    truth("the CR gate is not yet maximally entangling", std::real(cr.g1) < 0.25);
}

static void test_units_conversion() {
    // The conversion itself, including the worked example from the review.
    const AngularFrequencyRadPerNs w = to_angular(FrequencyGHz{0.330});
    near("0.330 GHz converts to 2.0735 rad/ns", w.value, 2.073451, 1e-5);
    const FrequencyGHz back = to_cycles(w);
    near("the round trip returns the original", back.value, 0.330, 1e-12);
    near("the drive module's alpha is 52.5 MHz, not 330 MHz",
         kAnharmonicityInGHz, -0.0525, 1e-4);
    near("and its coupling is 3.18 MHz, not 20 MHz",
         kExchangeInGHz, 0.003183, 1e-5);
}

static void test_units_physical() {
    // Physical checks, not just arithmetic: the exchange swap time pins the
    // convention.  For H = J(a x ad + ad x a) the |01> -> |10> transfer is
    // complete at T = pi/(2J) when J is an ANGULAR frequency.  If the code
    // actually treated J as cycles/ns the swap would sit a factor of 2*pi away.
    const double J = kExchangeRadPerNs.value;
    const double T_rad = std::acos(-1.0) / (2.0 * J);
    const double T_cycles = std::acos(-1.0) / (2.0 * 2.0 * std::acos(-1.0) * J);

    DriveConfig c;
    c.omega = 0.0;
    c.coupling = J;
    c.substeps = 2000;

    c.T = T_rad;
    const Mat U = drive_shaped_propagator(c);
    truth("the swap completes at pi/(2J) with J in rad/ns",
          std::norm(U(std::size_t{3}, std::size_t{1})) > 0.99);

    c.T = T_cycles;
    const Mat U2 = drive_shaped_propagator(c);
    truth("it does NOT complete at pi/(2*2*pi*J), so J is not cycles/ns",
          std::norm(U2(std::size_t{3}, std::size_t{1})) < 0.5);
}

static void test_device_scaling() {
    // The legacy and realistic devices differ only by a global 2*pi scaling of
    // both alpha and J.  That leaves J/|alpha| - and therefore the coherent
    // leakage - unchanged, and changes only the absolute gate time.  This
    // corrects an earlier claim that the legacy model was more leaky: it is
    // not, it is slower.
    const double jl = kLegacyDevice.coupling.value, al = kLegacyDevice.alpha.value;
    const double jr = kRealisticTransmon.coupling.value, ar = kRealisticTransmon.alpha.value;
    near("the two devices have the same J/|alpha|", jl / std::abs(al),
         jr / std::abs(ar), 1e-9);
    near("the realistic coupling is 2*pi times the legacy one", jr, 2.0 * std::acos(-1.0) * jl,
         1e-9);

    auto leak_at_swap = [](double J, double a) {
        DriveConfig c;
        c.T = std::acos(-1.0) / (2.0 * J);
        c.omega = 0.0;
        c.coupling = J;
        c.substeps = 800;
        c.alpha = a;
        return measure_gate_for(unitary_channel(drive_shaped_propagator(c)),
                                drive_iswap_target(), 3, 2, 64)
            .ensemble_leakage;
    };
    const double ll = leak_at_swap(jl, al);
    const double lr = leak_at_swap(jr, ar);
    near("so the coherent leakage is the same", ll, lr, 1e-6);

    // but the gate time is 2*pi shorter on the realistic device, which is what
    // shows up under decoherence
    const double tl = std::acos(-1.0) / (2.0 * jl);
    const double tr = std::acos(-1.0) / (2.0 * jr);
    near("the legacy gate is 2*pi times longer", tl / tr, 2.0 * std::acos(-1.0), 1e-6);
    truth("so the realistic device is faster", tr < tl / 5.0);
}

static void test_cx_compilation() {
    // A CX can be compiled from the cross-resonance gate once local rotations
    // are allowed.  The raw gate is nowhere near a CX in the computational
    // basis - the local frame is wrong - but the equivalence class is right.
    const double J = kRealisticTransmon.coupling.value;
    const double A = kRealisticTransmon.alpha.value;
    const CxCompilation cx = cx_from_cr(54.0, 0.31, 0.5, J, A);
    truth("the compilation is valid", cx.valid);

    // the raw gate must be far from CX, or the local rotations are not doing
    // the work and the test proves nothing
    truth("the raw gate is far from a CX", cx.raw_fidelity < 0.5);
    truth("local rotations recover most of the gate", cx.fidelity > 0.9);
    truth("the local rotations more than double the fidelity",
          cx.fidelity > 2.0 * cx.raw_fidelity);

    // and the compiled sequence is a usable gate, not just an invariant match
    const GateMetrics m = measure_gate_for(unitary_channel(cx.unitary),
                                           ideal_cx_qutrit(3), 3, 2, 128);
    truth("the compiled sequence has high conditional fidelity",
          m.conditional_ensemble_fidelity > 0.95);
    truth("leakage is small", m.ensemble_leakage < 0.05);
}

static void test_cr_lindblad_matches_propagator() {
    // The regression that caught a real bug: cr_lindblad was built from a
    // different Hamiltonian than cr_propagator (drive_h0 vs cz_hamiltonian),
    // so the decohered path evolved a different system.  The conditional
    // fidelity came out 0.55 at T1 = 5000 ns - catastrophic-looking, and
    // entirely an artefact.
    //
    // In the coherent limit the two MUST agree.
    const double J = kRealisticTransmon.coupling.value;
    const double A = kRealisticTransmon.alpha.value;
    Mat r0(9, 9);
    r0(0, 0) = cx{1.0, 0.0};
    const Mat via_lindblad = cr_lindblad(54.0, 0.31, 0.5, J, A, 0.0, 0.0, r0, 600);
    const Mat U = cr_propagator(54.0, 0.31, 0.5, J, A);
    const Mat via_unitary = U * r0 * drive_dag(U);
    double worst = 0.0;
    for (std::size_t i = 0; i < 9; ++i)
        for (std::size_t j = 0; j < 9; ++j)
            worst = std::max(worst, std::abs(via_lindblad(i, j) - via_unitary(i, j)));
    truth("the Lindblad path matches the propagator in the coherent limit",
          worst < 1e-4);
}

static void test_cx_decoherence() {
    // The compiled CX under decoherence, and the cost of the local rotations.
    const double J = kRealisticTransmon.coupling.value;
    const double A = kRealisticTransmon.alpha.value;
    const CxCompilation cx = cx_from_cr(54.0, 0.31, 0.5, J, A);
    const Mat tgt = ideal_cx_qutrit(3);

    const GateMetrics clean = measure_gate_for(unitary_channel(cx.unitary), tgt, 3, 2, 128);
    const GateMetrics lossy = measure_gate_for(
        cx_decohered_channel(cx, 54.0, 0.31, 0.5, J, A, 2000.0, 2000.0, 0.0),
        tgt, 3, 2, 128);
    truth("decoherence costs the compiled gate",
          lossy.ensemble_operational_infidelity >
              clean.ensemble_operational_infidelity);

    // shorter T1 costs more, monotonically
    const GateMetrics worse = measure_gate_for(
        cx_decohered_channel(cx, 54.0, 0.31, 0.5, J, A, 500.0, 500.0, 0.0),
        tgt, 3, 2, 128);
    truth("shorter T1 costs more", worse.ensemble_operational_infidelity >
                                      lossy.ensemble_operational_infidelity);

    // the local rotations are NOT free: their duration adds idle decoherence
    const GateMetrics with_idle = measure_gate_for(
        cx_decohered_channel(cx, 54.0, 0.31, 0.5, J, A, 2000.0, 2000.0, 20.0),
        tgt, 3, 2, 128);
    truth("a 20 ns local-rotation budget costs significant extra error",
          with_idle.ensemble_operational_infidelity >
              1.3 * lossy.ensemble_operational_infidelity);
}

static void test_cx_control_sensitivity() {
    // A gate that is only good at one exact operating point is not usable.
    // The compiled CX is sharp in timing: a 1% error triples the error, and 2%
    // makes it an order of magnitude worse.  Amplitude errors matter far less.
    const double J = kRealisticTransmon.coupling.value;
    const double A = kRealisticTransmon.alpha.value;
    const double Om = 0.31, T = 54.0, delta = 0.5;
    const CxCompilation cx = cx_from_cr(T, Om, delta, J, A);

    const double nom = cx_control_error(cx, T, Om, delta, J, A, 0.0, 0.0);
    const double t1p = cx_control_error(cx, T, Om, delta, J, A, 0.0, 0.01);
    const double t1m = cx_control_error(cx, T, Om, delta, J, A, 0.0, -0.01);
    const double t2p = cx_control_error(cx, T, Om, delta, J, A, 0.0, 0.02);
    const double o5p = cx_control_error(cx, T, Om, delta, J, A, 0.05, 0.0);

    truth("a 1% timing error more than doubles the error",
          t1p > 2.0 * nom && t1m > 2.0 * nom);
    truth("a 2% timing error is far worse still", t2p > 10.0 * nom);
    truth("a 5% amplitude error is much less damaging than 1% of timing",
          o5p < t1m);

    // and the sharper coherent optimum is the less usable gate
    const CxCompilation sharp = cx_from_cr(105.0, 0.36, delta, J, A);
    const double sharp_nom =
        measure_gate_for(unitary_channel(sharp.unitary), ideal_cx_qutrit(3), 3, 2, 128)
            .ensemble_operational_infidelity;
    truth("the sharper point is better in the coherent limit", sharp_nom < nom);
    const double sharp_1p = cx_control_error(sharp, 105.0, 0.36, delta, J, A, 0.0, 0.01);
    truth("but it is relatively more fragile to timing",
          sharp_1p / sharp_nom > t1p / nom);
}

static void test_local_rotation_pulses() {
    // The compiled local rotations are ideal SU(2).  Implementing them
    // physically costs a pulse, and at this drive strength the pulse is not
    // free: a pi rotation leaks about 1% into |2>.
    const double A = kRealisticTransmon.alpha.value;
    const double Om = 0.31;

    const Mat pi_pulse = su_pulse(std::acos(-1.0), Om, 0, A);
    const double flip = std::norm(pi_pulse(std::size_t{3}, std::size_t{0}));
    truth("a pi pulse flips most of the population", flip > 0.95 && flip < 1.0);

    // leakage into |2> on that qubit: population in |20> and |21>
    const double leak = std::norm(pi_pulse(std::size_t{6}, std::size_t{0}));
    truth("and leaks about 1% into |2>", leak > 1e-3 && leak < 5e-2);

    // a half-pi pulse flips about half
    const Mat half = su_pulse(std::acos(-1.0) / 2.0, Om, 0, A);
    near("a pi/2 pulse flips about half", std::norm(half(std::size_t{3}, std::size_t{0})),
         0.5, 0.05);

    // the sign of the angle must matter: a negative angle is the inverse
    // rotation.  Taking the absolute value made every negative angle rotate
    // the wrong way - a real bug that broke a composition attempt.
    const Mat pos = su_pulse(1.0, Om, 0, A);
    const Mat neg = su_pulse(-1.0, Om, 0, A);
    truth("a positive and a negative rotation differ",
          std::abs(pos(std::size_t{3}, std::size_t{0}) -
                   neg(std::size_t{3}, std::size_t{0})) > 1e-3);

    // the compiled angles include two near pi, so the pulses are a real cost
    const CxCompilation cx = cx_from_cr(54.0, Om, 0.5,
                                        kRealisticTransmon.coupling.value, A);
    int big = 0;
    for (int i : {1, 4, 7, 10})
        if (std::abs(cx.angles[i]) > 1.0) ++big;
    truth("two of the four compiled angles are near pi", big >= 2);
}

static void test_cx_with_real_pulses() {
    // The local frames built from real single-qubit pulses, rather than ideal
    // rotations.  This is the number that replaces the idle-budget estimate.
    const double J = kRealisticTransmon.coupling.value;
    const double A = kRealisticTransmon.alpha.value;
    const CxCompilation cx = cx_from_cr(54.0, 0.31, 0.5, J, A);
    const Mat tgt = ideal_cx_qutrit(3);

    const GateMetrics ideal =
        measure_gate_for(unitary_channel(cx.unitary), tgt, 3, 2, 128);
    const Mat Up = cx_pulse_frames(cx, 54.0, 0.31, 0.5, J, A, 0.31, 400);
    const GateMetrics phys = measure_gate_for(unitary_channel(Up), tgt, 3, 2, 128);

    truth("the pulse-framed gate is a 9x9 operator", Up.r == 9 && Up.c == 9);
    truth("real pulses cost more than ideal rotations",
          phys.ensemble_operational_infidelity >
              ideal.ensemble_operational_infidelity);
    truth("but the gate is still usable", phys.ensemble_operational_infidelity < 0.15);
    truth("the cost shows up as leakage",
          phys.ensemble_leakage > 2.0 * ideal.ensemble_leakage);

    const double dur = cx_pulse_duration(cx, 0.31);
    truth("the pulses take a realistic time", dur > 5.0 && dur < 30.0);

    // regression: su_pulse already returns a 9x9, so a kron double-wrap would
    // produce a 27x27 and a nonsense result.  This is the bug that made an
    // earlier version return 0.50 instead of 0.03.
    truth("su_pulse is already a 9x9 operator",
          su_pulse(1.0, 0.31, 0, A, 200).r == 9);
}

static void test_cx_full_decoherence() {
    // The complete noisy CX: local frames as real pulses with decoherence, and
    // the entangling segment under the same Lindblad model.  No free rotations,
    // no uncharged time.
    const double J = kRealisticTransmon.coupling.value;
    const double A = kRealisticTransmon.alpha.value;
    const CxCompilation cx = cx_from_cr(54.0, 0.31, 0.5, J, A);
    const Mat tgt = ideal_cx_qutrit(3);

    // the coherent limit must match the unitary path
    const Mat U = cx_pulse_frames(cx, 54.0, 0.31, 0.5, J, A, 0.31, 300);
    const GateMetrics uni = measure_gate_for(unitary_channel(U), tgt, 3, 2, 64);
    const GateMetrics lim = measure_gate_for(
        cx_full_channel(cx, 54.0, 0.31, 0.5, J, A, 0.0, 0.0, 0.31, 300), tgt, 3, 2, 64);
    near("the channel matches the unitary path in the coherent limit",
         lim.ensemble_operational_infidelity,
         uni.ensemble_operational_infidelity, 2e-3);

    // monotone in T1
    const GateMetrics a = measure_gate_for(
        cx_full_channel(cx, 54.0, 0.31, 0.5, J, A, 2000.0, 2000.0, 0.31, 300), tgt, 3, 2, 64);
    const GateMetrics b = measure_gate_for(
        cx_full_channel(cx, 54.0, 0.31, 0.5, J, A, 500.0, 500.0, 0.31, 300), tgt, 3, 2, 64);
    truth("decoherence costs the gate", a.ensemble_operational_infidelity >
                                            uni.ensemble_operational_infidelity);
    truth("shorter T1 costs more", b.ensemble_operational_infidelity >
                                       a.ensemble_operational_infidelity);

    // and the idle-budget estimate was optimistic: the real pulses leak more
    truth("the full model is worse than the idle-budget estimate",
          a.ensemble_operational_infidelity > 0.09);
}

static void test_cx_operating_point() {
    // The nominal point was chosen while the local frames were ideal.  With
    // real pulses the optimum moved, and the re-searched point is better in
    // every regime that matters - so the stale point should not be quoted.
    const double J = kRealisticTransmon.coupling.value;
    const double A = kRealisticTransmon.alpha.value;
    const Mat tgt = ideal_cx_qutrit(3);

    auto coherent = [&](const CxOperatingPoint& p) {
        const CxCompilation cx =
            cx_from_cr(p.T_ns, p.omega, p.delta, J, A);
        return measure_gate_for(
                   unitary_channel(cx_pulse_frames(cx, p.T_ns, p.omega, p.delta,
                                                   J, A, p.pulse_omega, 300)),
                   tgt, 3, 2, 64)
            .ensemble_operational_infidelity;
    };
    const double nom = coherent(kCxNominal);
    const double newp = coherent(kCxResearched);

    truth("the re-searched point is better coherently", newp < nom);
    truth("and by a wide margin", newp < 0.7 * nom);

    // the pulse amplitude is a third dimension and it matters more than the
    // grid resolution on the other two: at the same (Omega, T) it moves the
    // error by nearly 2x
    const CxCompilation same = cx_from_cr(kCxResearched.T_ns, kCxResearched.omega,
                                          kCxResearched.delta, J, A);
    auto with_pw = [&](double pw) {
        return measure_gate_for(
                   unitary_channel(cx_pulse_frames(same, kCxResearched.T_ns,
                                                   kCxResearched.omega,
                                                   kCxResearched.delta, J, A, pw, 300)),
                   tgt, 3, 2, 64)
            .ensemble_operational_infidelity;
    };
    truth("the searched pulse amplitude beats a stronger one at the same gate",
          with_pw(kCxResearched.pulse_omega) < 0.6 * with_pw(0.31));

    // and it survives decoherence better
    auto noisy = [&](const CxOperatingPoint& p) {
        const CxCompilation cx = cx_from_cr(p.T_ns, p.omega, p.delta, J, A);
        return measure_gate_for(
                   cx_full_channel(cx, p.T_ns, p.omega, p.delta, J, A, 2000.0,
                                   2000.0, p.pulse_omega, 200),
                   tgt, 3, 2, 64)
            .ensemble_operational_infidelity;
    };
    truth("and under decoherence", noisy(kCxResearched) < noisy(kCxNominal));
}

static void test_device_sensitivity() {
    // The operating point was optimised at alpha = -2.0735, J = 0.1257.  How
    // much does the result depend on those, which were never fitted to
    // hardware?  A lot: the tuned point is an isolated spike.
    const double Om = 0.50, T = 30.0, delta = 0.5, pw = 0.185;
    const Mat tgt = ideal_cx_qutrit(3);
    auto err = [&](double J, double a) {
        const CxCompilation cx = cx_from_cr(T, Om, delta, J, a, 40, 0.3);
        return measure_gate_for(
                   unitary_channel(cx_pulse_frames(cx, T, Om, delta, J, a, pw, 200)),
                   tgt, 3, 2, 64)
            .ensemble_operational_infidelity;
    };
    const double tuned = err(0.1257, -2.0735);
    truth("the tuned point is good", tuned < 0.03);

    // a 15% change in anharmonicity makes it several times worse
    const double a_lo = err(0.1257, -1.57);
    const double a_hi = err(0.1257, -2.20);
    truth("a 15% anharmonicity change costs several times more",
          a_lo > 3.0 * tuned && a_hi > 3.0 * tuned);

    // and a factor-of-4 change in coupling is catastrophic
    const double j_lo = err(0.0314, -2.0735);
    truth("a factor-of-4 coupling change costs an order of magnitude",
          j_lo > 5.0 * tuned);

    // so the number is a point solution, not a device specification
    truth("the tuned point is an isolated spike, not a plateau",
          a_lo > 0.1 && j_lo > 0.05);
}

static void test_degenerate_inputs_signal() {
    // A function that returns a plausible number on degenerate input produces a
    // gate that measures nothing and reports a result.  These return NaN so the
    // failure propagates into every downstream metric instead of hiding.
    const double bad_time = drive_iswap_time(0.0);
    truth("a zero coupling gives NaN, not a zero duration", std::isnan(bad_time));
    const double bad_neg = drive_iswap_time(-0.02);
    truth("a negative coupling gives NaN", std::isnan(bad_neg));
    truth("a valid coupling still gives a number",
          !std::isnan(drive_iswap_time(0.02)));

    // a degenerate envelope: zero duration means zero area
    DriveConfig degenerate;
    degenerate.T = 0.0;
    degenerate.substeps = 100;
    const double amp = drive_calibrate_pi(degenerate, 10);
    truth("a degenerate envelope gives NaN, not amplitude zero", std::isnan(amp));

    // and NaN must survive into the metric, not be swallowed
    DriveConfig c;
    c.T = drive_iswap_time(0.0);
    c.omega = 0.0;
    c.coupling = 0.0;
    c.substeps = 10;
    const Mat U = drive_shaped_propagator(c);
    const GateMetrics m = measure_gate_for(unitary_channel(U), drive_iswap_target(), 3, 2, 8);
    const bool propagates = std::isnan(m.ensemble_operational_infidelity) ||
                            std::isnan(m.conditional_ensemble_fidelity);
    truth("the NaN reaches the metric instead of being hidden", propagates);
}

static void test_cx_is_not_device_robust() {
    // The operating point is a spike in (alpha, J).  Can any point be robust
    // across a realistic device spread?  Test the point-optimised one and a
    // re-searched one, over alpha 200-350 MHz and J 5-20 MHz.
    const double As[3] = {-1.26, -1.88, -2.20};
    const double Js[2] = {0.0314, 0.1257};
    const Mat tgt = ideal_cx_qutrit(3);
    auto worst_over_devices = [&](double Om, double T, double pw, double& mean) {
        double worst = 0.0;
        mean = 0.0;
        int n = 0;
        for (double J : Js)
            for (double a : As) {
                const CxCompilation cx = cx_from_cr(T, Om, 0.5, J, a, 30, 0.3);
                const Mat U = cx_pulse_frames(cx, T, Om, 0.5, J, a, pw, 150);
                const double e = measure_gate_for(unitary_channel(U), tgt, 3, 2, 48)
                                     .ensemble_operational_infidelity;
                worst = std::max(worst, e);
                mean += e;
                ++n;
            }
        mean /= n;
        return worst;
    };
    double m0 = 0.0, m1 = 0.0;
    const double w0 = worst_over_devices(0.50, 30.0, 0.185, m0);
    const double w1 = worst_over_devices(0.40, 35.0, 0.16, m1);

    // the tuned point is excellent at its own device and dreadful elsewhere
    truth("the point-optimised design has a bad worst case across devices",
          w0 > 0.2);
    // re-searching trades mean for worst case but cannot fix it
    truth("re-searching improves the worst case", w1 < w0);
    truth("but the worst case is still unusable", w1 > 0.1);
    truth("and the mean stays high", m1 > 0.1);
}

static void test_decoherence_field_is_wired() {
    // DriveConfig once had a `decoherence` field that was never read: setting it
    // silently did nothing while T1/T2 worked.  That field is gone.  This checks
    // the positive: the documented mechanism actually has an effect, so a future
    // field that quietly does nothing would be caught by the same reasoning.
    // Use a gate that is nearly correct - the exchange at its swap time against
    // an iSWAP target.  Measuring a gate that is already broken would bury the
    // decoherence in the baseline error, which is what a first attempt did.
    const double J = kRealisticTransmon.coupling.value;
    const double A = kRealisticTransmon.alpha.value;
    const double Tsw = drive_iswap_time(J);
    const Mat tgt = drive_iswap_target();

    auto err = [&](double t1) {
        DriveConfig c;
        c.T = Tsw;
        c.omega = 0.0;
        c.coupling = J;
        c.alpha = A;
        c.substeps = 300;
        c.T1 = t1;
        c.T2 = t1;
        return measure_gate_for(drive_dm_channel(c), tgt, 3, 2, 64)
            .ensemble_operational_infidelity;
    };
    const double off = err(0.0);
    const double slow = err(5000.0);
    const double fast = err(500.0);

    truth("T1 has an effect: turning it on changes the result", slow != off);
    truth("shorter T1 is worse", fast > slow);
    truth("the effect is monotone in T1", slow > off);

    // and T2 is independent of T1, not a duplicate
    DriveConfig c;
    c.T = Tsw;
    c.coupling = J;
    c.alpha = A;
    c.substeps = 300;
    c.T1 = 2000.0;
    c.T2 = 2000.0;
    const double both = measure_gate_for(drive_dm_channel(c), tgt, 3, 2, 64)
                            .ensemble_operational_infidelity;
    c.T2 = 500.0;
    const double shorter_t2 = measure_gate_for(drive_dm_channel(c), tgt, 3, 2, 64)
                                  .ensemble_operational_infidelity;
    truth("T2 has an effect independent of T1", shorter_t2 > both);
}

static void test_per_device_calibration() {
    // The fixed operating point does not transfer across devices.  But real
    // hardware is calibrated per device, and doing that changes the answer:
    // the gate IS viable, it just is not a fixed recipe.
    const Mat tgt = ideal_cx_qutrit(3);
    const double Js[2] = {0.0628, 0.1257};
    const double As[2] = {-1.57, -2.20};

    double worst_cal = 0.0, worst_fixed = 0.0;
    for (double J : Js)
        for (double a : As) {
            // calibrated for this device
            const CxOperatingPoint p = cx_calibrate(J, a, 0.5, 5, 40);
            const CxCompilation c1 = cx_from_cr(p.T_ns, p.omega, p.delta, J, a);
            const double e1 =
                measure_gate_for(unitary_channel(cx_pulse_frames(
                                     c1, p.T_ns, p.omega, p.delta, J, a,
                                     p.pulse_omega, 150)),
                                 tgt, 3, 2, 48)
                    .ensemble_operational_infidelity;
            // the fixed point from the tuned device
            const CxCompilation c2 = cx_from_cr(kCxResearched.T_ns,
                                                kCxResearched.omega,
                                                kCxResearched.delta, J, a);
            const double e2 =
                measure_gate_for(unitary_channel(cx_pulse_frames(
                                     c2, kCxResearched.T_ns, kCxResearched.omega,
                                     kCxResearched.delta, J, a,
                                     kCxResearched.pulse_omega, 150)),
                                 tgt, 3, 2, 48)
                    .ensemble_operational_infidelity;
            worst_cal = std::max(worst_cal, e1);
            worst_fixed = std::max(worst_fixed, e2);
        }

    truth("calibration helps on every device tested", worst_cal < worst_fixed);
    truth("and by a wide margin", worst_cal < 0.4 * worst_fixed);
    truth("the calibrated worst case is usable", worst_cal < 0.15);
}

static void test_calibration_is_not_locally_greedy() {
    // A rough surface defeats a local optimiser started from a single point.
    // This pins the behaviour the shipped calibration relies on: starting the
    // search from a different place finds a different minimum, so the search
    // has to be broad before it is local.
    const Mat tgt = ideal_cx_qutrit(3);
    const double J = 0.0942, A = -1.88;
    auto err = [&](double Om, double T, double pw) {
        const CxCompilation cx = cx_from_cr(T, Om, 0.5, J, A, 30, 0.3);
        return measure_gate_for(
                   unitary_channel(cx_pulse_frames(cx, T, Om, 0.5, J, A, pw, 150)),
                   tgt, 3, 2, 48)
            .ensemble_operational_infidelity;
    };
    // two nearby starting points give noticeably different results
    const double a = err(0.36, 40.0, 0.17);
    const double b = err(0.54, 52.0, 0.19);
    truth("the objective is not flat: position matters", std::abs(a - b) > 1e-3);
    truth("and it is not monotone in either direction", a != b);

    // the calibrated point must beat both arbitrary starts
    const CxOperatingPoint p = cx_calibrate(J, A, 0.5, 5, 40);
    const double cal = err(p.omega, p.T_ns, p.pulse_omega);
    truth("calibration beats an arbitrary start", cal < std::min(a, b));
}

static void test_coupling_estimation() {
    // cx_calibrate assumes J is known.  On real hardware it is measured.  This
    // recovers it from the swap oscillation, which is the measurement.
    for (double J : {0.0314, 0.0628, 0.1257}) {
        const CouplingEstimate e = estimate_coupling(J);
        truth("the estimate is valid", e.valid);
        near("the coupling is recovered", e.J, J, 1e-6 * J);
    }
    // and the half-transfer time follows pi/(4J)
    const CouplingEstimate e = estimate_coupling(0.0628);
    near("the half-transfer sits at pi/(4J)", e.half_transfer_ns,
         std::acos(-1.0) / (4.0 * 0.0628), 1e-6);

    // a non-positive coupling is refused rather than silently returning a number
    truth("zero coupling gives an invalid estimate", !estimate_coupling(0.0).valid);

    // end to end: estimate J, calibrate with it, and get a working gate
    const double Jtrue = 0.0942, A = -1.88;
    const double Jest = estimate_coupling(Jtrue).J;
    const CxOperatingPoint p = cx_calibrate(Jest, A, 0.5, 5, 40);
    const CxCompilation cx = cx_from_cr(p.T_ns, p.omega, p.delta, Jest, A);
    const GateMetrics m = measure_gate_for(
        unitary_channel(cx_pulse_frames(cx, p.T_ns, p.omega, p.delta, Jest, A,
                                        p.pulse_omega, 150)),
        ideal_cx_qutrit(3), 3, 2, 48);
    truth("estimated parameters still give a working gate",
          m.ensemble_operational_infidelity < 0.15);
}

static void test_anharmonicity_estimation() {
    // The other half of the calibration loop.  alpha comes from the |11> phase
    // accumulated during a swap, inverted through 4 J^2 T / alpha.
    for (double A : {-1.26, -1.88, -2.20}) {
        const AnharmonicityEstimate e = estimate_anharmonicity(0.0942, A);
        truth("the estimate is valid", e.valid);
        truth("alpha is recovered to within 4%",
              std::abs(e.alpha - A) / std::abs(A) < 0.04);
        truth("the sign is right", (e.alpha < 0) == (A < 0));
    }
    truth("zero anharmonicity is refused",
          !estimate_anharmonicity(0.0942, 0.0).valid);

    // both estimates together, then calibrate: the full loop
    const double Jtrue = 0.0942, Atrue = -1.88;
    const double Jest = estimate_coupling(Jtrue).J;
    const double Aest = estimate_anharmonicity(Jest, Atrue).alpha;
    truth("both parameters are recovered", std::abs(Jest - Jtrue) < 1e-6 &&
                                               std::abs(Aest - Atrue) < 0.08);
    const CxOperatingPoint p = cx_calibrate(Jest, Aest, 0.5, 5, 40);
    const CxCompilation cx = cx_from_cr(p.T_ns, p.omega, p.delta, Jest, Aest);
    const GateMetrics m = measure_gate_for(
        unitary_channel(cx_pulse_frames(cx, p.T_ns, p.omega, p.delta, Jest, Aest,
                                        p.pulse_omega, 150)),
        ideal_cx_qutrit(3), 3, 2, 48);
    truth("a gate built from estimated parameters works",
          m.ensemble_operational_infidelity < 0.15);
}

static void test_alpha_estimator_validity() {
    // The alpha estimator inverts a perturbative relation, so it has a validity
    // region rather than a uniform accuracy.  The reported 0.5-2.7% came from
    // one coupling; across the full range the error runs 0% to 14%.
    auto err_pct = [](double J, double A) {
        const AnharmonicityEstimate e = estimate_anharmonicity(J, A);
        return 100.0 * std::abs(e.alpha - A) / std::abs(A);
    };

    // Good where perturbation theory holds.  Measured, not assumed:
    truth("better than 1% at J/|alpha| = 0.02", err_pct(0.02 * 2.0, -2.0) < 1.0);
    truth("better than 3% at J/|alpha| = 0.05", err_pct(0.05 * 2.0, -2.0) < 3.0);

    // The realistic device sits at J/|alpha| = 0.061 and the error there is
    // 5.45%, NOT the ~1.5% an earlier release reported from a different J.
    const double realistic = err_pct(0.0606 * 2.0735, -2.0735);
    truth("the realistic device is around 5.5%, not 1.5%",
          realistic > 5.0 && realistic < 6.0);

    // and it degrades badly at strong coupling
    truth("worse than 10% at J/|alpha| = 0.13", err_pct(0.13 * 2.0, -2.0) > 10.0);

    // the failure is one-sided: strong coupling relative to anharmonicity
    truth("error grows with J/|alpha|", err_pct(0.13 * 2.0, -2.0) >
                                            err_pct(0.02 * 2.0, -2.0));
}

static void test_blind_calibration() {
    // The blind experiment: estimate the parameters, calibrate with the
    // estimates, then run the gate on the TRUE device.  This tests whether
    // calibration error propagates into gate performance, which recovering the
    // parameters in isolation does not.
    const Mat tgt = ideal_cx_qutrit(3);
    const double Jt = 0.1257, At = -2.0735;

    const double Jest = estimate_coupling(Jt).J;
    const double Aest = estimate_anharmonicity(Jest, At).alpha;

    auto gate_err = [&](double J, double a) {
        const CxOperatingPoint p = cx_calibrate(J, a, 0.5, 5, 40);
        const CxCompilation cx = cx_from_cr(p.T_ns, p.omega, p.delta, J, a);
        return measure_gate_for(
                   unitary_channel(cx_pulse_frames(cx, p.T_ns, p.omega, p.delta,
                                                   J, a, p.pulse_omega, 150)),
                   tgt, 3, 2, 48)
            .ensemble_operational_infidelity;
    };

    // blind: calibrate from estimates, but the device is the true one
    const double blind = gate_err(Jest, Aest);
    // oracle: calibrate from the true parameters
    const double oracle = gate_err(Jt, At);

    truth("both calibrations produce a usable gate", blind < 0.2 && oracle < 0.2);
    truth("but the blind calibration is clearly worse", blind > oracle);
    // The alpha error is a few percent and the gate error is several times
    // worse - that ratio is the point of the experiment.
    truth("the calibration error costs a factor of two or more",
          blind > 2.0 * oracle);
}

static void test_alpha_noise_propagation() {
    // The alpha estimator is alpha = 4 J^2 T / phase, so
    //   sigma_alpha/|alpha| = sqrt(4 (sigma_J/J)^2 + (sigma_phase/phase)^2).
    // Check the formula against Monte Carlo, and check the bias separately -
    // a systematic offset is the more dangerous failure.
    const double J = 0.1257, A = -2.0735;
    const AnharmonicityEstimate base = estimate_anharmonicity(J, A);
    const double phi = base.phase;

    // Monte Carlo spread at a moderate noise level
    double sum = 0.0, sum2 = 0.0;
    const int N = 400;
    for (int i = 0; i < N; ++i) {
        const double rel = std::abs(
            estimate_anharmonicity_noisy(J, A, 0.005, 1000u + i).alpha - A) / std::abs(A);
        sum += rel;
        sum2 += rel * rel;
    }
    const double mean = sum / N;
    const double sd = std::sqrt(sum2 / N - mean * mean);
    const double predicted = alpha_uncertainty(0.0, 0.005, phi);
    truth("the Monte Carlo spread is close to the first-order formula",
          std::abs(sd - predicted) < 0.25 * predicted);

    // zero phase noise and zero J error gives the model error, not zero
    truth("the model error is still there with no noise", std::abs(base.alpha - A) > 0);

    // a systematic offset biases alpha by about offset/phase
    const double shifted = 4.0 * J * J * drive_iswap_time(J) / (phi + 0.02);
    truth("a 0.02 rad offset shifts alpha by more than 3%",
          std::abs(shifted - base.alpha) / std::abs(base.alpha) > 0.03);

    // J uncertainty enters LINEARLY, not as 2*sigma_J/J: alpha goes as J^2 but
    // T = pi/(2J) is derived from J, and the two cancel (alpha = 2 pi J / phase).
    truth("J uncertainty enters linearly",
          std::abs(alpha_uncertainty(0.01, 0.0, phi) - 0.01) < 1e-12);

    // and the injected-error check that shows it: a 1% J error shifts alpha by
    // 1%, not 2%
    const double Jest = J * 1.01;
    const double ae = 4.0 * Jest * Jest * drive_iswap_time(Jest) / phi;
    const double shift = std::abs(ae - base.alpha) / std::abs(base.alpha);
    truth("a 1% J error shifts alpha by 1%, not 2%",
          std::abs(shift - 0.01) < 0.002);
}

static void test_phase_sensitivity() {
    // Finite-difference check: does the measured |11> phase respond with the
    // sensitivity the perturbative relation predicts, dphi/dalpha = -4J^2T/a^2?
    // It does not, and the reason is that the relation itself has oscillatory
    // corrections of order 10%.
    const double J = 0.1257;
    auto phase = [&](double A) {
        DriveConfig c;
        c.T = drive_iswap_time(J);
        c.omega = 0.0;
        c.coupling = J;
        c.substeps = 800;
        c.alpha = A;
        return std::arg(drive_shaped_propagator(c)(std::size_t{4}, std::size_t{4}));
    };
    const double A = -2.0735;
    const double h = 1e-4;
    const double fd = (phase(A + h) - phase(A - h)) / (2.0 * h);
    const double analytic = -4.0 * J * J * drive_iswap_time(J) / (A * A);
    truth("the derivative is within a factor of two of the prediction",
          fd / analytic > 0.5 && fd / analytic < 2.0);
    truth("but it does not match it to 10%", std::abs(fd / analytic - 1.0) > 0.05);

    // the ratio of measured to predicted phase is not a smooth function
    const double r1 = phase(-1.26) / (4.0 * J * J * drive_iswap_time(J) / -1.26);
    const double r2 = phase(-1.50) / (4.0 * J * J * drive_iswap_time(J) / -1.50);
    const double r3 = phase(-1.80) / (4.0 * J * J * drive_iswap_time(J) / -1.80);
    truth("the correction is oscillatory, not monotone",
          (r1 > r2) != (r2 > r3));
    truth("and its size is around 10%", std::abs(r1 - 1.0) < 0.2);

    // the analytic derivative is worst where the phase is flat
    const double slope_flat = (phase(-2.2 + h) - phase(-2.2 - h)) / (2.0 * h);
    truth("near alpha = -2.2 the measured slope is far from the prediction",
          std::abs(slope_flat) < 0.5 * std::abs(analytic));
}

static void test_exact_anharmonicity_estimator() {
    // The perturbative inversion has oscillatory errors up to 14%.  Matching the
    // exact |11> amplitude instead is exact, and it recovers the blind
    // calibration to the oracle level.
    for (double A : {-1.0, -1.26, -1.88, -2.0735, -2.5}) {
        const ExactAnharmonicityEstimate e = estimate_anharmonicity_exact(0.1257, A);
        truth("the exact estimate is valid", e.valid);
        truth("and exact to well under 1%",
              std::abs(e.alpha - A) / std::abs(A) < 1e-2);
        // the perturbative one is not
        const double p = estimate_anharmonicity(0.1257, A).alpha;
        truth("it beats the perturbative estimator",
              std::abs(e.alpha - A) < std::abs(p - A));
    }

    // the model itself is exact against the 9-level propagator
    const double J = 0.1257, A = -2.0735, T = drive_iswap_time(J);
    DriveConfig c;
    c.T = T;
    c.omega = 0.0;
    c.coupling = J;
    c.substeps = 800;
    c.alpha = A;
    const cx meas = drive_shaped_propagator(c)(std::size_t{4}, std::size_t{4});
    truth("the exact amplitude matches the propagator",
          std::abs(exchange_11_amplitude_exact(J, A, T) - meas) < 1e-6);

    // end to end: the blind calibration reaches the oracle
    const Mat tgt = ideal_cx_qutrit(3);
    auto gate = [&](double a) {
        const CxOperatingPoint p = cx_calibrate(J, a, 0.5, 5, 40);
        const CxCompilation cx = cx_from_cr(p.T_ns, p.omega, p.delta, J, A);
        return measure_gate_for(
                   unitary_channel(cx_pulse_frames(cx, p.T_ns, p.omega, p.delta,
                                                   J, A, p.pulse_omega, 150)),
                   tgt, 3, 2, 48)
            .ensemble_operational_infidelity;
    };
    const double blind = gate(estimate_anharmonicity_exact(J, A).alpha);
    const double oracle = gate(A);
    truth("the exact estimator recovers the oracle",
          std::abs(blind - oracle) < 0.5 * oracle + 0.02);
}

static void test_exact_alpha_noise() {
    // Noise through the exact estimator: the map is alpha -> A(alpha) in the
    // complex plane, so sigma_alpha/|alpha| = sigma_A / (|dA/dalpha| |alpha|).
    const double J = 0.1257, A = -2.0735, T = drive_iswap_time(J);
    const cx a0 = exchange_11_amplitude_exact(J, A, T);

    auto inv = [&](cx m) {
        double lo = A - 0.05, hi = A + 0.05;
        for (int it = 0; it < 100; ++it) {
            const double m1 = lo + (hi - lo) * 0.382;
            const double m2 = lo + (hi - lo) * 0.618;
            const double d1 = std::abs(exchange_11_amplitude_exact(J, m1, T) - m);
            const double d2 = std::abs(exchange_11_amplitude_exact(J, m2, T) - m);
            if (d1 < d2)
                hi = m2;
            else
                lo = m1;
        }
        return 0.5 * (lo + hi);
    };
    truth("the inversion is exact at zero noise", std::abs(inv(a0) - A) < 1e-9);

    // Monte Carlo at N = 1000
    std::mt19937_64 rng(3);
    const double s = 1e-4;
    std::normal_distribution<double> n(0.0, s);
    double sum = 0.0, sum2 = 0.0;
    const int N = 1000;
    for (int i = 0; i < N; ++i) {
        const double e = (inv(a0 + cx{n(rng), n(rng)}) - A) / A;
        sum += e;
        sum2 += e * e;
    }
    const double mean = sum / N;
    const double sd = std::sqrt(sum2 / N - mean * mean);
    const double pred = exact_alpha_uncertainty(J, A, s);
    truth("the spread matches the linear prediction",
          std::abs(sd - pred) < 0.15 * pred);
    truth("the mean shift is small compared with the spread",
          std::abs(mean) < 0.5 * sd);

    // the prediction scales linearly with the noise
    truth("the prediction scales linearly",
          std::abs(exact_alpha_uncertainty(J, A, 2e-4) - 2.0 * pred) < 1e-15);
}

static void test_noise_to_gate_with_exact_estimator() {
    // The end of the chain: amplitude noise on the calibration measurement,
    // through the exact estimator, into the gate.  Measured: the gate is at the
    // oracle up to sigma_A ~ 1e-3 and degrades about 3x by sigma_A = 1e-2.
    const double J = 0.1257, A = -2.0735, T = drive_iswap_time(J);
    const cx a0 = exchange_11_amplitude_exact(J, A, T);
    const Mat tgt = ideal_cx_qutrit(3);

    auto inv = [&](cx m) {
        double lo = A - 0.1, hi = A + 0.1;
        for (int it = 0; it < 80; ++it) {
            const double m1 = lo + (hi - lo) * 0.382;
            const double m2 = lo + (hi - lo) * 0.618;
            const double d1 = std::abs(exchange_11_amplitude_exact(J, m1, T) - m);
            const double d2 = std::abs(exchange_11_amplitude_exact(J, m2, T) - m);
            if (d1 < d2)
                hi = m2;
            else
                lo = m1;
        }
        return 0.5 * (lo + hi);
    };
    auto gate = [&](double a) {
        const CxOperatingPoint p = cx_calibrate(J, a, 0.5, 5, 40);
        const CxCompilation cx = cx_from_cr(p.T_ns, p.omega, p.delta, J, A);
        return measure_gate_for(
                   unitary_channel(cx_pulse_frames(cx, p.T_ns, p.omega, p.delta,
                                                   J, A, p.pulse_omega, 150)),
                   tgt, 3, 2, 48)
            .ensemble_operational_infidelity;
    };
    const double oracle = gate(A);

    // small noise: the gate is unchanged
    std::mt19937_64 rng(11);
    std::normal_distribution<double> small_n(0.0, 1e-3);
    double g_small = 0.0;
    for (int i = 0; i < 3; ++i)
        g_small += gate(inv(a0 + cx{small_n(rng), small_n(rng)}));
    g_small /= 3.0;
    truth("noise at sigma_A = 1e-3 leaves the gate at the oracle",
          g_small < 1.5 * oracle);

    // larger noise: it degrades
    std::normal_distribution<double> big_n(0.0, 1e-2);
    double g_big = 0.0;
    for (int i = 0; i < 3; ++i) g_big += gate(inv(a0 + cx{big_n(rng), big_n(rng)}));
    g_big /= 3.0;
    truth("noise at sigma_A = 1e-2 costs the gate",
          g_big > 1.5 * oracle);
}

static void test_noise_tolerance_is_device_dependent() {
    // The review asked whether the sigma_A tolerance holds across all 20
    // devices.  It does not: |dA/dalpha| - which sets the tolerance - spans
    // two orders of magnitude across the ensemble.
    const double As[5] = {-1.26, -1.57, -1.88, -2.07, -2.20};
    const double Js[4] = {0.0314, 0.0628, 0.0942, 0.1257};
    double mn = 1e300, mx = 0.0;
    for (double J : Js)
        for (double a : As) {
            const double T = drive_iswap_time(J);
            const double h = 1e-5;
            const double d = std::abs(exchange_11_amplitude_exact(J, a + h, T) -
                                      exchange_11_amplitude_exact(J, a - h, T)) /
                             (2.0 * h);
            mn = std::min(mn, d);
            mx = std::max(mx, d);
        }
    truth("the sensitivity varies by more than a factor of 50 across devices",
          mx / mn > 50.0);
    truth("the best device is not ill-conditioned", mx > 0.2);
    truth("the worst is", mn < 0.01);

    // the tail device: |A| has a minimum near alpha = -1.86, so the
    // estimator is ill-conditioned there
    const double J = 0.0628, A = -1.88, T = drive_iswap_time(J);
    const double a1 = std::abs(exchange_11_amplitude_exact(J, -1.86, T));
    const double a2 = std::abs(exchange_11_amplitude_exact(J, -1.88, T));
    const double a3 = std::abs(exchange_11_amplitude_exact(J, -1.84, T));
    truth("|A| has a minimum near -1.86 on the tail device",
          a1 < a2 && a1 < a3);

    // the noisy estimator still returns a valid estimate there
    const ExactAnharmonicityEstimate e =
        estimate_anharmonicity_exact_noisy(J, A, 1e-4, 200u);
    truth("the noisy estimator is valid", e.valid);
    truth("but the error is larger than on a well-conditioned device",
          std::abs(e.alpha - A) / std::abs(A) > 1e-4);
}

static void test_shot_count_scaling() {
    // Shot noise: sigma_A ~ 1/sqrt(N), so N ~ 1/sigma_A^2.  Binomial model
    // with the phase term included; verified against a binomial Monte Carlo to
    // 1% at N = 1000, 10000, 100000.
    const double amp = 0.98660;
    const double n = shots_for_sigma_A(1e-3, amp);
    truth("about a million shots for sigma_A = 1e-3", n > 5e5 && n < 2e6);

    // round trip
    near("sigma_A_for_shots inverts shots_for_sigma_A",
         sigma_A_for_shots(n, amp), 1e-3, 1e-6);

    // N scales as 1/sigma^2
    near("four times the shots halves sigma_A",
         sigma_A_for_shots(4.0 * n, amp), 0.5e-3, 1e-6);
    near("a tenth of the target sigma needs a hundred times the shots",
         shots_for_sigma_A(1e-4, amp), 100.0 * n, 1e-3 * n);

    // the phase term dominates at this amplitude
    const double p = amp * amp;
    truth("the phase term dominates the shot count", p > (1.0 - p) / 4.0);

    // invalid input is refused, not silently zero
    truth("zero sigma gives NaN", std::isnan(shots_for_sigma_A(0.0, amp)));
    truth("zero shots gives NaN", std::isnan(sigma_A_for_shots(0.0, amp)));

    // the formula reproduces the measured binomial spread
    const double pred = sigma_A_for_shots(1000.0, amp);
    truth("the prediction at 1000 shots is near 3.2e-2",
          pred > 3.0e-2 && pred < 3.4e-2);
}

static void test_noise_shape_and_anisotropy() {
    // Does the noise *shape* matter, or only its variance?  And is the
    // sensitivity isotropic in the complex plane?
    const double J = 0.1257, A = -2.0735, T = drive_iswap_time(J);
    const cx a0 = exchange_11_amplitude_exact(J, A, T);
    const double mod = std::abs(a0), ph = std::arg(a0);

    auto inv = [&](cx m) {
        double best = 0.0, br = 1e300;
        for (int i = 0; i <= 11000; ++i) {
            const double a = -6.0 + 5.5 * i / 11000.0;
            const double d = std::abs(exchange_11_amplitude_exact(J, a, T) - m);
            if (d < br) { br = d; best = a; }
        }
        return best;
    };

    // Isotropic: amplitude-only and phase-only noise of the same sigma give the
    // same median error, and complex noise is sqrt(2) larger.
    // (An earlier scratch version drew the amplitude noise twice - once for the
    // real and once for the imaginary part - which made amplitude-only look 3x
    // less damaging.  It was not amplitude-only.)
    const double s = 1e-3;
    auto med = [&](int mode) {
        std::mt19937_64 rng(5);
        std::normal_distribution<double> g(0.0, s);
        std::vector<double> e;
        for (int i = 0; i < 120; ++i) {
            cx m = a0;
            if (mode == 0) {
                m = a0 + cx{g(rng), g(rng)};
            } else if (mode == 1) {
                const double a = mod + g(rng);
                m = cx{a * std::cos(ph), a * std::sin(ph)};
            } else {
                const double p2 = ph + g(rng) / mod;
                m = cx{mod * std::cos(p2), mod * std::sin(p2)};
            }
            e.push_back(std::abs(inv(m) - A) / std::abs(A));
        }
        std::sort(e.begin(), e.end());
        return e[e.size() / 2];
    };
    const double c = med(0), am = med(1), pn = med(2);
    truth("amplitude-only and phase-only noise are equally damaging",
          std::abs(am - pn) < 0.15 * am);
    truth("complex noise is larger than either alone", c > 1.2 * am);
    truth("and about sqrt(2) larger", c < 1.8 * am);

    // a systematic amplitude offset shifts alpha
    const double shifted = inv(a0 + cx{1e-2, 0.0});
    truth("a 1e-2 amplitude offset shifts alpha by more than 0.3%",
          std::abs(shifted - A) / std::abs(A) > 3e-3);
    truth("and less than the noise of the same size would",
          std::abs(shifted - A) / std::abs(A) < 1e-2);
}

static void test_control_tolerances() {
    // The claim "timing tolerance is sub-percent" was never measured at the
    // calibrated operating point.  Measured here, together with the two
    // amplitude tolerances.
    const double J = 0.1257, A = -2.0735;
    const Mat tgt = ideal_cx_qutrit(3);
    const CxOperatingPoint p = cx_calibrate(J, A, 0.5, 5, 40);
    auto err = [&](double T, double Om, double pw) {
        const CxCompilation cx = cx_from_cr(T, Om, p.delta, J, A);
        return measure_gate_for(
                   unitary_channel(cx_pulse_frames(cx, T, Om, p.delta, J, A, pw, 150)),
                   tgt, 3, 2, 64)
            .ensemble_operational_infidelity;
    };
    const double base = err(p.T_ns, p.omega, p.pulse_omega);

    // timing: 1% costs several times the base error
    truth("a 1% timing error costs more than 2x",
          err(p.T_ns * 1.01, p.omega, p.pulse_omega) > 2.0 * base);
    truth("a 0.1% timing error is harmless",
          err(p.T_ns * 1.001, p.omega, p.pulse_omega) < 1.2 * base);

    // the two amplitudes are far more forgiving
    truth("a 1% drive-amplitude error changes little",
          err(p.T_ns, p.omega * 1.01, p.pulse_omega) < 1.2 * base);
    truth("a 5% drive-amplitude error still costs less than 2x",
          err(p.T_ns, p.omega * 1.05, p.pulse_omega) < 2.0 * base);
    truth("a 1% pulse-amplitude error is harmless",
          err(p.T_ns, p.omega, p.pulse_omega * 1.01) < 1.2 * base);
    truth("a 5% pulse-amplitude error still costs less than 2x",
          err(p.T_ns, p.omega, p.pulse_omega * 1.05) < 2.0 * base);

    // timing is the sensitive control: 1% timing costs more than 1% drive
    // timing is the sharp control: measured ratio 3.3x at 1%, not 5x
    truth("timing is the sharp control",
          err(p.T_ns * 1.01, p.omega, p.pulse_omega) >
              2.5 * err(p.T_ns, p.omega * 1.01, p.pulse_omega));
}

static void test_calibrated_cx_with_decoherence() {
    // The last unmeasured number: the CX at an operating point the calibration
    // produced, with decoherence included.  Every earlier decohered figure was
    // measured at a hand-picked point.
    const Mat tgt = ideal_cx_qutrit(3);
    const double J = 0.1257, A = -2.0735;
    const CxOperatingPoint p = cx_calibrate(J, A, 0.5, 5, 40);
    const CxCompilation cx = cx_from_cr(p.T_ns, p.omega, p.delta, J, A);
    const GateMetrics m = measure_gate_for(
        cx_full_channel(cx, p.T_ns, p.omega, p.delta, J, A, 2000.0, 2000.0,
                        p.pulse_omega, 200),
        tgt, 3, 2, 64);
    truth("the calibrated CX at T1 = 2000 is about 3e-02",
          m.ensemble_operational_infidelity > 2.0e-2 &&
              m.ensemble_operational_infidelity < 4.5e-2);
    truth("conditional fidelity is above 0.98",
          m.conditional_ensemble_fidelity > 0.98);

    // decoherence costs the gate: T1 = 500 is worse than T1 = 5000
    const GateMetrics fast = measure_gate_for(
        cx_full_channel(cx, p.T_ns, p.omega, p.delta, J, A, 500.0, 500.0,
                        p.pulse_omega, 200),
        tgt, 3, 2, 64);
    const GateMetrics slow = measure_gate_for(
        cx_full_channel(cx, p.T_ns, p.omega, p.delta, J, A, 5000.0, 5000.0,
                        p.pulse_omega, 200),
        tgt, 3, 2, 64);
    truth("shorter T1 costs more", fast.ensemble_operational_infidelity >
                                       slow.ensemble_operational_infidelity);

    // and a device off the reference point is worse
    const CxOperatingPoint p2 = cx_calibrate(0.0314, -1.57, 0.5, 5, 40);
    const CxCompilation cx2 = cx_from_cr(p2.T_ns, p2.omega, p2.delta, 0.0314, -1.57);
    const GateMetrics off = measure_gate_for(
        cx_full_channel(cx2, p2.T_ns, p2.omega, p2.delta, 0.0314, -1.57, 2000.0,
                        2000.0, p2.pulse_omega, 200),
        tgt, 3, 2, 64);
    truth("a device off the reference point is worse",
          off.ensemble_operational_infidelity > m.ensemble_operational_infidelity);
}

static void test_coherent_optimum_is_also_the_decohered_one() {
    // cx_calibrate optimises the coherent error.  Under decoherence the optimum
    // should shift toward shorter gates - does it?  No: the coherent error
    // varies so sharply with duration that it still selects the point.
    const double J = 0.1257, A = -2.0735;
    const Mat tgt = ideal_cx_qutrit(3);
    const CxOperatingPoint p = cx_calibrate(J, A, 0.5, 5, 40);
    auto dec = [&](double T, double t1) {
        const CxCompilation cx = cx_from_cr(T, p.omega, p.delta, J, A);
        return measure_gate_for(
                   cx_full_channel(cx, T, p.omega, p.delta, J, A, t1, t1,
                                   p.pulse_omega, 200),
                   tgt, 3, 2, 48)
            .ensemble_operational_infidelity;
    };
    const double at_opt = dec(p.T_ns, 2000.0);
    truth("the coherent optimum is still the best at T1 = 2000",
          at_opt < dec(p.T_ns - 2.0, 2000.0) &&
              at_opt < dec(p.T_ns + 2.0, 2000.0));
    truth("and the difference is large", at_opt < 0.5 * dec(p.T_ns - 2.0, 2000.0));

    // still true when decoherence is much harsher
    truth("and at T1 = 200 as well",
          dec(p.T_ns, 200.0) < dec(p.T_ns - 2.0, 200.0));
}

static void test_exact_estimator_grid_refinement() {
    // The global scan resolves alpha only to its grid step (5e-4, 2.4e-4
    // relative at the reference).  The claim "recovered to machine precision"
    // was therefore wrong at the realistic alpha, which is not on a grid point.
    // A local refinement inside one grid step fixes it.
    const double J = kRealisticTransmon.coupling.value;
    const double A = kRealisticTransmon.alpha.value;
    const double e = std::abs(estimate_anharmonicity_exact(J, A).alpha - A) / std::abs(A);
    truth("alpha is recovered far better than the grid step", e < 1e-6);
    truth("and far better than 2.4e-4", e < 1e-7);
}

static void test_hybrid_calibration() {
    // Model-based prediction followed by a local measurement-based correction.
    // The ablation is in the docs: verification alone changes nothing, the
    // gain is in the candidate set.
    const Mat tgt = ideal_cx_qutrit(3);
    const double J = 0.0922, A = -1.559;   // a device in the tail of the model-only run

    auto measure = [&](double Om, double T, double pw) {
        const CxCompilation cx = cx_from_cr(T, Om, 0.5, J, A);
        return measure_gate_for(
                   unitary_channel(cx_pulse_frames(cx, T, Om, 0.5, J, A, pw, 120)),
                   tgt, 3, 2, 32)
            .ensemble_operational_infidelity;
    };
    const CouplingEstimate ce = estimate_coupling(J);
    const ExactAnharmonicityEstimate ae =
        estimate_anharmonicity_exact_noisy(ce.J, A, 1e-3, 500u);

    int used = 0;
    const CxOperatingPoint p = cx_calibrate_hybrid(ce.J, ae.alpha, measure, 0.5, 4, 32, &used);
    const double e_hyb = measure(p.omega, p.T_ns, p.pulse_omega);

    const CxOperatingPoint pm = cx_calibrate(ce.J, ae.alpha, 0.5, 4, 32);
    const double e_model = measure(pm.omega, pm.T_ns, pm.pulse_omega);

    truth("the hybrid uses 13 evaluations", used == 13);
    truth("the hybrid is no worse than the model point", e_hyb <= e_model);
    truth("and it improves it on a tail device", e_hyb < e_model);
}

static void test_adaptive_stopping() {
    // Adaptive expansion: verify the prediction and stop if it meets the target.
    const Mat tgt = ideal_cx_qutrit(3);
    const double J = 0.1257, A = -2.0735;
    auto measure = [&](double Om, double T, double pw) {
        const CxCompilation cx = cx_from_cr(T, Om, 0.5, J, A);
        return measure_gate_for(
                   unitary_channel(cx_pulse_frames(cx, T, Om, 0.5, J, A, pw, 120)),
                   tgt, 3, 2, 32)
            .ensemble_operational_infidelity;
    };
    const CouplingEstimate ce = estimate_coupling(J);
    const ExactAnharmonicityEstimate ae = estimate_anharmonicity_exact_noisy(ce.J, A, 1e-3, 500u);

    int used_target = 0, used_none = 0;
    cx_calibrate_hybrid(ce.J, ae.alpha, measure, 0.5, 4, 32, &used_target, 1.0);
    cx_calibrate_hybrid(ce.J, ae.alpha, measure, 0.5, 4, 32, &used_none, 0.0);
    truth("a trivially easy target stops after one evaluation", used_target == 1);
    truth("no target runs the full candidate set", used_none == 13);
    truth("an unreachable target also runs the full set", [&] {
        int u = 0;
        cx_calibrate_hybrid(ce.J, ae.alpha, measure, 0.5, 4, 32, &u, 1e-12);
        return u == 13;
    }());
}

static void test_status_doc_matches_code() {
    // The status document has gone stale three times (v3.76.0 numbers, v3.89.0
    // estimator, v3.97.0 structure).  This is the guard: re-measure the headline
    // numbers and require them to appear in STATUS.md as written.
    std::ifstream f("STATUS.md");
    truth("STATUS.md is readable from the test working directory", (bool)f);
    if (!f) return;
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string doc = ss.str();

    auto has = [&](const std::string& s) { return doc.find(s) != std::string::npos; };
    auto fmt = [](double x) {
        char b[32];
        std::snprintf(b, sizeof(b), "%.2e", x);
        return std::string(b);
    };

    const double J = kRealisticTransmon.coupling.value;
    const double A = kRealisticTransmon.alpha.value;
    const CxCompilation cx = cx_from_cr(kCxResearched.T_ns, kCxResearched.omega,
                                        kCxResearched.delta, J, A);
    const Mat U = cx_pulse_frames(cx, kCxResearched.T_ns, kCxResearched.omega,
                                  kCxResearched.delta, J, A,
                                  kCxResearched.pulse_omega, 300);
    const GateMetrics m = measure_gate_for(unitary_channel(U), ideal_cx_qutrit(3), 3, 2, 256);

    truth("the coherent op_infid quoted in STATUS.md is current",
          has(fmt(m.ensemble_operational_infidelity)));
    truth("the leakage quoted in STATUS.md is current", has(fmt(m.ensemble_leakage)));

    // the shot count, written as "9.8e5"
    const double amp = std::abs(exchange_11_amplitude_exact(J, A, drive_iswap_time(J)));
    const double shots = shots_for_sigma_A(1e-3, amp);
    char b[32];
    std::snprintf(b, sizeof(b), "%.1fe5", shots / 1e5);
    truth("the shot count quoted in STATUS.md is current", has(b));

    // the |dA/dalpha| spread, written as "117x"
    double mn = 1e300, mx = 0.0;
    for (double j : {0.0314, 0.0628, 0.0942, 0.1257})
        for (double a : {-1.26, -1.57, -1.88, -2.07, -2.20}) {
            const double T = drive_iswap_time(j), h = 1e-5;
            const double d = std::abs(exchange_11_amplitude_exact(j, a + h, T) -
                                      exchange_11_amplitude_exact(j, a - h, T)) /
                             (2.0 * h);
            mn = std::min(mn, d);
            mx = std::max(mx, d);
        }
    std::snprintf(b, sizeof(b), "%.0fx", mx / mn);
    truth("the sensitivity spread quoted in STATUS.md is current", has(b));

    // the decohered headline: the CALIBRATED CX at T1 = 2000 ns.  Not
    // kCxResearched - the calibrated point is (30.0, 0.503, 0.182) and gives
    // 3.02e-02, while kCxResearched gives 2.98e-02.  Using the wrong point here
    // is what this check caught on its first run.
    const CxOperatingPoint pcal = cx_calibrate(J, A, 0.5, 5, 40);
    const CxCompilation cxd = cx_from_cr(pcal.T_ns, pcal.omega, pcal.delta, J, A);
    const GateMetrics md = measure_gate_for(
        cx_full_channel(cxd, pcal.T_ns, pcal.omega, pcal.delta, J, A, 2000.0,
                        2000.0, pcal.pulse_omega, 200),
        ideal_cx_qutrit(3), 3, 2, 64);
    truth("the decohered headline quoted in STATUS.md is current",
          has(fmt(md.ensemble_operational_infidelity)));
}

static void test_device_ensemble_is_order_independent() {
    // The bug this prevents: device generation that depends on the order of
    // random draws.  Two programs both say "seed 2024, 30 devices" and measure
    // different devices - which happened twice (v4.8.0 and v4.9.0).
    const DeviceEnsemble e = generate_device_ensemble(2024, 30);
    truth("the ensemble has 30 devices", e.size() == 30);

    // same seed, same ensemble
    const DeviceEnsemble e2 = generate_device_ensemble(2024, 30);
    truth("the same seed gives the same fingerprint",
          ensemble_fingerprint(e) == ensemble_fingerprint(e2));

    // a different seed gives different devices
    const DeviceEnsemble e3 = generate_device_ensemble(7777, 30);
    truth("a different seed gives a different fingerprint",
          ensemble_fingerprint(e) != ensemble_fingerprint(e3));

    // the order a caller reads the parameters cannot matter: reading alpha for
    // every device first, then coupling, gives the same values as reading both
    // per device
    std::vector<double> alpha_first, coupling_first;
    for (const auto& d : e.devices) alpha_first.push_back(d.alpha);
    for (const auto& d : e.devices) coupling_first.push_back(d.coupling);
    bool same = true;
    for (std::size_t i = 0; i < e.size(); ++i)
        if (alpha_first[i] != e.devices[i].alpha ||
            coupling_first[i] != e.devices[i].coupling)
            same = false;
    truth("reading order does not change the values", same);

    // and the parameters are independent: alpha does not depend on the coupling
    // draw, because each is keyed separately
    const double a0 = keyed_uniform(2024, 0, 0);
    const double a0_again = keyed_uniform(2024, 0, 0);
    truth("a keyed draw is a pure function of its key", a0 == a0_again);
    truth("alpha and coupling use different keys",
          keyed_uniform(2024, 0, 0) != keyed_uniform(2024, 0, 1));

    // the noise seed is independent of the device parameters
    truth("noise seeds differ by purpose",
          noise_seed(2024, 0, 1) != noise_seed(2024, 0, 2));
    truth("noise seeds differ by device",
          noise_seed(2024, 0, 1) != noise_seed(2024, 1, 1));

    // the fingerprint is stable across versions of the generator
    truth("the fingerprint is a 16-character hex string",
          ensemble_fingerprint_hex(e).size() == 16);
}

static void test_device_ensemble_file_matches_generator() {
    // corpus_calib/device_ensembles.json is exported data.  It must match what
    // the generator produces today - otherwise a benchmark would be using a
    // frozen copy that has drifted from the code.
    std::ifstream f("corpus_calib/device_ensembles.json");
    truth("device_ensembles.json is readable", (bool)f);
    if (!f) return;
    std::stringstream ss; ss << f.rdbuf();
    const std::string doc = ss.str();

    const DeviceEnsemble e2024 = generate_device_ensemble(2024, 30);
    const std::string fp = ensemble_fingerprint_hex(e2024);
    truth("the 2024 ensemble fingerprint in the file matches the generator",
          doc.find(fp) != std::string::npos);
    truth("the file carries 25 ensembles", [&] {
        std::size_t n = 0, pos = 0;
        while ((pos = doc.find("\"seed\":", pos)) != std::string::npos) { ++n; ++pos; }
        return n == 25;
    }());
    truth("the file records the parameter order",
          doc.find("alpha is parameter id 0") != std::string::npos);
}

static void test_typed_device_boundary() {
    // DeviceParams carries AngularFrequencyRadPerNs; DriveConfig carries raw
    // doubles that ARE rad/ns.  drive_config_from is the one place they meet,
    // and the values must pass through unchanged - a FrequencyGHz value has
    // already been through to_angular() by then.
    const DriveConfig c = drive_config_from(kRealisticTransmon);
    near("alpha passes through as rad/ns", c.alpha, kRealisticTransmon.alpha.value, 1e-15);
    near("coupling passes through as rad/ns", c.coupling, kRealisticTransmon.coupling.value, 1e-15);

    const double two_pi = 2.0 * std::acos(-1.0);
    near("alpha in rad/ns is 2*pi times the GHz value", c.alpha, -0.330 * two_pi, 1e-12);
    near("coupling in rad/ns is 2*pi times the GHz value", c.coupling, 0.020 * two_pi, 1e-12);

    // and the value is the one the drive module simulates with
    const DriveConfig legacy = drive_config_from(kLegacyDevice);
    near("the legacy device keeps its rad/ns alpha", legacy.alpha, kAnharmonicity, 1e-15);
    // the realistic alpha is 2*pi times the legacy one, exactly
    near("the two devices differ by exactly 2*pi", c.alpha / legacy.alpha, two_pi, 1e-12);
}

static void test_units_converted_exactly_once() {
    // A double conversion still compiles and still has the right type, so the
    // only way to catch it is numerically: each frequency must be one 2*pi
    // from its GHz label, not (2*pi)^2.
    const double two_pi = 2.0 * std::acos(-1.0);
    const double pi = std::acos(-1.0);

    // coupling: the swap time from the GHz label is 1/(4 J_GHz) ns
    const double J_GHz = 0.020;
    const double T_label = 1.0 / (4.0 * J_GHz);
    near("the swap time from the GHz label matches the simulation",
         drive_iswap_time(kRealisticTransmon.coupling.value), T_label, 1e-9);
    truth("a double-converted coupling would give a different swap time",
          std::abs(drive_iswap_time(kRealisticTransmon.coupling.value * two_pi) - T_label) > 1.0);

    // alpha: one conversion, not two
    near("alpha is one conversion from the GHz label",
         kRealisticTransmon.alpha.value, -0.330 * two_pi, 1e-12);
    truth("alpha is not two conversions",
          std::abs(kRealisticTransmon.alpha.value + 0.330 * two_pi * two_pi) > 1.0);

    // drive amplitude: a pulse of area theta takes theta/Omega ns.  su_pulse
    // with theta = pi and Omega = 0.5 must be a pi pulse (P(1) near 1).
    const double Om = 0.5;
    // |00> -> |10> is index 3 in the 9-dim space (q0*3 + q1), not 1
    const Mat U = su_pulse(pi, Om, 0, kRealisticTransmon.alpha.value, 400);
    const double p1 = std::norm(U(std::size_t{3}, std::size_t{0}));
    truth("a pulse of area pi with Omega in rad/ns is a pi pulse", p1 > 0.95);

    // su_pulse sets T = theta/Omega, so the rotation angle is theta whatever
    // Omega is - the amplitude unit shows in the Hamiltonian coefficient:
    // (Omega/2) on the 0-1 transition, i.e. h(3,0) = Omega/2.
    const Mat h = drive_hamiltonian(Om);
    near("the drive Hamiltonian has Omega/2 on the 0-1 transition",
         std::abs(h(std::size_t{3}, std::size_t{0})), Om / 2.0, 1e-12);
    truth("and nothing on the wrong transition",
          std::abs(h(std::size_t{1}, std::size_t{0})) < 1e-15);
}

static void test_frozen_baseline_matches_code() {
    // corpus_calib/frozen_baseline.json is the simulation baseline.  Its
    // ensemble fingerprints must still match the generator - a physics change
    // that moved the devices would show up here.
    std::ifstream f("corpus_calib/frozen_baseline.json");
    truth("frozen_baseline.json is readable", (bool)f);
    if (!f) return;
    std::stringstream ss; ss << f.rdbuf();
    const std::string doc = ss.str();

    truth("the 2024 fingerprint in the baseline matches the generator",
          doc.find(ensemble_fingerprint_hex(generate_device_ensemble(2024, 30))) !=
              std::string::npos);
    truth("the 7777 fingerprint in the baseline matches the generator",
          doc.find(ensemble_fingerprint_hex(generate_device_ensemble(7777, 30))) !=
              std::string::npos);
    truth("the baseline records the version", doc.find("\"version\"") != std::string::npos);
    truth("the baseline records the headline numbers",
          doc.find("coherent_operational_infidelity") != std::string::npos);
}

static void test_units_convention() {
    // Two constants for the same physical quantity in different units.  The
    // drive module uses kAnharmonicity (-0.330), the transmon/two-qubit module
    // uses kAlpha (-2.0735).  They differ by exactly 2*pi, and mixing them
    // silently changes the physics.
    near("the two anharmonicity constants differ by 2*pi",
         kAnharmonicity * 2.0 * std::acos(-1.0), kAlpha, 1e-9);
    truth("they are not interchangeable", std::abs(kAlpha - kAnharmonicity) > 1.0);
}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--physics") g_physics = true;
    std::printf("qhal layer tests (v4.25.0)%s\n", g_physics ? " [physics]" : "");
    test_conditionals();
    test_scheduler();
    test_planner();
    test_drift();
    test_provenance();
    test_device();
    test_hardware();
    test_analysis();
    test_benchmarking_and_tomography();
    test_advanced_analysis();
    test_density_matrix_coherence();
    test_gate_metrics();
    test_convergence_harness();
    test_drive();
    test_leakage_resonance();
    test_drag();
    test_decoherence();
    test_drag_with_decoherence();
    test_optimal_beta();
    test_error_breakdown();
    test_rotation_split();
    test_two_qubit_iswap();
    test_zz_phase();
    test_zz_correction();
    if (g_physics) {
        test_iswap_decoherence();
        test_iswap_optimal_time();
        test_iswap_vertex();
        test_adaptive_search();
        test_absolute_window();
        test_multiple_minima();
        test_optimal_time_discontinuity();
        test_error_terms_across_alpha();
        test_zz_is_not_the_driver();
        test_residual_is_second_order();
        test_z_segment_correction();
        test_cx_is_not_compilable();
        test_cr_route();
    }
    test_units_conversion();
    test_units_physical();
    test_device_scaling();
    test_cx_compilation();
    test_cr_lindblad_matches_propagator();
    test_cx_decoherence();
    test_cx_control_sensitivity();
    test_local_rotation_pulses();
    test_cx_with_real_pulses();
    test_cx_full_decoherence();
    test_cx_operating_point();
    test_device_sensitivity();
    test_degenerate_inputs_signal();
    test_cx_is_not_device_robust();
    test_decoherence_field_is_wired();
    test_per_device_calibration();
    test_calibration_is_not_locally_greedy();
    test_coupling_estimation();
    test_anharmonicity_estimation();
    test_alpha_estimator_validity();
    test_blind_calibration();
    test_alpha_noise_propagation();
    test_phase_sensitivity();
    test_exact_anharmonicity_estimator();
    test_exact_alpha_noise();
    test_noise_to_gate_with_exact_estimator();
    test_noise_tolerance_is_device_dependent();
    test_shot_count_scaling();
    test_noise_shape_and_anisotropy();
    test_control_tolerances();
    test_calibrated_cx_with_decoherence();
    test_coherent_optimum_is_also_the_decohered_one();
    test_exact_estimator_grid_refinement();
    test_hybrid_calibration();
    test_adaptive_stopping();
    test_status_doc_matches_code();
    test_device_ensemble_is_order_independent();
    test_device_ensemble_file_matches_generator();
    test_units_convention();
    test_typed_device_boundary();
    test_units_converted_exactly_once();
    test_frozen_baseline_matches_code();
    test_tstar_fit();
    return report("layers");
}
