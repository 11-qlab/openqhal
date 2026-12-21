// Tests for the layers added in v3.0.0: classical feed-forward, scheduling,
// the experiment planner and drift tracking.
//
// NOTE: this file has never been compiled. It is written for phase B.
#include "harness.hpp"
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
    truth("ml fidelity high", state_fidelity(rho_ml, ideal_rho) > 0.98);

    // simultaneous RB over two qubits must decay, and faster than one qubit
    const RbResult sim = simultaneous_rb({1, 2, 4, 8, 16, 32}, 20, 2, 0.001, 44);
    const RbResult iso = randomized_benchmarking({1, 2, 4, 8, 16, 32}, 20, 0.001, 44);
    truth("simultaneous rb valid", sim.valid);
    truth("simultaneous decays faster than isolated", sim.p < iso.p);
}

int main() {
    std::printf("qhal layer tests (v3.23.0)\n");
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
    return report("layers");
}
