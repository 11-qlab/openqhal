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

int main() {
    std::printf("qhal layer tests (v3.0.0)\n");
    test_conditionals();
    test_scheduler();
    test_planner();
    test_drift();
    test_provenance();
    return report("layers");
}
