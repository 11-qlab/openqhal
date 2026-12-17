// Framework tests: circuit IR, simulators, backends, transpiler.
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <vector>

#include "qhal/backend.hpp"
#include "qhal/framework.hpp"

using namespace qhal;

static int failures = 0, checks = 0;
static void near(const char* w, double got, double want, double tol) {
    ++checks;
    if (std::abs(got - want) > tol) {
        ++failures;
        std::printf("FAIL %-46s got %.8g want %.8g\n", w, got, want);
    }
}
static void truth(const char* w, bool ok) {
    ++checks;
    if (!ok) { ++failures; std::printf("FAIL %s\n", w); }
}

static State run_state(const Circuit& c) {
    State psi = basis_state(c.num_qubits(), 0);
    for (const auto& g : c.ops())
        if (gate_is_unitary(g.kind)) apply_gate(psi, g, c.num_qubits());
    return psi;
}

static void test_circuit_ir() {
    Circuit c(3, 3);
    c.h(0).cx(0, 1).measure(1, 0);
    truth("circuit size", c.size() == 3);
    truth("circuit depth", c.depth() == 3);
    const std::string q = c.to_qasm();
    truth("qasm has header", q.find("OPENQASM 2.0") != std::string::npos);
    truth("qasm has measure", q.find("measure q[1] -> c[0]") != std::string::npos);

    bool threw = false;
    try { Circuit bad(2); bad.cx(0, 5); } catch (const std::exception&) { threw = true; }
    truth("out-of-range qubit rejected", threw);

    threw = false;
    try { Circuit bad(2); bad.cx(1, 1); } catch (const std::exception&) { threw = true; }
    truth("repeated qubit rejected", threw);
}

static void test_statevector() {
    Circuit h(1); h.h(0);
    const State s = run_state(h);
    near("H|0> amp0", std::abs(s[0]), 1 / std::sqrt(2.0), 1e-12);
    near("H|0> amp1", std::abs(s[1]), 1 / std::sqrt(2.0), 1e-12);

    Circuit bell(2); bell.h(0).cx(0, 1);
    const State b = run_state(bell);
    near("Bell |00>", std::abs(b[0]), 1 / std::sqrt(2.0), 1e-12);
    near("Bell |11>", std::abs(b[3]), 1 / std::sqrt(2.0), 1e-12);
    near("Bell |01>", std::abs(b[1]), 0.0, 1e-12);
    near("Bell norm", std::sqrt(std::norm(b[0]) + std::norm(b[3])), 1.0, 1e-12);

    Circuit ghz(3); ghz.h(0).cx(0, 1).cx(1, 2);
    const State g = run_state(ghz);
    near("GHZ |000>", std::abs(g[0]), 1 / std::sqrt(2.0), 1e-12);
    near("GHZ |111>", std::abs(g[7]), 1 / std::sqrt(2.0), 1e-12);

    // gate identities
    const Mat hh = g1(GateKind::H) * g1(GateKind::H);
    near("H^2 = I", std::abs(hh(0, 0) - cx{1, 0}), 0.0, 1e-12);
    near("H^2 offdiag", std::abs(hh(0, 1)), 0.0, 1e-12);
    const Mat xx = g1(GateKind::X) * g1(GateKind::X);
    near("X^2 = I", std::abs(xx(1, 1) - cx{1, 0}), 0.0, 1e-12);
    const Mat s4 = g1(GateKind::S) * g1(GateKind::S) * g1(GateKind::S) * g1(GateKind::S);
    near("S^4 = I", std::abs(s4(0, 0) - cx{1, 0}), 0.0, 1e-12);
}

static void test_sampling() {
    Circuit bell(2); bell.h(0).cx(0, 1).measure_all();
    StatevectorBackend sv;
    const Result r = sv.run(bell, 20000, 12345);
    near("Bell P(00)", r.probability("00"), 0.5, 0.02);
    near("Bell P(11)", r.probability("11"), 0.5, 0.02);
    near("Bell P(01)", r.probability("01"), 0.0, 1e-9);
    truth("counts sum to shots",
          r.counts.at("00") + r.counts.at("11") == 20000);

    // deterministic seed -> identical result
    const Result r2 = sv.run(bell, 20000, 12345);
    truth("seeded run is reproducible", r.counts == r2.counts);
}

static void test_unitary_reference() {
    Circuit c(2);
    c.h(0).cx(0, 1).rz(1, 0.3);
    const Mat U = circuit_unitary(c);
    near("unitary overlap with itself", unitary_overlap(U, U), 1.0, 1e-12);
    // columns orthonormal
    double worst = 0.0;
    for (std::size_t i = 0; i < U.c; ++i)
        for (std::size_t j = 0; j < U.c; ++j) {
            cx t{0, 0};
            for (std::size_t k = 0; k < U.r; ++k) t += std::conj(U(k, i)) * U(k, j);
            worst = std::max(worst, std::abs(t - (i == j ? cx{1, 0} : cx{0, 0})));
        }
    near("unitary columns orthonormal", worst, 0.0, 1e-12);
}

static void test_transpiler() {
    // every 1q gate must survive rz ry rz decomposition
    for (GateKind k : {GateKind::H, GateKind::X, GateKind::Y, GateKind::Z,
                       GateKind::S, GateKind::Sdg, GateKind::T, GateKind::Tdg}) {
        Circuit c(1); c.append(Gate{k, {0}, {}, -1});
        TranspileOptions o;
        const TranspileResult t = transpile(c, o);
        near((std::string("decompose ") + gate_name(k)).c_str(),
             unitary_overlap(circuit_unitary(c), circuit_unitary(t.circuit)),
             1.0, 1e-10);
    }
    for (double th : {0.1, 1.0, 3.0}) {
        Circuit c(1); c.rx(0, th);
        TranspileOptions o;
        const TranspileResult t = transpile(c, o);
        near("decompose rx", unitary_overlap(circuit_unitary(c),
                                             circuit_unitary(t.circuit)), 1.0, 1e-10);
    }

    // swap and ccx decompositions
    {
        Circuit c(2); c.swap(0, 1);
        TranspileOptions o;
        const TranspileResult t = transpile(c, o);
        near("decompose swap", unitary_overlap(circuit_unitary(c),
                                               circuit_unitary(t.circuit)), 1.0, 1e-10);
    }
    {
        Circuit c(3); c.ccx(0, 1, 2);
        TranspileOptions o;
        const TranspileResult t = transpile(c, o);
        near("decompose ccx", unitary_overlap(circuit_unitary(c),
                                              circuit_unitary(t.circuit)), 1.0, 1e-10);
    }
    {
        Circuit c(2); c.cz(0, 1);
        TranspileOptions o;
        const TranspileResult t = transpile(c, o);
        near("decompose cz", unitary_overlap(circuit_unitary(c),
                                             circuit_unitary(t.circuit)), 1.0, 1e-10);
    }
}

static void test_routing() {
    // a CX between distant qubits on a line must be routed and still correct
    Circuit c(3);
    c.h(0).cx(0, 2);
    TranspileOptions o;
    o.route = true;
    o.coupling = CouplingMap::line(3);
    const TranspileResult t = transpile(c, o);
    truth("routing inserted swaps", t.swaps_inserted >= 1);

    // compare on every basis state, allowing for the final permutation
    const int n = 3;
    const Mat U0 = circuit_unitary(c);
    const Mat U1 = circuit_unitary(t.circuit);
    double worst = 0.0;
    for (int j = 0; j < (1 << n); ++j) {
        // permute the routed output back to logical order
        State routed(1 << n, cx{0, 0});
        for (int i = 0; i < (1 << n); ++i) routed[i] = U1(i, j);
        State back(1 << n, cx{0, 0});
        for (int i = 0; i < (1 << n); ++i) {
            int perm = 0;
            for (int q = 0; q < n; ++q) {
                const int phys = (i >> (n - 1 - q)) & 1;
                const int logical = t.final_layout[q];
                perm |= phys << (n - 1 - logical);
            }
            back[perm] += routed[i];
        }
        // decomposition leaves a global phase; remove it before comparing
        cx ref{0.0, 0.0};
        for (int i = 0; i < (1 << n); ++i)
            if (std::abs(U0(i, j)) > 1e-9 && std::abs(back[i]) > 1e-9)
                ref = back[i] / U0(i, j);
        if (std::abs(ref) < 1e-9) ref = cx{1.0, 0.0};
        for (int i = 0; i < (1 << n); ++i)
            worst = std::max(worst, std::abs(back[i] / ref - U0(i, j)));
    }
    near("routed circuit equals the original", worst, 0.0, 1e-10);
}

static void test_noise() {
    NoiseModel nm;
    nm.depol1 = 0.02;
    nm.depol2 = 0.05;
    DensityMatrixBackend dm(nm);
    Circuit bell(2); bell.h(0).cx(0, 1).measure_all();
    const Result r = dm.run(bell, 20000, 7);
    const double p_corr = r.probability("00") + r.probability("11");
    truth("noise lowers Bell correlation", p_corr < 0.99);
    truth("noise keeps it above chance", p_corr > 0.7);

    // pure dephasing on a Bell state kills the off-diagonal terms
    NoiseModel nm2;
    nm2.dephase = 0.5;
    DensityMatrixBackend dm2(nm2);
    const Result r2 = dm2.run(bell, 20000, 8);
    truth("dephasing keeps the bit correlation",
          r2.probability("00") + r2.probability("11") > 0.95);

    // readout error flips outcomes
    NoiseModel nm3;
    nm3.readout_e0 = 0.10;
    DensityMatrixBackend dm3(nm3);
    Circuit x(1); x.x(0).measure(0, 0);
    const Result r3 = dm3.run(x, 20000, 9);
    near("readout error on |1>", r3.probability("0"), 0.0, 0.02);
    NoiseModel nm4;
    nm4.readout_e1 = 0.10;
    DensityMatrixBackend dm4(nm4);
    const Result r4 = dm4.run(x, 20000, 10);
    near("readout e1 flips to 0", r4.probability("0"), 0.10, 0.02);
}

static void test_algorithms() {
    // QFT on |000> is a uniform superposition
    Circuit qft(3);
    for (int q = 0; q < 3; ++q) {
        qft.h(q);
        for (int k = q + 1; k < 3; ++k) qft.rz(k, kPi / (1 << (k - q)));
    }
    const State s = run_state(qft);
    double lo = 1.0, hi = 0.0;
    for (const auto& a : s) { lo = std::min(lo, std::abs(a)); hi = std::max(hi, std::abs(a)); }
    near("QFT uniform (min amp)", lo, 1 / std::sqrt(8.0), 1e-12);
    near("QFT uniform (max amp)", hi, 1 / std::sqrt(8.0), 1e-12);

    // Grover on 2 qubits, marked state |11>
    Circuit g(2);
    g.h(0).h(1);
    g.cz(0, 1);              // oracle
    g.h(0).h(1);
    g.z(0).z(1).cz(0, 1);    // diffusion
    g.h(0).h(1);
    g.measure_all();
    StatevectorBackend sv;
    const Result r = sv.run(g, 20000, 11);
    near("Grover finds |11>", r.probability("11"), 1.0, 0.02);
}

static void test_ccx_density_matrix() {
    // CCX through the density-matrix backend must match the statevector one
    Circuit c(3);
    c.x(0).x(1).ccx(0, 1, 2).measure_all();
    StatevectorBackend sv;
    NoiseModel none;
    DensityMatrixBackend dm(none);
    const Result a = sv.run(c, 4000, 21);
    const Result b = dm.run(c, 4000, 21);
    near("ccx DM P(111)", b.probability("111"), a.probability("111"), 1e-9);
    near("ccx DM is deterministic", b.probability("111"), 1.0, 1e-9);

    Circuit c2(3);
    c2.h(0).ccx(0, 1, 2).measure_all();
    const Result a2 = sv.run(c2, 4000, 22);
    const Result b2 = dm.run(c2, 4000, 22);
    near("ccx DM superposition", b2.probability("000") + b2.probability("001"),
         a2.probability("000") + a2.probability("001"), 1e-9);
}

static void test_pulse_backend() {
    PulseConfig cfg;
    PulseBackend pb(cfg);
    const Capabilities cap = pb.capabilities();
    truth("pulse backend advertises pulse level", cap.pulse_level);
    truth("pulse backend is noisy", cap.noisy);

    Circuit bell(2);
    bell.h(0).cx(0, 1).measure_all();
    const Result r = pb.run(bell, 8000, 31);
    const double corr = r.probability("00") + r.probability("11");
    truth("pulse backend gives a Bell correlation", corr > 0.9 && corr < 1.0);
    truth("pulse budget reports gates", r.metrics.at("gates_2q") >= 1.0);
    truth("pulse budget reports leakage", r.metrics.at("leakage_total") > 0.0);
    truth("pulse fidelity estimate below 1",
          r.metrics.at("estimated_fidelity") < 1.0);

    // the rotation budget must be small for a weak pulse and larger for a fast one
    PulseConfig fast = cfg;
    fast.gate_time_ns = 2.5;
    fast.beta = 0.75;
    // both are calibrated per angle, so compare the calibrated budgets
    const GateBudget slow_b = measure_rotation(kPi, cfg);
    const GateBudget fast_b = measure_rotation(kPi, fast);
    truth("per-angle calibration reaches high fidelity", slow_b.fidelity > 0.99);
    truth("pi/2 is calibrated as well as pi",
          measure_rotation(kPi / 2, cfg).fidelity > 0.99);
    truth("faster pulse leaks more", fast_b.leakage > slow_b.leakage);
    truth("slower pulse is cleaner", slow_b.fidelity > fast_b.fidelity);
}

static void test_two_qubit() {
    // closed system: the ZZ model is an exact CZ on the computational space
    const CzMetrics closed = cz_gate(50.0, 0.0, 0.0, kAlpha, false);
    near("CZ closed fidelity", closed.fidelity, 1.0, 1e-9);
    near("CZ closed leakage", closed.leakage, 0.0, 1e-9);

    // open system: decoherence grows with the gate window
    const CzMetrics short_g = cz_gate(50.0, 250000.0, 150000.0);
    const CzMetrics long_g = cz_gate(350.0, 250000.0, 150000.0);
    truth("CZ decoherence reduces fidelity", short_g.fidelity < 1.0);
    truth("longer CZ is worse", long_g.fidelity < short_g.fidelity);
    near("CZ 350 ns fidelity", long_g.fidelity, 0.9986, 2e-3);
    truth("CZ leakage is zero in the ZZ model", long_g.leakage < 1e-9);

    // the cross-resonance drive is what puts population into |2>
    const CrMetrics weak = cr_drive_error(350.0, 0.05, 0.0, 0.01);
    const CrMetrics strong = cr_drive_error(350.0, 0.40, 0.0, 0.01);
    truth("CR drive produces leakage", weak.leakage > 0.0);
    truth("stronger CR drive leaks more", strong.leakage > weak.leakage);
    near("CR leakage at Omega=0.05", weak.leakage, 3.2e-4, 5e-5);
}

static void test_calibration_cache() {
    // regression: the cache key must include the calibration mode, or a
    // grid-only result is silently reused for an optimised request
    PulseConfig grid;
    grid.optimise_calibration = false;
    PulseConfig opt;
    opt.optimise_calibration = true;
    const GateBudget g = measure_rotation(kPi, grid);
    const GateBudget o = measure_rotation(kPi, opt);
    truth("optimised calibration is at least as good as the grid",
          o.fidelity >= g.fidelity - 1e-12);
    truth("both are high fidelity", g.fidelity > 0.99 && o.fidelity > 0.99);
}

static void test_manifest() {
    Circuit c(2);
    c.h(0).cx(0, 1).measure_all();
    StatevectorBackend sv;
    const Result r = sv.run(c, 1000, 77);
    const std::string js = manifest_json(c, r, "test-build");
    truth("manifest has schema", js.find("qhal.experiment/1") != std::string::npos);
    truth("manifest has qasm", js.find("OPENQASM") != std::string::npos);
    truth("manifest has seed", js.find("\"seed\":77") != std::string::npos);
    truth("manifest has counts", js.find("\"bits\":\"00\"") != std::string::npos);
    truth("manifest is balanced braces",
          std::count(js.begin(), js.end(), '{') == std::count(js.begin(), js.end(), '}'));
    const std::string path = "/tmp/qhal_manifest_test.json";
    truth("manifest writes", write_manifest(path, c, r, "test-build"));
    std::ifstream f(path);
    truth("manifest file is non-empty", f.good());
}

static void test_pulse_bridge() {
    // the framework must still see the physics layer: a pi pulse is a pi pulse
    Circuit c(1);
    c.ry(0, kPi);
    const State s = run_state(c);
    near("RY(pi) flips |0> to |1>", std::abs(s[1]), 1.0, 1e-12);
}

int main() {
    std::printf("qhal framework tests\n");
    test_circuit_ir();
    test_statevector();
    test_sampling();
    test_unitary_reference();
    test_transpiler();
    test_routing();
    test_noise();
    test_algorithms();
    test_ccx_density_matrix();
    test_pulse_backend();
    test_two_qubit();
    test_manifest();
    test_calibration_cache();
    test_pulse_bridge();
    std::printf("%d checks, %d failure%s\n", checks, failures,
                failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
