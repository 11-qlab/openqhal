// Tests for the C++ port. Golden values come from the Python suite
// (tsim.py / qec.py / calib.py) and are reproduced to 1e-5 unless noted.
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "qhal/calibration.hpp"
#include "qhal/cma.hpp"
#include "qhal/pulse.hpp"
#include "qhal/qec.hpp"
#include "qhal/surface.hpp"

using namespace qhal;

static int failures = 0;
static int checks = 0;

static void expect_near(const char* what, double got, double want, double tol) {
    ++checks;
    const double err = std::abs(got - want);
    if (!(err <= tol)) {
        ++failures;
        std::printf("FAIL %-46s got %.8g want %.8g (err %.2g > %.2g)\n", what,
                    got, want, err, tol);
    }
}

static void expect_true(const char* what, bool ok) {
    ++checks;
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what);
    }
}

static void test_matrix() {
    const Mat a = Mat::eye(3);
    expect_near("eye*eye trace", std::real(trace(a * a)), 3.0, 1e-15);

    Mat x(2, 2);
    x(0, 1) = x(1, 0) = cx{1.0, 0.0};
    const Mat x2 = x * x;
    expect_near("X^2 = I", std::abs(x2(0, 0) - 1.0), 0.0, 1e-15);

    // expm of a diagonal matrix
    Mat d(2, 2);
    d(0, 0) = cx{-1.0, 0.0};
    d(1, 1) = cx{-2.0, 0.0};
    const Mat e = expm(d);
    expect_near("expm diag 0", std::abs(e(0, 0) - std::exp(-1.0)), 0.0, 1e-14);
    expect_near("expm diag 1", std::abs(e(1, 1) - std::exp(-2.0)), 0.0, 1e-14);

    // expm of a rotation generator: exp(-i pi/2 X) = -i X
    Mat g(2, 2);
    g(0, 1) = cx{0.0, -1.0};
    g(1, 0) = cx{0.0, -1.0};
    const Mat r = expm(g * (kPi / 2.0));
    expect_near("exp(-i pi/2 X)", std::abs(r(0, 1) - cx{0.0, -1.0}), 0.0, 1e-14);

    // least squares on an exact linear model
    std::vector<std::vector<double>> A = {{1, 0}, {0, 1}, {1, 1}, {2, 1}};
    std::vector<double> b = {1, 2, 3, 4};   // y = 1*x0 + 2*x1 exactly
    const auto c = lstsq(A, b);
    expect_near("lstsq c0", c[0], 1.0, 1e-9);
    expect_near("lstsq c1", c[1], 2.0, 1e-9);
}

static void test_transmon() {
    // idle for one T1 must leave exactly 1/e in |1>
    const Mat S = liouvillian(250000.0, 150000.0, 0.0);
    Mat rho(3, 3);
    rho(1, 1) = cx{1.0, 0.0};
    expect_near("T1 decay at t = T1", std::real(idle(rho, 250000.0, S)(1, 1)),
                std::exp(-1.0), 1e-10);

    // coherence must decay at T2
    Mat coh(3, 3);
    coh(0, 1) = coh(1, 0) = cx{0.5, 0.0};
    const double c = std::abs(idle(coh, 150000.0, S)(0, 1));
    expect_near("T2 coherence at t = T2", c, 0.5 * std::exp(-1.0), 1e-9);

    // a pi pulse from a weak drive
    const Pulse p = square_pulse(0.15, 20.944);
    const Mat U = propagator(p.oi, p.oq, 0.0);
    expect_near("weak pi pulse P1", std::norm(U(1, 0)), 0.9960, 2e-3);

    // the strong pulse leaks: 13 % in |2>
    const Pulse s = square_pulse(1.2566, 2.5);
    const Mat Us = propagator(s.oi, s.oq, 0.0);
    expect_near("strong pi pulse leakage", std::norm(Us(2, 0)), 0.1331, 2e-3);
}

static void test_pulse_metrics() {
    const Pulse p = make_pulse("drag", 6.0, 0.8);
    const Mat U = propagator(p.oi, p.oq, 21.389 * 2 * kPi / 1000.0);
    const Metrics m = metrics(U);
    expect_near("DRAG T=6 P1", m.P1, 0.995156, 2e-5);
    expect_near("DRAG T=6 F_avg2", m.F_avg2, 0.996776, 2e-5);
    expect_near("DRAG T=6 leakage", m.leakage, 0.003895, 2e-5);
    expect_near("DRAG T=6 p_coh", m.p_coh, 0.000945, 2e-5);
    expect_true("p_coh >= 0", m.p_coh >= 0.0);
    expect_true("F_cond <= 1", m.F_cond <= 1.0 + 1e-12);

    const Pulse p4 = make_pulse("drag", 4.0, 0.75);
    const Metrics m4 = metrics(propagator(p4.oi, p4.oq, 34.639 * 2 * kPi / 1000.0));
    expect_near("DRAG T=4 P1", m4.P1, 0.965678, 2e-5);
    expect_near("DRAG T=4 leakage", m4.leakage, 0.027475, 2e-5);

    // Fourier family is a superset of DRAG
    FourierCoeffs c;
    c.a = {0, 0}; c.b = {0, 0}; c.q = {0, 0}; c.beta = 0.8;
    const Pulse f = make_pulse("fourier", 6.0, 0.0, &c, 2);
    const Metrics mf = metrics(propagator(f.oi, f.oq, 21.389 * 2 * kPi / 1000.0));
    expect_near("Fourier(x=0) reproduces DRAG", mf.P1, m.P1, 2e-3);
}

static void test_qec() {
    expect_near("QEC noiseless 0L", round_dm(0.0, 0.0, 0), 0.0, 1e-12);
    expect_near("QEC noiseless 1L", round_dm(0.0, 0.0, 1), 0.0, 1e-12);
    expect_near("QEC pauli only 0L", round_dm(0.0, 2e-3, 0), 0.010610, 5e-5);
    expect_near("QEC pauli only 1L", round_dm(0.0, 2e-3, 1), 0.010610, 5e-5);
    expect_near("QEC leak only 1L", round_dm(1e-3, 0.0, 1), 0.012916, 5e-5);
    expect_near("QEC A6 0L", round_dm(4e-3, 2e-3, 0), 0.010660, 5e-5);
    expect_near("QEC A6 1L", round_dm(4e-3, 2e-3, 1), 0.060680, 5e-5);
    expect_near("QEC high leak 1L", round_dm(8e-3, 0.0, 1), 0.098760, 5e-5);

    // leakage must be invisible on the logical zero and dominant on the one
    const double e0 = round_dm(8e-3, 2e-3, 0), e1 = round_dm(8e-3, 2e-3, 1);
    expect_true("leakage asymmetry 1L >> 0L", e1 > 5.0 * e0);
}

static void test_surface() {
    for (int d : {3, 5}) {
        const SurfaceDef def = (d == 3) ? surface_d3() : surface_d5();
        const SurfaceResult r = analyse_surface(def);
        expect_true("surface checks commute", r.commute);
        expect_true("surface rank = n", r.rank == r.n);
        expect_true("every data qubit is maximally mixed", r.all_half);
        for (double v : r.pop1) expect_near("surface |1> population", v, 0.5, 1e-12);
        const SurfaceResult h = analyse_surface(def, true);
        expect_true("H frame is still maximally mixed", h.all_half_hadamard);
    }
    // the d=3 code really is distance 3: the brute-force check lives in the
    // generator (tools/emit_sc.py); here we check the logical Z weight.
    expect_true("d=3 logical Z weight 3", surface_d3().logical_z.size() == 3);
    expect_true("d=5 logical Z weight 5", surface_d5().logical_z.size() == 5);
}

static std::vector<cx> codeword3(int a, int b, int c) {
    std::vector<cx> v(27, cx{0.0, 0.0});
    v[(a * 3 + b) * 3 + c] = cx{1.0, 0.0};
    return v;
}

static void test_general_round() {
    // the general-codeword round must agree with the |000>/|111> special case
    const auto v0 = codeword3(0, 0, 0), v1 = codeword3(1, 1, 1);
    expect_near("general round 0L", round_dm_general(4e-3, 2e-3, v0, v0),
                round_dm(4e-3, 2e-3, 0), 1e-9);
    expect_near("general round 1L", round_dm_general(4e-3, 2e-3, v1, v1),
                round_dm(4e-3, 2e-3, 1), 1e-9);

    // exposure: worst case over the logical z-axis, with and without the frame
    auto sup = [](double th) {
        std::vector<cx> v(27, cx{0.0, 0.0});
        v[0] = cx{std::cos(th / 2), 0.0};
        v[(1 * 3 + 1) * 3 + 1] = cx{std::sin(th / 2), 0.0};
        return v;
    };
    const int M = 8;
    const double L = 8e-3, P = 2e-3;
    std::vector<double> e(M + 1);
    for (int i = 0; i <= M; ++i) {
        const auto v = sup(kPi * i / M);
        e[i] = round_dm_general(L, P, v, v);
    }
    double plain = 0.0, framed = 0.0;
    for (int i = 0; i <= M; ++i) {
        plain = std::max(plain, e[i]);
        framed = std::max(framed, std::min(e[i], e[M - i]));
    }
    expect_near("exposure worst case (no frame)", plain, 0.10821, 5e-4);
    expect_near("exposure worst case (framed)", framed, 0.07187, 5e-4);
}

static void test_cma() {
    CmaEs es({0.0, 0.0, 0.0}, 0.5, 7u);
    const auto x = es.run([](const std::vector<double>& v) {
        return (v[0] - 1) * (v[0] - 1) + (v[1] + 2) * (v[1] + 2)
             + (v[2] - 0.5) * (v[2] - 0.5);
    }, 900);
    expect_near("CMA x0", x[0], 1.0, 2e-2);
    expect_near("CMA x1", x[1], -2.0, 2e-2);
    expect_near("CMA x2", x[2], 0.5, 2e-2);
}

static void test_calibration() {
    Truth tr;
    std::mt19937_64 rng(4242);
    std::vector<double> t;
    for (double v = 0; v <= 84.0; v += 2.0) t.push_back(v);
    const auto p = exp_rabi(0.15, t, tr, 2000, rng);
    const FitResult r = fit_rabi(t, p);
    expect_near("Rabi recovery", r.freq, 0.15, 0.006);

    std::vector<double> t1;
    for (int k = 0; k < 15; ++k) t1.push_back(600000.0 * k / 14.0);
    const auto p1 = exp_t1(t1, tr, 2000, rng);
    expect_near("T1 recovery", fit_decay(t1, p1).tau, 250000.0, 25000.0);

    std::vector<double> rt;
    for (int k = 0; k < 25; ++k) rt.push_back(120000.0 * k / 24.0);
    const auto pr = exp_coherence(rt, tr, "ramsey", std::sqrt(2.0) / 60000.0,
                                  12, 2000, rng);
    const FitResult fr = fit_ramsey(rt, pr);
    expect_near("Ramsey detuning", fr.freq / (2 * kPi) * 1000.0, 0.05, 0.005);

    // readout must be unbiased for a pure state
    const Mat M = assignment_matrix(tr.e0, tr.e1, tr.leak_to_one);
    Mat r0(3, 3);
    r0(0, 0) = cx{1.0, 0.0};
    expect_near("readout from |0>", p_readout_one(r0, M), tr.e0, 1e-12);
}

int main() {
    std::printf("qhal_research tests\n");
    test_matrix();
    test_transmon();
    test_pulse_metrics();
    test_qec();
    test_surface();
    test_general_round();
    test_cma();
    test_calibration();
    std::printf("%d checks, %d failure%s\n", checks, failures,
                failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
