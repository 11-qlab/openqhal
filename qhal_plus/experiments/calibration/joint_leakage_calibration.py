#!/usr/bin/env python3
"""
Block B4 — Joint (Δ, β) calibration from LEAKAGE, not P1.

Motivation (from B3): P1 is nearly blind to the difference between Δ and β.
The Δ-β correlation in the B3 posterior was 0.94–0.999.  Calibration from P1
fails regardless of active-vs-fixed strategy.

Hypothesis: P_leak = P(|2>) responds to both parameters with DIFFERENT
functional forms (δ shifts the AC Stark balance; β adds derivative
quadrature suppression), so the leakage posterior should show lower
Δ-β correlation and active selection should start to win.

Protocol identical to B3 except:
    - Observable:   P_leak  (instead of P1)
    - Shot model:   Binomial(N_SHOTS, P_leak)  — but P_leak is 1e-3,
                    so at N=2000 we get ~2 successes per experiment on
                    average.  That's Poisson-regime.  Use N_SHOTS=20000
                    to get ~10-20 counts so the Bayesian update is
                    informative.  This is realistic: leakage measurements
                    on hardware already use high shot counts.
    - Grid bounds:  β ∈ [0.0, 1.0]  (extend to 0 to fix the B3 sanity
                    extrapolation artifact)
    - Spline:       PCHIP in β for monotone behaviour (leakage decreases
                    monotonically with β near optimum), cubic in δ.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.special import logsumexp
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from physics import (
    gaussian_pi_pulse_amplitude,
    drag_envelope,
    transmon_hamiltonian,
    integrate_density_matrix,
)

ALPHA = -0.33 * 2.0 * np.pi
N_DIAG = np.diag([0.0, 1.0, 2.0]).astype(complex)
T_PULSE = 8.0
SIGMA_NS = T_PULSE / 6.0
DT_NS = 0.005
A_NOM = gaussian_pi_pulse_amplitude(T_PULSE, SIGMA_NS)

TRUE_OFFSET_MHz = +7.0
TRUE_BETA = 0.50

# Grids
DELTA_SIM = np.linspace(-70.0, 50.0, 49)
BETA_SIM = np.linspace(0.0, 1.0, 11)             # includes β=0

OFFSET_GRID = np.linspace(-40.0, 40.0, 81)
BETA_HYP_GRID = np.linspace(0.0, 1.0, 21)

# Higher shots — leakage is a 1e-3-probability event
N_SHOTS = 20000
N_EXPS = 20
SEED = 42

PROBE_CANDIDATES = [
    (-40.0, 0.0), (-30.0, 0.25), (-20.0, 0.5),
    (-10.0, 0.75), (0.0, 0.5), (10.0, 0.25),
    (20.0, 0.0), (30.0, 0.5),
]
FIXED_SCHEDULE = [
    (d, b)
    for d in (-40.0, -30.0, -20.0, -10.0, 0.0)
    for b in (0.0, 0.25, 0.5, 0.75)
]


def simulate_leak(delta_MHz: float, beta: float) -> float:
    delta = delta_MHz * 2.0 * np.pi / 1000.0
    def H(t):
        OI, OQ = drag_envelope(t, T_PULSE, A_NOM, SIGMA_NS, beta, ALPHA)
        return transmon_hamiltonian(OI, OQ, ALPHA, 3) + delta * N_DIAG
    rho0 = np.zeros((3, 3), dtype=complex); rho0[0, 0] = 1.0
    rho_f = integrate_density_matrix(H, rho0, T_PULSE, DT_NS,
                                     L_ops=None, n_levels=3)
    p_leak = float(np.real(rho_f[2, 2]))
    if not np.isfinite(p_leak):
        raise FloatingPointError(f"Non-finite leak at δ={delta_MHz}, β={beta}")
    return float(np.clip(p_leak, 0.0, 1.0))


def build_spline():
    print("Precomputing P_leak grid:")
    print(f"  δ ∈ [{DELTA_SIM[0]:.1f}, {DELTA_SIM[-1]:.1f}] MHz, "
          f"{len(DELTA_SIM)} points")
    print(f"  β ∈ [{BETA_SIM[0]:.2f}, {BETA_SIM[-1]:.2f}], {len(BETA_SIM)} points")
    table = np.zeros((len(DELTA_SIM), len(BETA_SIM)))
    t0 = time.time()
    for i, d in enumerate(DELTA_SIM):
        for j, b in enumerate(BETA_SIM):
            table[i, j] = simulate_leak(float(d), float(b))
        if (i + 1) % 10 == 0 or i == len(DELTA_SIM) - 1:
            print(f"  row {i+1:>3}/{len(DELTA_SIM)}  "
                  f"{time.time()-t0:5.1f}s elapsed")
    # Sanity at interior points
    interp = RegularGridInterpolator(
        (DELTA_SIM, BETA_SIM), table, method="linear", bounds_error=False,
        fill_value=None,
    )
    def _peek(d, b):
        return float(interp(np.array([[d, b]]))[0])
    print(f"  sanity P_leak(δ=0, β=0)     ≈ "
          f"{_peek(0.0, 0.0):.3e}  (A2: 5.88e-3)")
    print(f"  sanity P_leak(δ=-20, β=0)   ≈ "
          f"{_peek(-20.0, 0.0):.3e}  (A6: 1.10e-3)")
    print(f"  sanity P_leak(δ=0, β=0.5)   ≈ "
          f"{_peek(0.0, 0.5):.3e}  (A2: 2.61e-3)")
    return interp


LOG_PRIOR_2D = -np.log(len(OFFSET_GRID) * len(BETA_HYP_GRID)) * np.ones(
    (len(OFFSET_GRID), len(BETA_HYP_GRID))
)


def leak_matrix(interp, probe_delta):
    pts = np.array([
        [probe_delta + d, b]
        for d in OFFSET_GRID for b in BETA_HYP_GRID
    ])
    return np.clip(interp(pts).reshape(len(OFFSET_GRID), len(BETA_HYP_GRID)),
                   1e-15, 1.0 - 1e-15)


def normalize_log_2d(lw):
    z = logsumexp(lw)
    if not np.isfinite(z):
        raise FloatingPointError("Normalization failed")
    return lw - z


def bayes_update(interp, log_post, probe_delta, k):
    p = leak_matrix(interp, probe_delta)
    ll = binom.logpmf(k, N_SHOTS, p)
    return normalize_log_2d(log_post + ll)


def summarize_2d(log_post):
    w = np.exp(log_post)
    d_mean = float(np.sum(w * OFFSET_GRID[:, None]))
    b_mean = float(np.sum(w * BETA_HYP_GRID[None, :]))
    d_var = float(np.sum(w * (OFFSET_GRID[:, None] - d_mean) ** 2))
    b_var = float(np.sum(w * (BETA_HYP_GRID[None, :] - b_mean) ** 2))
    cov = float(np.sum(w * (OFFSET_GRID[:, None] - d_mean)
                       * (BETA_HYP_GRID[None, :] - b_mean)))
    corr = cov / max(np.sqrt(d_var * b_var), 1e-15)
    return {
        "offset_mean_MHz": d_mean,
        "offset_std_MHz": float(np.sqrt(max(d_var, 0.0))),
        "beta_mean": b_mean,
        "beta_std": float(np.sqrt(max(b_var, 0.0))),
        "delta_beta_corr": corr,
    }


def fim_logdet(interp, log_post, probe_delta):
    w = np.exp(log_post)
    p = leak_matrix(interp, probe_delta)
    h_d, h_b = 1.0, 0.02
    def grad(col_idx):
        m = np.empty_like(p)
        for i, d in enumerate(OFFSET_GRID):
            for j, b in enumerate(BETA_HYP_GRID):
                x = probe_delta + d
                if col_idx == 0:
                    hi = interp(np.array([[x + h_d, b]]))[0]
                    lo = interp(np.array([[x - h_d, b]]))[0]
                else:
                    hi = interp(np.array([[x, min(b + h_b, 1.0)]]))[0]
                    lo = interp(np.array([[x, max(b - h_b, 0.0)]]))[0]
                m[i, j] = (hi - lo) / (2.0 * (h_d if col_idx == 0 else h_b))
        return m
    dp_dd = grad(0); dp_db = grad(1)
    weight = N_SHOTS / (p * (1.0 - p))
    J_dd = float(np.sum(w * weight * dp_dd * dp_dd))
    J_db = float(np.sum(w * weight * dp_dd * dp_db))
    J_bb = float(np.sum(w * weight * dp_db * dp_db))
    det = J_dd * J_bb - J_db * J_db
    return float(np.log(max(det, 1e-30))), J_dd, J_bb, J_db


def choose_active(interp, log_post):
    scores = [fim_logdet(interp, log_post, pd)[0] for pd, _ in PROBE_CANDIDATES]
    best = int(np.argmax(scores))
    return PROBE_CANDIDATES[best], float(scores[best])


def measure(probe_delta, probe_beta, rng):
    p = simulate_leak(probe_delta + TRUE_OFFSET_MHz, TRUE_BETA)
    k = int(rng.binomial(N_SHOTS, p))
    return k, p


def run_active(interp, rng):
    log_post = LOG_PRIOR_2D.copy()
    hist = []
    for n in range(N_EXPS):
        (pd, pb), ld = choose_active(interp, log_post)
        k, p = measure(pd, pb, rng)
        log_post = bayes_update(interp, log_post, pd, k)
        hist.append({
            "n": n + 1, "probe_delta_MHz": pd, "probe_beta": pb,
            "k_observed": k, "P_leak_true": p, "logdet_FIM": ld,
            **summarize_2d(log_post),
        })
    return log_post, hist


def run_fixed(interp, rng):
    log_post = LOG_PRIOR_2D.copy()
    hist = []
    for n, (pd, pb) in enumerate(FIXED_SCHEDULE[:N_EXPS]):
        k, p = measure(pd, pb, rng)
        log_post = bayes_update(interp, log_post, pd, k)
        hist.append({
            "n": n + 1, "probe_delta_MHz": pd, "probe_beta": pb,
            "k_observed": k, "P_leak_true": p, **summarize_2d(log_post),
        })
    return log_post, hist


def print_hist(name, hist, active):
    print("\n" + "=" * 106)
    print(name)
    print("=" * 106)
    hdr = (f"{'n':>3} {'probe_δ':>8} {'probe_β':>8} {'k':>5} "
           f"{'P_leak':>10} {'Δ':>8} {'β':>7} {'σ_Δ':>7} {'σ_β':>7} {'corr':>7}")
    if active:
        hdr += f" {'logdet':>9}"
    print(hdr)
    for r in hist:
        line = (f"{r['n']:>3} {r['probe_delta_MHz']:>+8.2f} "
                f"{r['probe_beta']:>8.2f} {r['k_observed']:>5} "
                f"{r['P_leak_true']:>10.3e} {r['offset_mean_MHz']:>+8.3f} "
                f"{r['beta_mean']:>7.3f} {r['offset_std_MHz']:>7.3f} "
                f"{r['beta_std']:>7.3f} {r['delta_beta_corr']:>+7.3f}")
        if active:
            line += f" {r['logdet_FIM']:>9.2f}"
        print(line)


def main():
    print("=" * 106)
    print("Block B4 — Joint (Δ, β) calibration from LEAKAGE")
    print("=" * 106)
    print(f"Truth: Δ={TRUE_OFFSET_MHz:+.2f} MHz, β={TRUE_BETA:.2f}  (hidden)")
    print(f"Observable: P_leak = P(|2>)   Shots/exp: {N_SHOTS}")
    print(f"Experiments: {N_EXPS}   Seed: {SEED}")
    print(f"Prior: Δ ∈ [{OFFSET_GRID[0]:+.1f}, {OFFSET_GRID[-1]:+.1f}] MHz, "
          f"β ∈ [{BETA_HYP_GRID[0]:.2f}, {BETA_HYP_GRID[-1]:.2f}]")
    print()

    interp = build_spline()

    ss = np.random.SeedSequence(SEED)
    a_seed, f_seed = ss.spawn(2)
    a_rng = np.random.default_rng(a_seed)
    f_rng = np.random.default_rng(f_seed)

    print("\nRunning active strategy...")
    a_log, a_hist = run_active(interp, a_rng)
    print("Running fixed strategy...")
    f_log, f_hist = run_fixed(interp, f_rng)

    print_hist("ACTIVE STRATEGY (leakage observable)", a_hist, True)
    print_hist("FIXED STRATEGY (leakage observable)", f_hist, False)

    a_final = summarize_2d(a_log)
    f_final = summarize_2d(f_log)

    print("\n" + "=" * 106)
    print("FINAL COMPARISON — B4 (leakage) vs B3 (P1)")
    print("=" * 106)
    print(f"  Truth: Δ={TRUE_OFFSET_MHz:+.3f} MHz, β={TRUE_BETA:.4f}")
    print()
    print(f"  B4 Active (leak): Δ={a_final['offset_mean_MHz']:+.3f} "
          f"(σ={a_final['offset_std_MHz']:.3f}), "
          f"β={a_final['beta_mean']:.4f} (σ={a_final['beta_std']:.4f}), "
          f"corr={a_final['delta_beta_corr']:+.3f}")
    print(f"  B4 Fixed  (leak): Δ={f_final['offset_mean_MHz']:+.3f} "
          f"(σ={f_final['offset_std_MHz']:.3f}), "
          f"β={f_final['beta_mean']:.4f} (σ={f_final['beta_std']:.4f}), "
          f"corr={f_final['delta_beta_corr']:+.3f}")
    print()
    print(f"  B3 reference (P1, β correlation collapsed):")
    print(f"    corr(Δ,β) active = +0.936,  fixed = +0.999")
    print(f"    σ_β active = 0.259,  σ_β fixed = 0.178  (truth β=0.50)")

    print("\nConvergence ratio (fixed σ / active σ):")
    print(f"  {'n':>3}  {'σ_Δ ratio':>10}  {'σ_β ratio':>10}")
    for n in (3, 5, 8, 10, 15, 20):
        a = a_hist[min(n-1, len(a_hist)-1)]
        f = f_hist[min(n-1, len(f_hist)-1)]
        print(f"  {n:>3}  "
              f"{f['offset_std_MHz']/max(a['offset_std_MHz'],1e-9):>10.2f}  "
              f"{f['beta_std']/max(a['beta_std'],1e-9):>10.2f}")

    out_dir = ROOT / "experiments" / "calibration" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc)
    outfile = out_dir / f"joint_leak_{ts.strftime('%Y%m%dT%H%M%SZ')}.json"
    artifact = {
        "experiment": "joint_leakage_calibration",
        "block": "B4",
        "observable": "P_leak = P(|2>)",
        "config": {
            "truth": {"offset_MHz": TRUE_OFFSET_MHz, "beta": TRUE_BETA},
            "pulse": {"T_ns": T_PULSE, "A_rad_per_ns": float(A_NOM)},
            "alpha_rad_per_ns": ALPHA,
            "n_shots": N_SHOTS, "n_exps": N_EXPS,
            "probe_candidates": PROBE_CANDIDATES,
            "fixed_schedule": FIXED_SCHEDULE[:N_EXPS],
            "seed": SEED,
        },
        "active": {"history": a_hist, "final": a_final},
        "fixed": {"history": f_hist, "final": f_final},
        "comparison_to_b3": {
            "b3_corr_active": 0.936,
            "b3_corr_fixed": 0.999,
            "b3_sigma_beta_active": 0.259,
            "b3_sigma_beta_fixed": 0.178,
        },
        "timestamp_utc": ts.isoformat(),
    }
    with open(outfile, "w") as fh:
        json.dump(artifact, fh, indent=2, allow_nan=False)
    print(f"\n[OK] Artifact: {outfile.relative_to(ROOT)}")
    print(f"[OK] SHA256: {hashlib.sha256(outfile.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
