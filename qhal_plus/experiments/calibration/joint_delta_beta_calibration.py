#!/usr/bin/env python3
"""
Block B3 — Joint (Δ, β) active Bayesian calibration.

Two unknowns at once:
    Δ   : qubit offset (MHz) — physical detuning = δ_probe + Δ
    β   : DRAG coefficient

Fixed physics from Block A6:
    - T = 8 ns Gaussian envelope
    - Three-level transmon, closed-system evolution
    - Truth: Δ_true = +7.0 MHz, β_true = 0.50

Method:
    - Precompute P1(δ_phys, β) on a 49 × 10 grid using the RK4 simulator
    - Fit a smooth 2D spline for fast query and analytic derivatives
    - Run Bayesian inference on an 81 × 21 hypothesis grid
    - Active selection via D-optimality: max log|det(FIM)|
    - Compare against a fixed 5 × 4 sweep

What this tests:
    Does active calibration beat a fixed sweep when the parameter space
    is 2D?  In the 1D case (Block B2) the answer was ~1.10× — marginal.
    Here the FIM surface genuinely changes shape as the posterior updates,
    so the probe-to-probe adaptation matters.

Outputs:
    experiments/calibration/results/joint_delta_beta_<timestamp>.json
"""
from __future__ import annotations

import datetime
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import RectBivariateSpline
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

# ---------------------------------------------------------------------------
# Physics parameters — matched to Block A6
# ---------------------------------------------------------------------------
ALPHA = -0.33 * 2.0 * np.pi
N_DIAG = np.diag([0.0, 1.0, 2.0]).astype(complex)

T_PULSE = 8.0
SIGMA_NS = T_PULSE / 6.0
DT_NS = 0.005
A_NOM = gaussian_pi_pulse_amplitude(T_PULSE, SIGMA_NS)

# ---------------------------------------------------------------------------
# Ground truth — NOT passed to the estimator
# ---------------------------------------------------------------------------
TRUE_OFFSET_MHz = +7.0
TRUE_BETA = 0.50

# ---------------------------------------------------------------------------
# Precompute grid
# ---------------------------------------------------------------------------
DELTA_SIM = np.linspace(-70.0, 50.0, 49)     # 49 points, step 2.5 MHz
BETA_SIM = np.linspace(0.1, 1.0, 10)         # 10 points, step 0.1

# ---------------------------------------------------------------------------
# Hypothesis grid
# ---------------------------------------------------------------------------
OFFSET_GRID = np.linspace(-40.0, 40.0, 81)   # Δ prior
BETA_HYP_GRID = np.linspace(0.1, 1.0, 21)    # β prior

LOG_PRIOR_2D = -np.log(len(OFFSET_GRID) * len(BETA_HYP_GRID)) \
    * np.ones((len(OFFSET_GRID), len(BETA_HYP_GRID)))

# ---------------------------------------------------------------------------
# Calibration experiment settings
# ---------------------------------------------------------------------------
N_SHOTS = 2000
N_EXPS = 20

# Probe candidates: (probe_delta_MHz, probe_beta)
PROBE_CANDIDATES = [
    (-30.0, 0.30), (-20.0, 0.40), (-10.0, 0.50),
    (  0.0, 0.50), ( 10.0, 0.60), ( 20.0, 0.70),
    ( 30.0, 0.80),
]

# Fixed-sweep schedule — 20 experiments
FIXED_SCHEDULE = [
    (d, b)
    for d in (-20.0, -10.0, 0.0, 10.0, 20.0)
    for b in (0.30, 0.50, 0.70, 0.90)
]

SEED = 42

# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------
def simulate_p1(delta_MHz: float, beta: float) -> float:
    delta = delta_MHz * 2.0 * np.pi / 1000.0
    def H(t):
        OI, OQ = drag_envelope(t, T_PULSE, A_NOM, SIGMA_NS, beta, ALPHA)
        return transmon_hamiltonian(OI, OQ, ALPHA, 3) + delta * N_DIAG
    rho0 = np.zeros((3, 3), dtype=complex)
    rho0[0, 0] = 1.0
    rho_f = integrate_density_matrix(H, rho0, T_PULSE, DT_NS,
                                     L_ops=None, n_levels=3)
    p = float(np.real(rho_f[1, 1]))
    if not np.isfinite(p):
        raise FloatingPointError(f"Non-finite P1 at δ={delta_MHz}, β={beta}")
    return float(np.clip(p, 0.0, 1.0))

# ---------------------------------------------------------------------------
# Build spline
# ---------------------------------------------------------------------------
def build_spline() -> RectBivariateSpline:
    print("Precomputing P1 grid:")
    print(f"  δ ∈ [{DELTA_SIM[0]:.1f}, {DELTA_SIM[-1]:.1f}] MHz, "
          f"{len(DELTA_SIM)} points")
    print(f"  β ∈ [{BETA_SIM[0]:.2f}, {BETA_SIM[-1]:.2f}], "
          f"{len(BETA_SIM)} points")
    table = np.zeros((len(DELTA_SIM), len(BETA_SIM)))
    t0 = time.time()
    total = len(DELTA_SIM) * len(BETA_SIM)
    for i, d in enumerate(DELTA_SIM):
        for j, b in enumerate(BETA_SIM):
            table[i, j] = simulate_p1(float(d), float(b))
        pct = 100.0 * (i + 1) * len(BETA_SIM) / total
        if (i + 1) % 5 == 0 or i == len(DELTA_SIM) - 1:
            elapsed = time.time() - t0
            print(f"  row {i+1:>3}/{len(DELTA_SIM)}  "
                  f"{pct:5.1f}%  {elapsed:5.1f}s elapsed")

    # Sanity: at δ=0, β=0 should recover Block A's gaussian value (0.9614)
    test_p = float(RectBivariateSpline(DELTA_SIM, BETA_SIM, table, kx=3, ky=3)
                   .ev(0.0, 0.0))
    print(f"  sanity: P1(δ=0, β=0) ≈ {test_p:.6f}  "
          f"(Block A reported 0.961404)")

    spline = RectBivariateSpline(DELTA_SIM, BETA_SIM, table, kx=3, ky=3)
    return spline


# ---------------------------------------------------------------------------
# Bayesian machinery
# ---------------------------------------------------------------------------
def p1_matrix(spline, probe_delta: float) -> np.ndarray:
    """P1 for all (Δ, β_hyp) hypotheses at a given probe."""
    out = np.empty((len(OFFSET_GRID), len(BETA_HYP_GRID)))
    for i, delta_hyp in enumerate(OFFSET_GRID):
        for j, beta_hyp in enumerate(BETA_HYP_GRID):
            out[i, j] = spline.ev(probe_delta + delta_hyp, beta_hyp)
    return np.clip(out, 1e-12, 1.0 - 1e-12)


def p1_derivatives(spline, probe_delta: float):
    """Return (∂P1/∂Δ, ∂P1/∂β) as 2D matrices over hypotheses."""
    h_d = 0.5      # MHz
    h_b = 0.005    # beta

    d_delta = np.empty_like(LOG_PRIOR_2D)
    d_beta = np.empty_like(LOG_PRIOR_2D)
    for i, delta_hyp in enumerate(OFFSET_GRID):
        for j, beta_hyp in enumerate(BETA_HYP_GRID):
            x = probe_delta + delta_hyp
            d_delta[i, j] = (
                spline.ev(x + h_d, beta_hyp)
                - spline.ev(x - h_d, beta_hyp)
            ) / (2.0 * h_d)
            d_beta[i, j] = (
                spline.ev(x, beta_hyp + h_b)
                - spline.ev(x, beta_hyp - h_b)
            ) / (2.0 * h_b)
    return d_delta, d_beta


def normalize_log_2d(log_w: np.ndarray) -> np.ndarray:
    z = logsumexp(log_w)
    if not np.isfinite(z):
        raise FloatingPointError("Posterior normalization failed")
    return log_w - z


def bayes_update(spline, log_post, probe_delta, probe_beta, k):
    p = p1_matrix(spline, probe_delta)
    # For each hypothesis: P1 uses probe_beta replaced by hypothesis β
    # (probe_beta is what we programmed; the true β is what the simulator
    # sees — so we must evaluate at the *hypothesis* β, not probe_beta.)
    # Re-evaluate: p[i,j] = P1(probe_delta + Δ_i, β_j) — that's what
    # p1_matrix already returns.  probe_beta is not needed in the likelihood;
    # it only affects which hypotheses produce which observations.
    likelihood = binom.logpmf(k, N_SHOTS, p)
    return normalize_log_2d(log_post + likelihood)


def summarize_2d(log_post):
    w = np.exp(log_post)
    d_mean = float(np.sum(w * OFFSET_GRID[:, None]))
    b_mean = float(np.sum(w * BETA_HYP_GRID[None, :]))
    d_var = float(np.sum(w * (OFFSET_GRID[:, None] - d_mean) ** 2))
    b_var = float(np.sum(w * (BETA_HYP_GRID[None, :] - b_mean) ** 2))
    cov_db = float(np.sum(w * (OFFSET_GRID[:, None] - d_mean)
                          * (BETA_HYP_GRID[None, :] - b_mean)))
    corr = cov_db / max(np.sqrt(d_var * b_var), 1e-15)
    return {
        "offset_mean_MHz": d_mean,
        "offset_std_MHz": float(np.sqrt(max(d_var, 0.0))),
        "beta_mean": b_mean,
        "beta_std": float(np.sqrt(max(b_var, 0.0))),
        "delta_beta_corr": corr,
    }


# ---------------------------------------------------------------------------
# FIM
# ---------------------------------------------------------------------------
def fim_and_logdet(spline, log_post, probe_delta):
    """Sum over hypotheses of D-optimal 2×2 Fisher info at this probe."""
    w = np.exp(log_post)
    p = p1_matrix(spline, probe_delta)
    dp_dd, dp_db = p1_derivatives(spline, probe_delta)
    weight = N_SHOTS / (p * (1.0 - p))
    # Sum weighted outer products
    J_dd = float(np.sum(w * weight * dp_dd * dp_dd))
    J_db = float(np.sum(w * weight * dp_dd * dp_db))
    J_bb = float(np.sum(w * weight * dp_db * dp_db))
    det = J_dd * J_bb - J_db * J_db
    # Numerical guard for near-singular matrices
    eps = 1e-12
    logdet = np.log(max(det, eps)) if J_dd > eps and J_bb > eps else -np.inf
    return logdet, J_dd, J_bb, J_db


def choose_active_probe(spline, log_post):
    """Pick (probe_delta, probe_beta) maximizing log|det FIM|."""
    scores = []
    for pd, _pb in PROBE_CANDIDATES:
        # FIM uses the probe_delta only; probe_beta is irrelevant because the
        # likelihood is p1_matrix(probe_delta) over hypotheses.  We still
        # include it in the schedule so the "physical pulse" the lab actually
        # runs is well-defined.
        logdet, *_ = fim_and_logdet(spline, log_post, pd)
        scores.append(logdet)
    scores = np.array(scores, dtype=float)
    best_i = int(np.argmax(scores))
    return PROBE_CANDIDATES[best_i], float(scores[best_i])


# ---------------------------------------------------------------------------
# Measurement truth
# ---------------------------------------------------------------------------
def measure(probe_delta: float, probe_beta: float, rng):
    """Simulate the shot from the true (Δ, β)."""
    physical_delta = probe_delta + TRUE_OFFSET_MHz
    p = simulate_p1(physical_delta, TRUE_BETA)
    k = int(rng.binomial(N_SHOTS, p))
    return k, p


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------
def run_active(spline, rng):
    log_post = LOG_PRIOR_2D.copy()
    history = []
    for n in range(N_EXPS):
        (pd, pb), logdet = choose_active_probe(spline, log_post)
        k, p_true = measure(pd, pb, rng)
        log_post = bayes_update(spline, log_post, pd, pb, k)
        row = {
            "n": n + 1, "probe_delta_MHz": pd, "probe_beta": pb,
            "k_observed": k, "P1_true": p_true,
            "logdet_FIM": logdet,
            **summarize_2d(log_post),
        }
        history.append(row)
    return log_post, history


def run_fixed(spline, rng):
    log_post = LOG_PRIOR_2D.copy()
    history = []
    for n, (pd, pb) in enumerate(FIXED_SCHEDULE[:N_EXPS]):
        k, p_true = measure(pd, pb, rng)
        log_post = bayes_update(spline, log_post, pd, pb, k)
        row = {
            "n": n + 1, "probe_delta_MHz": pd, "probe_beta": pb,
            "k_observed": k, "P1_true": p_true,
            **summarize_2d(log_post),
        }
        history.append(row)
    return log_post, history


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def print_history(name, history, active):
    print("\n" + "=" * 106)
    print(name)
    print("=" * 106)
    header = (f"{'n':>3} {'probe_δ':>8} {'probe_β':>8} {'k':>5} "
              f"{'P1':>7} {'Δ':>8} {'β':>7} {'σ_Δ':>7} {'σ_β':>7} {'corr':>7}")
    if active:
        header += " {'logdet':>9}"
    print(header)
    for r in history:
        line = (f"{r['n']:>3} {r['probe_delta_MHz']:>+8.2f} "
                f"{r['probe_beta']:>8.2f} {r['k_observed']:>5} "
                f"{r['P1_true']:>7.4f} {r['offset_mean_MHz']:>+8.3f} "
                f"{r['beta_mean']:>7.3f} {r['offset_std_MHz']:>7.3f} "
                f"{r['beta_std']:>7.3f} {r['delta_beta_corr']:>+7.3f}")
        if active:
            line += f" {r['logdet_FIM']:>9.2f}"
        print(line)


def main():
    print("=" * 106)
    print("Block B3 — Joint (Δ, β) active Bayesian calibration")
    print("=" * 106)
    print(f"Truth: Δ={TRUE_OFFSET_MHz:+.2f} MHz, β={TRUE_BETA:.2f}  (hidden)")
    print(f"Pulse: T={T_PULSE} ns, Gaussian envelope, three-level transmon")
    print(f"Shots per experiment: {N_SHOTS}   Experiments: {N_EXPS}")
    print(f"Prior: Δ ∈ [{OFFSET_GRID[0]:+.1f}, {OFFSET_GRID[-1]:+.1f}] MHz, "
          f"β ∈ [{BETA_HYP_GRID[0]:.2f}, {BETA_HYP_GRID[-1]:.2f}]")
    print()

    spline = build_spline()

    # Independent seeds
    ss = np.random.SeedSequence(SEED)
    active_seed, fixed_seed = ss.spawn(2)
    active_rng = np.random.default_rng(active_seed)
    fixed_rng = np.random.default_rng(fixed_seed)

    print("\nRunning active strategy...")
    active_log, active_hist = run_active(spline, active_rng)

    print("Running fixed strategy...")
    fixed_log, fixed_hist = run_fixed(spline, fixed_rng)

    print_history("ACTIVE STRATEGY", active_hist, True)
    print_history("FIXED STRATEGY", fixed_hist, False)

    active_final = summarize_2d(active_log)
    fixed_final = summarize_2d(fixed_log)

    print("\n" + "=" * 106)
    print("FINAL COMPARISON")
    print("=" * 106)
    print(f"  Truth: Δ={TRUE_OFFSET_MHz:+.3f} MHz, β={TRUE_BETA:.4f}")
    for name, r in (("Active", active_final), ("Fixed", fixed_final)):
        print(f"  {name:>7}: Δ={r['offset_mean_MHz']:+.3f} "
              f"(σ={r['offset_std_MHz']:.3f}), "
              f"β={r['beta_mean']:.4f} (σ={r['beta_std']:.4f}), "
              f"corr={r['delta_beta_corr']:+.3f}")

    # Convergence ratio at several checkpoints
    print("\nConvergence ratio (fixed σ / active σ):")
    print(f"  {'n':>3}  {'σ_Δ ratio':>10}  {'σ_β ratio':>10}")
    for n in (3, 5, 8, 10, 15, 20):
        a = active_hist[min(n - 1, len(active_hist) - 1)]
        f = fixed_hist[min(n - 1, len(fixed_hist) - 1)]
        sd_ratio = f["offset_std_MHz"] / max(a["offset_std_MHz"], 1e-9)
        sb_ratio = f["beta_std"] / max(a["beta_std"], 1e-9)
        print(f"  {n:>3}  {sd_ratio:>10.2f}  {sb_ratio:>10.2f}")

    # Artifact
    out_dir = ROOT / "experiments" / "calibration" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc)
    outfile = out_dir / f"joint_delta_beta_{ts.strftime('%Y%m%dT%H%M%SZ')}.json"
    artifact = {
        "experiment": "joint_delta_beta_calibration",
        "block": "B3",
        "config": {
            "truth": {"offset_MHz": TRUE_OFFSET_MHz, "beta": TRUE_BETA},
            "pulse": {"T_ns": T_PULSE, "waveform": "drag",
                      "A_rad_per_ns": float(A_NOM)},
            "alpha_rad_per_ns": ALPHA,
            "n_shots": N_SHOTS, "n_exps": N_EXPS,
            "probe_candidates": PROBE_CANDIDATES,
            "fixed_schedule": FIXED_SCHEDULE[:N_EXPS],
            "seed": SEED,
            "precompute_grid": {
                "delta_MHz": [float(DELTA_SIM[0]), float(DELTA_SIM[-1]),
                              len(DELTA_SIM)],
                "beta": [float(BETA_SIM[0]), float(BETA_SIM[-1]),
                         len(BETA_SIM)],
            },
            "hypothesis_grid": {
                "offset_MHz": [float(OFFSET_GRID[0]), float(OFFSET_GRID[-1]),
                               len(OFFSET_GRID)],
                "beta": [float(BETA_HYP_GRID[0]),
                         float(BETA_HYP_GRID[-1]),
                         len(BETA_HYP_GRID)],
            },
        },
        "active": {"history": active_hist, "final": active_final},
        "fixed": {"history": fixed_hist, "final": fixed_final},
        "timestamp_utc": ts.isoformat(),
    }
    with open(outfile, "w", encoding="utf-8") as fh:
        json.dump(artifact, fh, indent=2, allow_nan=False)
    digest = hashlib.sha256(outfile.read_bytes()).hexdigest()
    print(f"\n[OK] Artifact: {outfile.relative_to(ROOT)}")
    print(f"[OK] SHA256: {digest}")


if __name__ == "__main__":
    main()
