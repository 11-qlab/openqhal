#!/usr/bin/env python3
"""
Block G1 — Automatic pulse discovery: Fourier-modulated Gaussian vs DRAG.

Question (audit §2.G / §4.P1):
    Can a discovered waveform robustly beat DRAG across a *distribution* of
    miscalibrations, not just at the nominal operating point?

Setup:
    T = 6 ns (from A6: this is where β has the largest effect)
    δ_calib = +21.39 MHz (A6's π-pulse optimum)
    Uncertainty cloud: A_scale ∈ {0.97, 1.00, 1.03}
                        δ_unc  ∈ {-5, 0, +5} MHz
    → 9 physical points per candidate

Candidate families:
    Baseline A6: DRAG, β=0.75 (A6's reported optimum for T=6)
    Baseline β*: best robust β from a coarse DRAG β scan
    Fourier: Ω_I(t) = A·W(t)·[1 + Σₖ aₖ cos(2πkt/T)]
             Ω_Q(t) = A·W(t)·[Σₖ bₖ sin(2πkt/T)]
             with A chosen so ∫Ω_I dt = π (Gaussian area preserved)
             Optimised for robust P1, 3 harmonics per quadrature
"""
from __future__ import annotations
import datetime, hashlib, json, sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from physics import (
    gaussian_pi_pulse_amplitude, drag_envelope,
    transmon_hamiltonian, integrate_density_matrix,
)

ALPHA = -0.33 * 2.0 * np.pi
N_DIAG = np.diag([0.0, 1.0, 2.0]).astype(complex)
T = 6.0
SIGMA = T / 6.0
DT = 0.01
DELTA_CALIB = 21.39

# Uncertainty cloud: 3 amplitude × 3 detuning = 9 points
A_SCALES = (0.97, 1.00, 1.03)
DELTA_UNC = (-5.0, 0.0, 5.0)
CLOUD = [(a, d) for a in A_SCALES for d in DELTA_UNC]

N_HARM = 3   # per quadrature


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------
def sim_p1(env_I, env_Q, delta_phys_MHz):
    delta = delta_phys_MHz * 2.0 * np.pi / 1000.0
    def H(t):
        return (transmon_hamiltonian(env_I(t), env_Q(t), ALPHA, 3)
                + delta * N_DIAG)
    rho0 = np.zeros((3, 3), dtype=complex); rho0[0, 0] = 1.0
    rho = integrate_density_matrix(H, rho0, T, DT, L_ops=None, n_levels=3)
    return float(np.real(rho[1, 1]))


# ---------------------------------------------------------------------------
# Envelope constructors
# ---------------------------------------------------------------------------
def drag_envs(beta):
    A = gaussian_pi_pulse_amplitude(T, SIGMA)
    def env_I(t):
        OI, _ = drag_envelope(t, T, A, SIGMA, beta, ALPHA)
        return OI
    def env_Q(t):
        _, OQ = drag_envelope(t, T, A, SIGMA, beta, ALPHA)
        return OQ
    return env_I, env_Q


def fourier_envs(a_coeffs, b_coeffs):
    """Gaussian × Fourier modulation.  Amplitude normalised to preserve area π."""
    ts_int = np.linspace(0.0, T, 1500)
    w_int = np.exp(-0.5 * ((ts_int - T / 2.0) / SIGMA) ** 2)
    mod_int = 1.0 + sum(c * np.cos(2.0 * np.pi * (k + 1) * ts_int / T)
                        for k, c in enumerate(a_coeffs))
    integral = float(np.trapezoid(w_int * mod_int, ts_int))
    A = np.pi / max(integral, 1e-9)

    def env_I(t):
        w = np.exp(-0.5 * ((t - T / 2.0) / SIGMA) ** 2)
        mod = 1.0 + sum(c * np.cos(2.0 * np.pi * (k + 1) * t / T)
                        for k, c in enumerate(a_coeffs))
        return A * w * mod

    def env_Q(t):
        w = np.exp(-0.5 * ((t - T / 2.0) / SIGMA) ** 2)
        mod = sum(c * np.sin(2.0 * np.pi * (k + 1) * t / T)
                  for k, c in enumerate(b_coeffs))
        return A * w * mod

    return env_I, env_Q


# ---------------------------------------------------------------------------
# Robust objective
# ---------------------------------------------------------------------------
def robust_p1(env_I_base, env_Q_base):
    """Mean and worst-case P1 over the uncertainty cloud."""
    p1s = []
    for A_scale, d_unc in CLOUD:
        env_I = lambda t, s=A_scale: s * env_I_base(t)
        env_Q = lambda t, s=A_scale: s * env_Q_base(t)
        p1 = sim_p1(env_I, env_Q, DELTA_CALIB + d_unc)
        p1s.append(p1)
    p1s = np.array(p1s)
    return {"mean": float(p1s.mean()),
            "worst": float(p1s.min()),
            "best":  float(p1s.max()),
            "nominal": float(sim_p1(env_I_base, env_Q_base, DELTA_CALIB))}


def loss_factory_fourier():
    def loss(params):
        a = params[:N_HARM]
        b = params[N_HARM:]
        # Regularise toward zero modulation (avoid wild shapes)
        reg = 0.01 * (float(np.sum(a ** 2)) + float(np.sum(b ** 2)))
        try:
            eI, eQ = fourier_envs(a, b)
            r = robust_p1(eI, eQ)
        except Exception:
            return 1e6
        return (1.0 - r["mean"]) + reg
    return loss


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 84)
    print("Block G1 — Automatic pulse discovery (Fourier vs DRAG, robust)")
    print("=" * 84)
    print(f"  T = {T} ns, σ = {SIGMA:.3f}, δ_calib = {DELTA_CALIB:+.2f} MHz")
    print(f"  Uncertainty: A_scale ∈ {A_SCALES}, δ_unc ∈ {DELTA_UNC} MHz")
    print(f"  Cloud size = {len(CLOUD)} points")
    print()

    # -------------------------------------------------------------------
    # Baseline A6 — DRAG at β=0.75
    # -------------------------------------------------------------------
    print("=" * 84)
    print("Baseline A6 — DRAG β=0.75 (A6's reported optimum)")
    print("=" * 84)
    eI_a6, eQ_a6 = drag_envs(0.75)
    r_a6 = robust_p1(eI_a6, eQ_a6)
    print(f"  nominal = {r_a6['nominal']:.6f}")
    print(f"  mean    = {r_a6['mean']:.6f}")
    print(f"  worst   = {r_a6['worst']:.6f}")
    print(f"  best    = {r_a6['best']:.6f}")
    print()

    # -------------------------------------------------------------------
    # Baseline — scan DRAG β for robust mean
    # -------------------------------------------------------------------
    print("=" * 84)
    print("Baseline — DRAG β scan for robust mean P1")
    print("=" * 84)
    print(f"  {'β':>6}  {'nominal':>10}  {'mean':>10}  {'worst':>10}")
    beta_scan = {}
    for beta in (0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 1.00):
        eI, eQ = drag_envs(beta)
        r = robust_p1(eI, eQ)
        beta_scan[beta] = r
        marker = "  ← A6" if beta == 0.75 else ""
        print(f"  {beta:>6.2f}  {r['nominal']:>10.6f}  "
              f"{r['mean']:>10.6f}  {r['worst']:>10.6f}{marker}")
    beta_best_robust = max(beta_scan, key=lambda b: beta_scan[b]["mean"])
    r_beta_best = beta_scan[beta_best_robust]
    print()
    print(f"  Best robust β = {beta_best_robust:.2f}  "
          f"(mean = {r_beta_best['mean']:.6f})")
    print(f"  A6's β      = 0.75  "
          f"(mean = {r_a6['mean']:.6f})")
    gain_beta = r_beta_best["mean"] - r_a6["mean"]
    print(f"  → β tuning alone: Δmean = {gain_beta:+.6f}")
    print()

    # -------------------------------------------------------------------
    # Fourier optimisation
    # -------------------------------------------------------------------
    print("=" * 84)
    print(f"Fourier optimisation ({N_HARM} harmonics per quadrature)")
    print("=" * 84)

    # Initial guess: DRAG-like Q modulation, small I modulation
    x0 = np.array([0.0, 0.0, 0.0,  0.40, 0.15, 0.05])
    print(f"  Initial: cI = {x0[:N_HARM].tolist()}, "
          f"cQ = {x0[N_HARM:].tolist()}")

    loss_fn = loss_factory_fourier()
    r_init = robust_p1(*fourier_envs(x0[:N_HARM], x0[N_HARM:]))
    print(f"  Initial robust mean = {r_init['mean']:.6f}, "
          f"worst = {r_init['worst']:.6f}")
    print()

    print("  Running Nelder-Mead optimiser (maxiter=300)...")
    res = minimize(loss_fn, x0, method="Nelder-Mead",
                   options={"maxiter": 300, "xatol": 1e-4, "fatol": 1e-6,
                            "disp": False})
    print(f"  Converged: {res.success}   nfev={res.nfev}")
    a_opt = res.x[:N_HARM]
    b_opt = res.x[N_HARM:]
    print(f"  Optimised: cI = {np.round(a_opt, 4).tolist()}, "
          f"cQ = {np.round(b_opt, 4).tolist()}")
    eI_opt, eQ_opt = fourier_envs(a_opt, b_opt)
    r_opt = robust_p1(eI_opt, eQ_opt)
    print(f"  Robust mean  = {r_opt['mean']:.6f}")
    print(f"  Robust worst = {r_opt['worst']:.6f}")
    print(f"  Nominal      = {r_opt['nominal']:.6f}")
    print()

    # -------------------------------------------------------------------
    # Head-to-head summary
    # -------------------------------------------------------------------
    print("=" * 84)
    print("Head-to-head: DRAG vs Fourier, robust metrics")
    print("=" * 84)
    print(f"  {'strategy':>22}  {'nominal':>10}  {'mean':>10}  {'worst':>10}")
    print(f"  {'A6 DRAG (β=0.75)':>22}  {r_a6['nominal']:>10.6f}  "
          f"{r_a6['mean']:>10.6f}  {r_a6['worst']:>10.6f}")
    print(f"  {f'DRAG (β={beta_best_robust:.2f})':>22}  "
          f"{r_beta_best['nominal']:>10.6f}  "
          f"{r_beta_best['mean']:>10.6f}  "
          f"{r_beta_best['worst']:>10.6f}")
    print(f"  {'Fourier (optimised)':>22}  {r_opt['nominal']:>10.6f}  "
          f"{r_opt['mean']:>10.6f}  {r_opt['worst']:>10.6f}")
    print()

    gain_mean = r_opt["mean"] - r_beta_best["mean"]
    gain_worst = r_opt["worst"] - r_beta_best["worst"]
    print(f"  Fourier over best DRAG:")
    print(f"    Δmean  = {gain_mean:+.6f}   "
          f"({100*gain_mean:+.3f} pts)")
    print(f"    Δworst = {gain_worst:+.6f}   "
          f"({100*gain_worst:+.3f} pts)")
    print()

    # -------------------------------------------------------------------
    # Verdict
    # -------------------------------------------------------------------
    print("=" * 84)
    print("Verdict")
    print("=" * 84)
    if gain_mean > 0.001:
        print(f"  → Fourier BEATS DRAG robustly by {100*gain_mean:.2f} points.")
        print(f"    Real gain, not shot noise — supports audit §2.G claim")
        print(f"    that waveform-level discovery outperforms DRAG.")
    elif gain_mean > 1e-4:
        print(f"  → Fourier marginally beats DRAG ({100*gain_mean:.3f} pts).")
        print(f"    Real but small — DRAG is nearly optimal robustly at T=6 ns.")
    else:
        print(f"  → Fourier does NOT beat DRAG robustly.")
        print(f"    Conclusion: at T=6 ns, δ_calib=+21.39 MHz, the DRAG")
        print(f"    family is at (or very near) the robust optimum.  Waveform")
        print(f"    discovery offers no advantage in this regime — a strong")
        print(f"    Block A result, not a Block G negative.")
    print()

    # -------------------------------------------------------------------
    # Artifact
    # -------------------------------------------------------------------
    out_dir = ROOT / "experiments" / "pulse_discovery" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc)
    outfile = out_dir / f"g1_fourier_robust_{ts.strftime('%Y%m%dT%H%M%SZ')}.json"

    artifact = {
        "experiment": "fourier_robust_discovery",
        "block": "G1",
        "config": {
            "T_ns": T, "sigma_ns": SIGMA, "delta_calib_MHz": DELTA_CALIB,
            "A_scales": list(A_SCALES), "delta_unc_MHz": list(DELTA_UNC),
            "n_harmonics": N_HARM, "dt_ns": DT,
            "optimizer": "Nelder-Mead", "maxiter": 300,
        },
        "baseline_a6": r_a6,
        "beta_scan": {str(b): r for b, r in beta_scan.items()},
        "beta_best_robust": beta_best_robust,
        "fourier": {
            "cI": a_opt.tolist(), "cQ": b_opt.tolist(),
            "initial_cI": x0[:N_HARM].tolist(),
            "initial_cQ": x0[N_HARM:].tolist(),
            "robust": r_opt, "nfev": int(res.nfev),
        },
        "verdict": {
            "fourier_vs_best_drag_mean": gain_mean,
            "fourier_vs_best_drag_worst": gain_worst,
            "beats_drag": bool(gain_mean > 0.001),
        },
        "timestamp_utc": ts.isoformat(),
    }
    with open(outfile, "w") as fh:
        json.dump(artifact, fh, indent=2, allow_nan=False)
    print(f"[OK] Artifact: {outfile.relative_to(ROOT)}")
    print(f"[OK] SHA256: {hashlib.sha256(outfile.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
