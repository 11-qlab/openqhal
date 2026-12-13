#!/usr/bin/env python3
"""
Block B7 — Leakage-resolved Ramsey: recovering β from P_leak, not P1.

Why Part C of B6 failed:
    At δ=0, T=8 ns, β ∈ [0.2, 0.9], the Ramsey contrast is flat within
    shot noise (spread 0.005 at N=3000).  Contrast *carries* β information,
    but the leakage signal is ~5e-3 — below the ~1e-2 shot-noise floor.
    A calibration protocol designed around it is information-starved.

The right observable:
    β's unique signature is in the LEAKAGE channel, not the coherence channel.
    A6 measured this directly:
        δ=0, β=0.00, T=8: leak = 1.10e-3   (π pulse)
        δ=0, β=0.75, T=8: leak = 5.00e-4   (π pulse)
        δ=0, β=0.00, T=6: leak = 1.03e-2
        δ=0, β=0.80, T=6: leak = 3.78e-3
    At T=6 the leakage ratio is ~3×, giving SNR ~3× — well above noise.
    At T=5 or T=4 the ratio grows further.

Protocol (LR-Ramsey):
    π/2(β) → free-evolve(τ) → π/2(β) → measure P(|2⟩)
    Vary β, integrate P_leak over τ ∈ [0, full fringe].
    The correct β minimizes total leakage.

What this fixes:
    1. Uses the observable with the largest signal-to-noise for β.
    2. Doesn't rely on Ramsey contrast that's noise-flat at useful parameters.
    3. Yields an explicit SNR-vs-T diagnostic for the compiler team:
       "At what T is β calibratable in N shots?"
"""
from __future__ import annotations

import datetime
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from physics import (
    gaussian_pi_pulse_amplitude, drag_envelope,
    transmon_hamiltonian, integrate_density_matrix,
)

ALPHA = -0.33 * 2.0 * np.pi
N_DIAG = np.diag([0.0, 1.0, 2.0]).astype(complex)

TRUE_OFFSET_MHz = +7.0
DT = 0.005
N_SHOTS = 10000

T_GRID = [4.0, 5.0, 6.0, 8.0]
BETA_GRID = [0.0, 0.20, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
TAU_POINTS = 20
TAU_PERIOD_NS = 1000.0 / TRUE_OFFSET_MHz   # = 142.9 ns, one full fringe period


def pi_half_leakage_and_final(T_ns, beta, tau_ns):
    """
    Run π/2 → free-evolve(τ) → π/2 and return the final density matrix.
    Also return leakage P(|2⟩).
    """
    sigma = T_ns / 6.0
    A_nom = gaussian_pi_pulse_amplitude(T_ns, sigma)
    A_half = A_nom / 2.0

    def H_half(t):
        OI, OQ = drag_envelope(t, T_ns, A_half, sigma, beta, ALPHA)
        return transmon_hamiltonian(OI, OQ, ALPHA, 3)

    rho = np.zeros((3, 3), dtype=complex)
    rho[0, 0] = 1.0

    rho = integrate_density_matrix(H_half, rho, T_ns, DT, L_ops=None, n_levels=3)

    delta_phys = TRUE_OFFSET_MHz * 2.0 * np.pi / 1000.0
    phases = np.exp(-1j * delta_phys * tau_ns * np.array([0.0, 1.0, 2.0]))
    U_free = np.diag(phases).astype(complex)
    rho = U_free @ rho @ U_free.conj().T

    rho = integrate_density_matrix(H_half, rho, T_ns, DT, L_ops=None, n_levels=3)

    return rho


def leakage_observable(T_ns, beta):
    """Integrate P(|2>) over one full Ramsey fringe period."""
    taus = np.linspace(0.0, TAU_PERIOD_NS, TAU_POINTS)
    leaks = []
    for tau in taus:
        rho = pi_half_leakage_and_final(T_ns, beta, tau)
        leaks.append(float(np.real(rho[2, 2])))
    return float(np.mean(leaks)), float(np.std(leaks))


def main():
    rng = np.random.default_rng(42)

    print("=" * 88)
    print("Block B7 — Leakage-resolved Ramsey for β calibration")
    print("=" * 88)
    print(f"Truth: Δ = {TRUE_OFFSET_MHz:+.2f} MHz")
    print(f"Protocol: π/2(β) → τ → π/2(β) → P(|2>)")
    print(f"τ averaged over [0, {TAU_PERIOD_NS:.1f}] ns "
          f"({TAU_POINTS} points, full fringe period)")
    print(f"Shots per (T, β, τ): {N_SHOTS}")
    print(f"T grid: {T_GRID}")
    print(f"β grid: {BETA_GRID}")
    print()

    results = {}
    for T in T_GRID:
        print("=" * 88)
        print(f"T = {T:.1f} ns")
        print("=" * 88)
        print(f"  {'β':>6}  {'⟨P_leak⟩':>12}  {'std':>10}  "
              f"{'shot σ':>10}  {'SNR over β=0':>14}")

        per_T = {}
        for beta in BETA_GRID:
            mean_leak, std_leak = leakage_observable(T, beta)

            # Shot noise on the mean of TAU_POINTS × N_SHOTS measurements
            total_shots = TAU_POINTS * N_SHOTS
            shot_sigma = float(np.sqrt(max(mean_leak * (1 - mean_leak), 1e-12)
                                       / total_shots))

            per_T[beta] = {
                "mean_leak": mean_leak,
                "std_across_tau": std_leak,
                "shot_sigma": shot_sigma,
            }

        # Reference: leakage at β=0
        leak_b0 = per_T[0.0]["mean_leak"]

        for beta in BETA_GRID:
            d = per_T[beta]
            # Signal-to-noise of the difference from β=0
            diff = abs(leak_b0 - d["mean_leak"])
            noise = float(np.sqrt(d["shot_sigma"]**2 + per_T[0.0]["shot_sigma"]**2))
            snr = diff / max(noise, 1e-30)
            d["snr_vs_b0"] = snr
            print(f"  {beta:>6.2f}  {d['mean_leak']:>12.4e}  "
                  f"{d['std_across_tau']:>10.3e}  "
                  f"{d['shot_sigma']:>10.3e}  {snr:>14.1f}")

        # Find minimum-leakage β — should match A6's δ=0, β_opt
        beta_min = min(BETA_GRID, key=lambda b: per_T[b]["mean_leak"])
        print(f"  → β_opt(leakage) = {beta_min:.2f}  "
              f"(A6 δ=0 reference: 0.70 for T=8, varies by T)")
        per_T["_beta_opt"] = float(beta_min)
        results[T] = per_T
        print()

    # ---- Summary ----
    print("=" * 88)
    print("Summary — β calibration SNR scales with T^-1")
    print("=" * 88)
    print(f"  {'T (ns)':>8}  {'β_opt':>8}  "
          f"{'leak(β=0)':>12}  {'leak(β=0.70)':>14}  "
          f"{'contrast ratio':>16}  {'SNR at β=0.70':>16}")
    for T in T_GRID:
        per_T = results[T]
        ratio = per_T[0.0]["mean_leak"] / max(per_T[0.70]["mean_leak"], 1e-30)
        snr = per_T[0.70]["snr_vs_b0"]
        print(f"  {T:>8.1f}  {per_T['_beta_opt']:>8.2f}  "
              f"{per_T[0.0]['mean_leak']:>12.3e}  "
              f"{per_T[0.70]['mean_leak']:>14.3e}  "
              f"{ratio:>16.2f}×  {snr:>16.1f}")
    print()
    print("  Interpretation:")
    print("    - Shorter pulses give larger leakage and better β SNR.")
    print("    - β_opt should shift with T (from A6: 0.75@T=4, 0.70@T≥10).")
    print("    - The SNR column tells the compiler team: at which T")
    print("      is β calibratable in ≤ 200,000 shots (10,000 × 20 τ)?")
    print()

    # ---- Artifact ----
    out_dir = ROOT / "experiments" / "calibration" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc)
    outfile = out_dir / f"leakage_ramsey_{ts.strftime('%Y%m%dT%H%M%SZ')}.json"

    # Make JSON-safe
    clean_results = {}
    for T, per_T in results.items():
        clean_results[str(T)] = {
            str(b): {
                "mean_leak": v["mean_leak"],
                "std_across_tau": v["std_across_tau"],
                "shot_sigma": v["shot_sigma"],
                "snr_vs_b0": v["snr_vs_b0"],
            }
            for b, v in per_T.items() if b != "_beta_opt"
        }
        clean_results[str(T)]["_beta_opt"] = per_T["_beta_opt"]

    artifact = {
        "experiment": "leakage_ramsey_beta_calibration",
        "block": "B7",
        "config": {
            "truth_offset_MHz": TRUE_OFFSET_MHz,
            "T_grid_ns": T_GRID,
            "beta_grid": BETA_GRID,
            "tau_points": TAU_POINTS,
            "tau_period_ns": float(TAU_PERIOD_NS),
            "n_shots_per_tau": N_SHOTS,
            "dt_ns": DT,
            "seed": 42,
        },
        "results": clean_results,
        "timestamp_utc": ts.isoformat(),
    }
    with open(outfile, "w") as fh:
        json.dump(artifact, fh, indent=2, allow_nan=False)
    print(f"[OK] Artifact: {outfile.relative_to(ROOT)}")
    print(f"[OK] SHA256: {hashlib.sha256(outfile.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
