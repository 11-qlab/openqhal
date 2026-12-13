#!/usr/bin/env python3
"""
Block B5 — Ramsey protocol decouples Δ from β.

Two 1D problems from one experiment type:

  A. Fringe FREQUENCY = Δ_true (β-independent)
     Ramsey: π/2 → free-evolve(τ) → π/2 → P1(τ)
     Fringe period T_f = 1 / |Δ_true| (for programmed δ=0)

  B. Fringe CONTRAST = f(β) (Δ-independent)
     Contrast = (P1_max - P1_min) / (P1_max + P1_min)
     Dropping contrast at fixed τ indicates β miscalibration.

No Bayesian machinery needed — direct Fourier + scan.
This is what a lab would actually run.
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
    gaussian_pi_pulse_amplitude, gaussian_envelope, drag_envelope,
    transmon_hamiltonian, integrate_density_matrix,
)

ALPHA = -0.33 * 2.0 * np.pi
N_DIAG = np.diag([0.0, 1.0, 2.0]).astype(complex)

T_PI = 8.0
SIGMA_PI = T_PI / 6.0
DT = 0.005
A_PI_NOM = gaussian_pi_pulse_amplitude(T_PI, SIGMA_PI)

TRUE_OFFSET_MHz = +7.0
TRUE_BETA = 0.50

N_SHOTS = 1000
N_TAU = 60
TAU_MIN, TAU_MAX = 0.0, 150.0     # ns — long enough for ~1.5 fringes at Δ=7 MHz (period 143 ns)


def pulse_H(t, A, beta):
    OI, OQ = drag_envelope(t, T_PI, A, SIGMA_PI, beta, ALPHA)
    return transmon_hamiltonian(OI, OQ, ALPHA, 3)


def ramp_on(t, t_ramp_ns=1.0):
    """Turn drive on/off smoothly to avoid a step discontinuity."""
    if t < t_ramp_ns:
        return t / t_ramp_ns
    return 1.0


def ramsey_p1(tau_ns, delta_programmed_MHz, beta_true, shots, rng):
    """
    Run one Ramsey sequence:
      |0> → π/2(A_half) → free-evolve(τ, δ_physical) → π/2(A_half) → P1
    Uses dt-stepped integration; free evolution is applied as a phase on |1>.
    """
    # ---- π/2 pulse (half the π amplitude, and same σ) ----
    A_half = A_PI_NOM / 2.0

    def H_pi_half(t):
        return pulse_H(t, A_half, beta_true)

    rho = np.zeros((3, 3), dtype=complex)
    rho[0, 0] = 1.0

    # First π/2
    rho = integrate_density_matrix(H_pi_half, rho, T_PI, DT, L_ops=None, n_levels=3)

    # Free evolution for tau: δ_physical = delta_programmed + TRUE_OFFSET
    delta_phys = (delta_programmed_MHz + TRUE_OFFSET_MHz) * 2.0 * np.pi / 1000.0
    # Apply exact phase: |1> picks up e^{-i·δ·τ}, |2> picks up e^{-i·2δ·τ}
    phases = np.exp(-1j * delta_phys * tau_ns * np.array([0.0, 1.0, 2.0]))
    U_free = np.diag(phases).astype(complex)
    rho = U_free @ rho @ U_free.conj().T

    # Second π/2
    rho = integrate_density_matrix(H_pi_half, rho, T_PI, DT, L_ops=None, n_levels=3)

    # Sample
    p1 = float(np.clip(np.real(rho[1, 1]), 0.0, 1.0))
    k = int(rng.binomial(shots, p1))
    return k, p1


def fringe_estimate(taus, counts, shots):
    """FFT-based frequency estimate from binned Ramsey data."""
    y = np.array(counts, dtype=float) / shots - 0.5   # subtract DC
    # Zero-pad for interpolation
    n_fft = 4096
    spec = np.abs(np.fft.rfft(y, n=n_fft))
    freqs_cycles_per_ns = np.fft.rfftfreq(n_fft, d=float(taus[1] - taus[0]))
    # Ignore DC bin
    k = 1 + int(np.argmax(spec[1:]))
    f_cycles_per_ns = float(freqs_cycles_per_ns[k])
    delta_MHz = f_cycles_per_ns * 1000.0
    contrast = float((spec.max() / (n_fft / 2)) * 2.0)
    return delta_MHz, contrast


def measure_ramsey_vs_tau(delta_programmed_MHz, beta_true, rng):
    taus = np.linspace(TAU_MIN, TAU_MAX, N_TAU)
    counts = []
    for tau in taus:
        k, _p1 = ramsey_p1(tau, delta_programmed_MHz, beta_true, N_SHOTS, rng)
        counts.append(k)
    delta_est, contrast = fringe_estimate(taus, counts, N_SHOTS)
    return taus, counts, delta_est, contrast


def main():
    rng = np.random.default_rng(42)

    print("=" * 80)
    print("Block B5 — Ramsey-based calibration of (Δ, β)")
    print("=" * 80)
    print(f"Truth: Δ = {TRUE_OFFSET_MHz:+.2f} MHz, β = {TRUE_BETA:.2f} (hidden)")
    print(f"Pulse: T_pi = {T_PI} ns, σ = {SIGMA_PI:.3f} ns, A_pi_nom = {A_PI_NOM:.4f}")
    print(f"Tau range: [{TAU_MIN}, {TAU_MAX}] ns, {N_TAU} points, {N_SHOTS} shots")
    print()

    # ---- Part A: Δ from fringe frequency ----
    print("=" * 80)
    print("Part A — Δ from fringe frequency (δ_programmed = 0)")
    print("=" * 80)
    taus, counts, delta_A, contrast_A = measure_ramsey_vs_tau(0.0, TRUE_BETA, rng)
    print(f"  Fringe frequency → |Δ|      = {delta_A:.3f} MHz")
    print(f"  Truth Δ                    = {TRUE_OFFSET_MHz:+.3f} MHz")
    print(f"  Error                       = {delta_A - TRUE_OFFSET_MHz:+.3f} MHz")
    print(f"  Fringe contrast             = {contrast_A:.3f}")
    print()
    print(f"  {'τ (ns)':>8}  {'k/N':>8}  {'P1':>8}")
    for i in range(0, N_TAU, 6):
        print(f"  {taus[i]:>8.2f}  {counts[i]/N_SHOTS:>8.4f}  "
              f"{counts[i]/N_SHOTS:>8.4f}")
    print()

    # ---- Part B: verify Δ estimate independent of β ----
    print("=" * 80)
    print("Part B — Δ estimate vs β_used (should be constant)")
    print("=" * 80)
    print(f"  {'β_used':>8}  {'Δ_est':>10}  {'contrast':>10}")
    delta_by_beta = {}
    for beta in (0.30, 0.50, 0.70, 0.90):
        # Use a faster but still reliable tau range for speed
        rng2 = np.random.default_rng(hash((42, beta)) & 0xFFFFFFFF)
        _, _, d_est, c = measure_ramsey_vs_tau(0.0, beta, rng2)
        delta_by_beta[beta] = {"delta_est_MHz": d_est, "contrast": c}
        print(f"  {beta:>8.2f}  {d_est:>+10.3f}  {c:>10.3f}")
    print()

    # ---- Part C: β from contrast, Δ from frequency ----
    print("=" * 80)
    print("Part C — β from contrast at fixed τ")
    print("=" * 80)
    # At a half-fringe delay, ideal Ramsey gives P1 = 1; miscalibrated pulse gives <1.
    # Choose τ so cos(Δ·τ/2)² is maximised → τ = π / Δ_physical / 2... just use a fixed τ.
    tau_probe = 0.5 * 1000.0 / (TRUE_OFFSET_MHz * np.pi)   # half-period-ish
    print(f"  Probe τ = {tau_probe:.1f} ns  (near half fringe)")
    print()
    print(f"  {'β_used':>8}  {'P1 at τ':>10}  {'contrast':>10}")
    beta_scan = {}
    for beta in (0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80):
        rng3 = np.random.default_rng(hash((42, beta, "C")) & 0xFFFFFFFF)
        # Average over a few tau's to reduce noise on the contrast
        ps = []
        for _ in range(8):
            k, p1 = ramsey_p1(tau_probe, 0.0, beta, N_SHOTS, rng3)
            ps.append(p1)
        p1_mean = float(np.mean(ps))
        beta_scan[beta] = {"P1_at_probe_tau": p1_mean}
        print(f"  {beta:>8.2f}  {p1_mean:>10.4f}")
    best_beta = max(beta_scan, key=lambda b: beta_scan[b]["P1_at_probe_tau"])
    print()
    print(f"  β_opt (contrast max)   = {best_beta:.2f}")
    print(f"  Truth β                = {TRUE_BETA:.2f}")
    print(f"  Error                  = {best_beta - TRUE_BETA:+.2f}")
    print()

    # ---- Summary ----
    print("=" * 80)
    print("B5 vs B3+B4")
    print("=" * 80)
    print(f"  B5 Δ estimate:  {delta_A:+.3f} MHz   "
          f"error {delta_A - TRUE_OFFSET_MHz:+.3f}")
    print(f"  B5 β estimate:  {best_beta:.2f}       "
          f"error {best_beta - TRUE_BETA:+.2f}")
    print(f"  B3 σ_Δ, σ_β:    14.9 MHz, 0.26")
    print(f"  B4 σ_Δ, σ_β:    16.9 MHz, 0.29")
    print()

    # ---- Artifact ----
    out_dir = ROOT / "experiments" / "calibration" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc)
    outfile = out_dir / f"ramsey_delta_beta_{ts.strftime('%Y%m%dT%H%M%SZ')}.json"
    artifact = {
        "experiment": "ramsey_delta_beta_calibration",
        "block": "B5",
        "config": {
            "truth": {"offset_MHz": TRUE_OFFSET_MHz, "beta": TRUE_BETA},
            "pulse": {"T_pi_ns": T_PI, "sigma_pi_ns": SIGMA_PI,
                      "A_pi_nom": float(A_PI_NOM)},
            "alpha_rad_per_ns": ALPHA,
            "tau_range_ns": [TAU_MIN, TAU_MAX],
            "n_tau": N_TAU, "n_shots": N_SHOTS, "seed": 42,
        },
        "part_A": {"delta_est_MHz": delta_A, "contrast": contrast_A,
                   "error_MHz": delta_A - TRUE_OFFSET_MHz},
        "part_B": delta_by_beta,
        "part_C": {"beta_scan": beta_scan, "best_beta": best_beta,
                   "probe_tau_ns": float(tau_probe)},
        "vs_b3_b4": {"b3_sigma_delta": 14.9, "b3_sigma_beta": 0.26,
                     "b4_sigma_delta": 16.9, "b4_sigma_beta": 0.29},
        "timestamp_utc": ts.isoformat(),
    }
    with open(outfile, "w", encoding="utf-8") as fh:
        json.dump(artifact, fh, indent=2, allow_nan=False)
    print(f"[OK] Artifact: {outfile.relative_to(ROOT)}")
    print(f"[OK] SHA256: {hashlib.sha256(outfile.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
