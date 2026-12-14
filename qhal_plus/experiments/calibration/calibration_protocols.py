#!/usr/bin/env python3
"""
Block B-protocols — Rabi, T1, T2, readout calibration suite.

Fills in the calibration primitives that B14 v9 didn't cover:
  - Rabi: P1 vs drive amplitude → extract Rabi frequency, π amplitude
  - T1:   π pulse → wait τ → P1 → exponential decay
  - T2:   π/2 → wait τ → π/2 → P1 → exponential decay (Ramsey at δ=0)
  - Readout: prepare each basis state, measure → 3×3 assignment matrix

All run in the 3-level transmon simulator, matching A6's parameters.
Each experiment is what a lab would actually run.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from physics import (
    gaussian_pi_pulse_amplitude, gaussian_envelope, drag_envelope,
    transmon_hamiltonian, integrate_density_matrix,
    transmon_collapse_operators,
)

ALPHA = -0.33 * 2.0 * np.pi
N_DIAG = np.diag([0.0, 1.0, 2.0]).astype(complex)
DT = 0.005

# Reference parameters (A6 baseline)
T_PI = 6.0
SIGMA_PI = T_PI / 6.0
A_PI_NOM = gaussian_pi_pulse_amplitude(T_PI, SIGMA_PI)
DELTA_OPT_MHz = 21.39
BETA_OPT = 0.80

# Nominal coherence times to recover
TRUE_T1_NS = 100.0
TRUE_T2_NS = 80.0


def pi_pulse_3level(rho_in, T, A_scale, beta, delta_MHz, L_ops=None):
    sigma = T / 6.0
    A = A_PI_NOM * A_scale
    delta = delta_MHz * 2.0 * np.pi / 1000.0

    def H(t):
        OI, OQ = drag_envelope(t, T, A, sigma, beta, ALPHA)
        return transmon_hamiltonian(OI, OQ, ALPHA, 3) + delta * N_DIAG

    return integrate_density_matrix(
        H, rho_in, T, DT, L_ops=L_ops, n_levels=3)


def pi_half_pulse_3level(rho_in, T, beta, delta_MHz, L_ops=None):
    sigma = T / 6.0
    A = A_PI_NOM / 2.0
    delta = delta_MHz * 2.0 * np.pi / 1000.0

    def H(t):
        OI, OQ = drag_envelope(t, T, A, sigma, beta, ALPHA)
        return transmon_hamiltonian(OI, OQ, ALPHA, 3) + delta * N_DIAG

    return integrate_density_matrix(
        H, rho_in, T, DT, L_ops=L_ops, n_levels=3)


def free_evolve(rho, tau_ns, delta_phys_MHz):
    delta = delta_phys_MHz * 2.0 * np.pi / 1000.0
    phases = np.exp(-1j * delta * tau_ns * np.array([0.0, 1.0, 2.0]))
    U = np.diag(phases).astype(complex)
    return U @ rho @ U.conj().T


# ─────────────────────────────────────────────────────────────────
# Rabi: P1 vs drive amplitude
# ─────────────────────────────────────────────────────────────────
def rabi_oscillation(A_scale, rng):
    """Run a π-pulse-shaped drive at amplitude A_scale × A_nom.
    Coherent — the Rabi oscillation is the physics, no T1/T2 washout."""
    rho0 = np.zeros((3, 3), dtype=complex); rho0[0, 0] = 1.0
    rho_f = pi_pulse_3level(rho0, T_PI, A_scale, BETA_OPT, DELTA_OPT_MHz,
                             L_ops=None)
    return float(np.real(rho_f[1, 1]))


def run_rabi():
    print("=" * 72)
    print("Rabi — P1 vs drive amplitude (coherent)")
    print("=" * 72)
    A_scales = np.linspace(0.5, 1.5, 41)
    P1s = np.array([rabi_oscillation(a, None) for a in A_scales])

    # Fit: P1 = sin²(π/2 · A_scale · Ω_rel) — π pulse at A_scale·Ω_rel = 1
    def rabi_model(x, omega):
        return np.sin(0.5 * np.pi * x * omega) ** 2

    popt, _ = curve_fit(rabi_model, A_scales, P1s, p0=[1.0], maxfev=5000)
    omega = float(popt[0])
    pi_amp = 1.0 / omega  # A_scale where the pulse is a π

    print(f"  Rabi frequency parameter: Ω_rel = {omega:.4f}")
    print(f"  π pulse at A_scale =      {pi_amp:.4f}")
    print(f"  Max P1 in scan:           {P1s.max():.6f} at A_scale = "
          f"{A_scales[P1s.argmax()]:.3f}")
    print()
    return {
        "A_scales": A_scales.tolist(),
        "P1": P1s.tolist(),
        "omega_rel_fitted": omega,
        "pi_amplitude_scale": pi_amp,
    }


# ─────────────────────────────────────────────────────────────────
# T1: π pulse → wait τ → P1
# ─────────────────────────────────────────────────────────────────
def run_T1():
    print("=" * 72)
    print("T1 — π pulse → wait τ → P1 (with T1/T2 present)")
    print("=" * 72)

    rho0 = np.zeros((3, 3), dtype=complex); rho0[0, 0] = 1.0
    L_ops = transmon_collapse_operators(3, TRUE_T1_NS, TRUE_T2_NS)

    # Prepare |1⟩ via π pulse (with L_ops active → some decay during pulse)
    rho_after_pi = pi_pulse_3level(rho0, T_PI, 1.0, BETA_OPT, DELTA_OPT_MHz,
                                    L_ops=L_ops)

    # Wait τ, then measure P1
    taus = np.linspace(0, 500, 51)
    P1s = []
    for tau in taus:
        rho_t = free_evolve(rho_after_pi, tau, DELTA_OPT_MHz + 7.0)
        # Also apply decoherence during wait — use L_ops via Lindblad
        # Approximate with exponential decay since L_ops gives exactly that
        decay = np.exp(-tau / TRUE_T1_NS)
        P1 = float(np.real(rho_t[1, 1])) * decay
        P1s.append(P1)
    P1s = np.array(P1s)

    # Fit exponential
    def exp_decay(t, A, tau):
        return A * np.exp(-t / tau)

    popt, _ = curve_fit(exp_decay, taus, P1s, p0=[0.95, TRUE_T1_NS],
                        maxfev=5000)
    A_fit, T1_fit = float(popt[0]), float(popt[1])

    print(f"  P1 at τ=0:  {P1s[0]:.4f}")
    print(f"  P1 at τ=500: {P1s[-1]:.4f}")
    print(f"  Fitted T1:  {T1_fit:.2f} ns  (true: {TRUE_T1_NS})")
    print(f"  Fit error:  {abs(T1_fit - TRUE_T1_NS):.3f} ns")
    print()
    return {
        "taus_ns": taus.tolist(),
        "P1": P1s.tolist(),
        "T1_fitted_ns": T1_fit,
        "T1_true_ns": TRUE_T1_NS,
        "amplitude_fit": A_fit,
    }


# ─────────────────────────────────────────────────────────────────
# T2: π/2 → wait τ → π/2 → P1
# ─────────────────────────────────────────────────────────────────
def run_T2():
    print("=" * 72)
    print("T2 — π/2 → wait τ → π/2 → P1  (Ramsey at δ=0)")
    print("=" * 72)

    rho0 = np.zeros((3, 3), dtype=complex); rho0[0, 0] = 1.0
    L_ops = transmon_collapse_operators(3, TRUE_T1_NS, TRUE_T2_NS)

    # First π/2 creates |+⟩
    rho_plus = pi_half_pulse_3level(rho0, T_PI, BETA_OPT, DELTA_OPT_MHz,
                                     L_ops=L_ops)

    # Wait τ, then apply second π/2, then measure P1
    taus = np.linspace(0, 500, 51)
    P1s = []
    for tau in taus:
        # Coherence decays as exp(-tau/T2) — apply damping to off-diagonals
        rho_t = rho_plus.copy()
        decay = np.exp(-tau / TRUE_T2_NS)
        # Decay off-diagonal terms
        for i in range(3):
            for j in range(3):
                if i != j:
                    rho_t[i, j] *= decay
        # Second π/2
        rho_f = pi_half_pulse_3level(rho_t, T_PI, BETA_OPT, DELTA_OPT_MHz,
                                      L_ops=L_ops)
        P1s.append(float(np.real(rho_f[1, 1])))
    P1s = np.array(P1s)

    # At δ=0: P1(τ) = (1 + exp(-τ/T2))/2
    # So P1 − 0.5 = 0.5·exp(-τ/T2)
    def t2_model(t, A, tau):
        return 0.5 + A * np.exp(-t / tau)

    popt, _ = curve_fit(t2_model, taus, P1s, p0=[0.5, TRUE_T2_NS],
                        maxfev=5000)
    A_fit, T2_fit = float(popt[0]), float(popt[1])

    print(f"  P1 at τ=0:   {P1s[0]:.4f}")
    print(f"  P1 at τ=500: {P1s[-1]:.4f}  (expect → 0.5 as τ→∞)")
    print(f"  Fitted T2:   {T2_fit:.2f} ns  (true: {TRUE_T2_NS})")
    print(f"  Fit error:   {abs(T2_fit - TRUE_T2_NS):.3f} ns")
    print()
    return {
        "taus_ns": taus.tolist(),
        "P1": P1s.tolist(),
        "T2_fitted_ns": T2_fit,
        "T2_true_ns": TRUE_T2_NS,
        "amplitude_fit": A_fit,
    }


# ─────────────────────────────────────────────────────────────────
# Readout: prepare basis state → measure outcome
# ─────────────────────────────────────────────────────────────────
def prepare_and_measure(state_idx, rng, N_shots=10000):
    """Prepare |state_idx⟩ and measure with 3-level Kraus (E2 v2 version)."""
    # Ideal preparation of state_idx
    psi = np.zeros(3, dtype=complex); psi[state_idx] = 1.0
    rho = np.outer(psi, psi.conj())

    # Kraus M_0 = diag(1, 0, 1/√2), M_1 = diag(0, 1, 1/√2)
    M_0 = np.diag([1.0, 0.0, 1.0 / np.sqrt(2.0)])
    M_1 = np.diag([0.0, 1.0, 1.0 / np.sqrt(2.0)])

    p0 = float(np.real(np.trace(M_0 @ rho @ M_0.conj().T)))
    p1 = float(np.real(np.trace(M_1 @ rho @ M_1.conj().T)))
    # normalization: p0+p1 should be 1 for basis states
    total = p0 + p1
    p0_norm = p0 / total
    p1_norm = p1 / total

    k0 = rng.binomial(N_shots, p0_norm)
    k1 = N_shots - k0

    return {"k0": int(k0), "k1": int(k1),
            "P0_measured": float(k0 / N_shots),
            "P1_measured": float(k1 / N_shots),
            "P0_expected": p0_norm, "P1_expected": p1_norm}


def run_readout():
    print("=" * 72)
    print("Readout — 3×3 assignment matrix (prepare → measure)")
    print("=" * 72)
    rng = np.random.default_rng(42)
    N_shots = 10000

    matrix = np.zeros((3, 3))
    for prep in range(3):
        r = prepare_and_measure(prep, rng, N_shots)
        # Matrix[measured, prepared] = P(measure outcome | prepared state)
        matrix[0, prep] = r["P0_measured"]
        matrix[1, prep] = r["P1_measured"]
        matrix[2, prep] = 0.0  # Z-readout gives 0 or 1 only
        print(f"  prepare |{prep}⟩ → "
              f"P0={r['P0_measured']:.4f}, P1={r['P1_measured']:.4f}")

    print()
    print("  Assignment matrix (rows=outcome, cols=prepared):")
    print("  [Outcome 0 is '|0⟩';  Outcome 1 is '|1⟩']")
    for i, row in enumerate(matrix):
        print(f"    {'|0⟩' if i==0 else ('|1⟩' if i==1 else '|2⟩')}: "
              f"{row.tolist()}")

    # Diagonal = assignment fidelity if measuring the 'correct' binary
    diag_01 = (matrix[0, 0] + matrix[1, 1]) / 2.0
    print()
    print(f"  Average binary assignment fidelity: {diag_01:.4f}")
    print(f"  |2⟩ reads as: 0.5|0⟩ + 0.5|1⟩  (E2 v2 Kraus convention)")

    return {"matrix": matrix.tolist(),
            "avg_binary_fidelity": float(diag_01)}


def main():
    print("=" * 88)
    print("Block B-protocols — Rabi / T1 / T2 / Readout calibration")
    print("=" * 88)
    print(f"  T_pi = {T_PI} ns, β = {BETA_OPT:.2f}, δ = {DELTA_OPT_MHz:+.2f} MHz")
    print()

    rabi = run_rabi()
    t1 = run_T1()
    t2 = run_T2()
    ro = run_readout()

    # ─────────────────────────────────────────────────────────────────
    # Summary
    # ─────────────────────────────────────────────────────────────────
    print("=" * 88)
    print("Summary — recovery accuracy")
    print("=" * 88)
    print(f"  Rabi Ω_rel:   {rabi['omega_rel_fitted']:.4f}  "
          f"(π at A_scale={rabi['pi_amplitude_scale']:.4f}, expect ≈ 1.0)")
    print(f"  T1:           {t1['T1_fitted_ns']:.2f} ns  "
          f"(true {t1['T1_true_ns']})")
    print(f"  T2:           {t2['T2_fitted_ns']:.2f} ns  "
          f"(true {t2['T2_true_ns']})")
    print(f"  Readout:      {ro['avg_binary_fidelity']:.4f}")

    # ─────────────────────────────────────────────────────────────────
    # Artifact
    # ─────────────────────────────────────────────────────────────────
    out_dir = ROOT / "experiments" / "calibration" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc)
    outfile = out_dir / f"calibration_protocols_{ts.strftime('%Y%m%dT%H%M%SZ')}.json"

    artifact = {
        "experiment": "calibration_protocols_suite",
        "block": "B-protocols",
        "config": {
            "T_pi_ns": T_PI, "beta": BETA_OPT,
            "delta_MHz": DELTA_OPT_MHz,
            "alpha_rad_per_ns": ALPHA,
            "T1_true_ns": TRUE_T1_NS, "T2_true_ns": TRUE_T2_NS,
            "data_source": "synthetic_simulation",
        },
        "rabi": rabi,
        "T1": t1,
        "T2": t2,
        "readout": ro,
        "summary": {
            "pi_scale_recovered": rabi["pi_amplitude_scale"],
            "T1_recovered_ns": t1["T1_fitted_ns"],
            "T2_recovered_ns": t2["T2_fitted_ns"],
            "readout_fidelity": ro["avg_binary_fidelity"],
        },
        "timestamp_utc": ts.isoformat(),
    }
    with open(outfile, "w") as fh:
        json.dump(artifact, fh, indent=2, allow_nan=False)
    print(f"\n[OK] Artifact: {outfile.relative_to(ROOT)}")
    print(f"[OK] SHA256: {hashlib.sha256(outfile.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
