#!/usr/bin/env python3
"""
Block A-5level — 5-level transmon validation of the 3-level model.

Every A/B/G result so far used n_levels=3.  The transmon has infinitely
many levels; the 3-level approximation is valid only if population in
|3⟩ and |4⟩ remains negligible at the pulse parameters used.

Question: at A6's operating point (T=6 ns, β=0.80, δ=21.39 MHz),
is the 3-level result still accurate, or does 5-level give a different
answer?

Method: run the same π-pulse experiment at n_levels=3 and n_levels=5.
Compare P1, P_leak (P|2⟩), and P_high (P|3⟩+P|4⟩).

The transmon Hamiltonian in the RWA frame (from physics/transmon.py):
    H = ω_q·n + (α/2)·n(n−1) + Ω_I·X + Ω_Q·Y + δ·n
For n_levels=5, the level energies are:
    E_0 = 0
    E_1 = ω_q
    E_2 = 2ω_q + α
    E_3 = 3ω_q + 3α
    E_4 = 4ω_q + 6α
Transition frequencies:
    |1⟩→|2⟩ at ω_q + α       (330 MHz below carrier at α=-330 MHz)
    |2⟩→|3⟩ at ω_q + 2α      (660 MHz below)
    |3⟩→|4⟩ at ω_q + 3α      (990 MHz below)

The pulse at ω_q is detuned by α·(k−1) from the |k⟩→|k+1⟩ transition.
For typical Ω_I ≈ 0.94 rad/ns = 150 MHz at peak, the ratio to the |2⟩→|3⟩
detuning is 150/660 ≈ 0.23 — enough for small |3⟩ population.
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
    transmon_collapse_operators,
)

ALPHA = -0.33 * 2.0 * np.pi
N_DIAG_3 = np.diag([0.0, 1.0, 2.0]).astype(complex)
N_DIAG_5 = np.diag([0.0, 1.0, 2.0, 3.0, 4.0]).astype(complex)
DT = 0.005

# A6 optimal π-pulse parameters
A6_OPTIMA = {
    4.0:  (0.75, +34.64),
    6.0:  (0.80, +21.39),
    8.0:  (0.75, +10.78),
    12.0: (0.70,  +3.86),
    16.0: (0.70,  +2.14),
}

T1_NS = 100.0
T2_NS = 80.0


def simulate_pi(T, beta, delta_MHz, n_levels):
    """Run a π pulse at (T, β, δ); return full population vector."""
    sigma = T / 6.0
    A = gaussian_pi_pulse_amplitude(T, sigma)
    delta = delta_MHz * 2.0 * np.pi / 1000.0
    N_DIAG = N_DIAG_3 if n_levels == 3 else N_DIAG_5

    def H(t):
        OI, OQ = drag_envelope(t, T, A, sigma, beta, ALPHA)
        return transmon_hamiltonian(OI, OQ, ALPHA, n_levels) + delta * N_DIAG

    rho = np.zeros((n_levels, n_levels), dtype=complex)
    rho[0, 0] = 1.0

    # First run coherent (T1/T2 off) to compare ideal behavior
    rho_coherent = integrate_density_matrix(
        H, rho, T, DT, L_ops=None, n_levels=n_levels)
    pops_coherent = np.real(np.diag(rho_coherent))

    # Then with T1/T2 to check realistic case
    L_ops = transmon_collapse_operators(n_levels, T1_NS, T2_NS)
    rho_real = integrate_density_matrix(
        H, rho, T, DT, L_ops=L_ops, n_levels=n_levels)
    pops_real = np.real(np.diag(rho_real))

    return {
        "coherent": pops_coherent.tolist(),
        "with_T1T2": pops_real.tolist(),
        "trace_coherent": float(np.real(np.trace(rho_coherent))),
        "trace_real": float(np.real(np.trace(rho_real))),
    }


def main():
    print("=" * 88)
    print("Block A-5level — 3-level vs 5-level transmon comparison")
    print("=" * 88)
    print(f"  α = {ALPHA:+.4f} rad/ns  ({ALPHA/(2*np.pi):+.1f} MHz)")
    print(f"  T1 = {T1_NS} ns, T2 = {T2_NS} ns")
    print(f"  A6 optima: {sorted(A6_OPTIMA)}")
    print()

    # ─────────────────────────────────────────────────────────────────
    # Per-T comparison
    # ─────────────────────────────────────────────────────────────────
    print("=" * 88)
    print("Coherent limit — P1 comparison and higher-level population")
    print("=" * 88)
    print(f"  {'T':>4}  {'β':>5}  {'δ':>7}  "
          f"{'P1_3':>10}  {'P1_5':>10}  {'ΔP1':>10}  "
          f"{'P2_5':>9}  {'P34_5':>9}")

    results = {}
    for T in sorted(A6_OPTIMA):
        beta, delta = A6_OPTIMA[T]
        r3 = simulate_pi(T, beta, delta, 3)
        r5 = simulate_pi(T, beta, delta, 5)

        p1_3 = r3["coherent"][1]
        p1_5 = r5["coherent"][1]
        p2_5 = r5["coherent"][2]
        p34_5 = r5["coherent"][3] + r5["coherent"][4]

        results[T] = {
            "beta": beta, "delta_MHz": delta,
            "P1_3level": p1_3, "P1_5level": p1_5,
            "delta_P1": p1_5 - p1_3,
            "P2_5level": p2_5,
            "P_high_5level": p34_5,
            "coherent_3level": r3["coherent"],
            "coherent_5level": r5["coherent"],
            "with_T1T2_3level": r3["with_T1T2"],
            "with_T1T2_5level": r5["with_T1T2"],
            "trace_3level": r3["trace_coherent"],
            "trace_5level": r5["trace_coherent"],
        }

        print(f"  {T:>4.1f}  {beta:>5.2f}  {delta:>+7.2f}  "
              f"{p1_3:>10.6f}  {p1_5:>10.6f}  {p1_5-p1_3:>+10.6f}  "
              f"{p2_5:>9.3e}  {p34_5:>9.3e}")

    print()

    # ─────────────────────────────────────────────────────────────────
    # Key question: is 3-level sufficient?
    # ─────────────────────────────────────────────────────────────────
    max_delta_p1 = max(abs(r["delta_P1"]) for r in results.values())
    max_p_high = max(r["P_high_5level"] for r in results.values())
    max_p2 = max(r["P2_5level"] for r in results.values())

    print("=" * 88)
    print("Verdict — is 3-level sufficient for the A6 operating points?")
    print("=" * 88)
    print(f"  Max |ΔP1| (5-level − 3-level):  {max_delta_p1:.6f}")
    print(f"  Max P2 in 5-level:              {max_p2:.3e}")
    print(f"  Max P3+P4 in 5-level:           {max_p_high:.3e}")
    print()

    # Threshold: if the 3→5 level difference is below 1e-4 in P1 and
    # P34 is below 1e-5, the 3-level model is accurate enough for all
    # our A/B/G/P2 results.
    if max_delta_p1 < 1e-4 and max_p_high < 1e-5:
        verdict = "3-level sufficient"
        note = (
            "The 5-level population P3+P4 is below 1e-5 and the "
            "3→5 level P1 difference is below 1e-4.  The 3-level model "
            "is accurate to better than 0.01% for all A6 operating points."
        )
    elif max_delta_p1 < 1e-3 and max_p_high < 1e-4:
        verdict = "3-level accurate to 0.1%"
        note = (
            f"P3+P4 reaches {max_p_high:.2e} at the shortest T, causing "
            f"P1 differences of {max_delta_p1:.6f}.  The 3-level model "
            "underestimates leakage slightly but the correction is "
            "below 0.1% of P1 — acceptable for our purposes."
        )
    else:
        verdict = "5-level required"
        note = (
            f"P3+P4 reaches {max_p_high:.2e}, causing P1 differences of "
            f"{max_delta_p1:.6f}.  The 3-level model is NOT accurate "
            "at the A6 operating points — Block A results should be "
            "revisited with 5-level simulation."
        )

    print(f"  → {verdict}")
    print(f"  {note}")
    print()

    # ─────────────────────────────────────────────────────────────────
    # Physical interpretation
    # ─────────────────────────────────────────────────────────────────
    print("=" * 88)
    print("Physical explanation")
    print("=" * 88)
    print("  At short T, the drive amplitude A_peak is large, so the")
    print("  ratio A_peak/|α·(k−1)| grows.  For T=4 ns:")
    print(f"    A_peak ≈ 1.885 rad/ns = 300 MHz")
    print(f"    |α| = {abs(ALPHA):.2f} rad/ns = {abs(ALPHA)/(2*np.pi)*1000:.0f} MHz")
    print(f"    A/|α| ≈ {1.885/abs(ALPHA):.2f}")
    print(f"    Leakage to |2⟩ ≈ (A/(2|α|))² ∝ A²/T²")
    print(f"    Leakage to |3⟩ ≈ (A/(4|α|))² — 4× smaller than |2⟩")
    print(f"    Leakage to |4⟩ ≈ (A/(6|α|))² — 9× smaller than |2⟩")
    print()
    print("  If |3⟩ and |4⟩ populations stay below shot noise, the")
    print("  3-level model is verified for the operating points tested.")
    print()

    # ─────────────────────────────────────────────────────────────────
    # Artifact
    # ─────────────────────────────────────────────────────────────────
    out_dir = ROOT / "experiments" / "pulse_physics" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc)
    outfile = out_dir / f"five_level_comparison_{ts.strftime('%Y%m%dT%H%M%SZ')}.json"

    artifact = {
        "experiment": "five_level_transmon_validation",
        "block": "A-5level",
        "config": {
            "alpha_rad_per_ns": ALPHA,
            "T1_ns": T1_NS, "T2_ns": T2_NS,
            "dt_ns": DT,
            "A6_optima": {str(k): list(v) for k, v in A6_OPTIMA.items()},
        },
        "results": {str(k): v for k, v in results.items()},
        "verdict": {
            "max_delta_P1": float(max_delta_p1),
            "max_P_high": float(max_p_high),
            "max_P2": float(max_p2),
            "verdict": verdict,
            "note": note,
        },
        "timestamp_utc": ts.isoformat(),
    }
    with open(outfile, "w") as fh:
        json.dump(artifact, fh, indent=2, allow_nan=False)
    print(f"[OK] Artifact: {outfile.relative_to(ROOT)}")
    print(f"[OK] SHA256: {hashlib.sha256(outfile.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
