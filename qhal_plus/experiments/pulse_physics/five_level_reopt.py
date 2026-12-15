#!/usr/bin/env python3
"""
Block A-5level v2 — fair comparison: re-optimize β, δ for 5-level.

v1 problem: compared 5-level to 3-level using A6's 3-level optima.
Result P3+P4 = 0.258 at T=4 — huge — but this may be because the
3-level optima aren't optimal for 5-level (different coupling ratios:
|1⟩↔|2⟩ is √2·A, |2⟩↔|3⟩ is √3·A, so DRAG tuned for the first
may amplify the second).

v2 protocol:
  1. Verify the 5-level Hamiltonian's eigenvalues are [0, 0, α, 3α, 6α]
  2. For each T, scan (β, δ) to find the 5-level optimum
  3. Compare: 3-level-optimal P1 vs 5-level-optimal P1 at each T
  4. Verdict: is 3-level accurate (5-level matches) or optimistic
     (5-level best < 3-level best)?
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
N_DIAG_3 = np.diag([0.0, 1.0, 2.0]).astype(complex)
N_DIAG_5 = np.diag([0.0, 1.0, 2.0, 3.0, 4.0]).astype(complex)
DT = 0.005

# A6 3-level optima
A6_OPTIMA = {
    4.0:  (0.75, +34.64),
    6.0:  (0.80, +21.39),
    8.0:  (0.75, +10.78),
    12.0: (0.70,  +3.86),
    16.0: (0.70,  +2.14),
}


def simulate_pi(T, beta, delta_MHz, n_levels):
    sigma = T / 6.0
    A = gaussian_pi_pulse_amplitude(T, sigma)
    delta = delta_MHz * 2.0 * np.pi / 1000.0
    N_DIAG = N_DIAG_3 if n_levels == 3 else N_DIAG_5

    def H(t):
        OI, OQ = drag_envelope(t, T, A, sigma, beta, ALPHA)
        return transmon_hamiltonian(OI, OQ, ALPHA, n_levels) + delta * N_DIAG

    rho = np.zeros((n_levels, n_levels), dtype=complex)
    rho[0, 0] = 1.0
    rho_f = integrate_density_matrix(H, rho, T, DT, L_ops=None,
                                      n_levels=n_levels)
    return np.real(np.diag(rho_f))


def main():
    print("=" * 88)
    print("Block A-5level v2 — verify Hamiltonian + fair re-optimization")
    print("=" * 88)

    # ─── Step 1: verify 5-level Hamiltonian eigenvalues ──────────────
    print("=" * 88)
    print("Step 1 — 5-level Hamiltonian eigenvalue check")
    print("=" * 88)
    H5_static = transmon_hamiltonian(0.0, 0.0, ALPHA, 5)
    eigs = np.linalg.eigvalsh(H5_static)
    expected = [0, 0, ALPHA, 3 * ALPHA, 6 * ALPHA]
    print(f"  Eigenvalues of transmon_hamiltonian(0, 0, α, 5):")
    for e in eigs:
        print(f"    {e:+.4f}")
    print(f"  Expected: {expected}")
    match = np.allclose(sorted(eigs), sorted(expected), atol=1e-6)
    print(f"  {'✓ MATCH' if match else '✗ MISMATCH — energies are wrong!'}")
    if not match:
        print("  Cannot proceed with fair test — fix transmon_hamiltonian first")
        return
    print()

    # ─── Step 2: 3-level vs 5-level at A6 optima ─────────────────────
    print("=" * 88)
    print("Step 2 — 5-level P1 at the A6 3-level optima (unfair test)")
    print("=" * 88)
    print(f"  {'T':>4}  {'β':>5}  {'δ':>7}  {'P1_3':>10}  {'P1_5':>10}  "
          f"{'P34':>10}")
    a6_results = {}
    for T in sorted(A6_OPTIMA):
        beta, delta = A6_OPTIMA[T]
        p3 = simulate_pi(T, beta, delta, 3)
        p5 = simulate_pi(T, beta, delta, 5)
        p34 = p5[3] + p5[4]
        a6_results[T] = {"P1_3": p3[1], "P1_5": p5[1],
                          "P2_5": p5[2], "P34_5": p34}
        print(f"  {T:>4.1f}  {beta:>5.2f}  {delta:>+7.2f}  "
              f"{p3[1]:>10.6f}  {p5[1]:>10.6f}  {p34:>10.4f}")
    print()

    # ─── Step 3: re-optimize β, δ for 5-level at each T ──────────────
    print("=" * 88)
    print("Step 3 — Re-optimize β, δ for 5-level (fair comparison)")
    print("=" * 88)
    print("  Scan β ∈ [0.4, 1.4], δ ∈ [δ_A6 − 40, δ_A6 + 60] MHz")
    print()

    # Coarse grid for speed (5×7 = 35 points per T)
    beta_grid = np.linspace(0.4, 1.4, 6)
    reopt_results = {}

    for T in sorted(A6_OPTIMA):
        beta_a6, delta_a6 = A6_OPTIMA[T]
        delta_grid = np.linspace(delta_a6 - 40, delta_a6 + 60, 8)
        best_p1 = -1.0
        best_beta = None
        best_delta = None

        for beta in beta_grid:
            for delta in delta_grid:
                p5 = simulate_pi(T, float(beta), float(delta), 5)
                if p5[1] > best_p1:
                    best_p1 = p5[1]
                    best_beta = float(beta)
                    best_delta = float(delta)

        # Refinement: small grid around the coarse optimum
        beta_fine = np.linspace(best_beta - 0.1, best_beta + 0.1, 5)
        delta_fine = np.linspace(best_delta - 10, best_delta + 10, 5)
        for beta in beta_fine:
            for delta in delta_fine:
                p5 = simulate_pi(T, float(beta), float(delta), 5)
                if p5[1] > best_p1:
                    best_p1 = p5[1]
                    best_beta = float(beta)
                    best_delta = float(delta)

        # Evaluate 3-level at the 5-level optimum (cross-check)
        p3_at_5opt = simulate_pi(T, best_beta, best_delta, 3)

        reopt_results[T] = {
            "beta_5level_opt": best_beta,
            "delta_5level_opt_MHz": best_delta,
            "P1_5level_opt": float(best_p1),
            "P1_3level_at_A6_opt": a6_results[T]["P1_3"],
            "P1_5level_at_A6_opt": a6_results[T]["P1_5"],
            "P1_3level_at_5opt": float(p3_at_5opt[1]),
        }
        print(f"  T={T:>4.1f}: β_5opt={best_beta:.2f}, δ_5opt={best_delta:+.1f} MHz "
              f"→ P1_5opt = {best_p1:.6f}")
        print(f"          3-level at A6 opt: {a6_results[T]['P1_3']:.6f} "
              f"(diff 5opt − A6_3 = {best_p1 - a6_results[T]['P1_3']:+.6f})")
    print()

    # ─── Verdict ─────────────────────────────────────────────────────
    print("=" * 88)
    print("Verdict — is 3-level accurate for pulse design?")
    print("=" * 88)

    diffs = [reopt_results[T]["P1_5level_opt"]
             - reopt_results[T]["P1_3level_at_A6_opt"]
             for T in sorted(reopt_results)]
    max_neg_diff = min(diffs)   # 5-level worse than 3-level by this much
    max_pos_diff = max(diffs)   # 5-level better than 3-level

    print(f"  5-level-opt P1 − 3-level-opt P1 across T:")
    for T in sorted(reopt_results):
        d = (reopt_results[T]["P1_5level_opt"]
             - reopt_results[T]["P1_3level_at_A6_opt"])
        print(f"    T={T:>4.1f}:  {d:+.6f}")
    print()
    print(f"  Worst case (5-level worst):  {max_neg_diff:+.6f}")
    print(f"  Best case (5-level best):    {max_pos_diff:+.6f}")
    print()

    if max_neg_diff > -1e-3:
        verdict = "3-level accurate to 0.1%"
        note = (
            f"After re-optimization, 5-level reaches P1 within "
            f"{abs(max_neg_diff):.6f} of the 3-level optimum at every T. "
            "The 3-level model is accurate for pulse design at the "
            "A6 operating points (though 5-level wants slightly "
            "different β, δ)."
        )
    elif max_neg_diff > -1e-2:
        verdict = "3-level off by <1%"
        note = (
            f"5-level best P1 is up to {abs(max_neg_diff):.4f} below "
            "3-level best. 3-level is optimistic by ~1% at worst. "
            "Pulse design needs 5-level simulation for 0.1% accuracy."
        )
    else:
        verdict = "5-level required"
        note = (
            f"Even after re-optimization, 5-level falls short of 3-level "
            f"by up to {abs(max_neg_diff):.4f} in P1. 3-level model "
            "significantly overestimates what 5-level can achieve. "
            "All 3-level A6 results need revisiting with 5-level simulation."
        )

    print(f"  → {verdict}")
    print(f"  {note}")
    print()

    # ─── Artifact ────────────────────────────────────────────────────
    out_dir = ROOT / "experiments" / "pulse_physics" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc)
    outfile = out_dir / f"five_level_reopt_{ts.strftime('%Y%m%dT%H%M%SZ')}.json"

    artifact = {
        "experiment": "five_level_transmon_reoptimization",
        "block": "A-5level_v2",
        "fixes_v1": (
            "v1 compared 5-level using A6's 3-level optima — unfair. "
            "v2 re-optimizes β, δ for 5-level at each T then compares."
        ),
        "eigenvalue_check": {
            "eigs_5level": eigs.tolist(),
            "expected": expected,
            "match": bool(match),
        },
        "a6_optima_at_5level": {
            str(k): v for k, v in a6_results.items()
        },
        "reopt_5level": {
            str(k): v for k, v in reopt_results.items()
        },
        "verdict": {
            "verdict": verdict,
            "note": note,
            "max_neg_diff": float(max_neg_diff),
            "max_pos_diff": float(max_pos_diff),
        },
        "timestamp_utc": ts.isoformat(),
    }
    with open(outfile, "w") as fh:
        json.dump(artifact, fh, indent=2, allow_nan=False)
    print(f"[OK] Artifact: {outfile.relative_to(ROOT)}")
    print(f"[OK] SHA256: {hashlib.sha256(outfile.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
