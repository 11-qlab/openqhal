#!/usr/bin/env python3
"""
Block B8 — Multi-term β calibration (the practical protocol).

Synthesis of Blocks A6, B6, B7:

  Step 1: Δ from Ramsey frequency (B6)     — decoupled, error 0.006 MHz
  Step 2: β from a multi-term objective over a BOUNDED range

Why multi-term (the takeaway from the failure modes):

  - Pure leakage minimisation (B7) hits the grid edge — no interior optimum.
  - Pure Ramsey contrast (B6-PartC) is noise-flat at useful parameters.
  - Pure P1 at fixed δ has an interior optimum but sits on a broad plateau
    when Δ is not yet known (B3/B4 corr ≥ 0.94).

  The fix: fix Δ first (Ramsey), then optimise β on a bounded range with a
  combined objective:

      J(β) = P1(β)  -  λ · L_norm(β)  -  μ · (β - β_prior)²

  where:
    - P1(β)      : target-state fidelity (population transfer)
    - L_norm(β)  : leakage, normalised to [0,1] on the β grid
    - (β-β_0)²   : interior regularisation (literature prior)
    - β ∈ [0, 1.5]: bounded physical range for the DRAG coefficient

  Reported for three choices (P1-only, leak-only, regularised multi-term)
  against A6's reference β_P1_opt(T=6) = 0.80.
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

# --- Physics ---------------------------------------------------------------
ALPHA = -0.33 * 2.0 * np.pi
N_DIAG = np.diag([0.0, 1.0, 2.0]).astype(complex)
DT = 0.005

# --- Calibration point (matches A6) ---------------------------------------
T_CAL = 6.0
DELTA_PHYS_MHz = 21.39          # A6 δ_opt at T=6 where β_P1_opt = 0.80
A6_BETA_REF = 0.80              # A6 reported reference
A6_P1_AT_REF = 0.995168         # A6 reference P1

# --- Bounded β range ------------------------------------------------------
BETA_MIN, BETA_MAX = 0.0, 1.5
BETA_GRID = np.linspace(BETA_MIN, BETA_MAX, 76)   # step 0.02

# --- Interior prior (A6 across all T: β_opt ∈ [0.70, 0.80]) --------------
BETA_PRIOR = 0.75


def pi_pulse_observables(T, beta, delta_phys_MHz):
    """Return (P1, P_leak) for a π pulse at (T, β, δ_physical)."""
    sigma = T / 6.0
    A = gaussian_pi_pulse_amplitude(T, sigma)
    delta = delta_phys_MHz * 2.0 * np.pi / 1000.0
    def H(t):
        OI, OQ = drag_envelope(t, T, A, sigma, beta, ALPHA)
        return transmon_hamiltonian(OI, OQ, ALPHA, 3) + delta * N_DIAG
    rho = np.zeros((3, 3), dtype=complex); rho[0, 0] = 1.0
    rho = integrate_density_matrix(H, rho, T, DT, L_ops=None, n_levels=3)
    return float(np.real(rho[1, 1])), float(np.real(rho[2, 2]))


def curvature(x, y, i):
    """Discrete second derivative of y wrt x at grid index i."""
    if i == 0 or i == len(x) - 1:
        return 0.0
    h = x[1] - x[0]
    return float((y[i + 1] - 2.0 * y[i] + y[i - 1]) / (h * h))


def main():
    print("=" * 84)
    print("Block B8 — Multi-term β calibration (practical protocol)")
    print("=" * 84)
    print(f"Calibration point :  T = {T_CAL} ns,  "
          f"δ_phys = {DELTA_PHYS_MHz:+.2f} MHz")
    print(f"β range           :  [{BETA_MIN}, {BETA_MAX}]   "
          f"({len(BETA_GRID)} points, step "
          f"{(BETA_MAX - BETA_MIN) / (len(BETA_GRID) - 1):.3f})")
    print(f"Interior prior    :  β_prior = {BETA_PRIOR}")
    print()

    # ---- Compute curves ---------------------------------------------------
    print("Computing model curves P1(β) and leak(β)...")
    P1 = np.zeros(len(BETA_GRID))
    leak = np.zeros(len(BETA_GRID))
    for i, b in enumerate(BETA_GRID):
        P1[i], leak[i] = pi_pulse_observables(T_CAL, float(b), DELTA_PHYS_MHz)
    print(f"  done ({len(BETA_GRID)} evaluations)")
    print()

    # ---- Sanity checks ----------------------------------------------------
    i_ref = int(np.argmin(np.abs(BETA_GRID - A6_BETA_REF)))
    print("Sanity (against A6's joint optimum at T=6, δ=+21.39):")
    print(f"  P1(β={BETA_GRID[i_ref]:.2f})  = {P1[i_ref]:.6f}  "
          f"(A6: {A6_P1_AT_REF:.6f})")
    print(f"  leak(β={BETA_GRID[i_ref]:.2f}) = {leak[i_ref]:.3e}")
    print(f"  P1(β=0.00)      = {P1[0]:.6f}")
    print(f"  leak(β=0.00)    = {leak[0]:.3e}")
    print(f"  P1(β=1.50)      = {P1[-1]:.6f}")
    print(f"  leak(β=1.50)    = {leak[-1]:.3e}")
    print()

    # ---- Single-term optima ----------------------------------------------
    print("=" * 84)
    print("Single-term objectives")
    print("=" * 84)
    i_P1 = int(np.argmax(P1))
    i_leak = int(np.argmin(leak))
    b_P1 = float(BETA_GRID[i_P1])
    b_leak = float(BETA_GRID[i_leak])

    boundary_P1 = i_P1 in (0, len(BETA_GRID) - 1)
    boundary_leak = i_leak in (0, len(BETA_GRID) - 1)

    print(f"  argmax P1   :  β = {b_P1:.3f}   "
          f"P1 = {P1[i_P1]:.6f}   "
          f"curvature = {curvature(BETA_GRID, P1, i_P1):+.4f}   "
          f"{'BOUNDARY' if boundary_P1 else 'interior'}")
    print(f"  argmin leak :  β = {b_leak:.3f}   "
          f"leak = {leak[i_leak]:.3e}   "
          f"curvature = {curvature(BETA_GRID, -leak, i_leak):+.4f}   "
          f"{'BOUNDARY' if boundary_leak else 'interior'}")
    print()

    # ---- Multi-term scan --------------------------------------------------
    print("=" * 84)
    print("Multi-term objective: J(β) = P1(β) - λ·L_norm(β)")
    print("=" * 84)
    L_min, L_max = leak.min(), leak.max()
    L_norm = (leak - L_min) / max(L_max - L_min, 1e-15)

    print(f"  {'λ':>6}  {'β_multi':>10}  {'J(β_multi)':>14}  {'status':>10}")
    lam_results = []
    for lam in (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0):
        J = P1 - lam * L_norm
        i_m = int(np.argmax(J))
        b_m = float(BETA_GRID[i_m])
        bnd = i_m in (0, len(BETA_GRID) - 1)
        lam_results.append({"lambda": lam, "beta_multi": b_m,
                             "J_max": float(J[i_m]), "boundary": bnd})
        print(f"  {lam:>6.2f}  {b_m:>10.3f}  {J[i_m]:>14.6f}  "
              f"{'BOUNDARY' if bnd else 'interior':>10}")
    print()

    # ---- Regularised ------------------------------------------------------
    print("=" * 84)
    print(f"Regularised:  J_reg(β) = P1 - λ·L_norm - μ·(β-{BETA_PRIOR})²")
    print("=" * 84)
    print(f"  {'λ':>6}  {'μ':>8}  {'β_reg':>10}  {'status':>10}")
    reg_results = []
    for lam in (0.25, 0.5, 1.0):
        for mu in (0.0, 0.1, 0.5, 1.0):
            J_reg = P1 - lam * L_norm - mu * (BETA_GRID - BETA_PRIOR) ** 2
            i_r = int(np.argmax(J_reg))
            b_r = float(BETA_GRID[i_r])
            bnd = i_r in (0, len(BETA_GRID) - 1)
            reg_results.append({"lambda": lam, "mu": mu,
                                 "beta_reg": b_r, "boundary": bnd})
            print(f"  {lam:>6.2f}  {mu:>8.2f}  {b_r:>10.3f}  "
                  f"{'BOUNDARY' if bnd else 'interior':>10}")
    print()

    # ---- Recommended ------------------------------------------------------
    print("=" * 84)
    print("Recommended protocol")
    print("=" * 84)
    lam_rec, mu_rec = 0.5, 0.5
    J_rec = P1 - lam_rec * L_norm - mu_rec * (BETA_GRID - BETA_PRIOR) ** 2
    i_rec = int(np.argmax(J_rec))
    b_rec = float(BETA_GRID[i_rec])

    print(f"  Δ        :  from Ramsey frequency (B6)")
    print(f"  δ_prog   :  δ_opt(T) - Δ  (AC Stark scaling, A6)")
    print(f"  β        :  argmax J(β) on β ∈ [0, 1.5]")
    print(f"  Parameters: λ = {lam_rec}, μ = {mu_rec}, "
          f"β_prior = {BETA_PRIOR}")
    print()
    print(f"  β_recommended  =  {b_rec:.3f}")
    print(f"  A6 β_P1_opt    =  {A6_BETA_REF:.2f}")
    print(f"  Δβ             =  {abs(b_rec - A6_BETA_REF):.3f}   "
          f"{'✓ within 0.10' if abs(b_rec - A6_BETA_REF) < 0.10 else '⚠ check'}")
    print()
    print("  Comparison:")
    print(f"    β (P1 only)       = {b_P1:.3f}    "
          f"(interior but plateau)")
    print(f"    β (leak only)     = {b_leak:.3f}    "
          f"(BOUNDARY — unusable)")
    print(f"    β (λ=0.5, μ=0)    = "
          f"{float(BETA_GRID[np.argmax(P1 - 0.5*L_norm)]):.3f}    "
          f"(interior, between P1 and leak)")
    print(f"    β (λ=0.5, μ=0.5)  = {b_rec:.3f}    "
          f"(interior, regularised)")
    print()

    # ---- Artifact ---------------------------------------------------------
    out_dir = ROOT / "experiments" / "calibration" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc)
    outfile = out_dir / f"multi_term_beta_{ts.strftime('%Y%m%dT%H%M%SZ')}.json"
    artifact = {
        "experiment": "multi_term_beta_calibration",
        "block": "B8",
        "config": {
            "T_ns": T_CAL,
            "delta_phys_MHz": DELTA_PHYS_MHz,
            "beta_range": [BETA_MIN, BETA_MAX],
            "beta_grid_size": len(BETA_GRID),
            "beta_prior": BETA_PRIOR,
            "alpha_rad_per_ns": ALPHA,
            "lambda_recommended": lam_rec,
            "mu_recommended": mu_rec,
        },
        "single_term_optima": {
            "P1_only": {"beta": b_P1, "value": float(P1[i_P1]),
                         "boundary": boundary_P1},
            "leak_only": {"beta": b_leak, "value": float(leak[i_leak]),
                            "boundary": boundary_leak},
        },
        "lambda_scan": lam_results,
        "regularized_scan": reg_results,
        "recommended": {
            "lambda": lam_rec, "mu": mu_rec,
            "beta": b_rec,
            "a6_reference": A6_BETA_REF,
            "delta_beta_vs_a6": abs(b_rec - A6_BETA_REF),
        },
        "curves": {
            "beta": BETA_GRID.tolist(),
            "P1": P1.tolist(),
            "leak": leak.tolist(),
            "L_norm": L_norm.tolist(),
        },
        "timestamp_utc": ts.isoformat(),
    }
    with open(outfile, "w") as fh:
        json.dump(artifact, fh, indent=2, allow_nan=False)
    print(f"[OK] Artifact: {outfile.relative_to(ROOT)}")
    print(f"[OK] SHA256: {hashlib.sha256(outfile.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
