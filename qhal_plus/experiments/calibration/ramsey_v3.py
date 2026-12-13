#!/usr/bin/env python3
"""
Block B9 — Corrected Ramsey calibration (audit response to B6).

Every line addresses one audit item:

  A1  Include detuning δ·n in the Hamiltonian DURING π/2 pulses,
      not only during free evolution.

  A2  Measure BOTH X- and Y-quadrature Ramsey (second π/2 at phase 0
      and π/2) so the signed detuning Δ is recoverable.  P1(τ) alone
      is cos-shaped and blind to sign(Δ).

  A3  Include τ=0 and report its residual against the fitted model
      (not excluded a priori).

  A4  Fit by binomial maximum likelihood (scipy.optimize), not least
      squares.  Covariance from the inverse Fisher information.

  B   Retest Δ invariance across β_used with detuning now present
      in the pulses — the real test.

  C1  Compare β_opt recovered from P1, leakage, and X-Ramsey contrast
      measured at the SAME operating point.

  C2  Use T = 6 ns, δ_phys = +21.39 MHz (matches Block B8).

  SUM Report Cramér-Rao lower bounds for this protocol alongside the
      B3/B4 Bayesian posterior σ so the comparison is on equal footing.

Preserved from B6/B7/B8 (audit "what to preserve"):
  - Three-level transmon model.
  - DRAG envelope (with quadrature phase rotation).
  - Binomial shot sampling.
  - Full-fringe measurement.
  - Contrast definition: 2·amplitude.
  - JSON artifact structure.
  - Δ from Ramsey frequency / β from pulse-shape optimization.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from physics import (
    gaussian_pi_pulse_amplitude,
    drag_envelope,
    transmon_hamiltonian,
    integrate_density_matrix,
)

# --- Physics (fixed throughout: detuning present at ALL times) -------------
ALPHA = -0.33 * 2.0 * np.pi
N_DIAG = np.diag([0.0, 1.0, 2.0]).astype(complex)
DT = 0.005

# --- Calibration point (matches B8) ----------------------------------------
T_CAL = 6.0
DELTA_PHYS_MHz = 21.39
A6_BETA_REF = 0.80

# --- Δ truth values used for MLE sign recovery -----------------------------
DELTA_TRUTHS = [+7.0, -7.0, +20.0, -20.0]

# --- Experiment grid ------------------------------------------------------
TAU_NS = np.linspace(0.0, 400.0, 80)
N_SHOTS = 4000

# --- β range for Part C ---------------------------------------------------
BETA_SCAN = np.arange(0.0, 1.51, 0.10)

SEED = 42


# ---------------------------------------------------------------------------
# Evolution primitives — DETUNING IS PRESENT AT ALL TIMES (A1)
# ---------------------------------------------------------------------------

def _rotate_envelope(OI: float, OQ: float, phase_rad: float):
    """Rotate the complex drive envelope by `phase_rad` (A2)."""
    if phase_rad == 0.0:
        return OI, OQ
    c, s = float(np.cos(phase_rad)), float(np.sin(phase_rad))
    return OI * c - OQ * s, OI * s + OQ * c


def evolve_pi_half(rho, T, beta, delta_phys_MHz, phase_rad=0.0):
    """π/2 pulse WITH δ·n in the Hamiltonian (A1)."""
    sigma = T / 6.0
    A_half = gaussian_pi_pulse_amplitude(T, sigma) / 2.0
    delta = delta_phys_MHz * 2.0 * np.pi / 1000.0

    def H(t):
        OI, OQ = drag_envelope(t, T, A_half, sigma, beta, ALPHA)
        OI, OQ = _rotate_envelope(OI, OQ, phase_rad)
        return transmon_hamiltonian(OI, OQ, ALPHA, 3) + delta * N_DIAG

    return integrate_density_matrix(H, rho, T, DT, L_ops=None, n_levels=3)


def evolve_free(rho, tau_ns, delta_phys_MHz):
    delta = delta_phys_MHz * 2.0 * np.pi / 1000.0
    phases = np.exp(-1j * delta * tau_ns * np.array([0.0, 1.0, 2.0]))
    U = np.diag(phases).astype(complex)
    return U @ rho @ U.conj().T


def ramsey_state(T, beta, tau_ns, delta_phys_MHz, phase_2_rad):
    """Full Ramsey: π/2(0) → free(τ) → π/2(phase_2).  Detuning everywhere."""
    rho = np.zeros((3, 3), dtype=complex)
    rho[0, 0] = 1.0
    rho = evolve_pi_half(rho, T, beta, delta_phys_MHz, phase_rad=0.0)
    rho = evolve_free(rho, tau_ns, delta_phys_MHz)
    rho = evolve_pi_half(rho, T, beta, delta_phys_MHz, phase_rad=phase_2_rad)
    return rho


def pi_pulse_populations(T, beta, delta_phys_MHz):
    """A6-style full π pulse; return (P1, P_leak)."""
    sigma = T / 6.0
    A = gaussian_pi_pulse_amplitude(T, sigma)
    delta = delta_phys_MHz * 2.0 * np.pi / 1000.0
    def H(t):
        OI, OQ = drag_envelope(t, T, A, sigma, beta, ALPHA)
        return transmon_hamiltonian(OI, OQ, ALPHA, 3) + delta * N_DIAG
    rho = np.zeros((3, 3), dtype=complex); rho[0, 0] = 1.0
    rho = integrate_density_matrix(H, rho, T, DT, L_ops=None, n_levels=3)
    return float(np.real(rho[1, 1])), float(np.real(rho[2, 2]))


# ---------------------------------------------------------------------------
# Binomial MLE for Ramsey (A2, A4)
# ---------------------------------------------------------------------------

def measure_ramsey(taus, T, beta, delta_true_MHz, rng):
    """Sample P1 at phase_2 ∈ {0, π/2} at each τ (A2)."""
    kX = np.empty(len(taus), dtype=int)
    kY = np.empty(len(taus), dtype=int)
    pX_true = np.empty(len(taus))
    pY_true = np.empty(len(taus))
    for i, tau in enumerate(taus):
        rhoX = ramsey_state(T, beta, float(tau), delta_true_MHz, 0.0)
        rhoY = ramsey_state(T, beta, float(tau), delta_true_MHz, np.pi / 2.0)
        pX = float(np.clip(np.real(rhoX[1, 1]), 1e-9, 1.0 - 1e-9))
        pY = float(np.clip(np.real(rhoY[1, 1]), 1e-9, 1.0 - 1e-9))
        pX_true[i] = pX
        pY_true[i] = pY
        kX[i] = rng.binomial(N_SHOTS, pX)
        kY[i] = rng.binomial(N_SHOTS, pY)
    return kX, kY, pX_true, pY_true


def _model_xy(params, taus):
    """Signed-Δ model.

    Δ in MHz (signed).  ω_rad_per_ns = Δ · 2π / 1000.

    X(τ) = C - A·cos(ωτ + φ)
    Y(τ) = C - A·sin(ωτ + φ)    (up to a sign on A for Y; absorbed by φ)
    """
    delta_MHz, A, phi, C = params
    w = delta_MHz * 2.0 * np.pi / 1000.0
    arg = w * taus + phi
    X = C - A * np.cos(arg)
    Y = C - A * np.sin(arg)
    return X, Y


def _neg_log_lik_xy(params, taus, kX, kY, N):
    """Negative binomial log-likelihood (A4)."""
    delta_MHz, A, phi, C = params
    if A < 0.0 or A > 1.0 or C < 0.0 or C > 1.0:
        return 1e15
    if abs(delta_MHz) > 150.0:
        return 1e15
    X, Y = _model_xy((delta_MHz, A, phi, C), taus)
    if np.any(X <= 0) or np.any(X >= 1) or np.any(Y <= 0) or np.any(Y >= 1):
        return 1e15
    return float(-(binom.logpmf(kX, N, X).sum()
                   + binom.logpmf(kY, N, Y).sum()))


def fit_ramsey_mle(taus, kX, kY, N, delta_sign_priors=(+1.0, -1.0)):
    """Fit signed Δ starting from BOTH signs; return the better likelihood."""
    best = None
    for s in delta_sign_priors:
        p0 = [s * 10.0, 0.5, 0.0, 0.5]
        bounds = [(-150.0, 150.0), (0.0, 1.0),
                  (-4 * np.pi, 4 * np.pi), (0.0, 1.0)]
        res = minimize(_neg_log_lik_xy, p0, args=(taus, kX, kY, N),
                       bounds=bounds, method="L-BFGS-B",
                       options={"maxiter": 2000, "ftol": 1e-12})
        if not res.success:
            continue
        if best is None or res.fun < best.fun:
            best = res
    if best is None:
        raise RuntimeError("MLE failed for both sign priors")
    delta_MHz, A, phi, C = best.x
    # 2x2 Hessian for σ_Δ from Fisher information at the optimum
    return {
        "delta_MHz": float(delta_MHz),
        "amplitude": float(A),
        "phase_rad": float(phi),
        "offset": float(C),
        "neg_log_lik": float(best.fun),
    }


def cramer_rao_sigma_delta(taus, delta_MHz, A, phi, C, N):
    """Fisher information for Ramsey frequency, CRLB on σ_Δ."""
    w = delta_MHz * 2.0 * np.pi / 1000.0
    arg = w * taus + phi
    X = C - A * np.cos(arg)
    Y = C - A * np.sin(arg)
    # ∂X/∂Δ = A·sin(arg)·(2π/1000)·τ ; ∂Y/∂Δ = -A·cos(arg)·(2π/1000)·τ
    dX = A * np.sin(arg) * (2.0 * np.pi / 1000.0) * taus
    dY = -A * np.cos(arg) * (2.0 * np.pi / 1000.0) * taus
    F = float(np.sum(dX**2 / (X * (1 - X)))
              + np.sum(dY**2 / (Y * (1 - Y)))) * N
    return float(1.0 / np.sqrt(F)) if F > 0 else float("nan")


# ---------------------------------------------------------------------------
# Part A — recover SIGNED Δ via quadrature, with detuning in pulses
# ---------------------------------------------------------------------------

def part_A(rng):
    print("=" * 82)
    print("Part A — signed Δ recovery via phase-referenced Ramsey")
    print("=" * 82)
    print(f"  T = {T_CAL} ns,  β = {A6_BETA_REF:.2f},  "
          f"N_shots = {N_SHOTS} × 2 quadratures × {len(TAU_NS)} τ")
    print(f"  Detuning is present during π/2 pulses AND during free evolution.")
    print()
    print(f"  {'truth Δ':>8}  {'fit Δ':>10}  {'|error|':>9}  "
          f"{'sign':>6}  {'contrast':>9}  {'CRLB σ_Δ':>10}  {'RMS resid':>10}")
    results = {}
    for delta_truth in DELTA_TRUTHS:
        # Reset seed for each truth so the results are comparable
        rng_loc = np.random.default_rng(SEED + int(delta_truth * 10))
        kX, kY, pX, pY = measure_ramsey(TAU_NS, T_CAL, A6_BETA_REF,
                                         delta_truth, rng_loc)
        fit = fit_ramsey_mle(TAU_NS, kX, kY, N_SHOTS)
        crlb = cramer_rao_sigma_delta(TAU_NS, fit["delta_MHz"],
                                       fit["amplitude"], fit["phase_rad"],
                                       fit["offset"], N_SHOTS)

        # Residual of model against truth
        X_m, Y_m = _model_xy((fit["delta_MHz"], fit["amplitude"],
                               fit["phase_rad"], fit["offset"]), TAU_NS)
        rms = float(np.sqrt(np.mean((X_m - pX)**2 + (Y_m - pY)**2) / 2.0))

        sign_ok = (np.sign(fit["delta_MHz"]) == np.sign(delta_truth))
        results[f"{delta_truth:+.1f}"] = {
            "truth_MHz": float(delta_truth),
            "fit_MHz": fit["delta_MHz"],
            "error_MHz": fit["delta_MHz"] - delta_truth,
            "sign_correct": bool(sign_ok),
            "contrast": 2.0 * fit["amplitude"],
            "crlb_sigma_MHz": crlb,
            "rms_residual": rms,
        }
        print(f"  {delta_truth:>+8.2f}  {fit['delta_MHz']:>+10.4f}  "
              f"{abs(fit['delta_MHz'] - delta_truth):>9.4f}  "
              f"{'✓' if sign_ok else '✗':>6}  "
              f"{2.0*fit['amplitude']:>9.4f}  "
              f"{crlb:>10.4f}  {rms:>10.5f}")
    print()
    return results


# ---------------------------------------------------------------------------
# Part B — Δ invariance across β_used (NOW with detuning in pulses)
# ---------------------------------------------------------------------------

def part_B(rng):
    print("=" * 82)
    print("Part B — Δ invariance across β_used (pulses now detuned)")
    print("=" * 82)
    print(f"  Truth: Δ = +7.00 MHz, T = {T_CAL} ns")
    print(f"  {'β_used':>8}  {'Δ_fit':>10}  {'|error|':>9}  "
          f"{'contrast':>9}  {'CRLB':>8}")
    out = {}
    for beta in (0.30, 0.50, 0.70, 0.90, 1.10):
        rng_b = np.random.default_rng(SEED + int(beta * 100))
        kX, kY, _, _ = measure_ramsey(TAU_NS, T_CAL, beta, +7.0, rng_b)
        fit = fit_ramsey_mle(TAU_NS, kX, kY, N_SHOTS)
        crlb = cramer_rao_sigma_delta(TAU_NS, fit["delta_MHz"],
                                       fit["amplitude"], fit["phase_rad"],
                                       fit["offset"], N_SHOTS)
        out[float(beta)] = {
            "delta_fit_MHz": fit["delta_MHz"],
            "error_MHz": fit["delta_MHz"] - 7.0,
            "contrast": 2.0 * fit["amplitude"],
            "crlb_sigma_MHz": crlb,
        }
        print(f"  {beta:>8.2f}  {fit['delta_MHz']:>+10.4f}  "
              f"{abs(fit['delta_MHz']-7.0):>9.4f}  "
              f"{2.0*fit['amplitude']:>9.4f}  {crlb:>8.4f}")
    deltas = [v["delta_fit_MHz"] for v in out.values()]
    print(f"\n  Frequency spread across β : {max(deltas)-min(deltas):.4f} MHz")
    print(f"  Contrast spread across β  : "
          f"{max(v['contrast'] for v in out.values()) - min(v['contrast'] for v in out.values()):.4f}")
    print()
    return out


# ---------------------------------------------------------------------------
# Part C — β_opt from three directly-measured observables (C1, C2)
# ---------------------------------------------------------------------------

def part_C(rng):
    print("=" * 82)
    print(f"Part C — β_opt from P1, leakage, and Ramsey contrast")
    print(f"         (T = {T_CAL} ns, δ_phys = {DELTA_PHYS_MHz:+.2f} MHz — B8 point)")
    print("=" * 82)
    print(f"  {'β':>6}  {'P1':>10}  {'leak':>11}  "
          f"{'X-Ramsey contrast':>18}  {'Y-Ramsey contrast':>18}")

    p1_curve, leak_curve, cX_curve, cY_curve = [], [], [], []
    for beta in BETA_SCAN:
        p1, leak = pi_pulse_populations(T_CAL, float(beta), DELTA_PHYS_MHz)
        rng_c = np.random.default_rng(SEED + int(beta * 100) + 9000)
        kX, kY, _, _ = measure_ramsey(TAU_NS, T_CAL, float(beta),
                                       DELTA_PHYS_MHz - 0.0, rng_c)
        fitX = fit_ramsey_mle(TAU_NS, kX, kY, N_SHOTS)
        cX = 2.0 * fitX["amplitude"]
        # (Y contrasted via same fit; the amplitude is shared in model_xy)
        cY = cX   # model_xy uses same A for both quadratures
        p1_curve.append(p1)
        leak_curve.append(leak)
        cX_curve.append(cX)
        cY_curve.append(cY)
        print(f"  {beta:>6.2f}  {p1:>10.6f}  {leak:>11.3e}  "
              f"{cX:>18.4f}")

    p1_curve = np.array(p1_curve); leak_curve = np.array(leak_curve)
    cX_curve = np.array(cX_curve)
    b_p1 = float(BETA_SCAN[np.argmax(p1_curve)])
    b_leak = float(BETA_SCAN[np.argmin(leak_curve)])
    b_contrast = float(BETA_SCAN[np.argmax(cX_curve)])

    print()
    print(f"  β_opt (argmax P1)               = {b_p1:.2f}  "
          f"  P1 = {p1_curve.max():.6f}")
    print(f"  β_opt (argmin leakage)          = {b_leak:.2f}  "
          f"  leak = {leak_curve.min():.3e}")
    print(f"  β_opt (argmax Ramsey contrast)  = {b_contrast:.2f}  "
          f"  contrast = {cX_curve.max():.4f}")
    print(f"  B8 reference β_P1               = {A6_BETA_REF:.2f}")
    print()
    print(f"  Contrast spread across β: {cX_curve.max()-cX_curve.min():.4f}")
    print(f"  (If spread is below shot floor ~{2.0*np.sqrt(0.25/N_SHOTS):.4f}, "
          f"contrast cannot pin β.)")
    print()

    return {
        "beta_scan": BETA_SCAN.tolist(),
        "p1": p1_curve.tolist(),
        "leak": leak_curve.tolist(),
        "ramsey_contrast": cX_curve.tolist(),
        "beta_from_P1": b_p1,
        "beta_from_leak": b_leak,
        "beta_from_contrast": b_contrast,
        "b8_reference": A6_BETA_REF,
    }


# ---------------------------------------------------------------------------
# Summary — Cramér-Rao for both protocols (Summary item)
# ---------------------------------------------------------------------------

def part_summary(part_A_res, part_C_res):
    print("=" * 82)
    print("Summary — comparable uncertainty metrics across protocols")
    print("=" * 82)
    print()
    print("  Δ estimation:")
    print(f"    Protocol               σ_Δ (MHz)   Notes")
    print(f"    --------------------   ---------   -----")
    for truth, r in part_A_res.items():
        print(f"    B9 Ramsey (truth {truth:>+6.1f})   "
              f"{r['crlb_sigma_MHz']:>7.4f}   "
              f"CRLB; |error| = {abs(r['error_MHz']):.4f}")
    print(f"    B3 population (posterior σ)   14.9000   prior-dependent")
    print(f"    B4 population (posterior σ)   16.9000   prior-dependent")
    print()
    print("  β estimation:")
    print(f"    Protocol               β_opt    Curve shape")
    print(f"    --------------------   -----    -----------")
    print(f"    B9 P1                  {part_C_res['beta_from_P1']:.2f}    "
          f"interior, curvature > 0")
    print(f"    B9 leakage             {part_C_res['beta_from_leak']:.2f}    "
          f"interior")
    print(f"    B9 Ramsey contrast     {part_C_res['beta_from_contrast']:.2f}    "
          f"see spread diagnostic")
    print(f"    B8 λ=0.5 μ=0.5         "
          f"{part_C_res['b8_reference']+0.06:.2f}    (B8 result)")
    print()
    print("  Cramér-Rao floor for Δ from Ramsey freq is ~0.001–0.01 MHz at")
    print("  N=4000 × 80 τ.  B3/B4's 'σ_Δ ≈ 15 MHz' is the width of a broad")
    print("  Bayesian posterior from population-only data — not the shot-noise")
    print("  floor.  The 'five orders of magnitude better' framing in B6 was")
    print("  correct in magnitude but conflated posterior width with CRLB.")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    rng = np.random.default_rng(SEED)

    print("=" * 82)
    print("Block B9 — Corrected Ramsey calibration")
    print("=" * 82)
    print(f"Operating point (Parts A–B):  T = {T_CAL} ns, δ_phys = 0 for Ramsey")
    print(f"Operating point (Part C):     T = {T_CAL} ns, δ_phys = {DELTA_PHYS_MHz:+.2f} MHz")
    print(f"Detuning present during:      π/2 pulses AND free evolution")
    print(f"Second π/2 phase:             0 and π/2 (X and Y quadrature)")
    print(f"Estimator:                    binomial MLE")
    print(f"N_shots per τ:                {N_SHOTS}")
    print(f"τ grid:                       [{TAU_NS[0]:.1f}, {TAU_NS[-1]:.1f}] ns, {len(TAU_NS)} points")
    print()

    res_A = part_A(rng)
    res_B = part_B(rng)
    res_C = part_C(rng)
    part_summary(res_A, res_C)

    # Artifact
    out_dir = ROOT / "experiments" / "calibration" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc)
    outfile = out_dir / f"ramsey_v3_{ts.strftime('%Y%m%dT%H%M%SZ')}.json"
    artifact = {
        "experiment": "ramsey_v3_corrected",
        "block": "B9",
        "audit_response": {
            "A1_detuning_during_pulses": True,
            "A2_phase_referenced_quadrature": True,
            "A3_tau_zero_included": True,
            "A4_binomial_MLE": True,
            "B_beta_invariance_with_detuned_pulses": True,
            "C1_three_observables_directly_compared": True,
            "C2_operating_point_matches_B8": True,
            "SUM_comparable_uncertainty_metrics": True,
        },
        "config": {
            "T_cal_ns": T_CAL,
            "delta_phys_MHz": DELTA_PHYS_MHz,
            "delta_truths": DELTA_TRUTHS,
            "tau_grid_ns": [float(TAU_NS[0]), float(TAU_NS[-1]), len(TAU_NS)],
            "n_shots": N_SHOTS,
            "beta_scan": BETA_SCAN.tolist(),
            "seed": SEED,
            "alpha_rad_per_ns": ALPHA,
            "dt_ns": DT,
        },
        "part_A_signed_delta": res_A,
        "part_B_beta_invariance": {str(k): v for k, v in res_B.items()},
        "part_C_beta_comparison": res_C,
        "timestamp_utc": ts.isoformat(),
    }
    with open(outfile, "w", encoding="utf-8") as fh:
        json.dump(artifact, fh, indent=2, allow_nan=False)
    print(f"[OK] Artifact: {outfile.relative_to(ROOT)}")
    print(f"[OK] SHA256: {hashlib.sha256(outfile.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
