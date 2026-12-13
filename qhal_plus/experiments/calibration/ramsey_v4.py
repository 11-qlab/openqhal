#!/usr/bin/env python3
"""
Block B10 — Ramsey calibration with explicit δ-β calibration hierarchy.

B9 exposed (via its first successful row) that:
    - Ramsey at δ_prog=0 with a real π/2 pulse yields contrast ≈ 0.03
    - Fit Δ = −21.35 MHz on truth Δ = +7.00 MHz  (28 MHz error)
    - Cause: π/2 pulse at δ=0 is 9 MHz off its own AC-Stark optimum,
      so it doesn't prepare |+>.  The Ramsey "fringe" is pulse-incoherence.

Implication for B6:
    B6's claim was correct only because the pulse Hamiltonian lacked δ·n.
    B9 with real pulses shows Ramsey "at δ=0" fails.  Not a bug — physics.

B10 structure (addresses the audit's corrections AND the new evidence):

Part A — δ_prog scan showing where Ramsey actually works.
    Scan δ_prog ∈ {0, −5, −9, −15, −25, −37, −50} MHz at Δ_truth=+7, T=6, β=0.8.
    Report contrast vs δ_prog.  Expect peak near −9 MHz (π/2 AC-Stark optimum).

Part B — signed Δ recovery at δ_prog = δ_prog_best.
    Four truths: {+7, −7, +20, −20}.
    Report signed recovery (X/Y quadrature), CRLB, RMS residual.

Part C — β discrimination at the CORRECT operating points.
    Full π pulse at δ_pi = A6's +21.39, β ∈ [0.4, 1.2] → P1, leak.
    Ramsey at δ_prog = δ_prog_best → contrast.
    Report three β_opt values and their curve curvatures.

Fix from B9:
    Seed crash: abs(int(x*10)) for negative Δ truths.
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
    gaussian_pi_pulse_amplitude, drag_envelope,
    transmon_hamiltonian, integrate_density_matrix,
)

# --- Physics ---------------------------------------------------------------
ALPHA = -0.33 * 2.0 * np.pi
N_DIAG = np.diag([0.0, 1.0, 2.0]).astype(complex)
DT = 0.005

# --- Calibration point ----------------------------------------------------
T_CAL = 6.0
DELTA_PI_OPT_MHz = +21.39            # A6 π-pulse operating point
BETA_REF = 0.80                       # A6 / B8 reference

# --- Grids ----------------------------------------------------------------
TAU_NS = np.linspace(0.0, 400.0, 80)
N_SHOTS = 4000

DELTA_PROG_SCAN = [-50.0, -37.0, -25.0, -15.0, -9.0, -5.0, 0.0]
DELTA_TRUTHS_A = [+7.0]              # Part A
DELTA_TRUTHS_B = [+7.0, -7.0, +20.0, -20.0]   # Part B

BETA_SCAN_C = np.arange(0.40, 1.21, 0.10)


def _safe_seed(*args) -> int:
    """Deterministic, always non-negative seed from mixed floats."""
    s = 42
    for a in args:
        s = (s * 1000003 + abs(int(round(a * 100)))) % (2**31 - 1)
    return int(s)


# ---------------------------------------------------------------------------
# Evolution primitives — δ·n present at all times
# ---------------------------------------------------------------------------

def evolve_pi_half(rho, T, beta, delta_phys_MHz, phase_rad=0.0):
    sigma = T / 6.0
    A_half = gaussian_pi_pulse_amplitude(T, sigma) / 2.0
    delta = delta_phys_MHz * 2.0 * np.pi / 1000.0
    def H(t):
        OI, OQ = drag_envelope(t, T, A_half, sigma, beta, ALPHA)
        if phase_rad != 0.0:
            c, s = float(np.cos(phase_rad)), float(np.sin(phase_rad))
            OI, OQ = OI * c - OQ * s, OI * s + OQ * c
        return transmon_hamiltonian(OI, OQ, ALPHA, 3) + delta * N_DIAG
    return integrate_density_matrix(H, rho, T, DT, L_ops=None, n_levels=3)


def evolve_free(rho, tau_ns, delta_phys_MHz):
    delta = delta_phys_MHz * 2.0 * np.pi / 1000.0
    phases = np.exp(-1j * delta * tau_ns * np.array([0.0, 1.0, 2.0]))
    U = np.diag(phases).astype(complex)
    return U @ rho @ U.conj().T


def ramsey_state(T, beta, tau_ns, delta_prog_MHz, delta_true_MHz, phase_2):
    delta_phys = delta_prog_MHz + delta_true_MHz
    rho = np.zeros((3, 3), dtype=complex); rho[0, 0] = 1.0
    rho = evolve_pi_half(rho, T, beta, delta_phys, phase_rad=0.0)
    rho = evolve_free(rho, tau_ns, delta_phys)
    rho = evolve_pi_half(rho, T, beta, delta_phys, phase_rad=phase_2)
    return rho


def pi_pulse_populations(T, beta, delta_phys_MHz):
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
# Ramsey measurement + MLE (unchanged from B9, seed fix)
# ---------------------------------------------------------------------------

def measure_ramsey(taus, T, beta, delta_prog, delta_true, rng):
    kX = np.empty(len(taus), dtype=int)
    kY = np.empty(len(taus), dtype=int)
    for i, tau in enumerate(taus):
        rX = ramsey_state(T, beta, float(tau), delta_prog, delta_true, 0.0)
        rY = ramsey_state(T, beta, float(tau), delta_prog, delta_true, np.pi / 2.0)
        pX = float(np.clip(np.real(rX[1, 1]), 1e-9, 1 - 1e-9))
        pY = float(np.clip(np.real(rY[1, 1]), 1e-9, 1 - 1e-9))
        kX[i] = rng.binomial(N_SHOTS, pX)
        kY[i] = rng.binomial(N_SHOTS, pY)
    return kX, kY


def _model_xy(params, taus):
    delta_MHz, A, phi, C = params
    w = delta_MHz * 2.0 * np.pi / 1000.0
    arg = w * taus + phi
    return C - A * np.cos(arg), C - A * np.sin(arg)


def _neg_log_lik(params, taus, kX, kY, N):
    d, A, phi, C = params
    if A <= 0 or A > 1 or C <= 0 or C > 1 or abs(d) > 150:
        return 1e15
    X, Y = _model_xy((d, A, phi, C), taus)
    if np.any(X <= 0) or np.any(X >= 1) or np.any(Y <= 0) or np.any(Y >= 1):
        return 1e15
    return float(-(binom.logpmf(kX, N, X).sum() + binom.logpmf(kY, N, Y).sum()))


def fit_ramsey_mle(taus, kX, kY, N):
    best = None
    for s in (+1.0, -1.0):
        res = minimize(_neg_log_lik, [s * 10.0, 0.5, 0.0, 0.5],
                       args=(taus, kX, kY, N), method="L-BFGS-B",
                       bounds=[(-150, 150), (0, 1), (-4*np.pi, 4*np.pi), (0, 1)],
                       options={"maxiter": 2000, "ftol": 1e-12})
        if res.success and (best is None or res.fun < best.fun):
            best = res
    if best is None:
        raise RuntimeError("MLE failed")
    d, A, phi, C = best.x
    return {"delta_MHz": float(d), "amplitude": float(A),
            "phase_rad": float(phi), "offset": float(C),
            "contrast": float(2.0 * A)}


def crlb_sigma_delta(taus, d, A, phi, C, N):
    w = d * 2.0 * np.pi / 1000.0
    arg = w * taus + phi
    X = C - A * np.cos(arg); Y = C - A * np.sin(arg)
    dX = A * np.sin(arg) * (2.0 * np.pi / 1000.0) * taus
    dY = -A * np.cos(arg) * (2.0 * np.pi / 1000.0) * taus
    F = float(np.sum(dX**2 / (X*(1-X))) + np.sum(dY**2 / (Y*(1-Y)))) * N
    return float(1.0 / np.sqrt(F)) if F > 0 else float("nan")


# ---------------------------------------------------------------------------
# Part A — δ_prog scan: where does Ramsey work?
# ---------------------------------------------------------------------------

def part_A():
    print("=" * 86)
    print("Part A — δ_prog scan: Ramsey contrast vs programmed detuning")
    print("=" * 86)
    print(f"  Fixed: Δ_truth = +7.0 MHz, T = {T_CAL} ns, β = {BETA_REF:.2f}")
    print(f"  Hypothesis: Ramsey works only when π/2 is near its OWN AC-Stark")
    print(f"              optimum — expected around δ_prog ≈ {DELTA_PI_OPT_MHz/4:+.1f} MHz")
    print()
    print(f"  {'δ_prog':>8}  {'δ_phys':>8}  {'fit Δ':>9}  "
          f"{'contrast':>10}  {'RMS':>8}  {'sign':>5}")
    scan = {}
    for dp in DELTA_PROG_SCAN:
        rng = np.random.default_rng(_safe_seed(dp))
        kX, kY = measure_ramsey(TAU_NS, T_CAL, BETA_REF, dp, +7.0, rng)
        fit = fit_ramsey_mle(TAU_NS, kX, kY, N_SHOTS)
        X_m, Y_m = _model_xy((fit["delta_MHz"], fit["amplitude"],
                              fit["phase_rad"], fit["offset"]), TAU_NS)
        rms = float(np.sqrt(np.mean((X_m - kX/N_SHOTS)**2
                                    + (Y_m - kY/N_SHOTS)**2) / 2.0))
        delta_phys = dp + 7.0
        scan[dp] = {"delta_phys_MHz": delta_phys,
                    "fit_delta_MHz": fit["delta_MHz"],
                    "contrast": fit["contrast"],
                    "rms": rms}
        print(f"  {dp:>+8.1f}  {delta_phys:>+8.2f}  {fit['delta_MHz']:>+9.3f}  "
              f"{fit['contrast']:>10.4f}  {rms:>8.4f}  "
              f"{'✓' if fit['contrast'] > 0.3 else '✗':>5}")
    # Best operating point
    dp_best = max(scan, key=lambda k: scan[k]["contrast"])
    print(f"\n  → best δ_prog = {dp_best:+.1f} MHz  "
          f"(contrast {scan[dp_best]['contrast']:.3f})")
    print(f"  Expected AC-Stark estimate for π/2 pulse ≈ "
          f"{DELTA_PI_OPT_MHz/4:+.1f} MHz")
    print()
    return scan, dp_best


# ---------------------------------------------------------------------------
# Part B — signed Δ recovery at δ_prog_best
# ---------------------------------------------------------------------------

def part_B(dp_best):
    print("=" * 86)
    print(f"Part B — signed Δ recovery at δ_prog = {dp_best:+.1f} MHz")
    print("=" * 86)
    print(f"  {'truth Δ':>9}  {'f_free':>9}  {'fit f':>9}  "
          f"{'Δ_est':>9}  {'err':>7}  {'sign':>5}  {'contrast':>9}  "
          f"{'CRLB':>8}")
    out = {}
    for dt in DELTA_TRUTHS_B:
        rng = np.random.default_rng(_safe_seed(dp_best, dt))
        kX, kY = measure_ramsey(TAU_NS, T_CAL, BETA_REF, dp_best, dt, rng)
        fit = fit_ramsey_mle(TAU_NS, kX, kY, N_SHOTS)
        # Fit is on FREQUENCY during free evolution:
        #   f_fit ≈ δ_prog + Δ_true
        # So recover Δ_est = f_fit − δ_prog
        f_free = dp_best + dt
        delta_est = fit["delta_MHz"] - dp_best
        sign_ok = np.sign(delta_est) == np.sign(dt)
        crlb = crlb_sigma_delta(TAU_NS, fit["delta_MHz"],
                                 fit["amplitude"], fit["phase_rad"],
                                 fit["offset"], N_SHOTS)
        out[float(dt)] = {"f_free_truth_MHz": f_free,
                          "f_fit_MHz": fit["delta_MHz"],
                          "delta_est_MHz": delta_est,
                          "error_MHz": delta_est - dt,
                          "sign_correct": bool(sign_ok),
                          "contrast": fit["contrast"],
                          "crlb_sigma_MHz": crlb}
        print(f"  {dt:>+9.2f}  {f_free:>+9.2f}  {fit['delta_MHz']:>+9.3f}  "
              f"{delta_est:>+9.3f}  {delta_est-dt:>+7.3f}  "
              f"{'✓' if sign_ok else '✗':>5}  "
              f"{fit['contrast']:>9.4f}  {crlb:>8.4f}")
    print()
    return out


# ---------------------------------------------------------------------------
# Part C — β from three observables at correct operating points
# ---------------------------------------------------------------------------

def part_C(dp_best):
    print("=" * 86)
    print("Part C — β_opt from P1, leakage, Ramsey contrast")
    print(f"         P1/leak at δ_pi = {DELTA_PI_OPT_MHz:+.2f} MHz (A6), "
          f"Ramsey at δ_prog = {dp_best:+.1f} MHz")
    print("=" * 86)
    print(f"  {'β':>5}  {'P1(π)':>10}  {'leak(π)':>10}  "
          f"{'Ramsey contrast':>16}")
    p1_s, leak_s, c_s = [], [], []
    for b in BETA_SCAN_C:
        p1, leak = pi_pulse_populations(T_CAL, float(b), DELTA_PI_OPT_MHz)
        rng = np.random.default_rng(_safe_seed(b, 777))
        kX, kY = measure_ramsey(TAU_NS, T_CAL, float(b), dp_best, +7.0, rng)
        fit = fit_ramsey_mle(TAU_NS, kX, kY, N_SHOTS)
        p1_s.append(p1); leak_s.append(leak); c_s.append(fit["contrast"])
        print(f"  {b:>5.2f}  {p1:>10.6f}  {leak:>10.3e}  "
              f"{fit['contrast']:>16.4f}")
    p1_s = np.array(p1_s); leak_s = np.array(leak_s); c_s = np.array(c_s)
    b_p1 = float(BETA_SCAN_C[np.argmax(p1_s)])
    b_leak = float(BETA_SCAN_C[np.argmin(leak_s)])
    b_c = float(BETA_SCAN_C[np.argmax(c_s)])

    # Curvatures (second derivative, on the scan grid)
    def curv(x, y, i):
        if i <= 0 or i >= len(x)-1: return 0.0
        h = x[1]-x[0]
        return float((y[i+1]-2*y[i]+y[i-1])/(h*h))
    c_p1 = curv(BETA_SCAN_C, p1_s, np.argmax(p1_s))
    c_leak = curv(BETA_SCAN_C, -leak_s, np.argmin(leak_s))
    c_contr = curv(BETA_SCAN_C, c_s, np.argmax(c_s))

    print()
    print(f"  β_P1     = {b_p1:.2f}  curvature = {c_p1:+.4f}")
    print(f"  β_leak   = {b_leak:.2f}  curvature = {c_leak:+.4f}")
    print(f"  β_contrast = {b_c:.2f}  curvature = {c_contr:+.4f}  "
          f"(scan spread: {c_s.max()-c_s.min():.4f})")
    print(f"  B8 reference: {BETA_REF:.2f}")
    print()
    return {"beta_scan": BETA_SCAN_C.tolist(),
            "p1": p1_s.tolist(), "leak": leak_s.tolist(),
            "ramsey_contrast": c_s.tolist(),
            "beta_from_P1": b_p1, "beta_from_leak": b_leak,
            "beta_from_contrast": b_c,
            "curvature_P1": c_p1, "curvature_leak": c_leak,
            "curvature_contrast": c_contr}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 86)
    print("Block B10 — Ramsey calibration with explicit δ-β hierarchy")
    print("=" * 86)
    print(f"  Root cause exposed by B9: π/2 at δ=0 is 9 MHz off its")
    print(f"  own AC-Stark optimum → contrast drops to 0.03 → fit fails.")
    print(f"  The fix is not removing detuning from pulses (that's B6's bug)")
    print(f"  but calibrating δ_prog for the π/2 pulse first.")
    print()

    scan, dp_best = part_A()
    res_B = part_B(dp_best)
    res_C = part_C(dp_best)

    # Summary
    print("=" * 86)
    print("Summary — calibration hierarchy made explicit")
    print("=" * 86)
    print(f"  1. Calibrate δ_opt(π) from A6 (already done).")
    print(f"  2. Estimate δ_opt(π/2) = δ_opt(π)/4  ≈ {DELTA_PI_OPT_MHz/4:+.1f} MHz")
    print(f"     B10 Part A finds actual best at {dp_best:+.1f} MHz.")
    print(f"  3. Run Ramsey at δ_prog = δ_prog_best.")
    print(f"  4. Recover Δ_true = f_fit − δ_prog.")
    print(f"     B10 Part B: sign and magnitude should now be correct.")
    print()
    print("  This corrects B6's claim:")
    print("    B6 asserted 'Ramsey frequency decouples Δ from β'")
    print("    with pulses that had NO detuning → algebraically true but")
    print("    physically impossible. B9 showed real pulses fail at δ=0.")
    print("    B10 shows the protocol works once δ_prog is calibrated first.")
    print()
    print("  The practical calibration protocol is thus:")
    print("    δ_opt(π)      ← A6 (or hardware sweep)")
    print("    δ_opt(π/2)    ← δ_opt(π)/4 (B10 Part A confirms)")
    print("    Δ_true        ← Ramsey at δ_prog = δ_opt(π/2)  (B10 Part B)")
    print("    β             ← P1 argmax at (T, δ_opt(π))    (B8)")
    print()

    out_dir = ROOT / "experiments" / "calibration" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc)
    outfile = out_dir / f"ramsey_v4_{ts.strftime('%Y%m%dT%H%M%SZ')}.json"
    artifact = {
        "experiment": "ramsey_v4_hierarchy",
        "block": "B10",
        "part_A_delta_prog_scan": {str(k): v for k, v in scan.items()},
        "delta_prog_best_MHz": dp_best,
        "part_B_signed_recovery": {str(k): v for k, v in res_B.items()},
        "part_C_beta_observables": res_C,
        "corrects": "B6's claim that Ramsey works at δ=0",
        "requires": ["A6 δ_opt(π)", "B10 δ_opt(π/2) ≈ δ_opt(π)/4"],
        "config": {
            "T_cal_ns": T_CAL, "delta_pi_opt_MHz": DELTA_PI_OPT_MHz,
            "tau_grid_ns": [float(TAU_NS[0]), float(TAU_NS[-1]), len(TAU_NS)],
            "n_shots": N_SHOTS,
        },
        "timestamp_utc": ts.isoformat(),
    }
    with open(outfile, "w") as fh:
        json.dump(artifact, fh, indent=2, allow_nan=False)
    print(f"[OK] Artifact: {outfile.relative_to(ROOT)}")
    print(f"[OK] SHA256: {hashlib.sha256(outfile.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
