#!/usr/bin/env python3
"""
Block B12 — robust Ramsey MLE (multi-start frequency scan).

Fixes three issues from B11:

  1. Multi-start over a frequency grid around the expected fringe,
     not just ±10 MHz init.  L-BFGS-B alone finds aliasing artifacts.
     Nyquist at τ=5 ns is 100 MHz; 141 MHz folds to 59 MHz.

  2. Clip X, Y to [ε, 1−ε] inside NLL instead of a hard 1e15 penalty.
     The hard penalty at X=0 makes the true optimum (A≈0.498, C≈0.5,
     X_min≈0.002) unstable when AMP_MAX hits the same boundary.

  3. No A <= 0 rejection inside NLL — L-BFGS-B bounds handle it,
     and allowing A=0 introduces a "fit a constant" attractor that
     the optimizer will happily slide into.  Reject at reporting
     time instead if contrast < min_contrast.

Also — Part A no longer raises when all fits fail.  It reports every
row and proceeds with the best available (or exits gracefully if none).

Key check: at δ_prog = −15 with the multi-start, we must recover the
B10 result: fit Δ ≈ −8.00, contrast ≈ 0.996, RMS ≈ 0.005.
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

ALPHA = -0.33 * 2.0 * np.pi
N_DIAG = np.diag([0.0, 1.0, 2.0]).astype(complex)
DT = 0.005

T_CAL = 6.0
DELTA_PI_OPT_MHz = +21.39
BETA_REF = 0.80

TAU_NS = np.linspace(0.0, 400.0, 80)
N_SHOTS = 4000

DELTA_PROG_SCAN = [-50.0, -37.0, -25.0, -20.0, -15.0, -10.0, -5.0, 0.0]
DELTA_TRUTHS_B = [+7.0, -7.0, +20.0, -20.0, +35.0, -35.0]
BETA_SCAN_C = np.arange(0.40, 1.21, 0.10)

RMS_GOOD = 0.02
AMP_MAX = 0.50
MIN_CONTRAST = 0.30
EPS = 1e-9
NYQUIST_MHz = 1000.0 / (2.0 * (TAU_NS[1] - TAU_NS[0]))   # = 100 MHz


def _safe_seed(*args) -> int:
    s = 42
    for a in args:
        s = (s * 1000003 + abs(int(round(a * 100)))) % (2**31 - 1)
    return int(s)


# ---------------------------------------------------------------------------
# Physics (identical to B10)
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
    rho = evolve_pi_half(rho, T, beta, delta_phys, 0.0)
    rho = evolve_free(rho, tau_ns, delta_phys)
    rho = evolve_pi_half(rho, T, beta, delta_phys, phase_2)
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


def measure_ramsey(taus, T, beta, delta_prog, delta_true, rng):
    kX = np.empty(len(taus), dtype=int)
    kY = np.empty(len(taus), dtype=int)
    for i, tau in enumerate(taus):
        rX = ramsey_state(T, beta, float(tau), delta_prog, delta_true, 0.0)
        rY = ramsey_state(T, beta, float(tau), delta_prog, delta_true, np.pi / 2.0)
        pX = float(np.clip(np.real(rX[1, 1]), EPS, 1 - EPS))
        pY = float(np.clip(np.real(rY[1, 1]), EPS, 1 - EPS))
        kX[i] = rng.binomial(N_SHOTS, pX)
        kY[i] = rng.binomial(N_SHOTS, pY)
    return kX, kY


# ---------------------------------------------------------------------------
# Robust MLE — frequency multi-start, clipped predictions
# ---------------------------------------------------------------------------
def _model_xy(params, taus):
    d, A, phi, C = params
    w = d * 2.0 * np.pi / 1000.0
    arg = w * taus + phi
    return C - A * np.cos(arg), C - A * np.sin(arg)


def _neg_log_lik(params, taus, kX, kY, N):
    d, A, phi, C = params
    if abs(d) > 200.0:
        return 1e15
    X, Y = _model_xy((d, A, phi, C), taus)
    # CLIP rather than reject — avoids the boundary attractor
    X = np.clip(X, EPS, 1.0 - EPS)
    Y = np.clip(Y, EPS, 1.0 - EPS)
    return float(-(binom.logpmf(kX, N, X).sum() + binom.logpmf(kY, N, Y).sum()))


def fit_ramsey_mle(taus, kX, kY, N, delta_hint_MHz=None):
    """Multi-start MLE: coarse frequency grid → L-BFGS-B refinement."""
    # Build frequency grid
    if delta_hint_MHz is not None:
        # Search ±(Nyquist/2) around hint
        span = NYQUIST_MHz / 2.0
        grid = np.linspace(delta_hint_MHz - span, delta_hint_MHz + span, 15)
    else:
        grid = np.linspace(-NYQUIST_MHz, +NYQUIST_MHz, 21)

    candidates = []
    for d0 in grid:
        for A0 in (0.35, 0.48):
            res = minimize(_neg_log_lik, [float(d0), A0, 0.0, 0.5],
                           args=(taus, kX, kY, N), method="L-BFGS-B",
                           bounds=[(-NYQUIST_MHz, NYQUIST_MHz),
                                   (0.0, AMP_MAX),
                                   (-4*np.pi, 4*np.pi),
                                   (0.0, 1.0)],
                           options={"maxiter": 800, "ftol": 1e-10})
            if res.success:
                candidates.append(res)
    if not candidates:
        raise RuntimeError("All multi-start optimizations failed")

    best = min(candidates, key=lambda r: r.fun)
    d, A, phi, C = best.x
    X_m, Y_m = _model_xy(best.x, taus)
    rms = float(np.sqrt(np.mean((X_m - kX/N)**2 + (Y_m - kY/N)**2) / 2.0))
    contrast = float(2.0 * A)
    return {
        "delta_MHz": float(d), "amplitude": float(A),
        "phase_rad": float(phi), "offset": float(C),
        "contrast": contrast,
        "rms_residual": rms,
        "rms_good": bool(rms < RMS_GOOD),
        "contrast_good": bool(contrast > MIN_CONTRAST),
        "trustworthy": bool(rms < RMS_GOOD and contrast > MIN_CONTRAST),
    }


def crlb_sigma_delta(taus, d, A, phi, C, N):
    w = d * 2.0 * np.pi / 1000.0
    arg = w * taus + phi
    X = np.clip(C - A * np.cos(arg), EPS, 1 - EPS)
    Y = np.clip(C - A * np.sin(arg), EPS, 1 - EPS)
    dX = A * np.sin(arg) * (2.0 * np.pi / 1000.0) * taus
    dY = -A * np.cos(arg) * (2.0 * np.pi / 1000.0) * taus
    F = float(np.sum(dX**2/(X*(1-X))) + np.sum(dY**2/(Y*(1-Y)))) * N
    return float(1.0 / np.sqrt(F)) if F > 0 else float("nan")


# ---------------------------------------------------------------------------
# Sanity — reproduce B10's δ_prog = −15 result
# ---------------------------------------------------------------------------
def sanity_b10_reproduction():
    print("=" * 90)
    print("Sanity — reproduce B10's successful δ_prog = −15 row")
    print("=" * 90)
    print(f"  Expected: fit Δ ≈ −8.00, contrast ≈ 0.996, RMS ≈ 0.005")
    rng = np.random.default_rng(_safe_seed(-15.0))
    kX, kY = measure_ramsey(TAU_NS, T_CAL, BETA_REF, -15.0, +7.0, rng)
    fit = fit_ramsey_mle(TAU_NS, kX, kY, N_SHOTS,
                         delta_hint_MHz=-15.0 + 7.0)
    print(f"  Got:      fit Δ = {fit['delta_MHz']:+.3f}, "
          f"contrast = {fit['contrast']:.4f}, RMS = {fit['rms_residual']:.5f}")
    ok = abs(fit['delta_MHz'] - (-8.0)) < 0.5 and fit['rms_residual'] < 0.01
    print(f"  {'✓ PASS' if ok else '✗ FAIL'}")
    print()
    return ok, fit


# ---------------------------------------------------------------------------
# Part A — δ_prog scan
# ---------------------------------------------------------------------------
def part_A():
    print("=" * 90)
    print("Part A — δ_prog scan (multi-start MLE, RMS gate)")
    print("=" * 90)
    print(f"  Fixed: Δ_truth = +7.0, T = {T_CAL} ns, β = {BETA_REF:.2f}")
    print(f"  δ_hint = δ_prog + Δ_truth (from physics estimate)")
    print()
    print(f"  {'δ_prog':>8}  {'δ_phys':>8}  {'fit Δ':>9}  {'|err|':>7}  "
          f"{'contrast':>9}  {'RMS':>8}  {'verdict':>10}")
    scan = {}
    for dp in DELTA_PROG_SCAN:
        rng = np.random.default_rng(_safe_seed(dp))
        kX, kY = measure_ramsey(TAU_NS, T_CAL, BETA_REF, dp, +7.0, rng)
        fit = fit_ramsey_mle(TAU_NS, kX, kY, N_SHOTS,
                             delta_hint_MHz=dp + 7.0)
        delta_phys = dp + 7.0
        err = abs(fit["delta_MHz"] - delta_phys)
        verdict = "GOOD" if fit["trustworthy"] else "bad"
        scan[dp] = {"delta_phys_MHz": delta_phys,
                    "fit_delta_MHz": fit["delta_MHz"],
                    "err_MHz": err,
                    "contrast": fit["contrast"],
                    "rms": fit["rms_residual"],
                    "trustworthy": fit["trustworthy"]}
        print(f"  {dp:>+8.1f}  {delta_phys:>+8.2f}  {fit['delta_MHz']:>+9.3f}  "
              f"{err:>7.3f}  {fit['contrast']:>9.3f}  "
              f"{fit['rms_residual']:>8.4f}  {verdict:>10}")

    good = [k for k in scan if scan[k]["trustworthy"]]
    if not good:
        print("\n  No δ_prog passed the RMS gate.")
        return scan, None
    dp_best = min(good, key=lambda k: scan[k]["rms"])
    print(f"\n  → RMS-optimal δ_prog = {dp_best:+.1f} MHz")
    print(f"     fit Δ = {scan[dp_best]['fit_delta_MHz']:+.3f}, "
          f"true δ_phys = {scan[dp_best]['delta_phys_MHz']:+.3f}, "
          f"error = {scan[dp_best]['err_MHz']:.4f}")
    print()
    return scan, dp_best


# ---------------------------------------------------------------------------
# Part B — signed Δ recovery
# ---------------------------------------------------------------------------
def part_B(dp_best):
    if dp_best is None:
        print("=" * 90)
        print("Part B — SKIPPED (no valid δ_prog)")
        print("=" * 90)
        return {}
    print("=" * 90)
    print(f"Part B — signed Δ recovery at δ_prog = {dp_best:+.1f} MHz")
    print("=" * 90)
    print(f"  {'truth':>8}  {'δ_phys':>9}  {'fit Δ':>9}  "
          f"{'Δ_est':>9}  {'err':>8}  {'sign':>5}  "
          f"{'CRLB':>8}  {'contrast':>9}  {'RMS':>8}  {'verdict':>10}")
    out = {}
    for dt in DELTA_TRUTHS_B:
        rng = np.random.default_rng(_safe_seed(dp_best, dt))
        kX, kY = measure_ramsey(TAU_NS, T_CAL, BETA_REF, dp_best, dt, rng)
        fit = fit_ramsey_mle(TAU_NS, kX, kY, N_SHOTS,
                             delta_hint_MHz=dp_best + dt)
        delta_phys = dp_best + dt
        delta_est = fit["delta_MHz"] - dp_best
        crlb = crlb_sigma_delta(TAU_NS, fit["delta_MHz"],
                                 fit["amplitude"], fit["phase_rad"],
                                 fit["offset"], N_SHOTS)
        verdict = "GOOD" if fit["trustworthy"] else "bad"
        # Sign is only judged if fit is trustworthy
        sign_ok = (fit["trustworthy"]
                    and np.sign(delta_est) == np.sign(dt))
        out[float(dt)] = {"delta_phys_MHz": delta_phys,
                          "fit_f_MHz": fit["delta_MHz"],
                          "delta_est_MHz": delta_est,
                          "err_MHz": delta_est - dt,
                          "sign_correct": bool(sign_ok),
                          "contrast": fit["contrast"],
                          "rms": fit["rms_residual"],
                          "trustworthy": fit["trustworthy"],
                          "crlb_sigma_MHz": crlb}
        print(f"  {dt:>+8.2f}  {delta_phys:>+9.2f}  {fit['delta_MHz']:>+9.3f}  "
              f"{delta_est:>+9.3f}  {delta_est-dt:>+8.3f}  "
              f"{'✓' if sign_ok else '—':>5}  {crlb:>8.4f}  "
              f"{fit['contrast']:>9.3f}  {fit['rms_residual']:>8.4f}  {verdict:>10}")

    n_good = sum(1 for v in out.values() if v["trustworthy"])
    print(f"\n  {n_good}/{len(out)} truths passed RMS+contrast gate.")
    good = [v for v in out.values() if v["trustworthy"]]
    if good:
        max_err = max(abs(v["err_MHz"]) for v in good)
        print(f"  Max |error| among good fits: {max_err:.4f} MHz")
    print()
    return out


# ---------------------------------------------------------------------------
# Part C — β observables
# ---------------------------------------------------------------------------
def part_C(dp_best):
    if dp_best is None:
        print("=" * 90)
        print("Part C — SKIPPED (no valid δ_prog)")
        print("=" * 90)
        return {}
    print("=" * 90)
    print(f"Part C — β observables "
          f"(δ_pi = {DELTA_PI_OPT_MHz:+.2f}, δ_prog(π/2) = {dp_best:+.1f})")
    print("=" * 90)
    print(f"  {'β':>5}  {'P1(π)':>10}  {'leak(π)':>10}  "
          f"{'contrast':>10}  {'RMS':>8}  {'verdict':>10}")
    p1_s, leak_s, c_s, rms_s, trust_s = [], [], [], [], []
    for b in BETA_SCAN_C:
        p1, leak = pi_pulse_populations(T_CAL, float(b), DELTA_PI_OPT_MHz)
        rng = np.random.default_rng(_safe_seed(b, 777))
        kX, kY = measure_ramsey(TAU_NS, T_CAL, float(b), dp_best, +7.0, rng)
        fit = fit_ramsey_mle(TAU_NS, kX, kY, N_SHOTS,
                             delta_hint_MHz=dp_best + 7.0)
        p1_s.append(p1); leak_s.append(leak)
        c_s.append(fit["contrast"]); rms_s.append(fit["rms_residual"])
        trust_s.append(fit["trustworthy"])
        verdict = "GOOD" if fit["trustworthy"] else "bad"
        print(f"  {b:>5.2f}  {p1:>10.6f}  {leak:>10.3e}  "
              f"{fit['contrast']:>10.3f}  {fit['rms_residual']:>8.4f}  {verdict:>10}")

    p1_s = np.array(p1_s); leak_s = np.array(leak_s)
    c_s = np.array(c_s); rms_s = np.array(rms_s); trust_s = np.array(trust_s)

    b_p1 = float(BETA_SCAN_C[np.argmax(p1_s)])
    b_leak = float(BETA_SCAN_C[np.argmin(leak_s)])
    if trust_s.any():
        idx_trust = np.where(trust_s)[0]
        b_contrast = float(BETA_SCAN_C[idx_trust[np.argmax(c_s[idx_trust])]])
        contrast_note = f"GOOD over β ∈ {BETA_SCAN_C[idx_trust.min()]:.2f}..{BETA_SCAN_C[idx_trust.max()]:.2f}"
    else:
        b_contrast = float("nan")
        contrast_note = "no good fits"

    print()
    print(f"  β_P1       = {b_p1:.2f}")
    print(f"  β_leak     = {b_leak:.2f}")
    print(f"  β_contrast = {b_contrast:.2f}  ({contrast_note})")
    print(f"  B8 reference: {BETA_REF:.2f}")
    print()
    return {"beta_scan": BETA_SCAN_C.tolist(),
            "p1": p1_s.tolist(), "leak": leak_s.tolist(),
            "contrast": c_s.tolist(), "rms": rms_s.tolist(),
            "trustworthy": trust_s.tolist(),
            "beta_from_P1": b_p1, "beta_from_leak": b_leak,
            "beta_from_contrast": b_contrast}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 90)
    print("Block B12 — robust Ramsey MLE (multi-start, clipped)")
    print("=" * 90)
    print(f"  Nyquist for τ grid: {NYQUIST_MHz:.1f} MHz")
    print(f"  Quality gates: RMS < {RMS_GOOD}, contrast > {MIN_CONTRAST}")
    print(f"  Multi-start: frequency grid, A0 ∈ {{0.35, 0.48}}")
    print()

    ok, _ = sanity_b10_reproduction()
    if not ok:
        print("  ⚠  Sanity failed — proceeding anyway for diagnostic output")

    scan, dp_best = part_A()
    res_B = part_B(dp_best)
    res_C = part_C(dp_best)

    print("=" * 90)
    print("Summary")
    print("=" * 90)
    if dp_best is not None:
        good_A = [k for k in scan if scan[k]["trustworthy"]]
        n_B = sum(1 for v in res_B.values() if v["trustworthy"])
        print(f"  Part A: {len(good_A)}/{len(scan)} δ_prog trustworthy. "
              f"Best: {dp_best:+.1f}")
        print(f"  Part B: {n_B}/{len(res_B)} truths trustworthy.")
        print(f"  Part C: β_P1={res_C['beta_from_P1']:.2f}, "
              f"β_leak={res_C['beta_from_leak']:.2f}, "
              f"β_contrast={res_C['beta_from_contrast']:.2f}")
    else:
        print("  Calibration failed: no valid δ_prog found.")
    print()

    out_dir = ROOT / "experiments" / "calibration" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc)
    outfile = out_dir / f"ramsey_v6_{ts.strftime('%Y%m%dT%H%M%SZ')}.json"
    artifact = {
        "experiment": "ramsey_v6_multistart",
        "block": "B12",
        "sanity_pass": bool(ok),
        "config": {"T_cal_ns": T_CAL,
                    "delta_pi_opt_MHz": DELTA_PI_OPT_MHz,
                    "nyquist_MHz": float(NYQUIST_MHz),
                    "n_shots": N_SHOTS,
                    "rms_good": RMS_GOOD,
                    "min_contrast": MIN_CONTRAST},
        "part_A": {str(k): v for k, v in scan.items()},
        "delta_prog_best_MHz": dp_best,
        "part_B": {str(k): v for k, v in res_B.items()},
        "part_C": res_C,
        "timestamp_utc": ts.isoformat(),
    }
    with open(outfile, "w") as fh:
        json.dump(artifact, fh, indent=2, allow_nan=False)
    print(f"[OK] Artifact: {outfile.relative_to(ROOT)}")
    print(f"[OK] SHA256: {hashlib.sha256(outfile.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
