#!/usr/bin/env python3
"""
Block B11 — Ramsey validation, corrected quality gate and dynamic range.

Fixes three B10 bugs:
  1. Quality gate is RMS, not contrast (contrast > 0.5 is unphysical).
  2. Enforce amplitude ∈ [0, 0.5] in MLE (P1 ∈ [0,1] physical bound).
  3. Run Parts B and C at the RMS-optimal δ_prog, not the contrast-max.

Adds:
  4. Dynamic-range diagnostic — for each δ_phys, does MLE recover it?
     Ramsey frequency estimation has bounded useful range because:
       - Low freq: aliasing with DC offset at short windows.
       - High freq: local minima / Nyquist issues at coarse τ spacing.
  5. Empirical δ_opt(π/2) vs theoretical estimate, side by side.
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

# Quality gates
RMS_GOOD = 0.02              # residuals at shot-noise floor
AMP_MAX = 0.50               # amplitude physical bound (P1 ∈ [0,1])


def _safe_seed(*args) -> int:
    s = 42
    for a in args:
        s = (s * 1000003 + abs(int(round(a * 100)))) % (2**31 - 1)
    return int(s)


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
    # Enforce PHYSICAL bounds on amplitude and offset
    if A < 0.0 or A > AMP_MAX or C < 0.0 or C > 1.0 or abs(d) > 150.0:
        return 1e15
    X, Y = _model_xy((d, A, phi, C), taus)
    if np.any(X <= 0) or np.any(X >= 1) or np.any(Y <= 0) or np.any(Y >= 1):
        return 1e15
    return float(-(binom.logpmf(kX, N, X).sum() + binom.logpmf(kY, N, Y).sum()))


def fit_ramsey_mle(taus, kX, kY, N):
    """Bounded MLE.  Returns fit + RMS residual (the correct quality gate)."""
    best = None
    for s in (+1.0, -1.0):
        res = minimize(_neg_log_lik, [s * 10.0, 0.4, 0.0, 0.5],
                       args=(taus, kX, kY, N), method="L-BFGS-B",
                       bounds=[(-150, 150), (0.0, AMP_MAX),
                               (-4*np.pi, 4*np.pi), (0.0, 1.0)],
                       options={"maxiter": 2000, "ftol": 1e-12})
        if res.success and (best is None or res.fun < best.fun):
            best = res
    if best is None:
        raise RuntimeError("MLE failed")
    d, A, phi, C = best.x
    X_m, Y_m = _model_xy(best.x, taus)
    pX_obs = kX / N
    pY_obs = kY / N
    rms = float(np.sqrt(np.mean((X_m - pX_obs)**2 + (Y_m - pY_obs)**2) / 2.0))
    return {"delta_MHz": float(d), "amplitude": float(A),
            "phase_rad": float(phi), "offset": float(C),
            "contrast": float(2.0 * A),
            "rms_residual": rms,
            "rms_good": bool(rms < RMS_GOOD)}


def crlb_sigma_delta(taus, d, A, phi, C, N):
    w = d * 2.0 * np.pi / 1000.0
    arg = w * taus + phi
    X = C - A * np.cos(arg); Y = C - A * np.sin(arg)
    dX = A * np.sin(arg) * (2.0 * np.pi / 1000.0) * taus
    dY = -A * np.cos(arg) * (2.0 * np.pi / 1000.0) * taus
    F = float(np.sum(dX**2/(X*(1-X))) + np.sum(dY**2/(Y*(1-Y)))) * N
    return float(1.0 / np.sqrt(F)) if F > 0 else float("nan")


# ---------------------------------------------------------------------------
# Part A — δ_prog scan with RMS as quality gate
# ---------------------------------------------------------------------------

def part_A():
    print("=" * 90)
    print("Part A — δ_prog scan (RMS gate, amplitude bounded)")
    print("=" * 90)
    print(f"  Fixed: Δ_truth = +7.0 MHz, T = {T_CAL} ns, β = {BETA_REF:.2f}")
    print(f"  Quality gates: RMS < {RMS_GOOD}, amplitude ≤ {AMP_MAX}")
    print()
    print(f"  {'δ_prog':>8}  {'δ_phys':>8}  {'fit Δ':>9}  {'|Δ−δ_phys|':>12}  "
          f"{'contrast':>9}  {'RMS':>8}  {'quality':>8}")
    scan = {}
    for dp in DELTA_PROG_SCAN:
        rng = np.random.default_rng(_safe_seed(dp))
        kX, kY = measure_ramsey(TAU_NS, T_CAL, BETA_REF, dp, +7.0, rng)
        fit = fit_ramsey_mle(TAU_NS, kX, kY, N_SHOTS)
        delta_phys = dp + 7.0
        mismatch = abs(fit["delta_MHz"] - delta_phys)
        scan[dp] = {"delta_phys_MHz": delta_phys,
                    "fit_delta_MHz": fit["delta_MHz"],
                    "mismatch_MHz": mismatch,
                    "contrast": fit["contrast"],
                    "rms": fit["rms_residual"],
                    "rms_good": fit["rms_good"]}
        quality = "GOOD" if fit["rms_good"] else "bad"
        print(f"  {dp:>+8.1f}  {delta_phys:>+8.2f}  {fit['delta_MHz']:>+9.3f}  "
              f"{mismatch:>12.3f}  {fit['contrast']:>9.3f}  "
              f"{fit['rms_residual']:>8.4f}  {quality:>8}")

    good = [k for k in scan if scan[k]["rms_good"]]
    if not good:
        raise RuntimeError("No δ_prog passed RMS gate — investigate physics")
    dp_best = min(good, key=lambda k: scan[k]["rms"])
    print(f"\n  → RMS-optimal δ_prog = {dp_best:+.1f} MHz")
    print(f"     RMS = {scan[dp_best]['rms']:.5f}, "
          f"fit Δ = {scan[dp_best]['fit_delta_MHz']:+.3f} "
          f"(true δ_phys = {scan[dp_best]['delta_phys_MHz']:+.3f})")
    print()
    return scan, dp_best


# ---------------------------------------------------------------------------
# Part B — signed Δ recovery across dynamic range at δ_prog_best
# ---------------------------------------------------------------------------

def part_B(dp_best):
    print("=" * 90)
    print(f"Part B — signed Δ recovery at δ_prog = {dp_best:+.1f} MHz, "
          f"dynamic-range test")
    print("=" * 90)
    print(f"  {'truth Δ':>9}  {'δ_phys':>9}  {'fit Δ':>9}  "
          f"{'Δ_est':>9}  {'err':>7}  {'sign':>5}  {'CRLB':>8}  "
          f"{'RMS':>8}  {'quality':>8}")
    out = {}
    for dt in DELTA_TRUTHS_B:
        rng = np.random.default_rng(_safe_seed(dp_best, dt))
        kX, kY = measure_ramsey(TAU_NS, T_CAL, BETA_REF, dp_best, dt, rng)
        fit = fit_ramsey_mle(TAU_NS, kX, kY, N_SHOTS)
        delta_phys = dp_best + dt
        delta_est = fit["delta_MHz"] - dp_best
        sign_ok = np.sign(delta_est) == np.sign(dt)
        crlb = crlb_sigma_delta(TAU_NS, fit["delta_MHz"],
                                 fit["amplitude"], fit["phase_rad"],
                                 fit["offset"], N_SHOTS)
        out[float(dt)] = {"delta_phys_MHz": delta_phys,
                          "fit_f_MHz": fit["delta_MHz"],
                          "delta_est_MHz": delta_est,
                          "error_MHz": delta_est - dt,
                          "sign_correct": bool(sign_ok),
                          "contrast": fit["contrast"],
                          "rms": fit["rms_residual"],
                          "rms_good": fit["rms_good"],
                          "crlb_sigma_MHz": crlb}
        q = "GOOD" if fit["rms_good"] else "bad"
        print(f"  {dt:>+9.2f}  {delta_phys:>+9.2f}  {fit['delta_MHz']:>+9.3f}  "
              f"{delta_est:>+9.3f}  {delta_est-dt:>+7.3f}  "
              f"{'✓' if sign_ok else '✗':>5}  {crlb:>8.4f}  "
              f"{fit['rms_residual']:>8.4f}  {q:>8}")
    good = [k for k, v in out.items() if v["rms_good"]]
    print(f"\n  {len(good)}/{len(out)} truths passed RMS gate.")
    if good:
        max_err = max(abs(out[k]["error_MHz"]) for k in good)
        print(f"  Max |error| among good fits: {max_err:.4f} MHz")
    print()
    return out


# ---------------------------------------------------------------------------
# Part C — β observables at the correct operating point
# ---------------------------------------------------------------------------

def part_C(dp_best):
    print("=" * 90)
    print(f"Part C — β observables at δ_pi = {DELTA_PI_OPT_MHz:+.2f}, "
          f"δ_prog(π/2) = {dp_best:+.1f}")
    print("=" * 90)
    print(f"  {'β':>5}  {'P1(π)':>10}  {'leak(π)':>10}  "
          f"{'contrast':>10}  {'RMS':>8}  {'quality':>8}")
    p1_s, leak_s, c_s, rms_s = [], [], [], []
    for b in BETA_SCAN_C:
        p1, leak = pi_pulse_populations(T_CAL, float(b), DELTA_PI_OPT_MHz)
        rng = np.random.default_rng(_safe_seed(b, 777))
        kX, kY = measure_ramsey(TAU_NS, T_CAL, float(b), dp_best, +7.0, rng)
        fit = fit_ramsey_mle(TAU_NS, kX, kY, N_SHOTS)
        p1_s.append(p1); leak_s.append(leak)
        c_s.append(fit["contrast"]); rms_s.append(fit["rms_residual"])
        q = "GOOD" if fit["rms_good"] else "bad"
        print(f"  {b:>5.2f}  {p1:>10.6f}  {leak:>10.3e}  "
              f"{fit['contrast']:>10.3f}  {fit['rms_residual']:>8.4f}  {q:>8}")

    p1_s, leak_s, c_s, rms_s = map(np.array, (p1_s, leak_s, c_s, rms_s))
    b_p1 = float(BETA_SCAN_C[np.argmax(p1_s)])
    b_leak = float(BETA_SCAN_C[np.argmin(leak_s)])

    # Only trust contrast β when its RMS was good
    good_mask = rms_s < RMS_GOOD
    if good_mask.sum() > 0:
        idx = np.where(good_mask)[0]
        b_contrast = float(BETA_SCAN_C[idx[np.argmax(c_s[idx])]])
        contrast_note = "GOOD"
    else:
        b_contrast = float("nan")
        contrast_note = "no good fits"

    def curv(x, y, i):
        if i <= 0 or i >= len(x)-1: return 0.0
        h = x[1]-x[0]
        return float((y[i+1]-2*y[i]+y[i-1])/(h*h))

    print()
    print(f"  β_P1       = {b_p1:.2f}  curvature = "
          f"{curv(BETA_SCAN_C, p1_s, np.argmax(p1_s)):+.4f}")
    print(f"  β_leak     = {b_leak:.2f}  curvature = "
          f"{curv(BETA_SCAN_C, -leak_s, np.argmin(leak_s)):+.4f}")
    print(f"  β_contrast = {b_contrast:.2f}  {contrast_note}")
    print(f"  B8 reference: {BETA_REF:.2f}")
    print()
    return {"beta_scan": BETA_SCAN_C.tolist(),
            "p1": p1_s.tolist(), "leak": leak_s.tolist(),
            "contrast": c_s.tolist(), "rms": rms_s.tolist(),
            "beta_from_P1": b_p1, "beta_from_leak": b_leak,
            "beta_from_contrast": b_contrast}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 90)
    print("Block B11 — Ramsey validation with RMS gate and dynamic range")
    print("=" * 90)
    print(f"Operating points:  δ_pi = {DELTA_PI_OPT_MHz:+.2f} MHz (A6)")
    print(f"                   T = {T_CAL} ns,  β = {BETA_REF:.2f},  "
          f"N = {N_SHOTS}")
    print(f"Quality gates:     RMS < {RMS_GOOD}  (shot-noise floor)")
    print(f"                   amplitude ≤ {AMP_MAX}  (P1 physical bound)")
    print()

    scan, dp_best = part_A()
    res_B = part_B(dp_best)
    res_C = part_C(dp_best)

    print("=" * 90)
    print("Summary")
    print("=" * 90)
    good_A = [k for k in scan if scan[k]["rms_good"]]
    print(f"  Part A: {len(good_A)}/{len(scan)} δ_prog passed RMS gate.")
    print(f"          Best: δ_prog = {dp_best:+.1f} MHz")
    print(f"  Part B: {sum(1 for v in res_B.values() if v['rms_good'])}"
          f"/{len(res_B)} truths passed.")
    print(f"  Part C: β_P1 = {res_C['beta_from_P1']:.2f}, "
          f"β_leak = {res_C['beta_from_leak']:.2f}, "
          f"β_contrast = {res_C['beta_from_contrast']:.2f}")
    print()
    print(f"  Empirical δ_opt(π/2) = {dp_best:+.1f} MHz")
    print(f"  Theoretical estimate δ_opt(π)/4 = {DELTA_PI_OPT_MHz/4:+.1f} MHz")
    print(f"  → the /4 scaling is {'CONFIRMED' if abs(dp_best - DELTA_PI_OPT_MHz/4) < 5 else 'NOT confirmed empirically'}")
    print()

    out_dir = ROOT / "experiments" / "calibration" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc)
    outfile = out_dir / f"ramsey_v5_{ts.strftime('%Y%m%dT%H%M%SZ')}.json"
    artifact = {
        "experiment": "ramsey_v5_rms_gate",
        "block": "B11",
        "config": {
            "T_cal_ns": T_CAL, "delta_pi_opt_MHz": DELTA_PI_OPT_MHz,
            "beta_ref": BETA_REF,
            "tau_grid_ns": [float(TAU_NS[0]), float(TAU_NS[-1]), len(TAU_NS)],
            "n_shots": N_SHOTS, "rms_good": RMS_GOOD, "amp_max": AMP_MAX,
        },
        "part_A_scan": {str(k): v for k, v in scan.items()},
        "delta_prog_best_MHz": dp_best,
        "part_B_recovery": {str(k): v for k, v in res_B.items()},
        "part_C_observables": res_C,
        "timestamp_utc": ts.isoformat(),
    }
    with open(outfile, "w") as fh:
        json.dump(artifact, fh, indent=2, allow_nan=False)
    print(f"[OK] Artifact: {outfile.relative_to(ROOT)}")
    print(f"[OK] SHA256: {hashlib.sha256(outfile.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
