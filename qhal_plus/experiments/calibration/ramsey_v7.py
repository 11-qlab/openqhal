#!/usr/bin/env python3
"""
Block B13 — hint-free Ramsey MLE via FFT initialization.

Fixes B12's seed-fragility:
  B12 used delta_hint = delta_prog + delta_truth (cheating — uses truth).
  B12 had seed-dependent convergence: same signal, different noise
  realization, different fit outcome.  6/8 and 4/6 pass rates reflect
  local minima, not physics failures.

  FFT peak-picking from raw data gives an unbiased frequency guess
  without any prior, robust to local minima.  Then L-BFGS-B refines.
  This is the standard recipe for sinusoidal frequency estimation.

Validation:
  Same seeds as B12 → directly comparable.  If FFT init succeeds where
  B12's hint-based grid failed, that isolates the fit bug from the physics.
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
NYQUIST_MHz = 1000.0 / (2.0 * (TAU_NS[1] - TAU_NS[0]))


def _safe_seed(*args) -> int:
    s = 42
    for a in args:
        s = (s * 1000003 + abs(int(round(a * 100)))) % (2**31 - 1)
    return int(s)


# ---------------------------------------------------------------------------
# Physics (identical to B12)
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
# FFT-based initial guess — the key fix
# ---------------------------------------------------------------------------
def fft_initial_guess(taus, kX, kY, N):
    """Peak-pick the fringe frequency from raw X/Y quadrature data.

    Physical signal (ideal):
        X(τ) = C - A·cos(ωτ + φ)
        Y(τ) = C - A·sin(ωτ + φ)
    Define:
        z(τ) = (C - X) + i·(C - Y) = A·e^{i(ωτ + φ)}
    FFT of z gives a peak at +|ω| (ω>0) or −|ω| (ω<0) → signed frequency.
    """
    # Estimate baseline C from mean of both quadratures
    C0 = 0.5 * (float(np.mean(kX)) + float(np.mean(kY))) / N
    C0 = float(np.clip(C0, 0.10, 0.90))

    zx = C0 - kX / N
    zy = C0 - kY / N
    z = zx + 1j * zy
    z = z - z.mean()                              # kill DC

    dt_ns = float(taus[1] - taus[0])
    n_fft = 16 * len(taus)                         # heavy zero-pad
    spec = np.fft.fft(z, n=n_fft)
    freqs_MHz = np.fft.fftfreq(n_fft, d=dt_ns) * 1000.0

    # Restrict to Nyquist (frequencies above are aliases)
    mask = np.abs(freqs_MHz) <= NYQUIST_MHz
    abs_spec = np.where(mask, np.abs(spec), 0.0)
    peak_idx = int(np.argmax(abs_spec))
    f_guess_MHz = float(freqs_MHz[peak_idx])

    # Rough amplitude: 2 × std(z) / sqrt(2) for a sinusoid
    A_guess = float(np.sqrt(2.0) * np.std(z))
    A_guess = float(np.clip(A_guess, 0.05, AMP_MAX - 1e-3))

    return f_guess_MHz, A_guess, C0


# ---------------------------------------------------------------------------
# Fit primitives (same model as B12)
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
    X = np.clip(X, EPS, 1.0 - EPS)
    Y = np.clip(Y, EPS, 1.0 - EPS)
    return float(-(binom.logpmf(kX, N, X).sum() + binom.logpmf(kY, N, Y).sum()))


def fit_ramsey(taus, kX, kY, N):
    """FFT init, then a few L-BFGS-B polish steps from nearby grid points."""
    f0, A0, C0 = fft_initial_guess(taus, kX, kY, N)

    starts = [(f0, A0, C0)]
    # Safety net: coarse grid at ±Nyquist/2 around f0 for pathological cases
    for delta_f in (-NYQUIST_MHz / 4.0, -NYQUIST_MHz / 8.0,
                    NYQUIST_MHz / 8.0, NYQUIST_MHz / 4.0):
        fc = float(np.clip(f0 + delta_f, -NYQUIST_MHz, NYQUIST_MHz))
        starts.append((fc, A0, C0))

    best = None
    for f_init, A_init, C_init in starts:
        res = minimize(
            _neg_log_lik, [f_init, A_init, 0.0, C_init],
            args=(taus, kX, kY, N), method="L-BFGS-B",
            bounds=[(-NYQUIST_MHz, NYQUIST_MHz),
                    (0.0, AMP_MAX), (-4*np.pi, 4*np.pi), (0.0, 1.0)],
            options={"maxiter": 1000, "ftol": 1e-12},
        )
        if res.success and (best is None or res.fun < best.fun):
            best = res
    if best is None:
        raise RuntimeError("FFT init + L-BFGS-B failed")
    d, A, phi, C = best.x
    X_m, Y_m = _model_xy(best.x, taus)
    rms = float(np.sqrt(np.mean((X_m - kX/N)**2 + (Y_m - kY/N)**2) / 2.0))
    contrast = float(2.0 * A)
    return {
        "delta_MHz": float(d),
        "amplitude": float(A),
        "phase_rad": float(phi),
        "offset": float(C),
        "contrast": contrast,
        "rms_residual": rms,
        "rms_good": bool(rms < RMS_GOOD),
        "trustworthy": bool(rms < RMS_GOOD and contrast > MIN_CONTRAST),
        "fft_init_MHz": float(f0),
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
# Sanity — reproduce B12 failures via FFT
# ---------------------------------------------------------------------------
def sanity_reproduce_b12_failures():
    print("=" * 88)
    print("Sanity — re-fit B12's failure cases with FFT init (same seeds)")
    print("=" * 88)
    print(f"  These 4 rows failed in B12.  Same seeds, same data, FFT init.")
    print()
    cases = [
        ("Part A δ_prog=−20", _safe_seed(-20.0), -20.0, +7.0),
        ("Part A δ_prog=−10", _safe_seed(-10.0), -10.0, +7.0),
        ("Part B Δ=+7 at δ_prog=−25", _safe_seed(-25.0, +7.0), -25.0, +7.0),
        ("Part B Δ=−7 at δ_prog=−25", _safe_seed(-25.0, -7.0), -25.0, -7.0),
    ]
    all_pass = True
    for label, seed, dp, dt in cases:
        rng = np.random.default_rng(seed)
        kX, kY = measure_ramsey(TAU_NS, T_CAL, BETA_REF, dp, dt, rng)
        fit = fit_ramsey(TAU_NS, kX, kY, N_SHOTS)
        true_phys = dp + dt
        err = abs(fit["delta_MHz"] - true_phys)
        ok = fit["trustworthy"] and err < 0.5
        all_pass = all_pass and ok
        print(f"  {label:>28}  fit Δ={fit['delta_MHz']:>+9.3f}  "
              f"(true {true_phys:>+8.2f})  "
              f"contrast={fit['contrast']:.3f}  RMS={fit['rms_residual']:.4f}  "
              f"{'✓' if ok else '✗'}")
    print(f"\n  {'ALL PASSED' if all_pass else 'SOME STILL FAIL'}")
    print()
    return all_pass


# ---------------------------------------------------------------------------
# Part A / B / C — identical structure to B12, no hints
# ---------------------------------------------------------------------------
def part_A():
    print("=" * 88)
    print("Part A — δ_prog scan (FFT init, no truth prior)")
    print("=" * 88)
    print(f"  {'δ_prog':>8}  {'δ_phys':>8}  {'FFT init':>9}  "
          f"{'fit Δ':>9}  {'|err|':>7}  {'contrast':>9}  {'RMS':>8}  {'verdict':>10}")
    scan = {}
    for dp in DELTA_PROG_SCAN:
        rng = np.random.default_rng(_safe_seed(dp))
        kX, kY = measure_ramsey(TAU_NS, T_CAL, BETA_REF, dp, +7.0, rng)
        fit = fit_ramsey(TAU_NS, kX, kY, N_SHOTS)
        delta_phys = dp + 7.0
        err = abs(fit["delta_MHz"] - delta_phys)
        verdict = "GOOD" if fit["trustworthy"] else "bad"
        scan[dp] = {"delta_phys_MHz": delta_phys,
                    "fft_init_MHz": fit["fft_init_MHz"],
                    "fit_delta_MHz": fit["delta_MHz"],
                    "err_MHz": err,
                    "contrast": fit["contrast"],
                    "rms": fit["rms_residual"],
                    "trustworthy": fit["trustworthy"]}
        print(f"  {dp:>+8.1f}  {delta_phys:>+8.2f}  {fit['fft_init_MHz']:>+9.2f}  "
              f"{fit['delta_MHz']:>+9.3f}  {err:>7.3f}  "
              f"{fit['contrast']:>9.3f}  {fit['rms_residual']:>8.4f}  {verdict:>10}")
    good = [k for k in scan if scan[k]["trustworthy"]]
    dp_best = min(good, key=lambda k: scan[k]["rms"]) if good else None
    print(f"\n  {len(good)}/{len(scan)} trustworthy.  "
          f"Best: δ_prog = {dp_best:+.1f} MHz" if dp_best else
          f"\n  {len(good)}/{len(scan)} trustworthy.")
    print()
    return scan, dp_best


def part_B(dp_best):
    if dp_best is None:
        print("Part B — SKIPPED (no valid δ_prog)\n")
        return {}
    print("=" * 88)
    print(f"Part B — signed Δ recovery at δ_prog = {dp_best:+.1f} MHz")
    print("=" * 88)
    print(f"  {'truth':>8}  {'δ_phys':>9}  {'fit Δ':>9}  "
          f"{'Δ_est':>9}  {'err':>8}  {'sign':>5}  "
          f"{'contrast':>9}  {'RMS':>8}  {'verdict':>10}")
    out = {}
    for dt in DELTA_TRUTHS_B:
        rng = np.random.default_rng(_safe_seed(dp_best, dt))
        kX, kY = measure_ramsey(TAU_NS, T_CAL, BETA_REF, dp_best, dt, rng)
        fit = fit_ramsey(TAU_NS, kX, kY, N_SHOTS)
        delta_est = fit["delta_MHz"] - dp_best
        sign_ok = fit["trustworthy"] and np.sign(delta_est) == np.sign(dt)
        out[float(dt)] = {"delta_phys_MHz": dp_best + dt,
                          "fit_f_MHz": fit["delta_MHz"],
                          "delta_est_MHz": delta_est,
                          "err_MHz": delta_est - dt,
                          "sign_correct": bool(sign_ok),
                          "contrast": fit["contrast"],
                          "rms": fit["rms_residual"],
                          "trustworthy": fit["trustworthy"]}
        print(f"  {dt:>+8.2f}  {dp_best+dt:>+9.2f}  {fit['delta_MHz']:>+9.3f}  "
              f"{delta_est:>+9.3f}  {delta_est-dt:>+8.3f}  "
              f"{'✓' if sign_ok else '—':>5}  {fit['contrast']:>9.3f}  "
              f"{fit['rms_residual']:>8.4f}  "
              f"{'GOOD' if fit['trustworthy'] else 'bad':>10}")
    n = sum(1 for v in out.values() if v["trustworthy"])
    print(f"\n  {n}/{len(out)} trustworthy.")
    good = [v for v in out.values() if v["trustworthy"]]
    if good:
        print(f"  Max |error|: {max(abs(v['err_MHz']) for v in good):.4f} MHz")
    print()
    return out


def part_C(dp_best):
    if dp_best is None:
        print("Part C — SKIPPED\n")
        return {}
    print("=" * 88)
    print(f"Part C — β observables (δ_pi={DELTA_PI_OPT_MHz:+.2f}, "
          f"δ_prog(π/2)={dp_best:+.1f})")
    print("=" * 88)
    print(f"  {'β':>5}  {'P1(π)':>10}  {'leak(π)':>10}  "
          f"{'contrast':>10}  {'RMS':>8}  {'verdict':>10}")
    p1_s, leak_s, c_s, rms_s, trust_s = [], [], [], [], []
    for b in BETA_SCAN_C:
        p1, leak = pi_pulse_populations(T_CAL, float(b), DELTA_PI_OPT_MHz)
        rng = np.random.default_rng(_safe_seed(b, 777))
        kX, kY = measure_ramsey(TAU_NS, T_CAL, float(b), dp_best, +7.0, rng)
        fit = fit_ramsey(TAU_NS, kX, kY, N_SHOTS)
        p1_s.append(p1); leak_s.append(leak)
        c_s.append(fit["contrast"]); rms_s.append(fit["rms_residual"])
        trust_s.append(fit["trustworthy"])
        print(f"  {b:>5.2f}  {p1:>10.6f}  {leak:>10.3e}  "
              f"{fit['contrast']:>10.3f}  {fit['rms_residual']:>8.4f}  "
              f"{'GOOD' if fit['trustworthy'] else 'bad':>10}")

    p1_s = np.array(p1_s); leak_s = np.array(leak_s)
    c_s = np.array(c_s); trust_s = np.array(trust_s)
    b_p1 = float(BETA_SCAN_C[np.argmax(p1_s)])
    b_leak = float(BETA_SCAN_C[np.argmin(leak_s)])
    if trust_s.any():
        idx = np.where(trust_s)[0]
        # Report contrast spread among trustworthy points (is it flat?)
        c_good = c_s[idx]
        c_spread = float(c_good.max() - c_good.min())
        b_contrast = float(BETA_SCAN_C[idx[np.argmax(c_good)]])
    else:
        c_spread = float("nan"); b_contrast = float("nan")

    print()
    print(f"  β_P1       = {b_p1:.2f}")
    print(f"  β_leak     = {b_leak:.2f}")
    print(f"  β_contrast = {b_contrast:.2f}  "
          f"(contrast spread among good fits: {c_spread:.4f})")
    if c_spread < 0.05:
        print(f"  → contrast is FLAT in β (spread {c_spread:.4f} below shot noise)")
        print(f"    Confirms B10: contrast is not a β observable")
    print(f"  B8 reference: {BETA_REF:.2f}")
    print()
    return {"beta_scan": BETA_SCAN_C.tolist(),
            "p1": p1_s.tolist(), "leak": leak_s.tolist(),
            "contrast": c_s.tolist(), "trustworthy": trust_s.tolist(),
            "beta_from_P1": b_p1, "beta_from_leak": b_leak,
            "beta_from_contrast": b_contrast,
            "contrast_spread_trustworthy": c_spread}


def main():
    print("=" * 88)
    print("Block B13 — hint-free Ramsey MLE via FFT initialization")
    print("=" * 88)
    print(f"  Nyquist: {NYQUIST_MHz:.1f} MHz")
    print(f"  Quality gates: RMS < {RMS_GOOD}, contrast > {MIN_CONTRAST}")
    print(f"  Init: FFT peak-pick (no truth prior)")
    print()

    sanity_ok = sanity_reproduce_b12_failures()
    scan, dp_best = part_A()
    res_B = part_B(dp_best)
    res_C = part_C(dp_best)

    print("=" * 88)
    print("Summary")
    print("=" * 88)
    print(f"  Sanity (re-fit B12 failures): {'✓ PASS' if sanity_ok else '✗ FAIL'}")
    if dp_best is not None:
        n_good_A = sum(1 for k in scan if scan[k]["trustworthy"])
        n_good_B = sum(1 for v in res_B.values() if v["trustworthy"])
        print(f"  Part A: {n_good_A}/{len(scan)} trustworthy  "
              f"(B12 hint-assisted: 6/8)")
        print(f"  Part B: {n_good_B}/{len(res_B)} trustworthy  "
              f"(B12: 4/6)")
        print(f"  Part C: β_P1={res_C['beta_from_P1']:.2f} "
              f"(B8 ref {BETA_REF:.2f}),  "
              f"contrast spread = {res_C['contrast_spread_trustworthy']:.4f}")
    print()

    out_dir = ROOT / "experiments" / "calibration" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc)
    outfile = out_dir / f"ramsey_v7_{ts.strftime('%Y%m%dT%H%M%SZ')}.json"
    artifact = {
        "experiment": "ramsey_v7_fft_init",
        "block": "B13",
        "sanity_b12_failures_refit_pass": bool(sanity_ok),
        "config": {"T_cal_ns": T_CAL, "delta_pi_opt_MHz": DELTA_PI_OPT_MHz,
                    "nyquist_MHz": float(NYQUIST_MHz), "n_shots": N_SHOTS,
                    "rms_good": RMS_GOOD, "min_contrast": MIN_CONTRAST},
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
